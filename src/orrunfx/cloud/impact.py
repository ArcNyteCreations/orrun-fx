"""Test impact selection for pull requests: run only the test files a change can affect.

Two maps, best first:

1. **Coverage map** from main's last full Linux run (``--cov-context=test``): for every source file, the test
   files whose tests executed a line of it. This is the precise one: the app's engine imports nearly every
   package, so by imports alone over half the suite "depends" on any module, but only the cloth tests ever
   run cloth grading code.
2. **Static import graph** over ``src/orrunfx`` and ``tests``, for files the coverage map doesn't know (new
   files, test helpers, code no test ran): a test file is affected when it (or a ``conftest.py`` above it, or
   a helper it imports) imports a changed module, directly or through other modules. Strings naming
   ``orrunfx.<module>`` (``importlib``, ``python -m``) count as imports too.

With the diff, a change inside functions selects only the test files that ran those functions on main
(a change at module or class level, or to a function main never ran, uses the whole file). A changed test
file always runs itself; changed test data runs the test files that name it.

The selection falls back to the whole suite whenever it can't be trusted:

* a shared file changed (pyproject, tests.yml, root conftest/helpers, ``orrunfx/__init__.py``),
* a changed module is imported (through the graph) by more than ``SHARED_FRACTION`` of all test files,
  so it is core code and the "selection" would be most of the suite anyway,
* a changed file is neither docs, a Python module of ours, nor a data file inside a package we can map,
* the changed-file list is empty or missing.

Main and the nightly always run everything (tests.yml only uses this on pull requests).

CLI: ``python -m orrunfx.cloud.impact select --changed changed.txt [--map impact-map.json]`` prints
``all`` or the selected test files, one per line; ``build-map --coverage .coverage --out impact-map.json``
writes the coverage map (main's Linux job).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

SHARED_FRACTION = 0.8  # Tora 2026-12-13: at 0.5 three in four PRs ran everything (core modules)
SHARED_FILES = re.compile(
    r"^(pyproject\.toml|setup\.cfg|\.github/workflows/tests\.yml|tests/conftest\.py|tests/orrunfx_testing\.py"
    r"|tests/orrunfx_strategies\.py|src/orrunfx/__init__\.py)$"
)
# Paths that never change test results here (their own workflows test them, or they are prose).
IGNORED = re.compile(r"(\.md$|^docs/|^LICENSE|^\.github/workflows/(?!tests\.yml)|^experimental/|^packages/splatchar/(?!.*\.py$)"
                     r"|^\.gitignore$|^\.claude/)")
_MOD_STRING = re.compile(r"\borrunfx(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def _module_name(path: Path, root: Path) -> str | None:
    """Dotted name of a Python file under src/ or tests/ (tests modules are named ``tests.x.y``)."""
    rel = path.relative_to(root)
    parts = list(rel.with_suffix("").parts)
    if parts[0] == "src":
        parts = parts[1:]
    elif parts[0] != "tests":
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path, mod: str) -> set[str]:
    """Modules ``path`` names: import statements (relative ones resolved) and ``orrunfx.x`` strings."""
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return set()
    pkg = mod if path.name == "__init__.py" else mod.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = pkg.split(".")
                up = up[: len(up) - (node.level - 1)] if node.level > 1 else up
                base = ".".join([*up, base] if base else up)
            out.add(base)
            out.update(f"{base}.{a.name}" for a in node.names)  # "from pkg import submodule"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.update(_MOD_STRING.findall(node.value))
    # tests import their helpers by bare name (pythonpath includes tests/ via rootdir conftest)
    return out


class Graph:
    def __init__(self, root: Path):
        self.root = root
        self.files: dict[str, Path] = {}
        for base in ("src/orrunfx", "tests"):
            for p in sorted((root / base).rglob("*.py")):
                if "__pycache__" in p.parts or "_out" in p.parts:
                    continue
                name = _module_name(p, root)
                if name:
                    self.files[name] = p
        # bare-name helpers in tests/ (e.g. ``import orrunfx_testing``) resolve to tests.<name>
        self._bare = {n.rpartition(".")[2]: n for n in self.files if n.startswith("tests.") and n.count(".") == 1}
        self.deps: dict[str, set[str]] = {n: self._resolve(_imports(p, n)) for n, p in self.files.items()}

    def _resolve(self, names: set[str]) -> set[str]:
        out = set()
        for name in names:
            if name in self._bare:
                name = self._bare[name]
            # longest known module prefix: "orrunfx.core.engine.Engine" -> "orrunfx.core.engine"
            while name and name not in self.files:
                name = name.rpartition(".")[0]
            if name:
                out.add(name)
                # importing a package runs its __init__, and every parent package's __init__
                parent = name.rpartition(".")[0]
                while parent:
                    if parent in self.files:
                        out.add(parent)
                    parent = parent.rpartition(".")[0]
        return out

    def test_files(self) -> list[str]:
        return [n for n, p in self.files.items() if n.startswith("tests.") and p.name.startswith("test_")]

    def closure(self, start: str) -> set[str]:
        seen, todo = set(), [start]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo.extend(self.deps.get(n, ()))
        return seen

    def test_closure(self, test: str) -> set[str]:
        """Everything a test file loads: itself, conftest.py files above it, and their imports."""
        seen = self.closure(test)
        parts = test.split(".")
        for i in range(1, len(parts)):
            conf = ".".join([*parts[:i], "conftest"])
            if conf in self.files:
                seen |= self.closure(conf)
        return seen


def _functions(source: str) -> list[tuple[int, int, str]]:
    """(first line, last line, qualified name) of every function, innermost last for equal starts."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[tuple[int, int, str]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                out.append((child.lineno, child.end_lineno or child.lineno, name))
                walk(child, f"{name}.")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _innermost(funcs: list[tuple[int, int, str]], line: int) -> str | None:
    best = None
    for lo, hi, name in funcs:
        if lo <= line <= hi and (best is None or lo >= best[0]):
            best = (lo, name)
    return best[1] if best else None


def _changed_lines(patch: str) -> list[int]:
    """New-file line numbers a unified diff adds, edits or deletes at (a deletion marks the next line)."""
    lines: list[int] = []
    new = 0
    for row in patch.splitlines():
        if row.startswith("@@"):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", row)
            new = int(m.group(1)) if m else 0
        elif row.startswith("+"):
            lines.append(new)
            new += 1
        elif row.startswith("-"):
            lines.append(max(new, 1))
        elif not row.startswith("\\"):
            new += 1
    return lines


def _changed_functions(path: Path, patch: str | None) -> set[str] | None:
    """Functions a patch touches, or None when it touches module or class level (or there is no patch)."""
    if not patch:
        return None
    try:
        funcs = _functions(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    names: set[str] = set()
    for line in _changed_lines(patch):
        name = _innermost(funcs, line)
        if name is None:
            return None
        names.add(name)
    return names


def select(root: Path, changed: list, shared_fraction: float = SHARED_FRACTION,
           cov_map: dict | None = None) -> tuple[list[str] | None, str]:
    """(test file paths, reason); ``None`` means run the whole suite.

    ``changed`` holds paths, or GitHub's PR file entries (``filename``, ``status``, ``patch``): with a patch
    and a coverage map, a change inside functions selects only the test files that ran those functions.
    """
    entries = [c if isinstance(c, dict) else {"filename": c} for c in changed]
    entries = [e for e in entries if str(e.get("filename", "")).strip()]
    if not entries:
        return None, "no changed-file list"
    g = Graph(root)
    tests = g.test_files()
    closures = {t: g.test_closure(t) for t in tests}
    by_path = {str(p.relative_to(root)).replace("\\", "/"): n for n, p in g.files.items()}
    covered = (cov_map or {}).get("files", {})
    hit: dict[str, set[str] | None] = {}  # module -> changed functions (None: the whole file)
    direct: set[str] = set()

    def add(mod: str, funcs: set[str] | None) -> None:
        if mod in hit and hit[mod] is None:
            return
        hit[mod] = None if funcs is None else (hit.get(mod) or set()) | funcs

    for e in entries:
        f = e["filename"].strip()
        if SHARED_FILES.match(f):
            return None, f"shared file changed: {f}"
        if IGNORED.search(f):
            continue
        if f.startswith("packages/splatchar/"):
            # its own char-* workflows test it; only our modules that import it can break
            for n, mp in g.files.items():
                if "splatchar" in mp.read_text(encoding="utf-8", errors="replace"):
                    add(n, None)
            continue
        p = root / f
        if f.endswith(".py") and (f.startswith("src/orrunfx/") or f.startswith("tests/")):
            name = _module_name(p, root)
            if not p.exists() or e.get("status") == "removed":  # who imported it is unknown now
                return None, f"module removed: {f}"
            if name in closures:
                direct.add(name)
            else:
                add(name, _changed_functions(p, e.get("patch")))
            continue
        if f.startswith("tests/"):
            # test data (saved scenes, grooms, golden images): the test files that name it or its folder
            stem, folder = Path(f).name, Path(f).parent.name
            users = {t for t in tests if stem in g.files[t].read_text(encoding="utf-8", errors="replace")}
            users = users or {t for t in tests if f'"{folder}"' in g.files[t].read_text(encoding="utf-8", errors="replace")}
            if not users:
                return None, f"can't map {f} to a test"
            direct |= users
            continue
        if f.startswith("src/orrunfx/"):
            # data file (toml, json, shader): every module of the folder that holds it
            folder = Path(f).parent
            mods = [n for n, mp in g.files.items() if mp.parent.relative_to(root) == folder]
            if not mods:
                return None, f"can't map {f} to a module"
            for m in mods:
                add(m, None)
            continue
        return None, f"unmapped change: {f}"

    selected = set(direct)
    for mod, funcs in hit.items():
        path = str(g.files[mod].relative_to(root)).replace("\\", "/")
        entry = covered.get(path)
        if isinstance(entry, list):  # version 1 map: file level only
            entry = {"tests": entry, "funcs": {}}
        entry = entry or {"tests": [], "funcs": {}}
        users: set[str] = set()
        if funcs is not None and all(fn in entry["funcs"] for fn in funcs):
            # every changed function is one main's run knows: the test files that ran it
            for fn in funcs:
                users |= {by_path[t] for t in entry["funcs"][fn] if t in by_path}
            why_mod = f"{mod} ({', '.join(sorted(funcs))[:80]})"
        else:
            users = {by_path[t] for t in entry["tests"] if t in by_path}
            if not users:  # not in the coverage map (new file, helper, never run): fall back to imports
                users = {t for t, c in closures.items() if mod in c}
            why_mod = mod
        if len(users) > shared_fraction * len(tests):
            return None, f"{why_mod} is shared by {len(users)}/{len(tests)} test files"
        selected |= users
    paths = sorted(str(g.files[t].relative_to(root)).replace("\\", "/") for t in selected)
    return paths, f"{len(paths)}/{len(tests)} test files affected"


def build_map(coverage_file: Path, root: Path) -> dict:
    """{"files": {src path: {"tests": [...], "funcs": {qualname: [...]}}}}: which test files ran each source
    file and each function in it, from a coverage file recorded with ``--cov-context=test``."""
    from coverage import CoverageData  # dev dependency (pytest-cov); only main's Linux job builds the map

    data = CoverageData(basename=str(coverage_file))
    data.read()
    root = root.resolve()
    files: dict[str, dict] = {}
    for measured in data.measured_files():
        try:
            rel = str(Path(measured).resolve().relative_to(root)).replace("\\", "/")
            source = Path(measured).read_text(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            continue
        funcs = _functions(source)
        all_tests: set[str] = set()
        per_func: dict[str, set[str]] = {name: set() for _, _, name in funcs}
        for line, ctxs in data.contexts_by_lineno(measured).items():
            owners = {ctx.split("::", 1)[0] for ctx in ctxs}
            owners = {t for t in owners if t.startswith("tests/") and t.endswith(".py")}
            if not owners:
                continue
            all_tests |= owners
            fn = _innermost(funcs, line)
            if fn is not None:
                per_func[fn] |= owners
        files[rel] = {"tests": sorted(all_tests), "funcs": {k: sorted(v) for k, v in per_func.items()}}
    return {"version": 2, "files": files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="print 'all' or the affected test files")
    s.add_argument("--root", default=".")
    s.add_argument("--changed", required=True, help="file with one changed path, or one PR files API JSON object, per line ('-' = stdin)")
    s.add_argument("--map", help="coverage map JSON from main (missing or unreadable: imports only)")
    b = sub.add_parser("build-map", help="coverage map from a .coverage file with test contexts")
    b.add_argument("--root", default=".")
    b.add_argument("--coverage", default=".coverage")
    b.add_argument("--out", default="impact-map.json")
    a = ap.parse_args(argv)
    if a.cmd == "build-map":
        m = build_map(Path(a.coverage), Path(a.root))
        Path(a.out).write_text(json.dumps(m, separators=(",", ":")), encoding="utf-8")
        print(f"test impact map: {len(m['files'])} source files", file=sys.stderr)
        return 0
    text = sys.stdin.read() if a.changed == "-" else Path(a.changed).read_text(encoding="utf-8")
    # either plain paths, or one JSON object per line from the PR files API (filename, status, patch)
    changed = [json.loads(row) if row.lstrip().startswith("{") else row for row in text.splitlines() if row.strip()]
    cov_map = None
    if a.map:
        try:
            cov_map = json.loads(Path(a.map).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("::warning::test impact: no coverage map from main; using imports only", file=sys.stderr)
    paths, why = select(Path(a.root).resolve(), changed, cov_map=cov_map)
    print(f"::notice::test impact: {why}", file=sys.stderr)
    print("all" if paths is None else "\n".join(paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
