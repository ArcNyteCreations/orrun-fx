# SPDX-License-Identifier: GPL-3.0-or-later
"""Licence audit and THIRD_PARTY_NOTICES.txt for the Windows app (PRE_RELEASE 2.5, docs/LICENSING.md).

    python packaging/release/notices.py --frozen dist/orrunfx [--cargo native/orrunfx-core/Cargo.toml]
    python packaging/release/notices.py --table          # markdown table of the environment, for the docs

Finds what ships: the Python distributions whose modules PyInstaller froze into ``--frozen`` (without it,
the installed requirements of orrunfx[zozo] and splatchar, followed recursively), the Rust crates linked into the compiled core
(``cargo metadata``, normal dependencies only), the components the installer bundles (components.toml
``bundle = true``) and the extras in packaging/release/licences.toml (CPython, PyInstaller's bootloader,
Qt). Each one's licence is checked against that file's policy and its licence texts are collected.

Writes ``<frozen>/THIRD_PARTY_NOTICES.txt`` (or ``--out``). Exits 1, listing the culprits, when something
ships under a licence the policy does not allow, or with no licence we can read. The windows-app job runs
it after PyInstaller, so a new dependency with a bad licence stops the installer build.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICY = HERE / "licences.toml"
TEXTS = HERE / "licence-texts"
COMPONENTS = ROOT / "src" / "orrunfx" / "components" / "components.toml"
OUR_OWN = ("orrunfx", "splatchar", "orrunfx-core", "orrunrender")  # our GPL code (LICENSE.txt beside the notices), not third party
_LICENCE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|THIRDPARTY|THIRD_PARTY|OFL|AUTHORS)", re.I)

# licence strings seen in metadata that are not SPDX, and what they mean
_ALIASES = {
    "mit": "MIT", "mit license": "MIT", "bsd-3-clause": "BSD-3-Clause", "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0", "apache software license": "Apache-2.0", "apache license 2.0": "Apache-2.0",
    "isc license (iscl)": "ISC", "isc license": "ISC", "isc": "ISC", "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "gnu general public license v3 or later (gplv3+)": "GPL-3.0-or-later", "gplv3": "GPL-3.0-only",
    "python software foundation license": "PSF-2.0",
}


def canon(name: str) -> str:
    """PEP 503 name: pyside6-essentials, praat-parselmouth."""
    return re.sub(r"[-_.]+", "-", name).lower()


# ---------------------------------------------------------------------------------------------- SPDX
def _tokens(expr: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", expr)


def spdx_ok(expr: str, allowed: set[str]) -> bool:
    """True when the SPDX expression can be met with allowed licences (AND: all parts, OR: any choice).
    ``X WITH Y`` is one licence id and must be allowed as written. Unparsable expressions are not ok."""
    toks = _tokens(expr)
    pos = 0

    def atom() -> bool:
        nonlocal pos
        if pos >= len(toks):
            raise ValueError(expr)
        if toks[pos] == "(":
            pos += 1
            v = disj()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError(expr)
            pos += 1
            return v
        lic = toks[pos]
        pos += 1
        if pos + 1 < len(toks) and toks[pos] == "WITH":
            lic = f"{lic} WITH {toks[pos + 1]}"
            pos += 2
        if lic.endswith("+"):  # old-style "GPL-2.0+"
            lic = lic[:-1] + "-or-later"
        return lic in allowed

    def conj() -> bool:
        nonlocal pos
        v = atom()
        while pos < len(toks) and toks[pos] == "AND":
            pos += 1
            v = atom() and v
        return v

    def disj() -> bool:
        nonlocal pos
        v = conj()
        while pos < len(toks) and toks[pos] == "OR":
            pos += 1
            v = conj() or v
        return v

    try:
        v = disj()
        return v and pos == len(toks)
    except ValueError:
        return False


# --------------------------------------------------------------------------------------------- model
@dataclass
class Item:
    kind: str  # "python", "rust", "component", "extra"
    name: str
    version: str
    licence: str  # SPDX expression, "" when unknown
    texts: list[tuple[str, str]] = field(default_factory=list)  # (title, text)
    note: str = ""
    source: str = ""  # where the licence came from: metadata, override, classifier, ...


def load_policy(path: Path = POLICY) -> dict:
    pol = tomllib.loads(path.read_text(encoding="utf-8"))
    pol["override"] = {canon(k): v for k, v in pol.get("override", {}).items()}
    pol["build_only"] = {canon(n) for n in pol.get("build_only", [])}
    return pol


def verdict(item: Item, pol: dict) -> str:
    """'ok', 'note' (ships under a licence accepted with a note) or 'bad'."""
    if not item.licence:
        return "bad"
    free = set(pol["allowed"])
    if spdx_ok(item.licence, free):
        return "ok"
    if spdx_ok(item.licence, free | set(pol.get("accepted_with_note", []))):
        return "note"
    return "bad"


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _python_licence(d: md.Distribution, pol: dict) -> tuple[str, str]:
    name = canon(d.metadata["Name"])
    o = pol["override"].get(name)
    if o and ("versions" not in o or d.version in o["versions"]):  # versions: the override fits only those
        return o["licence"], "override"
    expr = d.metadata.get("License-Expression")
    if expr:
        return expr.strip(), "metadata"
    lic = (d.metadata.get("License") or "").strip()
    if lic and "\n" not in lic and len(lic) < 60:
        alias = _ALIASES.get(lic.lower())
        if alias:
            return alias, "license field"
    cls = [c.split("::")[-1].strip() for c in d.metadata.get_all("Classifier") or [] if c.startswith("License ::")]
    mapped = {_ALIASES.get(c.lower()) for c in cls} - {None}
    if len(mapped) == 1:
        return mapped.pop(), "classifier"
    return "", ""


def _python_texts(d: md.Distribution) -> list[tuple[str, str]]:
    out, seen = [], set()
    base = Path(str(d.locate_file("")))
    files = [str(f) for f in d.files or []]
    named = [f for f in files if ".dist-info/" in f and _LICENCE_FILE.match(f.rsplit("/", 1)[-1])]
    named += [f for f in files if ".dist-info/licenses/" in f and f not in named]
    for f in sorted(set(named)):
        text = _read(base / f)
        if text and text not in seen:
            seen.add(text)
            out.append((f.split(".dist-info/", 1)[1], text))
    return out


def import_names(d: md.Distribution) -> set[str]:
    top = d.read_text("top_level.txt")
    names = {n.strip() for n in top.split()} if top else set()
    for f in d.files or []:
        first = f.parts[0]
        if first.endswith((".dist-info", ".egg-info", ".data")) or first in ("..", "__pycache__", "bin", "share"):
            continue
        names.add(first.split(".", 1)[0])
    return {n for n in names if n}


def frozen_modules(frozen: Path) -> set[str]:
    """Top-level module and folder names inside a PyInstaller one-folder app (its _internal folder and the
    PYZ archive inside the exe)."""
    names: set[str] = set()
    internal = frozen / "_internal"
    for p in (internal if internal.is_dir() else frozen).iterdir():
        names.add(p.name.split(".", 1)[0])
    exe = next((p for p in frozen.glob("orrunfx*") if p.is_file() and p.suffix in ("", ".exe")), None)
    if exe is not None:
        try:
            from PyInstaller.archive.readers import CArchiveReader  # build env only

            arch = CArchiveReader(str(exe))
            for entry in arch.toc:
                if entry.endswith(".pyz"):
                    for mod in arch.open_embedded_archive(entry).toc:
                        names.add(mod.split(".", 1)[0])
        except Exception as e:  # noqa: BLE001 - _internal still counts; say what was missed
            print(f"notices: could not read the PYZ archive in {exe.name} ({e}); using _internal only", file=sys.stderr)
    return names


def app_closure(roots: tuple[tuple[str, tuple[str, ...]], ...] = (("orrunfx", ("zozo",)), ("splatchar", ()))) -> set[str]:
    """Names of the installed distributions the app depends on (its requirements, with the extras the
    installer build installs, followed recursively). Without a frozen app, this is what would ship."""
    from packaging.requirements import Requirement

    out: set[str] = set()
    todo = [(canon(n), extras) for n, extras in roots]
    while todo:
        name, extras = todo.pop()
        if name in out:
            continue
        try:
            d = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        out.add(name)
        for line in d.requires or []:
            r = Requirement(line)
            if r.marker is None or any(r.marker.evaluate({"extra": e}) for e in (*extras, "")):
                todo.append((canon(r.name), tuple(r.extras)))
    return out - set(OUR_OWN)


def python_items(pol: dict, frozen: Path | None) -> list[Item]:
    mods = frozen_modules(frozen) if frozen else None
    closure = None if frozen else app_closure()
    items, seen = [], set()
    for d in md.distributions():
        name = canon(d.metadata["Name"] or "")
        if not name or name in seen or name in pol["build_only"] or name in OUR_OWN:
            continue
        if mods is not None and not (import_names(d) & mods):
            continue
        if closure is not None and name not in closure:
            continue
        seen.add(name)
        lic, src = _python_licence(d, pol)
        items.append(Item("python", d.metadata["Name"], d.version, lic, _python_texts(d), source=src))
    return sorted(items, key=lambda i: i.name.lower())


def rust_items(manifest: Path) -> list[Item]:
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(manifest),
         "--filter-platform", "x86_64-pc-windows-msvc"], check=True, capture_output=True, text=True).stdout)
    pkgs = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    keep, todo = set(), [root]
    while todo:  # crates linked into the library: follow normal (not build or dev) dependencies only
        nid = todo.pop()
        if nid in keep:
            continue
        if any("proc-macro" in t["kind"] for t in pkgs[nid]["targets"]):
            continue  # runs in the compiler; neither it nor its dependencies end up in the library
        keep.add(nid)
        for dep in nodes[nid]["deps"]:
            if any(k["kind"] is None for k in dep["dep_kinds"]):
                todo.append(dep["pkg"])
    items = []
    for nid in sorted(keep - {root}, key=lambda i: pkgs[i]["name"]):
        p = pkgs[nid]
        folder = Path(p["manifest_path"]).parent
        texts = [(f.name, _read(f)) for f in sorted(folder.iterdir()) if f.is_file() and _LICENCE_FILE.match(f.name)]
        lic = (p.get("license") or "").replace("/", " OR ")
        items.append(Item("rust", p["name"], p["version"], lic, [t for t in texts if t[1]], source="Cargo.toml"))
    return items


def component_items(frozen: Path | None) -> list[Item]:
    comps = tomllib.loads(COMPONENTS.read_text(encoding="utf-8"))["component"]
    items = []
    for c in comps:
        if not c.get("bundle"):
            continue
        texts: list[tuple[str, str]] = []
        if frozen is not None:
            dest = Path(c["dest"].replace("{components}", str(frozen / "components")))
            for f in sorted(dest.rglob("*")) if dest.exists() else []:
                if f.is_file() and _LICENCE_FILE.match(f.name):
                    texts.append((f.relative_to(frozen).as_posix(), _read(f)))
        lic = c["licence"]
        items.append(Item("component", c["name"], str(c.get("version", "")), lic, texts,
                          note=f"Bundled by the installer ({c.get('homepage') or c.get('licence_url', '')}).",
                          source="components.toml"))
    return items


def extra_items(pol: dict) -> list[Item]:
    items = []
    for e in pol.get("extra", []):
        ref, texts = e["text"], []
        if ref == "python":
            for cand in (Path(sys.base_prefix) / "LICENSE.txt",
                         Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"):
                if cand.exists():
                    texts.append((f"Python {sys.version.split()[0]} LICENSE.txt", _read(cand)))
                    break
        elif ref.startswith("dist:"):
            try:
                texts = _python_texts(md.distribution(ref[5:]))
            except md.PackageNotFoundError:
                pass
        elif ref.startswith("file:"):
            texts.append((ref[5:], _read(TEXTS / ref[5:])))
        version = sys.version.split()[0] if ref == "python" else ""
        items.append(Item("extra", e["name"], version, e["licence"], [t for t in texts if t[1]], note=e.get("note", ""),
                          source="licences.toml"))
    return items


def _fallback_text(item: Item) -> list[tuple[str, str]]:
    """Canonical texts (packaging/release/licence-texts) for the licences named, when a package ships none."""
    out = []
    for lic in sorted(set(re.findall(r"[A-Za-z0-9.+-]+", item.licence)) - {"AND", "OR", "WITH"}):
        p = TEXTS / f"{lic}.txt"
        if p.exists():
            out.append((f"{lic} (standard text; the package ships none)", _read(p)))
    return out


# ---------------------------------------------------------------------------------------------- output
def audit(items: list[Item], pol: dict) -> list[str]:
    problems = []
    for it in items:
        v = verdict(it, pol)
        if v == "bad":
            why = f"licence '{it.licence}' is not allowed" if it.licence else "no licence found (add an override)"
            problems.append(f"{it.kind} {it.name} {it.version}: {why}")
        if not it.texts:
            it.texts = _fallback_text(it)
        if not it.texts:
            problems.append(f"{it.kind} {it.name} {it.version}: no licence text found")
    return problems


def render(items: list[Item], app_version: str) -> str:
    rule = "=" * 100
    head = [
        f"Orrun FX {app_version}: third-party notices",
        "",
        "Orrun FX is free software under the GNU General Public License, version 3 or later (LICENSE.txt in this",
        "folder), with an additional permission to combine it with NVIDIA's CUDA libraries",
        "(LICENSE-CUDA-EXCEPTION.txt). Its source code, and how to get the source of the GPL and LGPL parts below, is described in",
        "docs/LICENSING.md at https://github.com/ArcNyteCreations/orrun-fx (the release's tag holds the exact source).",
        "",
        "This app contains the following third-party software, each under its own licence:",
        "",
    ]
    for it in items:
        head.append(f"  {it.name} {it.version}".rstrip() + f"  ({it.licence})")
    out = ["\n".join(head)]
    for it in items:
        block = [rule, f"{it.name} {it.version}".rstrip(), f"Licence: {it.licence}"]
        if it.note:
            block.append(it.note)
        for title, text in it.texts:
            block += ["", f"--- {title} ---", "", text]
        out.append("\n".join(block))
    return "\n\n".join(out) + "\n"


def table(items: list[Item], pol: dict) -> str:
    rows = ["| Kind | Name | Version | Licence | Status |", "| --- | --- | --- | --- | --- |"]
    for it in items:
        rows.append(f"| {it.kind} | {it.name} | {it.version} | {it.licence or '?'} | {verdict(it, pol)} |")
    return "\n".join(rows) + "\n"


def collect(frozen: Path | None, cargo: Path | None, pol: dict) -> list[Item]:
    items = python_items(pol, frozen)
    if cargo is not None:
        items += rust_items(cargo)
    return items + component_items(frozen) + extra_items(pol)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frozen", type=Path, help="the PyInstaller app folder (dist/orrunfx)")
    ap.add_argument("--cargo", type=Path, help="Cargo.toml of the compiled core, to list its crates")
    ap.add_argument("--out", type=Path, help="notices file (default <frozen>/THIRD_PARTY_NOTICES.txt)")
    ap.add_argument("--table", action="store_true", help="print a markdown table instead of writing notices")
    a = ap.parse_args(argv)
    pol = load_policy()
    items = collect(a.frozen, a.cargo, pol)
    problems = audit(items, pol)
    if a.table:
        sys.stdout.write(table(items, pol))
    else:
        out = a.out or (a.frozen / "THIRD_PARTY_NOTICES.txt" if a.frozen else None)
        if out is None:
            ap.error("--out or --frozen is needed")
        sys.path.insert(0, str(ROOT / "src"))
        from orrunfx import __version__

        out.write_text(render(items, __version__), encoding="utf-8")
        if a.frozen:  # the GPL's own text and our section 7 permission go beside the notices
            for src, dst in (("LICENSE", "LICENSE.txt"), ("LICENSE-CUDA-EXCEPTION.txt", "LICENSE-CUDA-EXCEPTION.txt")):
                (a.frozen / dst).write_text((ROOT / src).read_text(encoding="utf-8"), encoding="utf-8")
        print(f"notices: {len(items)} entries -> {out}")
    for it in items:
        if verdict(it, pol) == "note":
            print(f"notices: {it.name} ships under '{it.licence}' (accepted with a note, docs/LICENSING.md)")
    if problems:
        print("notices: licence audit failed (packaging/release/licences.toml):", *problems, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
