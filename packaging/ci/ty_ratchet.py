"""Type-check ratchet for the main package (backlog B41).

`ty` (Astral's type checker, pinned in tests.yml) still reports a few thousand diagnostics on src/orrunfx,
most of them from untyped dicts of solvers and numpy unions. Fixing them all at once is not the goal; not
adding more is. This runs `ty check src/orrunfx`, counts the diagnostics per file and compares them with
packaging/ci/ty-baseline.json:

- a file with more diagnostics than its baseline fails the check, and its diagnostics are printed;
- a file with fewer is fine; `--update` writes the lower counts back so the ratchet tightens.

    python packaging/ci/ty_ratchet.py            # check (CI: tests.yml, Linux 3.13 job)
    python packaging/ci/ty_ratchet.py --update   # rewrite the baseline after fixing diagnostics

Rule settings are in pyproject.toml [tool.ty]. A new file starts at zero. When a diagnostic is wrong (ty
cannot see a dynamic attribute), prefer a precise annotation; `# ty: ignore[rule]` only as a last resort.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "packaging" / "ci" / "ty-baseline.json"
TARGET = "src/orrunfx"
# concise output: `path:line:col: severity[rule] message`
LINE = re.compile(r"^(?P<path>[^:\s]+\.pyi?):\d+:\d+: (?:error|warning)\[")


def run_ty(python: str | None) -> list[str]:
    cmd = ["ty", "check", TARGET, "--output-format", "concise", "--no-progress"]
    if python:
        cmd += ["--python", python]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode not in (0, 1):  # 0 clean, 1 diagnostics found; anything else is ty failing to run
        sys.exit(f"ty failed to run (exit {p.returncode}):\n{p.stderr}")
    return [ln for ln in p.stdout.splitlines() if LINE.match(ln)]


def counts(diags: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(LINE.match(d)["path"].replace("\\", "/") for d in diags).items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--update", action="store_true", help="write the current counts as the new baseline")
    ap.add_argument("--python", help="environment ty resolves imports from (default: the active one)")
    a = ap.parse_args(argv)
    diags = run_ty(a.python)
    now = counts(diags)
    if a.update:
        # only ever lowers a file's count (new files start at their current count); raising it is a hand edit
        old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
        now = {f: min(n, old.get(f, n)) for f, n in now.items()}
        BASELINE.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")
        print(f"baseline: {sum(now.values())} diagnostics in {len(now)} files")
        return 0
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    worse = {f: (base.get(f, 0), n) for f, n in now.items() if n > base.get(f, 0)}
    better = sum(max(0, b - now.get(f, 0)) for f, b in base.items())
    print(f"ty: {sum(now.values())} diagnostics (baseline {sum(base.values())}), {len(worse)} file(s) worse")
    for f, (was, n) in worse.items():
        print(f"\n{f}: {n} diagnostics, baseline {was}. New code there must type-check:")
        for d in diags:
            if d.replace("\\", "/").startswith(f + ":"):
                print("  " + d)
    if better and not worse:
        print(f"{better} fewer than the baseline: run `python packaging/ci/ty_ratchet.py --update` to lock it in")
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())
