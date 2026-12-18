# SPDX-License-Identifier: GPL-3.0-or-later
"""The gate board: ``python -m orrunfx.character.fit [--json PATH] [--constants] [--refit NAME]``.

Prints each CPU gate's verdict and numbers, the external (GPU) gates, the look values still inline in code, and
with ``--constants`` every catalogued constant with its value, status, source and next phase. Exit code 1 when a
gate fails. ``--refit NAME`` (``refit.REFITS``) re-runs a fit and writes its fitted files into the package's
``data/fitted`` first.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import catalogue as cat
from . import gates


def _fmt(v) -> str:
    s = repr(v)
    return s if len(s) <= 40 else s[:37] + "..."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.character.fit", description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="also write the board as JSON here")
    ap.add_argument("--constants", action="store_true", help="list every catalogued constant")
    ap.add_argument("--refit", action="append", default=[], help="re-run a fit and write its fitted files")
    a = ap.parse_args(argv)
    if a.refit:
        from importlib import resources
        from pathlib import Path

        from .refit import REFITS

        folder = Path(str(resources.files("orrunfx.character").joinpath("data/fitted")))
        for name in a.refit:
            for f in REFITS[name]():
                print(f"wrote {f.save(folder)}: {f.values}")
    results = gates.run_all()
    print("Gate board (docs/plans/data-fitted-humans.md)\n")
    for r in results:
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name}: {r.summary}")
        for p in r.problems:
            print(f"         - {p}")
    print("\n  Gates in other jobs (GPU renders; the renderer's CPU tests):")
    for name, what, how in gates.EXTERNAL:
        print(f"    {name}: {what} ({how})")
    print("\n  Look values still inline (to move):")
    for where, what, plan in cat.GAPS:
        print(f"    {where}: {what} [{plan}]")
    rows = cat.catalogue()
    if a.constants:
        print("\n  Constants:")
        for c in rows:
            print(f"    {c.status:10} {c.plan:3} {c.where} = {_fmt(c.value())}  ({c.source}){'  ' + c.note if c.note else ''}")
    if a.json:
        out = {"gates": [r.__dict__ for r in results],
               "constants": [{**c.__dict__, "value": c.value()} for c in rows],
               "gaps": [dict(zip(("where", "what", "plan"), g, strict=True)) for g in cat.GAPS]}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
