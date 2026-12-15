# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 exit test of "grow bodies from anatomy" (gates in ``orrunfx.character.grown_bench``):

    python -m orrunrender.bench.grown_hand [--out docs/characters/grown] [--no-fist]

The fist is posed through the FR9 shell (``orrunrender.shell.ShellMap``), so the command lives here: orrunfx may
not import the isolated renderer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orrunfx.character import grown_bench

from orrunrender.shell import ShellMap


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=grown_bench.OUT)
    ap.add_argument("--no-fist", action="store_true")
    a = ap.parse_args(argv)
    rep = grown_bench.run(a.out, not a.no_fist, shell_map=ShellMap)
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
