# SPDX-License-Identifier: GPL-3.0-or-later
"""How a gpu-tests run is cut up: which tests, and over how many GPU machines at once.

A full GPU run takes 40-50 minutes on one RTX 4090 (December 2026), almost all of it the GPU rendering and
simulating. Two things make it shorter (owner 2026-12-16, after the speed-vs-testing judge round):

* **Pull requests run only the GPU tests their change can reach**, with the same test impact selection the CPU
  jobs use (``orrunfx.cloud.impact``, the map main's nightly writes). Shared files and unmapped changes run
  everything. Pushes to main, the nightly and hand-started runs always run everything.
* **The run is split over parallel 4090 pods**, each with whole test modules balanced by main's measured test
  times (``ORRUNFX_SHARD``, as in tests.yml). Pods are billed by the minute, so N pods cost about what one does
  for N times as long, plus a few minutes' start-up each.

Rules (``parts``):

* nightly runs: one machine (its extreme tests, repeats and look stills run one after another in one job);
* a selection with no tests: no run at all;
* fewer than ``SPLIT_MIN_FILES`` test files: one machine (start-up would eat the gain);
* fewer than ``FULL_MIN_FILES``: ``PARTS_SOME`` machines; more, or everything: ``PARTS_FULL``.

The local 4090 (Obelisk) is a single machine, so a run that goes there is never split. A pull request run that
would be split goes to pods even when Obelisk is free: a thread is waiting on it. Pushes to main keep the free
local GPU first (nobody waits on them).

Usage (gpu-tests.yml)::

    python -m orrunfx.cloud.gpu_plan parts --tests "$SEL" [--nightly]   -> 0, 1, 2 or 3
    python -m orrunfx.cloud.gpu_plan shards --parts 3                   -> [1,2,3]
"""

from __future__ import annotations

import argparse
import json
import sys

SPLIT_MIN_FILES = 25  # test files below which one GPU machine does it
FULL_MIN_FILES = 120  # test files from which a selection is split as much as a full run
PARTS_SOME = 2
PARTS_FULL = 3


def parts(tests: str, nightly: bool = False) -> int:
    """GPU machines for a run. ``tests`` is the impact selection: 'all', 'none' or space-separated test files."""
    sel = (tests or "all").strip()
    if sel == "none":
        return 0
    if nightly:
        return 1
    if sel == "all":
        return PARTS_FULL
    n = len(sel.split())
    if n < SPLIT_MIN_FILES:
        return 1
    return PARTS_SOME if n < FULL_MIN_FILES else PARTS_FULL


def shards(n: int) -> list[int]:
    return list(range(1, max(1, n) + 1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.gpu_plan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parts", help="print how many GPU machines the run should use (0 = no run)")
    p.add_argument("--tests", default="all", help="'all', 'none' or the selected test files")
    p.add_argument("--nightly", action="store_true")
    s = sub.add_parser("shards", help="print the matrix list for that many machines")
    s.add_argument("--parts", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "parts":
        print(parts(a.tests, a.nightly))
    else:
        print(json.dumps(shards(a.parts)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
