# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing re-check for the unified backend alone (slang-render cmd=): the side-by-side's drape and layers cases, with
the frame split into the solver core's submit-and-wait and the host work round it."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SBS_BACKENDS", "unified")
os.environ.setdefault("SBS_CASES", "drape,layers")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import side_by_side  # noqa: E402

from orrunfx.solid import core  # noqa: E402

_step = core.SolidCore.step
spent = {"core": 0.0, "calls": 0}


def timed(self, *a, **k):
    t = time.perf_counter()
    try:
        return _step(self, *a, **k)
    finally:
        spent["core"] += time.perf_counter() - t
        spent["calls"] += 1


core.SolidCore.step = timed
t0 = time.perf_counter()
rc = side_by_side.main()
print(f"core.step: {spent['core']:.1f} s over {spent['calls']} calls; whole run {time.perf_counter() - t0:.1f} s",
      flush=True)
sys.exit(rc)
