# SPDX-License-Identifier: GPL-3.0-or-later
"""Milliseconds a frame of one garment, for settings of the unified solver's linear solve and for the solvers it replaces
(slang-render cmd=). SBS_CASES picks the scenes of side_by_side.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SBS_CASES", "tunic,layers")
os.environ.setdefault("SBS_MATCHED", "0")  # as shipped, damping and air included
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import side_by_side  # noqa: E402

from orrunfx.components.manifest import load  # noqa: E402
from orrunfx.components.store import activate, install  # noqa: E402
from orrunfx.solid import core  # noqa: E402
from orrunfx.solvers import cloth_nedo  # noqa: E402

activate()
if not cloth_nedo.available()[0]:  # a rented card starts without it
    for tool in ("uv", "nedo"):
        install(next(c for c in load().components if c.id == tool))
        activate()
print("SPEED NeDO:", cloth_nedo.available()[1], flush=True)

WAYS = {"60 rounds": (0, 60), "30 rounds, coarse level": (48, 30), "15 rounds, coarse level": (48, 15), "8 rounds, coarse level": (48, 8)}
_step = core.SolidCore.step
way = [0, 60]


def step(self, *a, **k):
    if not getattr(self, "_way", False):  # before its first step
        self._way, self.coarse, self.cg_iterations = True, *way
    return _step(self, *a, **k)


def show(case: str, name: str, backend: str) -> None:
    try:
        r = side_by_side.run(case, backend)
        print(f"SPEED {case} | {name}: {r['ms_per_frame']} ms/frame, {r['frames']} frames, {len(r['x'])} points, "
              f"inside the body {r['penetrations']}, crossings {r['crossings']}, nan {r['nan']} ({r['solver']})", flush=True)  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - say so and go on with the next
        print(f"SPEED {case} | {name}: {type(exc).__name__}: {exc}", flush=True)


core.SolidCore.step = step
for case in os.environ["SBS_CASES"].split(","):
    for name, w in WAYS.items():
        way[:] = w
        show(case, name, "unified")
    for old in ("vbd", "nedo"):
        show(case, old, old)
