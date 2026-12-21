# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing re-check for the unified backend alone (slang-render cmd=): side-by-side cases at several sync counts per
frame, with the GPU time of the solver's submits and the GPU's SM clock over the run (nvidia-smi)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SBS_BACKENDS", "unified")
os.environ.setdefault("SBS_CASES", "tunic,drape")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import side_by_side  # noqa: E402

from orrunfx.solid import core  # noqa: E402

_step, _rec = core.SolidCore.step, core.SolidCore._recording
spent = {"core": 0.0, "gpu": 0.0, "calls": 0}


def remember(self, *a):
    out = _rec(self, *a)
    self._last_rec = out[0]
    return out


def timed(self, *a, **k):
    t = time.perf_counter()
    try:
        return _step(self, *a, **k)
    finally:
        if getattr(self, "_last_rec", None) is not None and self._last_rec in self._recs.values():
            spent["gpu"] += self._last_rec.gpu_ms() * 1e-3  # GPU time between the first and last dispatch
        spent["core"] += time.perf_counter() - t
        spent["calls"] += 1


core.SolidCore._recording = remember


def clocks(stop, out):
    """SM clock and power state once a second (nvidia-smi): a GPU fed many short submits may never clock up."""
    import subprocess

    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,pstate,utilization.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            out.append(r.stdout.strip())
        except Exception:  # noqa: BLE001 - no nvidia-smi: no clock log
            return
        stop.wait(1.0)


import threading  # noqa: E402

_stop, _clk = threading.Event(), []
threading.Thread(target=clocks, args=(_stop, _clk), daemon=True).start()
core.SolidCore.step = timed
from orrunfx.solvers import cloth_unified  # noqa: E402

t0 = time.perf_counter()
rc = 0
for syncs in [int(v) for v in os.environ.get("UT_SYNCS", "24,8,4").split(",")]:
    cloth_unified.SYNC_STEPS = syncs  # sync points per frame for a lone unified cloth (24 = every substep)
    for case in os.environ["SBS_CASES"].split(","):
        spent.update(core=0.0, gpu=0.0, calls=0)
        r = side_by_side.run(case, "unified")
        r.pop("x"), r.pop("snaps")
        print(f"syncs {syncs} {case}: {r['ms_per_frame']} ms/frame, penetrations {r['penetrations']}, crossings "
              f"{r['crossings']}, GPU {spent['gpu']:.1f} s of core {spent['core']:.1f} s over {spent['calls']} submits",
              flush=True)
print(f"whole run {time.perf_counter() - t0:.1f} s", flush=True)
_stop.set()
if _clk:
    sm = [int(c.split(",")[0]) for c in _clk if c and c.split(",")[0].strip().isdigit()]
    print(f"SM clock MHz over the run: median {sorted(sm)[len(sm) // 2] if sm else 'n/a'}, samples {_clk[::max(1, len(_clk) // 12)]}",
          flush=True)
sys.exit(rc)
