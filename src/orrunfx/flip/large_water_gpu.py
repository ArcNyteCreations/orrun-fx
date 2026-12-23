# SPDX-License-Identifier: GPL-3.0-or-later
"""Large-scale water on a hardware GPU (docs/plans/large-water.md M2, S1; slang-render's cmd input, target=moonhome,
app=true): how long a frame of open sea takes by the size of its patch, where that time goes, and the look shots.
Prints SEA lines (JSON) and the shots of app/sims_shot_gpu.py. ``ORRUNFX_SEA_ONLY``: "time" or "shots"."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SEA = r"""
import sys
from orrunfx.flip.core import FlipCore
from orrunfx.flip.ocean import Ocean
from orrunfx.flip.patches import Patches, Sea
side, dx, how, mg = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4] == "grids"
o = Ocean(wind=11, fetch=8000, shortest=8 * dx, seed=2, as_saved=sys.argv[4] == "before")  # (before: the older tables too)
none = np.zeros((0, 3), np.float32)
c = FlipCore(dx, none, none, origin=(0, 0, 0), multigrid=mg)
p = Patches(c, Sea(o, 0.0), reach=side / 2)
need = p.need((-0.01, -0.01, -0.3), (0.01, 0.01, 0.3), (0, 0, 0))
its = []

def step():
    p.aim([need], 1 / 24)
    c.run(1 / 24)
    its.append(c.last_iters)

def drop():
    c._drop_recordings()

def extra():
    return dict(side=side, cell=dx, multigrid=mg, particles=int((c.read("flag") < 2).sum()), tiles=len(p.tiles()), missing=p.missing,
                substeps=c.last_substeps, iterations=float(np.mean(its[-10:])), unconverged=int(c.unconverged))

if how == "time":
    profile(step, 12, 10, extra)
elif how == "kernels":
    for _ in range(12):
        step()
    say(**by_kernel(drop, step))
else:
    for _ in range(12):
        step()
    say(**host(step))
"""


def times() -> None:
    from orrunfx.coupling import together_gate_gpu as gate
    from orrunfx.coupling.together_profile_gpu import COUNT

    for args in ((12, 0.25, "time", "grids"), (12, 0.25, "time", "plain"), (25, 0.25, "time", "grids"),
                 (50, 0.25, "time", "plain"), (50, 0.25, "time", "grids"), (50, 0.25, "time", "before"), (50, 0.25, "kernels", "grids"),
                 (50, 0.25, "host", "grids"), (25, 0.125, "time", "plain"), (25, 0.125, "time", "grids")):
        try:
            out = gate.run(COUNT + SEA, *args)
        except Exception as e:  # noqa: BLE001 - the next case still runs
            out = {"error": f"{type(e).__name__}: {e}"}
        print("SEA", *args, json.dumps(out), flush=True)


def main() -> int:
    only = os.environ.get("ORRUNFX_SEA_ONLY", "")
    if only != "shots":
        times()
    if only == "time":
        return 0
    # (its own program: it opens the app, which the engine never imports)
    shots = Path(__file__).resolve().parents[1] / "app" / "sims_shot_gpu.py"
    env = {"ORRUNFX_SHOT_ONLY": "ocean,far_sea,river", **os.environ}
    return subprocess.run([sys.executable, str(shots)], env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
