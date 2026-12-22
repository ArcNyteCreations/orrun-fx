# SPDX-License-Identifier: GPL-3.0-or-later
"""Shoulder test run (docs/plans/flesh-sim.md). FLESH_MESH, FLESH_CASES (side, front), FLESH_FRAMES, FLESH_TRACE as in
../flesh-arm/run_arm.py; prints FLESH <json> lines."""
import base64
import os
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "flesh-arm"), str(HERE.parents[1] / "src")]
from run_arm import ENV, OUT, play, say, smooth  # noqa: E402
from shoulder import Shoulder  # noqa: E402

from orrunfx.solid.checks import crossings  # noqa: E402

CASES = {"side": (150.0, (0.0, 1.0, 0.0), 40.0), "front": (120.0, (1.0, 0.0, 0.0), 0.0)}


def main():
    s = Shoulder(HERE / ENV("FLESH_MESH", "shoulder-8.npz"), contact=ENV("FLESH_CONTACT", "1") == "1", bulk=float(ENV("FLESH_BULK", "1e6")), skin=float(ENV("FLESH_SKIN", "300")))
    sub, newton, cg, frames = (int(ENV(k, d)) for k, d in (("FLESH_SUB", "8"), ("FLESH_NEWTON", "2"), ("FLESH_CG", "50"), ("FLESH_FRAMES", "30")))
    OUT.mkdir(parents=True, exist_ok=True)
    say(nodes=s.m.n, free=int((s.m.mass > 0).sum()), tets=len(s.tet), skin=len(s.tri))
    move = 0.8 * frames
    for case in ENV("FLESH_CASES", "side,front").split(","):
        deg, axis, roll = CASES[case]

        def at(t):
            k = smooth(t / move)
            return np.radians(deg) * k, axis, np.radians(roll) * k

        worst = []
        marks = range(1, frames + 1)
        x, keep, tm = play(s, lambda t: s.posed(*at(t)), lambda t: float(smooth(t / move)), frames, sub, newton, cg, marks, bone=lambda t: s.bone(*at(t)))
        for f in marks:
            worst.append(100 * float((s.J(keep[f]) <= 0).mean()) if f in keep else float("nan"))
        np.savez_compressed(OUT / f"flesh-shoulder-{case}.npz", x=x.astype(np.float32), **{f"f{k}": v.astype(np.float32) for k, v in keep.items() if k % 6 == 0})
        if ENV("FLESH_LOG"):  # the final state through the job log (0.02 mm steps), for a machine that cannot fetch artifacts
            q = np.round((x - s.x) / 2e-5).astype(np.int32)
            raw = base64.b64encode(zlib.compress(np.stack([q & 255, q >> 8 & 255, q >> 16 & 255]).astype(np.uint8).tobytes(), 9)).decode()
            for i in range(0, len(raw), 30000):
                print(f"FLESHX {case} {raw[i:i + 30000]}", flush=True)
        st = s.skin_stretch(x)
        say(case=case, **tm, worst_inside_out_pct=round(max(worst), 3), crossed_pct=round(100 * len(crossings(x, s.tri, which=True)) / len(s.tri), 2), skin=len(s.tri), stretch_p99=round(float(np.quantile(st, 0.99)), 2), stretch_max=round(float(st.max()), 2))
        J, vol = s.J(x), s.m.tet_p[:, 9].astype(np.float64)
        say(case=case, volume_pct=round(100 * (np.average(J, weights=vol) - 1), 2), muscles={n: round(100 * (np.average(J[s.muscle == i], weights=vol[s.muscle == i]) - 1), 1) for i, n in enumerate(s.names) if (s.muscle == i).sum() > 100})


if __name__ == "__main__":
    os.environ.setdefault("FLESH_CONTACT_K", "4000")  # the chest and arm press harder than the elbow's crease
    os.environ.setdefault("FLESH_REST_MIN", "0.012")
    if not ENV("FLESH_CASES"):  # the GPU run
        os.environ["FLESH_LOG"] = "1"
    main()
