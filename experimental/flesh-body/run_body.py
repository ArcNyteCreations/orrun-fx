# SPDX-License-Identifier: GPL-3.0-or-later
"""The shoulder test inside a fitted body: python run_body.py tissue.npz side|front out.npz (FLESH_* as in run_shoulder.py)."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "flesh-arm"), str(HERE.parents[1] / "src")]
from body import Body, smooth  # noqa: E402
from run_arm import ENV, play, say  # noqa: E402

from orrunfx.solid.checks import crossings  # noqa: E402

LIFT = {"part of left deltoid": 1.0, "Left supraspinatus": 1.0}


def main(path, case, out):
    s = Body(path, bulk=float(ENV("FLESH_BULK", "1e6")), skin=float(ENV("FLESH_SKIN", "300")))
    sub, newton, cg, frames = (int(ENV(k, d)) for k, d in (("FLESH_SUB", "8"), ("FLESH_NEWTON", "2"), ("FLESH_CG", "50"), ("FLESH_FRAMES", "30")))
    move = 0.8 * frames
    hang = s.hang("left")
    turn, axis, roll = (np.radians(150) - hang, (0.0, 1.0, 0.0), np.radians(40)) if case == "side" else (np.radians(110), (1.0, 0.0, 0.0), 0.0)
    say(nodes=s.m.n, free=int((s.hold == 0).sum()), tets=len(s.tet), skin=len(s.tri), arm_stands_out_deg=round(float(np.degrees(hang))))
    B = lambda t: s.raised("left", turn * smooth(t / move), axis, roll * smooth(t / move))  # noqa: E731
    x, keep, tm = play(s, lambda t: s.posed(B(t)), lambda t: {k: v * float(smooth(t / move)) for k, v in LIFT.items()}, frames, sub, newton, cg,
                       range(1, frames + 1), bone=lambda t: s.bone(B(t)))
    J, vol = s.J(x), s.m.tet_p[:, 9].astype(np.float64)
    st = s.skin_stretch(x)
    crossed = crossings(x, s.tri, which=True)
    say(case=case, **tm, worst_inside_out_pct=round(max(100 * float((s.J(k) <= 0).mean()) for k in keep.values()), 3),
        crossed_pct=round(100 * len(crossed) / len(s.tri), 2), stretch_p99=round(float(np.quantile(st, 0.99)), 2),
        volume_pct=round(100 * (np.average(J, weights=vol) - 1), 2))
    big = {n: (s.muscle == i) for i, n in enumerate(s.names) if (s.muscle == i).sum() > 100}
    say(case=case, muscles={n: round(100 * (np.average(J[w], weights=vol[w]) - 1), 1) for n, w in big.items()})
    np.savez_compressed(out, x=x.astype(np.float32), crossed=crossed, inside_out=np.nonzero(J <= 0)[0])


if __name__ == "__main__":
    os.environ.setdefault("FLESH_CONTACT_K", "4000")
    os.environ.setdefault("FLESH_REST_MIN", "0.012")
    main(*sys.argv[1:4])
