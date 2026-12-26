# SPDX-License-Identifier: GPL-3.0-or-later
"""How well a body copies each ready motion: the angle between every bone it moves and that bone in the recording.

    python fit_check.py PACKAGE.usda [--names yawn,arms_folded] [--mode warn|stop|off] [--every 1] [--no-room] [--out x.json]

Prints, per motion, the median and the 95th percentile of the angle in degrees for the upper arms, forearms, hands
and trunk."""

import argparse
import json
import time

import numpy as np


def angles(b, a, Q, root):
    """{segment: (F, k) degrees} between the fitted bones and what the recording asked for (``a``). The legs are measured
    against the points their feet and knees were given, so only the arms and the trunk are compared here."""
    from orrunfx.character import moves as M

    names = [b.ix[f"{s}_{n}"] for n in ("uparm", "lowarm", "wrist", "middle1", "upleg") for s in M.SIDES]
    names.append(b.ix["c_neck"])
    t = b.lim.world(Q, joints=sorted(names))[1]
    R = M.rz(np.radians(root[:, 3]))
    P = lambda n: np.einsum("fab,fkb->fka", R, t[:, [b.ix[f"l_{n}"], b.ix[f"r_{n}"]]])  # noqa: E731
    off = lambda u, v: np.degrees(np.arccos(np.clip((M._unit(u) * M._unit(v)).sum(-1), -1, 1)))  # noqa: E731
    sh, el, wr, mid, hip = (P(n) for n in ("uparm", "lowarm", "wrist", "middle1", "upleg"))
    neck = np.einsum("fab,fb->fa", R, t[:, b.ix["c_neck"]])
    return {
        "upper": off(el - sh, a.upper), "fore": off(wr - el, a.fore), "hand": off(mid - wr, a.hand),
        "trunk": off(neck - hip.mean(1), a.up)[:, None],
    }  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package")
    p.add_argument("--names", default="")
    p.add_argument("--mode", default="warn")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--no-room", action="store_true")
    p.add_argument("--out", default="")
    o = p.parse_args()
    from orrunfx.character import moves as M
    from orrunfx.solvers.character import rig_limits

    b = M.body(rig_limits(o.package, o.mode))
    if o.no_room:
        b.__dict__["room"] = None
    every = [*M.shelf(), *(f"pose:{n}" for n in M.poses())]
    names = [n for n in o.names.split(",") if n] or every
    out = {}
    for n in names:
        a, fps = M.carry(b, n)
        want = a[:: o.every]
        fps /= o.every
        t0 = time.time()
        Q, root, _ = M.fit(b, M.plant(want, fps) if len(want) > 1 else want, fps)
        got = angles(b, want, Q, root)
        out[n] = {k: [round(float(np.percentile(v, q)), 1) for q in (50, 95)] for k, v in got.items()}
        cells = "  ".join(f"{k} {v[0]:5.1f} {v[1]:5.1f}" for k, v in out[n].items())
        print(f"{n:22s} {len(want):4d} {time.time() - t0:5.1f}s  {cells}", flush=True)
    if o.out:
        with open(o.out, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
