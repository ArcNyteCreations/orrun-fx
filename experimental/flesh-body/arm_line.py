# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the middle of the arm runs in a pose, against the rig's bones: the arm cut in tenths, each tenth's skin carried
rigidly, and how far the bone's line inside it ends up from the bone [mm: in the bend's plane, across it, along].
slang-render cmd=experimental/flesh-body/arm_line.py app=true target=moonhome"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def line(names, bind, W, rest, world, p, side, part, own=0.5):
    """[(share of the bone, points, weight on the arm, (3,) mm)] of the skin ``p``."""
    from orrunfx.flesh.check import _turn

    j, k = (names.index(f"{side}_{n}") for n in (("uparm", "lowarm") if part == "upper" else ("lowarm", "wrist")))
    keys = ("uparm",) if part == "upper" else ("lowarm", "wrist_twist")
    w = W[:, [n.startswith(tuple(f"{side}_{q}" for q in keys)) for n in names]].sum(1)
    if part == "upper":  # the elbow's blend is the arm's too
        w = w + W[:, [n.startswith(f"{side}_lowarm") for n in names]].sum(1)
    at, d = bind[j, :3, 3], bind[k, :3, 3] - bind[j, :3, 3]
    up, lo, end = (bind[names.index(f"{side}_{n}"), :3, 3] for n in ("uparm", "lowarm", "wrist"))
    x = np.cross(lo - up, end - lo)
    y = np.cross(d, x)
    F = np.stack([v / np.linalg.norm(v) for v in (y, x, d)])
    M = world[j] @ np.linalg.inv(bind[j])
    t, out = (rest - at) @ d / (d @ d), []
    for a in np.arange(0, 1, 0.1):
        m = (w > own) & (t > a) & (t < a + 0.1)
        if m.sum() < 5:
            continue
        c = at + (a + 0.05) * d
        R = _turn(rest[m], p[m])
        got = R @ (c - rest[m].mean(0)) + p[m].mean(0)
        off = F @ M[:3, :3].T @ (got - M[:3, :3] @ c - M[:3, 3])
        out.append((round(a + 0.05, 2), int(m.sum()), round(float(w[m].mean()), 2), np.round(1e3 * off, 1).tolist()))
    return out


def show(who, move, skeleton, s, world):
    names, bind, W, rest = list(skeleton.joints), np.asarray(skeleton.bind, float), np.asarray(s.W), np.asarray(s.rest, float)
    for side in "lr":
        for part in ("upper", "fore"):
            for what, p in (("rig ", s.anchors()), ("seen", s.points())):
                print("LINE", who, move, side, part, what, *(f"{a}:{n}/{w}:{o[0]:+.0f},{o[1]:+.0f},{o[2]:+.0f}" for a, n, w, o in line(names, bind, W, rest, world, np.asarray(p, float), side, part)), flush=True)


if __name__ == "__main__":
    import arm_check

    sys.argv[1:] = sys.argv[1:] or ["side,front,lying,elbow"]
    arm_check.main()
