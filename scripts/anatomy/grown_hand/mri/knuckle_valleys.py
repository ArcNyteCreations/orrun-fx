# SPDX-License-Identifier: GPL-3.0-or-later
"""How far each knuckle stands out in a real hand: in a bent scan, the soft tissue over each metacarpal head
(out between its axis and the back of the hand) and the depth of the valley in the skin between neighbouring
knuckle tops, as ``orrunfx.character.grown_bench.knuckles`` measures the grown fist.
Usage: knuckle_valleys.py joints.npz open_sd.npy bones.npz skin_sd.npy
(joints: the person's open-hand scan's bone ends; open_sd: its skin level set; bones, skin_sd: the bent scan's
from fit_bones.py and skin_level_set.py, 0.5 mm voxels). Prints one line: tissue mm per knuckle, valleys mm."""

import sys

import numpy as np
from scipy import ndimage as ndi

VOX = 0.0005
MC = ("mc_index", "mc_middle", "mc_ring", "mc_pinky")
J = dict(np.load(sys.argv[1]))
open_sd = np.load(sys.argv[2], mmap_mode="r")
X = dict(np.load(sys.argv[3]))
sd = np.asarray(np.load(sys.argv[4], mmap_mode="r"), np.float32)


def skin(x):
    return ndi.map_coordinates(sd, (np.atleast_2d(x) / VOX).T, order=1, mode="nearest")


mc = np.concatenate([J[b] for b in MC])
palm = np.linalg.svd(mc - mc.mean(0))[2][2]


def depth(o):
    i = np.clip(np.round((mc.mean(0) + palm * o) / VOX).astype(int), 0, np.array(open_sd.shape) - 1)
    return float(open_sd[tuple(i)])


if depth(-0.014) < depth(0.014):  # toward the palm (the skin is deeper there than on the back)
    palm = -palm
tops, dirs, tissue = {}, {}, {}
for b in MC:
    a0, a1 = J[b]
    u = (a1 - a0) / np.linalg.norm(a1 - a0)
    back = -(palm - u * (palm @ u))
    back /= np.linalg.norm(back)
    a = X[b][:3, :3] @ ((u + back) / np.linalg.norm(u + back))
    head = X[b][:3, :3] @ (a1 - u * 0.004) + X[b][:3, 3]  # the head's centre, a little back from the bone's end
    t = np.arange(0.0, 0.03, 0.0001)
    k = int(np.argmax(skin(head + t[:, None] * a) > 0))
    tops[b], dirs[b], tissue[b] = head + t[k] * a, a, t[k]
valleys = []
for f, g in zip(MC[:-1], MC[1:], strict=True):
    n = dirs[f] + dirs[g]
    n /= np.linalg.norm(n)
    h = np.arange(-0.01, 0.01, 0.0001)
    prof = []
    for t in np.linspace(0.0, 1.0, 41):
        inside = np.where(skin(tops[f] + (tops[g] - tops[f]) * t + h[:, None] * n) < 0)[0]
        prof.append(h[inside.max()] if len(inside) else np.nan)
    prof = np.array(prof)
    best = 0.0
    for i in range(1, len(prof) - 1):
        if np.isfinite(prof[i]):
            best = max(best, min(np.nanmax(prof[: i + 1]), np.nanmax(prof[i:])) - prof[i])
    valleys.append(best)
print(
    "tissue_mm", [round(float(v) * 1e3, 2) for v in tissue.values()], "valleys_mm", [round(v * 1e3, 2) for v in valleys]
)
