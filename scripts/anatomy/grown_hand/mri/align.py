# SPDX-License-Identifier: GPL-3.0-or-later
"""The shipped skin field: the subjects' rest-space skin level sets lined up skin to skin, then averaged.

The bone fit (``register.py``) lines people up by their bones only; their creases, pads and webs still land a few
millimetres apart, and a plain mean shows a ghost bump wherever they disagree. Here each subject gets a smooth
displacement field (demons forces, Gaussian-smoothed, capped) toward the group's mean, and the subjects'
displacements are made to sum to zero, so every feature settles at its average place and not on one person's.
On the four USC subjects the spread between people at the mean surface falls from 1.6 mm to 0.6 mm (median).
The mean is robust (a value counts less the further it lies from the others, smoothly: dropping the lowest and
highest value instead leaves steps where the dropped subject changes).

Usage: align.py out_prefix a.rest_sd.npz b.rest_sd.npz ..."""

import sys

import numpy as np
from scipy import ndimage as ndi

out = sys.argv[1]
fs = [np.load(f) for f in sys.argv[2:]]
STEP = 2  # worked and shipped at every second sample (1 mm): after the filter the surface differs by 0.04 mm (p99)
SIG = 4.0  # mm: how smooth each subject's displacement field is kept
CAP = 0.005  # m: the furthest any point of a skin may be moved
# the scans' skin carries the casting mould's texture and voxel noise (ripples of 1 to 3 mm, not anatomy): a 1.2 mm
# Gaussian on the level set removes it and keeps knuckles, tendons and the palm's folds
SMOOTH_MM = 1.2
lo, cell = fs[0]["lo"], float(fs[0]["cell"]) * STEP
S = np.stack([np.clip(f["sd"][::STEP, ::STEP, ::STEP], -0.006, 0.006).astype(np.float32) for f in fs])
n, shape = len(S), S.shape[1:]
grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij"))


def rmean(S):
    m = S.mean(0)
    for _ in range(3):
        w = 1 / (1 + ((S - m) / 0.0015) ** 2)
        m = (w * S).sum(0) / w.sum(0)
    return m


def warp(k, u):
    return ndi.map_coordinates(S[k], grid + u / cell, order=1, mode="nearest")


U = np.zeros((n, 3) + shape, np.float32)
W = S.copy()


def report(tag):
    m = rmean(W)
    near = np.abs(m) < 0.001
    print(
        tag,
        "spread at the mean surface mm: median",
        round(float(np.median(W.std(0)[near])) * 1e3, 2),
        "p90",
        round(float(np.percentile(W.std(0)[near], 90)) * 1e3, 2),
        flush=True,
    )
    return m


M = report("before")
for outer in range(4):
    for k in range(n):
        for _ in range(15):
            g = np.stack(np.gradient(W[k], cell))
            diff = M - W[k]
            band = (np.abs(M) < 0.005) | (np.abs(W[k]) < 0.005)
            f = diff * g / ((g * g).sum(0) + (diff / (2 * cell)) ** 2 + 1e-9) * band
            U[k] += 0.5 * f
            U[k] = np.stack([ndi.gaussian_filter(c, SIG * 1e-3 / cell) for c in U[k]])
            mag = np.linalg.norm(U[k], axis=0)
            U[k] *= np.minimum(1.0, CAP / np.maximum(mag, 1e-9))
            W[k] = warp(k, U[k])
    U -= U.mean(0, keepdims=True)  # features settle at their average place
    for k in range(n):
        W[k] = warp(k, U[k])
    M = report(f"round {outer + 1}")
print(
    "displacement mm: median",
    round(float(np.median(np.linalg.norm(U, axis=1)[:, np.abs(M) < 0.001])) * 1e3, 2),
    "max",
    round(float(np.linalg.norm(U, axis=1).max()) * 1e3, 2),
)
F = ndi.gaussian_filter(M, SMOOTH_MM * 1e-3 / cell, mode="nearest")
Cs = np.stack([f["coarse"] for f in fs]).astype(np.float32)
np.savez_compressed(
    out + ".npz",
    sd=F.astype(np.float16),
    lo=lo,
    cell=cell,
    coarse=rmean(Cs).astype(np.float16),
    coarse_cell=float(fs[0]["coarse_cell"]),
)
