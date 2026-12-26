# SPDX-License-Identifier: GPL-3.0-or-later
"""Mean skin field in the grown skeleton's rest space from several registered subjects, and its picture.
Usage: average.py out_prefix a.rest_sd.npz b.rest_sd.npz ..."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from orrunfx.character.core.body import surface_nets
from orrunfx.character.core.preview import rasterize, write_png

try:  # view labels come from the app when it is importable; previews work without them
    from orrunfx.character.grown_bench import label_image
except ImportError:

    def label_image(img, _name):
        return img


def robust_mean(S, scale: float = 0.0015, rounds: int = 3):
    """Mean over subjects (axis 0) in which a value counts less the further it lies from the others (Cauchy
    weights, ``scale`` metres, started from the plain mean): one person's mould bump, touching fingers or lost
    fingertip barely marks the result. The weights vary smoothly from point to point; dropping the lowest and
    highest value, or the one furthest out, switches which subject is left out and leaves steps in the surface."""
    S = np.asarray(S, np.float32)
    m = S.mean(0)
    for _ in range(rounds if len(S) >= 3 else 0):
        w = 1.0 / (1.0 + ((S - m) / scale) ** 2)
        m = (w * S).sum(0) / w.sum(0)
    return m.astype(np.float32)


out = sys.argv[1]
fs = [np.load(f) for f in sys.argv[2:]]
lo, cell = fs[0]["lo"], float(fs[0]["cell"])
S = np.stack([np.clip(f["sd"], -0.006, 0.006) for f in fs])
F = robust_mean(S)
# the scans' skin carries the casting mould's texture and voxel noise (ripples of 1 to 3 mm, not anatomy): a
# 1.2 mm Gaussian on the level set removes it and keeps knuckles, tendons and the palm's folds. Skin relief
# finer than that is not in a 0.5 mm MRI at all; it comes from the skin detail recipe on the bricks.
SMOOTH_MM = 1.2
F = ndi.gaussian_filter(F, SMOOTH_MM * 1e-3 / cell, mode="nearest")
spread = S.std(0)
near = np.abs(F) < 0.001
print(
    "subjects",
    len(fs),
    "spread between subjects at the mean surface, mm: median",
    round(float(np.median(spread[near])) * 1e3, 2),
    "p90",
    round(float(np.percentile(spread[near], 90)) * 1e3, 2),
)
# the same mean of the coarse whole-range grids: the field far from the skin (true distances, not clamped)
Cs = np.stack([f["coarse"] for f in fs])
coarse = robust_mean(Cs).astype(np.float16)
# shipped at every second sample (1 mm from 0.5 mm scans): after the 1.2 mm filter the surface differs by 0.04 mm
# at the 99th percentile, for a quarter of the file
SHIP_STEP = 2
np.savez_compressed(
    out + ".npz",
    sd=F[::SHIP_STEP, ::SHIP_STEP, ::SHIP_STEP].astype(np.float16),
    lo=lo,
    cell=cell * SHIP_STEP,
    coarse=coarse,
    coarse_cell=float(fs[0]["coarse_cell"]),
)
hi = lo + cell * (np.array(F.shape) - 1)


def fn(p):
    return ndi.map_coordinates(F, ((np.asarray(p) - lo) / cell).T, order=1, mode="nearest")


v, quads = surface_nets(fn, lo + cell, hi - cell, cell)
f = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
c = (v.min(0) + v.max(0)) / 2
ext = float(np.ptp(v, 0).max()) * 0.55
e = np.eye(3)
row = []
for name, fw, up in (
    ("PALM", -e[2], e[0]),
    ("BACK OF HAND", e[2], e[0]),
    ("THUMB SIDE", -e[1], e[0]),
    ("FINGERTIPS", -e[0], e[2]),
):
    img = np.maximum(
        rasterize([(v, f, (0.86, 0.72, 0.62))], (fw, up), size=520, center=c, extent=ext),
        rasterize([(v, f[:, ::-1], (0.86, 0.72, 0.62))], (fw, up), size=520, center=c, extent=ext),
    )
    row.append(label_image(img, name))
write_png(Path(out + ".png"), np.concatenate(row, 1))
