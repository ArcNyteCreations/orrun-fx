# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-ray profiles of the traced tubes: centre line, area, mean intensity; picture for joint finding.
Usage: ray_profiles.py vol.npy rays.npz out_prefix"""

import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

vol = np.load(sys.argv[1], mmap_mode="r")
d = np.load(sys.argv[2])
M = d["masks"]
ys = d["ys"]
Z0 = int(d["z0"])
rays = [str(r) for r in d["rays"]]
cols = {
    "index": (255, 60, 60),
    "middle": (60, 255, 60),
    "ring": (80, 140, 255),
    "pinky": (255, 220, 0),
    "thumb": (255, 0, 255),
}
sub = np.asarray(vol[::2, ::2, ::2])
occ = np.argwhere(sub > 2500) * 2
ext = np.percentile(occ, 98, 0) - np.percentile(occ, 2, 0)
THIN = 0 if ext[0] < ext[2] else 2  # the axis through the palm
base = np.asarray(vol).max(THIN).astype(np.float32)
base = base.T if THIN == 0 else base  # rows = across fingers, cols = along the hand
im = np.stack([(np.clip(base / 14000, 0, 1) * 255).astype(np.uint8)] * 3, -1)
prof = {}
for k, r in enumerate(rays):
    rows = []
    for f, y in enumerate(ys):
        m = M[k, f]
        a = int(m.sum())
        if a < 20:
            rows.append((y, np.nan, np.nan, 0, np.nan, np.nan))
            continue
        c = ndi.center_of_mass(m)
        sl = np.asarray(vol[:, y, Z0 : Z0 + m.shape[1]]).astype(np.float32)
        core = ndi.binary_erosion(m, iterations=2)
        rows.append((y, c[0], c[1] + Z0, a, sl[m].mean(), sl[core].mean() if core.any() else np.nan))
        fp = m.any(1) if THIN == 2 else np.r_[np.zeros(Z0, bool), m.any(0)]
        fp = np.r_[fp, np.zeros(im.shape[0] - len(fp), bool)]
        im[fp, y] = (0.4 * im[fp, y] + 0.6 * np.array(cols[r])).astype(np.uint8)
    prof[r] = np.array(rows)
np.savez(sys.argv[3] + ".npz", **prof)
top = Image.fromarray(im).resize((1024, 736))
np.save(sys.argv[3] + ".thin.npy", np.array(THIN))
# profile strips: area (white) and mean intensity (yellow) against y
W, H = 1024, 110
strip = Image.new("RGB", (W, H * len(rays)), (0, 0, 0))
dr = ImageDraw.Draw(strip)
for k, r in enumerate(rays):
    p = prof[r]
    x = p[:, 0] * 2
    for col, v, top_ in (
        ((255, 255, 255), p[:, 3], 900.0),
        ((255, 220, 0), p[:, 4], 9000.0),
        ((0, 200, 255), p[:, 5], 9000.0),
    ):
        pts = [
            (float(a), float(k * H + H - 4 - np.clip(b / top_, 0, 1) * (H - 10)))
            for a, b in zip(x, v, strict=False)
            if np.isfinite(b)
        ]
        if len(pts) > 1:
            dr.line(pts, fill=col)
    dr.text((4, k * H + 2), r + "  white area, yellow mean, blue core mean", fill=cols[r])
out = Image.new("RGB", (1024, 736 + strip.height))
out.paste(top, (0, 0))
out.paste(strip, (0, 736))
out.save(sys.argv[3] + ".png")
