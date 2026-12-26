# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin surface of a hand MRI volume (0.5 mm voxels): tissue mask -> largest piece -> smooth level set -> mesh."""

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


vol = np.load(sys.argv[1]).astype(np.float32)
out = sys.argv[2]
VOX = 0.0005
sm = ndi.gaussian_filter(vol, 1.0)
# tissue vs background: Otsu on the log intensity
lv = sm[::2, ::2, ::2].ravel()
lv = np.log1p(lv[lv > 60])
hist, edges = np.histogram(lv, 256)
mids = 0.5 * (edges[1:] + edges[:-1])
w0 = np.cumsum(hist)
w1 = w0[-1] - w0
m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
thr = float(np.expm1(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)]))
mask = sm > thr
mask = ndi.binary_opening(mask, iterations=3)
lab, n = ndi.label(mask)
sizes = ndi.sum(mask, lab, range(1, n + 1))
hand = lab == (1 + int(np.argmax(sizes)))
hand = ndi.binary_fill_holes(ndi.binary_closing(hand, iterations=3))
print(
    "threshold",
    round(thr),
    "pieces",
    n,
    "hand voxels",
    int(hand.sum()),
    "volume cm3",
    round(hand.sum() * VOX**3 * 1e6, 1),
)
# signed distance (voxels), lightly smoothed, as the level set
sd = ndi.distance_transform_edt(~hand) - ndi.distance_transform_edt(hand)
sd = ndi.gaussian_filter(sd.astype(np.float32), 0.8) * VOX
np.save(out + ".sd.npy", sd.astype(np.float32))
shape = np.array(sd.shape)


def fn(q):
    return ndi.map_coordinates(sd, (np.asarray(q) / VOX).T, order=1, mode="nearest")


idx = np.argwhere(hand)
lo = (idx.min(0) - 3) * VOX
hi = (idx.max(0) + 3) * VOX
lo = np.maximum(lo, 0)
hi = np.minimum(hi, (shape - 1) * VOX)
v, quads = surface_nets(fn, lo, hi, 0.0005)
f = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
print("skin mesh", len(v), len(f))
np.savez(out + ".skin.npz", v=v, f=f)
c = (v.min(0) + v.max(0)) / 2
ext = float(np.ptp(v, 0).max()) * 0.55
ax = np.argsort(np.ptp(v, 0))  # thinnest axis = palm normal, longest = along the hand
e = np.eye(3)
n_, s_, l_ = e[ax[0]], e[ax[1]], e[ax[2]]
row = []
for name, fw, up in (("SIDE A", n_, l_), ("SIDE B", -n_, l_), ("EDGE", s_, l_), ("END", l_, s_)):
    img = np.maximum(
        rasterize([(v, f, (0.86, 0.72, 0.62))], (fw, up), size=520, center=c, extent=ext),
        rasterize([(v, f[:, ::-1], (0.86, 0.72, 0.62))], (fw, up), size=520, center=c, extent=ext),
    )
    row.append(label_image(img, name))
write_png(Path(out + ".png"), np.concatenate(row, 1))
