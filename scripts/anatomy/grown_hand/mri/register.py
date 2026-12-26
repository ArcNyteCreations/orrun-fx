# SPDX-License-Identifier: GPL-3.0-or-later
"""Register the grown bones to the bone ends found in an MRI, then carry the MRI skin level set into the grown
skeleton's rest space. Usage: register.py sd.npy joints.npz out_prefix [voxel_mm]"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from orrunfx.character.core.body import surface_nets
from orrunfx.character.core.grown import GrownHand
from orrunfx.character.core.preview import rasterize, write_png

try:  # view labels come from the app when it is importable; previews work without them
    from orrunfx.character.grown_bench import label_image
except ImportError:

    def label_image(img, _name):
        return img


sd = np.load(sys.argv[1])
J = dict(np.load(sys.argv[2]))
out = sys.argv[3]
cell = float(sys.argv[4]) / 1000.0 if len(sys.argv) > 4 else 0.001
VOX = 0.0005
h = GrownHand.grow()


def ends(b):
    f = h.frames[b]
    return f.centre - f.axes[0] * f.length, f.centre + f.axes[0] * f.length


def similarity(A, B):
    """rotation, scale, translation taking points A onto B (least squares)"""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / ((A - ca) ** 2).sum()
    return R, s, cb - s * R @ ca


bones = list(J)
A = np.concatenate([np.stack(ends(b)) for b in bones])


def fit(JJ):
    B_ = np.concatenate([JJ[b] for b in bones])
    R_, s_, t_ = similarity(A, B_)
    return float(np.sqrt((((s_ * A @ R_.T + t_) - B_) ** 2).sum(1).mean())), B_, (R_, s_, t_)


# a right hand fits the (left) grown skeleton only when flipped: work in coordinates flipped along axis 0
FLIP = (sd.shape[0] - 1) * VOX
Jm = {k: v * np.array([-1.0, 1, 1]) + np.array([FLIP, 0, 0]) for k, v in J.items()}
MIRROR = fit(Jm)[0] < fit(J)[0]
if MIRROR:
    J = Jm
print(
    "right hand (flipped)" if MIRROR else "left hand",
    "rms either way mm",
    round(fit(Jm if not MIRROR else J)[0] * 1e3, 1),
    round(fit(J)[0] * 1e3, 1),
)
_, B, (Rg, sg, tg) = fit(J)
print(
    "whole hand: scale",
    round(float(sg), 3),
    "rms mm",
    round(float(np.sqrt((((sg * A @ Rg.T + tg) - B) ** 2).sum(1).mean())) * 1e3, 2),
    "det",
    round(float(np.linalg.det(Rg)), 2),
)
mcs = [b for b in bones if b.startswith("mc_") and b != "mc_thumb"]
Rp, sp, tp = similarity(np.concatenate([np.stack(ends(b)) for b in mcs]), np.concatenate([J[b] for b in mcs]))
print("palm: scale", round(float(sp), 3))


def turn(a, b):
    """shortest rotation taking unit a to unit b"""
    v = np.cross(a, b)
    c = float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


X = {}
for b in h.bones:
    M = np.eye(4)
    if b in bones:
        p0, d0 = ends(b)
        p1, d1 = J[b]
        a0 = (d0 - p0) / np.linalg.norm(d0 - p0)
        u = (d1 - p1) / np.linalg.norm(d1 - p1)
        Rb = turn(Rg @ a0, u) @ Rg
        ax = np.linalg.norm(d1 - p1) / np.linalg.norm(d0 - p0)
        Aff = Rb @ (ax * np.outer(a0, a0) + sg * (np.eye(3) - np.outer(a0, a0)))
        M[:3, :3] = Aff
        M[:3, 3] = 0.5 * (p1 + d1) - Aff @ (0.5 * (p0 + d0))
    else:
        M[:3, :3] = sp * Rp
        M[:3, 3] = tp
    X[b] = M
np.savez(out + ".X.npz", **X)
lo, hi = h.box()
lo = lo - 0.012
hi = hi + 0.012
lo[0] = max(lo[0], -0.03)
n = np.ceil((hi - lo) / cell).astype(int) + 1
# smooth bone weights from plain distances to each bone's axis segment (no ownership switches, so no seams)
names = list(h.bones)
seg = []
for b_ in names:
    f_ = h.frames[b_]
    v_ = h.bones[b_] - f_.centre
    rad = float(np.median(np.linalg.norm(v_ - np.outer(v_ @ f_.axes[0], f_.axes[0]), axis=1)))
    hl = max(f_.length - rad, 0.0)
    seg.append((f_.centre - f_.axes[0] * hl, f_.centre + f_.axes[0] * hl, rad))
Aff = np.stack([X[b_] for b_ in names])
SIG = 0.004


def rest_to_scan_sd(g):
    q = np.zeros_like(g)
    for i0 in range(0, len(g), 400000):
        p = g[i0 : i0 + 400000]
        D = np.empty((len(p), len(names)), np.float32)
        for k, (p0, p1, rad) in enumerate(seg):
            d_ = p1 - p0
            L2 = float(d_ @ d_)
            t_ = np.clip(((p - p0) @ d_) / L2, 0, 1) if L2 > 0 else np.zeros(len(p))
            D[:, k] = np.linalg.norm(p - (p0 + t_[:, None] * d_), axis=1) - rad
        W = np.exp(-(D - D.min(1, keepdims=True)) / SIG)
        W /= W.sum(1, keepdims=True)
        M = np.einsum("nk,kij->nij", W, Aff[:, :3, :])
        q[i0 : i0 + 400000] = np.einsum("nij,nj->ni", M[:, :, :3], p) + M[:, :, 3]
    if MIRROR:
        q = q * np.array([-1.0, 1, 1]) + np.array([FLIP, 0, 0])
    q = q / VOX
    val = ndi.map_coordinates(sd, q.T, order=1, mode="nearest") / float(sg)  # distances back in rest units
    outside = ((q < 1) | (q > np.array(sd.shape) - 2)).any(1)
    val[outside] = np.maximum(val[outside], 0.004)
    return val


# coarse everywhere, fine only near the skin
cc = max(cell, 0.002)
nc = np.ceil((hi - lo) / cc).astype(int) + 2
gc = np.stack(np.meshgrid(*[lo[k] + cc * np.arange(nc[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
C = rest_to_scan_sd(gc).reshape(nc)
g = np.stack(np.meshgrid(*[lo[k] + cell * np.arange(n[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
val = ndi.map_coordinates(C, ((g - lo) / cc).T, order=1, mode="nearest")
band = np.abs(val) < 0.0045
print("rest grid", n, len(g), "evaluated near the skin:", int(band.sum()))
for i0 in range(0, len(g), 4000000):
    m = band[i0 : i0 + 4000000]
    if m.any():
        val[i0 : i0 + 4000000][m] = rest_to_scan_sd(g[i0 : i0 + 4000000][m])
F = val.reshape(n).astype(np.float32)
np.savez_compressed(out + ".rest_sd.npz", sd=F, lo=lo, cell=cell, coarse=C.astype(np.float32), coarse_cell=cc)


def fn(p):
    return ndi.map_coordinates(F, ((np.asarray(p) - lo) / cell).T, order=1, mode="nearest")


v, quads = surface_nets(fn, lo + cell, hi - cell, cell)
f = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
print("rest skin", len(v), len(f))
np.savez(out + ".rest_skin.npz", v=v, f=f)
c = (v.min(0) + v.max(0)) / 2
ext = float(np.ptp(v, 0).max()) * 0.55
e = np.eye(3)


def layers(ff):
    return [(v, ff, (0.86, 0.72, 0.62))]


row = []
for name, fw, up in (
    ("PALM", -e[2], e[0]),
    ("BACK OF HAND", e[2], e[0]),
    ("THUMB SIDE", -e[1], e[0]),
    ("FINGERTIPS", -e[0], e[2]),
):
    img = np.maximum(
        rasterize(layers(f), (fw, up), size=520, center=c, extent=ext),
        rasterize(layers(f[:, ::-1]), (fw, up), size=520, center=c, extent=ext),
    )
    row.append(label_image(img, name))
write_png(Path(out + ".rest.png"), np.concatenate(row, 1))
