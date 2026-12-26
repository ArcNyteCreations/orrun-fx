# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the palm block (metacarpals 2-5 + carpals) of the pose-1 scan in another scan of the same hand: coarse
rotation search with FFT correlation, then local refinement.
Usage: find_palm.py ref.npy joints.npz other.npy out.npz [rotations]"""

import sys
import time

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot

ref, J, oth, out = (
    np.load(sys.argv[1], mmap_mode="r"),
    dict(np.load(sys.argv[2])),
    np.load(sys.argv[3], mmap_mode="r"),
    sys.argv[4],
)
VOX = 0.0005


def prep(v, k):
    """block mean by k, coil shading divided out, tissue ~1"""
    s = [n // k * k for n in v.shape]
    a = (
        np.asarray(v[: s[0], : s[1], : s[2]], np.float32)
        .reshape(s[0] // k, k, s[1] // k, k, s[2] // k, k)
        .mean((1, 3, 5))
    )
    body = a > 0.25 * np.percentile(a, 99)
    m = ndi.gaussian_filter(a * body, 12 / (k * 0.5)) / np.maximum(
        ndi.gaussian_filter(body.astype(np.float32), 12 / (k * 0.5)), 0.05
    )
    return np.where(body, a / np.maximum(m, 1e-6), 0.0).astype(np.float32), body


def mask_of(shape, k, rad):
    """voxels within rad (m) of the palm's bones"""
    idx = (
        np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3) * (k * VOX)
        + 0.5 * (k - 1) * VOX
    )
    d = np.full(len(idx), np.inf)
    for b in ("mc_index", "mc_middle", "mc_ring", "mc_pinky"):
        a, c = J[b]
        ab = c - a
        t = np.clip(((idx - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(idx - (a + t[:, None] * ab), axis=1))
    return (d < rad).reshape(shape)


def search(k, rots, centre_t=None, win=None, smooth=0.0):
    A, bodyA = prep(ref, k)
    B, bodyB = prep(oth, k)
    if smooth:
        A, B = ndi.gaussian_filter(A, smooth), ndi.gaussian_filter(B, smooth)
    M = mask_of(A.shape, k, 0.011) & bodyA
    c = np.array(ndi.center_of_mass(M))  # template centre (voxels of A)
    r = int(np.ceil(np.linalg.norm(np.argwhere(M) - c, axis=1).max())) + 2
    n = 2 * r + 1
    g = np.stack(np.meshgrid(*[np.arange(n) - r] * 3, indexing="ij"))  # template box offsets
    shape = [fft.next_fast_len(s + n) for s in B.shape]
    FB = fft.rfftn(B, shape, workers=4)
    FB2 = fft.rfftn(B * B, shape, workers=4)
    best = []
    for q in rots:
        R = q.as_matrix()
        # template in its rotated pose: value at box offset o = A(c + R^T o)
        co = np.einsum("ij,jxyz->ixyz", R.T, g) + c[:, None, None, None]
        T = ndi.map_coordinates(A, co, order=1, mode="constant")
        W = ndi.map_coordinates(M.astype(np.float32), co, order=1, mode="constant") > 0.5
        nw = W.sum()
        T = np.where(W, T - T[W].mean(), 0.0).astype(np.float32)
        tn = np.sqrt((T * T).sum())
        FT = np.conj(fft.rfftn(T, shape, workers=4))
        FW = np.conj(fft.rfftn(W.astype(np.float32), shape, workers=4))
        num = fft.irfftn(FB * FT, shape, workers=4)
        s1 = fft.irfftn(FB * FW, shape, workers=4)
        s2 = fft.irfftn(FB2 * FW, shape, workers=4)
        den = np.sqrt(np.maximum(s2 - s1 * s1 / nw, 1e-6)) * tn
        ncc = num / den
        ncc[s1 < 0.6 * nw] = -1  # template mostly over background
        if centre_t is not None:
            c0 = np.round((centre_t - 0.5 * (k - 1) * VOX) / (k * VOX)).astype(int) - r
            ax = [np.arange(c0[d] - win, c0[d] + win + 1) % shape[d] for d in range(3)]
            sub = ncc[np.ix_(*ax)]
            j = np.unravel_index(sub.argmax(), sub.shape)
            val = float(sub[j])
            i = c0 - win + np.array(j)
        else:
            j = np.unravel_index(ncc.argmax(), ncc.shape)
            val = float(ncc[j])
            i = np.array(j)
            i = np.where(i > np.array(B.shape), i - np.array(shape), i)  # wrap: a corner before the volume's start
        best.append((val, q, (i + r) * (k * VOX) + 0.5 * (k - 1) * VOX))
    best.sort(key=lambda t: -t[0])
    return best, (c * (k * VOX) + 0.5 * (k - 1) * VOX)


t0 = time.time()
coarse, c_ref = search(5, Rot.random(int(sys.argv[5]) if len(sys.argv) > 5 else 3000, random_state=0), smooth=1.0)
print("coarse best", [round(b[0], 3) for b in coarse[:6]], round(time.time() - t0), "s", flush=True)
cands = []
for sc, q, t in coarse[:4]:
    for step, k, sm in ((8, 5, 1.0), (4, 4, 0.5), (2, 3, 0.0)):
        near = [q] + [
            Rot.from_rotvec(np.radians(step) * np.array(v)) * q
            for v in (
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
                (1, 1, 0),
                (1, -1, 0),
                (0, 1, 1),
                (0, 1, -1),
                (1, 0, 1),
                (-1, 0, 1),
            )
        ]
        for _ in range(2):
            res, c_ref = search(k, near, centre_t=t, win=4, smooth=sm)
            sc, q, t = res[0]
            near = [q] + [
                Rot.from_rotvec(np.radians(step) * np.array(v)) * q
                for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            ]
    cands.append((sc, q, t))
    print(
        "refined",
        round(sc, 3),
        np.round(q.as_euler("xyz", degrees=True)),
        np.round(t * 1e3, 1),
        round(time.time() - t0),
        "s",
        flush=True,
    )
sc, q, t = max(cands, key=lambda c: c[0])
M = np.eye(4)
M[:3, :3] = q.as_matrix()
M[:3, 3] = t - q.as_matrix() @ c_ref  # pose-1 scan metres -> other scan metres
np.savez(out, M=M, score=sc)
print("palm ncc", round(sc, 3))
