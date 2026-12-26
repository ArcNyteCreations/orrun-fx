# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit each bone of the pose-1 scan into another scan of the same hand, joint by joint: a bone keeps its own look
(cortex ring, marrow, the tissue hugging it), so each one is found by turning it about its joint until the other scan
looks the same around it (normalised correlation), proximal to distal.
Usage: fit_bones.py ref.npy ref_sd.npy joints.npz other.npy palm.npz out"""

import itertools
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot

ref, J, oth = np.load(sys.argv[1], mmap_mode="r"), dict(np.load(sys.argv[3])), np.load(sys.argv[4], mmap_mode="r")
Mp, out = np.load(sys.argv[5])["M"], sys.argv[6]
VOX, K = 0.0005, 1


def prep(v, k=K):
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
    return np.where(body, a / np.maximum(m, 1e-6), 0.0).astype(np.float32)


A, B = prep(ref), prep(oth)


def sample(V, p):
    return ndi.map_coordinates(V, (p / (K * VOX) - 0.5 * (K - 1) / K).T, order=1, mode="constant")


mc = np.concatenate([J[b] for b in ("mc_index", "mc_middle", "mc_ring", "mc_pinky")])
palm_n = np.linalg.svd(mc - mc.mean(0))[2][2]
# toward the palm (deeper under the skin than the back of the hand is), so flexion has one sign for every subject
_sd = np.load(sys.argv[2], mmap_mode="r")


def _depth(o):
    return float(_sd[tuple(np.clip(np.round((mc.mean(0) + palm_n * o) / VOX).astype(int), 0, np.array(_sd.shape) - 1))])


if _depth(-0.014) < _depth(0.014):
    palm_n = -palm_n


def frame(b):
    p, d = J[b]
    u = (d - p) / np.linalg.norm(d - p)
    v = np.cross(palm_n, u)
    v /= np.linalg.norm(v)
    return u, v, np.cross(u, v)


def patch(b, rad=0.005, step=0.0005):
    """sample points around bone b in the pose-1 scan, and the scan's values there (zero mean, unit norm)"""
    p, d = J[b]
    u, v, w = frame(b)
    L = np.linalg.norm(d - p)
    s = np.arange(-0.002, L + 0.002 + 1e-9, step)
    r = np.arange(-rad, rad + 1e-9, step)
    g = np.stack(np.meshgrid(s, r, r, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.hypot(g[:, 1], g[:, 2]) <= rad]
    pts = p + g[:, :1] * u + g[:, 1:2] * v + g[:, 2:3] * w
    t = sample(A, pts)
    t = t - t.mean()
    return pts, t / max(np.linalg.norm(t), 1e-9)


_patches = {}


def ncc(b, M):
    if b not in _patches:
        _patches[b] = patch(b)
    pts, t = _patches[b]
    x = sample(B, pts @ M[:3, :3].T + M[:3, 3])
    x = x - x.mean()
    return float(t @ x / max(np.linalg.norm(x), 1e-9))


def about(point, R):
    """4x4: rotation R about a point"""
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = point - R @ point
    return M


HEAD = {"pp": 0.0055, "mp": 0.0035, "dp": 0.0025}  # a joint turns about the centre of the parent bone's head
PARENT = {"pp": "mc", "mp": "pp", "dp": "mp"}


def pivot(b):
    kind, f = b.split("_")
    if kind == "mc":
        return J[b][0]
    par = ("pp_thumb" if kind == "dp" else "mc_thumb") if f == "thumb" else PARENT[kind] + "_" + f
    p, d = J[par]
    return d - (d - p) / np.linalg.norm(d - p) * HEAD[kind]


def turn(b, M_parent, flex, abd, twist):
    """parent's map, then the bone turned about its joint's centre (in the pose-1 scan's frame)"""
    u, v, w = frame(b)
    R = (
        Rot.from_rotvec(np.radians(flex) * v)
        * Rot.from_rotvec(np.radians(abd) * w)
        * Rot.from_rotvec(np.radians(twist) * u)
    )
    return M_parent @ about(pivot(b), R.as_matrix())


def fit(b, M_parent, flexes, abds, twists=(0.0,)):
    best = max(
        ((ncc(b, turn(b, M_parent, f, a, t)), f, a, t) for f, a, t in itertools.product(flexes, abds, twists)),
        key=lambda r: r[0],
    )
    sc, f, a, t = best
    for step in (2.0, 1.0):  # local polish, all three turns and a small shift of the joint
        sc, f, a, t = max(
            (
                (ncc(b, turn(b, M_parent, f + df, a + da, t + dt)), f + df, a + da, t + dt)
                for df, da, dt in itertools.product((-step, 0, step), repeat=3)
            ),
            key=lambda r: r[0],
        )
    M = turn(b, M_parent, f, a, t)
    # the joint itself is only roughly known (most of all the thumb's base): small shifts and turns in turn

    def moved(o, step):
        S = np.eye(4)
        S[:3, 3] = np.array(o) * step
        return S

    def spun(o, deg):
        return about(
            M[:3, :3] @ (0.5 * (J[b][0] + J[b][1])) + M[:3, 3],
            Rot.from_rotvec(np.radians(deg) * np.array(o, float)).as_matrix(),
        )

    for step, deg in ((0.002, 3.0), (0.001, 1.5), (0.0005, 0.75)):
        for _ in range(2):
            s2, S = max(
                ((ncc(b, moved(o, step) @ M), moved(o, step)) for o in itertools.product((-1, 0, 1), repeat=3)),
                key=lambda r: r[0],
            )
            if s2 > sc:
                sc, M = s2, S @ M
            s2, S = max(
                ((ncc(b, spun(o, deg) @ M), spun(o, deg)) for o in itertools.product((-1, 0, 1), repeat=3)),
                key=lambda r: r[0],
            )
            if s2 > sc:
                sc, M = s2, S @ M
    return M, sc, (f, a, t)


X, score = {}, {}
for b in ("mc_index", "mc_middle", "mc_ring", "mc_pinky"):
    X[b], score[b], ang = fit(b, Mp, (-6, -3, 0, 3, 6), (-6, -3, 0, 3, 6))
    print(b, round(score[b], 3), ang, flush=True)
for f in ("index", "middle", "ring", "pinky"):
    X["pp_" + f], score["pp_" + f], ang = fit("pp_" + f, X["mc_" + f], np.arange(-110, 31, 4), np.arange(-25, 26, 5))
    print("pp_" + f, round(score["pp_" + f], 3), ang, flush=True)
    X["mp_" + f], score["mp_" + f], ang = fit("mp_" + f, X["pp_" + f], np.arange(-120, 41, 4), (-6, 0, 6))
    print("mp_" + f, round(score["mp_" + f], 3), ang, flush=True)
    X["dp_" + f], score["dp_" + f], ang = fit("dp_" + f, X["mp_" + f], np.arange(-90, 31, 4), (-6, 0, 6))
    print("dp_" + f, round(score["dp_" + f], 3), ang, flush=True)
X["mc_thumb"], score["mc_thumb"], ang = fit(
    "mc_thumb", Mp, np.arange(-50, 51, 5), np.arange(-50, 51, 5), (-30, -15, 0, 15, 30)
)
print("mc_thumb", round(score["mc_thumb"], 3), ang, flush=True)
X["pp_thumb"], score["pp_thumb"], ang = fit("pp_thumb", X["mc_thumb"], np.arange(-90, 91, 6), np.arange(-90, 91, 6))
print("pp_thumb", round(score["pp_thumb"], 3), ang, flush=True)
X["dp_thumb"], score["dp_thumb"], ang = fit("dp_thumb", X["pp_thumb"], np.arange(-96, 97, 6), np.arange(-96, 97, 6))
print("dp_thumb", round(score["dp_thumb"], 3), ang, flush=True)
np.savez(out + ".npz", **X)
np.savez(out + "_score.npz", **score)
print("ncc: min", round(min(score.values()), 3), "median", round(float(np.median(list(score.values()))), 3))
