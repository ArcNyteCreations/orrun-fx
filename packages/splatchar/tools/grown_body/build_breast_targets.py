"""Build data/grown_body_breast.npz: MakeHuman's breast targets (CC0) carried onto the real-scan woman's LOD 1 skin.

Each target is a per-vertex move of MakeHuman's base mesh. It is carried onto the anchor woman's rest skin
(``tissue.base_points(0.0, 1)``) per side: MakeHuman's young adult woman is placed with her breast apex on ours and
scaled by stature, and each of our points near the apex takes the inverse-distance mean of the nearest MakeHuman
points' moves, faded out by 16 cm from the apex and smoothed over the mesh. Our points share one topology for every
member, so the moves apply to any member by vertex (``tissue.breast_form``).

    python -I tools/grown_body/build_breast_targets.py MAKEHUMAN/makehuman/data \
        src/splatchar/data/grown_body_breast.npz

MakeHuman's assets (base mesh, targets) are CC0 since 2020 (makehumancommunity/makehuman, LICENSE.ASSETS.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

YOUNG = "female-young-averagemuscle-averageweight-"
# slider -> (target at +1, target at -1); MakeHuman's own breast modifiers (cup, firmness and the breast group)
TARGETS = {
    "breast_size": (YOUNG + "maxcup-averagefirmness", YOUNG + "mincup-averagefirmness"),
    "breast_firmness": (YOUNG + "averagecup-maxfirmness", YOUNG + "averagecup-minfirmness"),
    "breast_spacing": ("breast-dist-incr", "breast-dist-decr"),
    "breast_projection": ("breast-point-incr", "breast-point-decr"),
    "breast_shape": ("breast-volume-vert-up", "breast-volume-vert-down"),  # + fuller above (round), - below (teardrop)
    "breast_height": ("breast-trans-up", "breast-trans-down"),
}
REACH = 0.18  # m from the apex (smooth fade over its outer 60 %)
SMOOTH = 8


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    v, f, g = [], [], None
    for ln in open(path):
        if ln.startswith("v "):
            v.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("g "):
            g = ln.split()[1]
        elif ln.startswith("f ") and g == "body":
            idx = [int(t.split("/")[0]) - 1 for t in ln.split()[1:]]
            f.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    return np.array(v), np.array(f)


def target(path: Path, n: int) -> np.ndarray:
    d = np.zeros((n, 3))
    for ln in open(path):
        if ln[0] != "#" and ln.strip():
            t = ln.split()
            d[int(t[0])] = [float(x) for x in t[1:4]]
    return d


def ours(v: np.ndarray) -> np.ndarray:
    """MakeHuman (decimetres, Y up, +Z front) to the package frame (m, Z up, -Y front)."""
    return np.c_[-v[:, 0], -v[:, 2], v[:, 1]] * 0.1


def apex(p: np.ndarray) -> list[np.ndarray]:
    h = float(np.ptp(p[:, 2]))
    out = []
    for sx in (1.0, -1.0):
        x = sx * p[:, 0]
        k = (p[:, 2] > 0.66 * h) & (p[:, 2] < 0.80 * h) & (x > 0.04 * h / 1.7) & (x < 0.15 * h / 1.7)
        i = np.nonzero(k)[0][np.argmin(p[k, 1])]
        out.append(p[i])
    return out


def build(data: Path) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from splatchar.grown import tissue as T

    base, faces = load_obj(data / "3dobjs/base.obj")
    n = len(base)
    tg = data / "targets"
    woman = base + target(tg / "macrodetails/universal-female-young-averagemuscle-averageweight.target", n)
    for e in ("african", "asian", "caucasian"):
        woman += target(tg / f"macrodetails/{e}-female-young.target", n) / 3
    used = np.unique(faces)
    q = ours(woman)
    q[:, 2] -= q[used, 2].min()
    p = T.base_points(0.0, 1)
    f1 = T.mhr_shape()["lod1_faces"].astype(np.int64)
    s = float(np.ptp(p[:, 2]) / np.ptp(q[used, 2]))
    pa, qa = apex(p), apex(q[used])
    moves = {}
    for key, pair in TARGETS.items():
        for sign, name in zip((1, -1), pair, strict=True):
            moves[(key, sign)] = ours(target(tg / f"breast/{name}.target", n)) * s
    out = {k: np.zeros_like(p) for k in moves}
    for side, sx in enumerate((1.0, -1.0)):
        idx = used[sx * q[used, 0] > 0]
        tree = cKDTree((q[idx] - qa[side]) * s + pa[side])
        r = np.linalg.norm(p - pa[side], axis=1)
        sel = np.nonzero((sx * p[:, 0] > 0) & (r < REACH))[0]
        d, ii = tree.query(p[sel], k=6)
        w = 1.0 / (d + 1e-3)
        w /= w.sum(1, keepdims=True)
        t = np.clip((REACH - r[sel]) / (0.6 * REACH), 0.0, 1.0)
        fade = t * t * (3.0 - 2.0 * t)
        for k, mv in moves.items():
            out[k][sel] = np.einsum("nk,nkd->nd", w, mv[idx][ii]) * fade[:, None]
    e = np.r_[f1[:, [0, 1]], f1[:, [1, 2]], f1[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p), len(p))).tocsr()
    a.data[:] = 1.0
    avg = sp.diags(1.0 / np.asarray(a.sum(1)).ravel()) @ a
    for k in out:
        for _ in range(SMOOTH):
            out[k] = 0.5 * out[k] + 0.5 * (avg @ out[k])
    keep = np.nonzero(np.max([np.linalg.norm(v, axis=1) for v in out.values()], axis=0) > 1e-5)[0]
    res = {"index": keep.astype(np.int32), "sliders": np.array(list(TARGETS))}
    for (key, sign), v in out.items():
        res[f"{key}_{'up' if sign > 0 else 'down'}"] = v[keep].astype(np.float32)
    return res


if __name__ == "__main__":
    r = build(Path(sys.argv[1]))
    np.savez_compressed(sys.argv[2], **r)
    print(len(r["index"]), "points;", {k: float(np.abs(v).max()) for k, v in r.items() if k.endswith(("up", "down"))})
