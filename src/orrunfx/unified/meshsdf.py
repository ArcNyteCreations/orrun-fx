# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact signed distance to a triangle mesh, for building brick stores from imported props.

The compiled core (native/orrunfx-core/src/mesh.rs) builds a bounding volume hierarchy over the triangles and
finds each point's closest point exactly; the sign comes from the angle-weighted pseudonormal of the closest
face, edge or vertex, so an open or double-sided mesh takes the sign of the side the point is on. Meshes are
welded first (``weld``: one index per position), or the seams of a UV split read as open edges.

``distance_np`` is the numpy twin: the same operations in the same order, against every triangle (fine for
tests and small meshes). Without the compiled core, big meshes use ``materials.mesh_distance`` (nearest of
dense surface samples, within about half the sample spacing) because the brute-force twin would take hours.
"""

from __future__ import annotations

import json

import numpy as np

from ..core import native

TWIN_MAX = 2_000  # triangles: above this, without the core, imports use the sampled approximation


WELD = 1e-7  # points closer than this fraction of the mesh's size (on a grid) are one point


def weld(points: np.ndarray, tris: np.ndarray, tol: float = WELD) -> tuple[np.ndarray, np.ndarray]:
    """One point per position (to ``tol`` of the mesh's size, snapped to a grid; the first point found keeps its
    exact position), triangles reindexed, triangles that lost a corner dropped."""
    P = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
    if not len(P):
        return P, np.zeros((0, 3), np.int64)
    ext = float(np.max(P.max(0) - P.min(0))) or 1.0
    q = np.round((P - P.min(0)) / (tol * ext)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    u = P[first]
    T = inv.reshape(-1)[np.asarray(tris, np.int64).reshape(-1, 3)]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return u, np.ascontiguousarray(T[ok])


def program(mesh: int = 0) -> str:
    """The field program (``sdf_native``) that reads mesh ``mesh`` of the meshes passed beside it."""
    return json.dumps({"nodes": [{"kind": "mesh", "mesh": int(mesh), "xf": None}], "root": 0})


def _dot(a, b):
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _unit(a):
    ln = np.sqrt(_dot(a, a))
    safe = np.where(ln > 0, ln, 1.0)
    return np.where((ln > 0)[..., None], a / safe[..., None], 0.0)


def pseudonormals(V: np.ndarray, T: np.ndarray):
    """Unit face normals (m, 3), edge pseudonormals per triangle edge (m, 3 edges, 3), vertex pseudonormals."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = _unit(np.cross(b - a, c - a))
    m = len(T)
    e0 = T
    e1 = np.roll(T, -1, axis=1)
    key = np.minimum(e0, e1) * len(V) + np.maximum(e0, e1)  # (m, 3)
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    esum = np.zeros((len(uk), 3))
    # triangle by triangle, edge by edge: the order the core adds them in
    np.add.at(esum, inv, np.repeat(fn, 3, axis=0))
    en = esum[inv].reshape(m, 3, 3)
    vn = np.zeros((len(V), 3))
    o = V[T]  # (m, 3, 3)
    e1u = _unit(V[np.roll(T, -1, 1)] - o)
    e2u = _unit(V[np.roll(T, -2, 1)] - o)
    ang = np.arccos(np.clip(_dot(e1u, e2u), -1.0, 1.0))  # (m, 3)
    np.add.at(vn, T.ravel(), (fn[:, None, :] * ang[..., None]).reshape(-1, 3))
    return fn, en, vn


def _closest(p, a, b, c):
    """Ericson's closest point on triangles (a, b, c) to points p (all (k, 3)), and the feature code."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = p - b
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = p - c
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / ((va + vb) + vc)
        out = (a + ab * (vb * denom)[:, None]) + ac * (vc * denom)[:, None]
        feat = np.zeros(len(p), np.uint8)
        done = np.zeros(len(p), bool)

        def take(cond, q, f):
            nonlocal done
            s = cond & ~done
            out[s] = q[s]
            feat[s] = f
            done |= s

        take((d1 <= 0) & (d2 <= 0), a, 4)
        take((d3 >= 0) & (d4 <= d3), b, 5)
        take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[:, None], 1)
        take((d6 >= 0) & (d5 <= d6), c, 6)
        take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[:, None], 3)
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        take((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * w[:, None], 2)
    return out, feat


def distance_np(V: np.ndarray, T: np.ndarray, p: np.ndarray, normals=None, chunk: int = 262_144) -> np.ndarray:
    """numpy twin of the core's mesh distance (welded V, T): exact, against every triangle that can be nearest."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    p = np.asarray(p, np.float64).reshape(-1, 3)
    fn, en, vn = normals if normals is not None else pseudonormals(V, T)
    out = np.full(len(p), np.nan)
    if not len(p):
        return out
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    # only triangles that can be nearest: a ball around each, against the distance to the nearest corner. The slack
    # is far above the rounding of either, so every triangle that ties for nearest is among them
    from scipy.spatial import KDTree
    from scipy.spatial.distance import cdist

    mid = (a + b + c) / 3.0
    size = np.sqrt(np.max([_dot(x - mid, x - mid) for x in (a, b, c)], 0))
    near = KDTree(V[np.unique(T)]).query(p)[0]
    slack = 1e-9 * (np.abs(V).max() + np.abs(p).max() + 1.0)
    for s in range(0, len(p), 512):  # a brick's worth: points asked together lie together
        q, reach = p[s:s + 512], near[s:s + 512] + slack
        o = 0.5 * (q.min(0) + q.max(0))
        r = np.sqrt(_dot(q - o, q - o).max())
        some = np.flatnonzero(np.sqrt(_dot(mid - o, mid - o)) - size <= r + reach.max() + slack)
        pi, ti = np.nonzero(cdist(q, mid[some]) <= size[some] + reach[:, None])  # by point, then triangle
        ti = some[ti]
        for lo, hi in _runs(pi, chunk):
            i, t = pi[lo:hi], ti[lo:hi]
            cl, ft = _closest(q[i], a[t], b[t], c[t])
            d = q[i] - cl
            d2 = _dot(d, d)
            start = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
            low = np.repeat(np.minimum.reduceat(d2, start), np.diff(np.r_[start, len(i)]))
            hit = np.flatnonzero(d2 == low)
            r = hit[np.unique(i[hit], return_index=True)[1]]  # ties: the lowest triangle index, as the core
            f, tr = ft[r].astype(np.int64), t[r]
            n = np.where((f == 0)[:, None], fn[tr],
                         np.where(((f >= 1) & (f <= 3))[:, None], en[tr, np.clip(f - 1, 0, 2)],
                                  vn[T[tr, np.clip(f - 4, 0, 2)]]))
            sign = np.where(_dot(d[r], n) < 0, -1.0, 1.0)
            out[s + i[r]] = sign * np.sqrt(d2[r])
    return out


def _runs(pi: np.ndarray, most: int):
    """Ranges of about ``most`` pairs that never split a point (``pi``: each pair's point, in order)."""
    lo = 0
    while lo < len(pi):
        hi = min(lo + most, len(pi))
        if hi < len(pi):
            hi = int(np.searchsorted(pi, pi[hi - 1], "right"))
        yield lo, hi
        lo = hi


def distance(points: np.ndarray, tris: np.ndarray, use_native: bool | None = None):
    """``distance(p) -> (m,)`` for a mesh (welded here): the compiled core when it has ``sdf_eval``, else the
    numpy twin. Returns (distance function, welded points, welded triangles)."""
    V, T = weld(points, tris)
    if native.wants("sdf_eval", use_native):
        core = native._core
        assert core is not None
        prog = program(0)

        def run(p):
            return core.sdf_eval(prog, np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)), [(V, T)])

        return run, V, T
    nrm = pseudonormals(V, T)
    return (lambda p: distance_np(V, T, p, nrm)), V, T
