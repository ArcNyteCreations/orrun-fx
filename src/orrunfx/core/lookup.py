# SPDX-License-Identifier: GPL-3.0-or-later
"""Questions about geometry that the value nodes ask (docs/VALUES.md "Looking at other geometry"): what is nearest, what a ray
hits, who is next to whom, sums and averages over groups. Pure NumPy and the mesh queries of unified/meshquery.py."""

from __future__ import annotations

import numpy as np

from . import native
from .geometry import Geometry


def edge_corners(g: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every side of every face and curve: its first and last point, and the primitive it is on."""
    n = g.count("vertex")
    if not n:
        z = np.zeros(0, np.int64)
        return z, z, z
    own, vp = g.vertex_prim(), g.vertex_point
    nxt = np.arange(n) + 1
    some = np.diff(g.prim_start) > 0
    last = g.prim_start[1:][some] - 1
    nxt[last] = g.prim_start[:-1][some]
    keep = np.ones(n, bool)
    keep[last] = g.prim_closed[some]
    return vp[keep], vp[nxt[keep]], own[keep]


def edges(g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """The edges of a geometry, each once: (m, 2) points, smaller first, and which edge every side is."""
    a, b, _own = edge_corners(g)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = g.count("point")
    keys, back = np.unique(lo * n + hi, return_inverse=True)
    return np.column_stack([keys // max(n, 1), keys % max(n, 1)]), back


def neighbours(g: Geometry, cls: str = "point") -> tuple[np.ndarray, np.ndarray]:
    """Pairs (from, to) of elements next to each other, both ways: points joined by an edge, faces that share one."""
    if cls == "point":
        e, _ = edges(g)
        e = e[e[:, 0] != e[:, 1]]
        return np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    _a, _b, own = edge_corners(g)
    _e, which = edges(g)
    order = np.argsort(which, kind="stable")
    w, f = which[order], own[order]
    start = np.flatnonzero(np.r_[True, w[1:] != w[:-1]]) if len(w) else np.zeros(0, np.int64)
    many = np.diff(np.r_[start, len(w)])
    out_a, out_b = [], []
    for k in np.unique(many[many > 1]):  # all pairs of the faces round one edge
        rows = f[start[many == k][:, None] + np.arange(k)]
        i, j = np.nonzero(~np.eye(k, dtype=bool))
        out_a.append(rows[:, i].ravel())
        out_b.append(rows[:, j].ravel())
    if not out_a:
        z = np.zeros(0, np.int64)
        return z, z
    a, b = np.concatenate(out_a), np.concatenate(out_b)
    keep = a != b
    return a[keep], b[keep]


def add_up(a: np.ndarray, to: np.ndarray, n: int) -> np.ndarray:
    """The rows of ``a`` added up into ``n`` places."""
    if a.ndim == 1:
        return np.bincount(to, a, minlength=n)
    return np.column_stack([np.bincount(to, a[:, k], minlength=n) for k in range(a.shape[1])]) if n else np.zeros((0, a.shape[1]))


def blur(a: np.ndarray, pairs: tuple[np.ndarray, np.ndarray], times: int, weight: np.ndarray) -> np.ndarray:
    """``a`` mixed with its neighbours ``times`` times; ``weight``: how much of the neighbours each element takes (Blender's Blur
    Attribute)."""
    here, there = pairs
    n = len(a)
    a = np.asarray(a, float)
    w = np.maximum(np.asarray(weight, float), 0.0)
    share = 1.0 / (1.0 + w * np.bincount(here, minlength=n))
    if a.ndim == 2:
        w, share = w[:, None], share[:, None]
    for _ in range(times):
        a = (a + w * add_up(a[there], here, n)) * share
    return a


def labels(ids: np.ndarray) -> tuple[np.ndarray, int]:
    """Group numbers as 0, 1, 2, ... and how many there are."""
    u, back = np.unique(ids, return_inverse=True)
    return back.reshape(-1), len(u)


def running(a: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sums along the elements of each group: with this one (leading), without it (trailing), and of the whole group."""
    a = np.asarray(a, float)
    g, n = labels(ids)
    order = np.argsort(g, kind="stable")
    s = np.cumsum(a[order], axis=0)
    first = np.flatnonzero(np.r_[True, g[order][1:] != g[order][:-1]]) if len(g) else np.zeros(0, np.int64)
    before = (s[first] - a[order][first])[g[order]] if len(g) else s
    lead = np.empty_like(a)
    lead[order] = s - before
    return lead, lead - a, add_up(a, g, n)[g] if len(g) else lead


def spread(a: np.ndarray, ids: np.ndarray) -> dict[str, np.ndarray]:
    """The mean, middle, least, most, variance and deviation of each element's group."""
    a = np.asarray(a, float)
    g, n = labels(ids)
    if not len(g):
        return dict.fromkeys(("mean", "median", "least", "most", "variance", "deviation"), a)
    many = np.bincount(g, minlength=n)
    each = many if a.ndim == 1 else many[:, None]
    mean = add_up(a, g, n) / each
    var = add_up((a - mean[g]) ** 2, g, n) / each
    lo, hi = np.full(mean.shape, np.inf), np.full(mean.shape, -np.inf)
    np.minimum.at(lo, g, a)
    np.maximum.at(hi, g, a)
    first = np.cumsum(many) - many
    mid = np.empty_like(mean)
    for k in range(1 if a.ndim == 1 else a.shape[1]):
        c = a if a.ndim == 1 else a[:, k]
        c = c[np.lexsort((c, g))]
        m = 0.5 * (c[first + (many - 1) // 2] + c[first + many // 2])
        if a.ndim == 1:
            mid = m
        else:
            mid[:, k] = m
    return {"mean": mean[g], "median": mid[g], "least": lo[g], "most": hi[g], "variance": var[g], "deviation": np.sqrt(var)[g]}


def tree(P: np.ndarray):
    from scipy.spatial import cKDTree

    return cKDTree(P)


def by_group(ids: np.ndarray, asked: np.ndarray):
    """(rows of ``ids``, rows of ``asked``) of every group both have."""
    for k in np.intersect1d(ids, asked):
        yield np.flatnonzero(ids == k), np.flatnonzero(asked == k)


def nearest_other(P: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest other element of the same group, itself where there is none; and whether there is one."""
    n = len(P)
    out, has = np.arange(n), np.zeros(n, bool)
    for rows, _ in by_group(ids, ids):
        if len(rows) < 2:
            continue
        _d, near = tree(P[rows]).query(P[rows], k=2, workers=-1)
        me = np.arange(len(rows))
        other = np.where(near[:, 0] == me, near[:, 1], near[:, 0])
        out[rows], has[rows] = rows[other], True
    return out, has


def cluster(P: np.ndarray, ids: np.ndarray, reach: float, chained: bool = False) -> np.ndarray:
    """The number of the cluster of every point: the first point of it. Points within ``reach`` of that one join it;
    ``chained``: also points near those, and so on."""
    n = len(P)
    out = np.arange(n)
    if reach < 0:
        return out
    for rows, _ in by_group(ids, ids):
        if len(rows) < 2:
            continue
        pairs = tree(P[rows]).query_pairs(reach, output_type="ndarray")
        if not len(pairs):
            continue
        if chained:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            _k, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(rows),) * 2), directed=False)
            first = np.full(lab.max() + 1, len(rows))
            np.minimum.at(first, lab, np.arange(len(rows)))
            out[rows] = rows[first[lab]]
            continue
        # in order of their numbers: a point nobody has taken takes every free point after it within reach
        lo, hi = pairs.min(1), pairs.max(1)
        order = np.lexsort((hi, lo))
        lo, hi = lo[order], hi[order]
        start = np.searchsorted(lo, np.arange(len(rows) + 1))
        mine = np.arange(len(rows))
        for i in np.unique(lo):
            if mine[i] == i:
                to = hi[start[i]:start[i + 1]]
                mine[to[mine[to] == to]] = i
        out[rows] = rows[mine]
    return out


class Surface:
    """The triangles of a geometry to ask about: nearest place, first hit, and numbers mixed between corners."""

    def __init__(self, g: Geometry, prims: np.ndarray | None = None):
        from ..unified.meshquery import MeshQuery

        self.g = g
        tri, own = corner_triangles(g)
        if prims is not None:
            keep = np.isin(own, prims)
            tri, own = tri[keep], own[keep]
        self.tri, self.own = tri, own
        self.points = g.vertex_point[tri] if len(tri) else np.zeros((0, 3), np.int64)
        self.q = MeshQuery(np.asarray(g.P), self.points, engine_="core" if native.wants("MeshBvh") else "numpy") if len(tri) else None

    def nearest(self, p: np.ndarray):
        """(place, signed distance, triangle, weights of its corners); triangle -1 where there is no surface."""
        if self.q is None:
            n = len(p)
            return np.zeros((n, 3)), np.zeros(n), np.full(n, -1), np.zeros((n, 3))
        d, t, w = self.q.query(np.asarray(p, float))
        return self.mixed(np.asarray(self.g.P)[self.points[np.maximum(t, 0)]], w), d, t, w

    def ray(self, p: np.ndarray, d: np.ndarray, reach: np.ndarray):
        if self.q is None:
            n = len(p)
            return np.full(n, -1.0), np.full(n, -1), np.zeros((n, 3))
        return self.q.ray(np.asarray(p, float), np.asarray(d, float), np.asarray(reach, float))

    @staticmethod
    def mixed(corners: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (corners * w).sum(1) if corners.ndim == 2 else np.einsum("nk,nkc->nc", w, corners)

    def normal(self, t: np.ndarray) -> np.ndarray:
        a, b, c = np.moveaxis(np.asarray(self.g.P)[self.points[t]], 1, 0)
        n = np.cross(b - a, c - a)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def corner_triangles(g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of the closed faces as corner numbers (the fan of ``Geometry.triangles``) and the face each is of."""
    sizes = np.diff(g.prim_start)
    m = np.flatnonzero(g.prim_closed & (sizes >= 3))
    if not len(m):
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    k = sizes[m] - 2
    own = np.repeat(m, k)
    j = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    s = g.prim_start[own]
    return np.column_stack([s, s + j + 1, s + j + 2]), own


def nearest_edge(g: Geometry, p: np.ndarray, near: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """The nearest place on the edges of ``g`` and how far it is."""
    e, _ = edges(g)
    P = np.asarray(g.P)
    a, b = P[e[:, 0]], P[e[:, 1]]
    best, at = np.full(len(p), np.inf), np.zeros((len(p), 3))
    if not len(e):
        return at, best
    # the middle of the nearest edges first; every edge whose middle is nearer than that plus half its length can still win
    mid, half = (a + b) / 2, np.linalg.norm(b - a, axis=1) / 2
    t = tree(mid)
    k = min(near, len(e))
    todo = np.arange(len(p))
    while len(todo):
        d, ix = t.query(p[todo], k=k, workers=-1)
        d, ix = d.reshape(len(todo), -1), ix.reshape(len(todo), -1)
        ab = b[ix] - a[ix]
        q = p[todo][:, None]
        s = np.clip(((q - a[ix]) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-300), 0, 1)
        c = a[ix] + s[..., None] * ab
        far = np.linalg.norm(q - c, axis=2)
        j = far.argmin(1)
        row = np.arange(len(todo))
        best[todo], at[todo] = far[row, j], c[row, j]
        if k == len(e):
            break
        todo = todo[best[todo] > d[:, -1] - half.max()]
        k = min(k * 4, len(e))
    return at, best
