# SPDX-License-Identifier: GPL-3.0-or-later
"""Small triangle-mesh helpers for rigging an imported body (numpy; scipy inside the functions)."""

from __future__ import annotations

import numpy as np


def weld(points: np.ndarray, faces: np.ndarray, tol: float = 1e-5):
    """Points at the same place made one (files split points along texture seams and between skin parts): (points,
    faces, index of each old point in the new ones). Points on open edges are joined within ``tol`` metres, all others
    only when equal."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    _u, first, inv = np.unique(points, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    v, f = points[first], inv[faces]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, count = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(u[count == 1])
    pairs = cKDTree(v[rim]).query_pairs(tol, output_type="ndarray") if len(rim) else np.empty((0, 2), int)
    if len(pairs):
        a, b = rim[pairs[:, 0]], rim[pairs[:, 1]]
        _n, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v),) * 2), directed=False)
        _l, keep = np.unique(lab, return_index=True)
        v, f, inv = v[keep], lab[f], lab[inv]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    return v, f[ok], inv


def edges(faces: np.ndarray) -> np.ndarray:
    """(E, 2) unique edges, lower index first."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    return np.unique(e, axis=0)


def components(faces: np.ndarray, n: int) -> np.ndarray:
    """(n,) connected piece of each point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


def face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(F, 3) normals, twice the face's area long."""
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = face_normals(v, f)
    out = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(v)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)


def geodesic(v: np.ndarray, f: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """(n,) shortest path along the edges from the nearest of ``sources`` (inf where there is none)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    e = edges(f)
    w = np.maximum(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), 1e-12)
    g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    return dijkstra(g, directed=False, indices=np.asarray(sources), min_only=True)


def closest_on_triangles(p, a, b, c):
    """Closest point of each triangle (n, 3) to each point (n, 3): (points, barycentric weights) (Ericson 2004)."""
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp, cp = p - b, p - c
    d3, d4, d5, d6 = dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-300, 1.0, va + vb + vc)
    w = np.stack([va / den, vb / den, vc / den], 1)
    safe = lambda n, d: n / np.where(np.abs(d) < 1e-300, 1.0, d)  # noqa: E731
    zero = np.zeros(len(p))

    def put(mask, x, y, z):
        w[mask] = np.stack([x, y, z], 1)[mask]

    t = safe(d4 - d3, (d4 - d3) + (d5 - d6))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), zero, 1 - t, t)
    t = safe(d2, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, zero, t)
    t = safe(d1, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, zero)
    put((d6 >= 0) & (d5 <= d6), zero, zero, zero + 1)
    put((d3 >= 0) & (d4 <= d3), zero, zero + 1, zero)
    put((d1 <= 0) & (d2 <= 0), zero + 1, zero, zero)
    return w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c, w


class Surface:
    """Closest points on a triangle mesh that also face the same way."""

    def __init__(self, v: np.ndarray, f: np.ndarray):
        from scipy.spatial import cKDTree

        self.v, self.f = v, f
        self.vn = vertex_normals(v, f)
        self.tree = cKDTree(v[f].mean(1))
        fn = face_normals(v, f)
        self.fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)

    def closest(self, p, n, turn: float = 0.01, k: int = 16, chunk: int = 60000):
        """For points ``p`` with normals ``n``: (triangle, barycentric, distance, normal agreement) of the triangle
        with the least distance plus ``turn`` metres per unit of normal difference."""
        k = min(k, len(self.f))
        tri = np.empty(len(p), np.int64)
        bary, dist, agree = np.empty((len(p), 3)), np.empty(len(p)), np.empty(len(p))
        for s in range(0, len(p), chunk):
            q, qn = p[s : s + chunk], n[s : s + chunk]
            _, c = self.tree.query(q, k=k, workers=-1)
            c = c.reshape(len(q), -1)
            fl = self.f[c.ravel()]
            qq = np.repeat(q, c.shape[1], 0)
            x, w = closest_on_triangles(qq, self.v[fl[:, 0]], self.v[fl[:, 1]], self.v[fl[:, 2]])
            d = np.linalg.norm(x - qq, axis=1).reshape(c.shape)
            m = np.einsum("nk,nkd->nd", w, self.vn[fl])
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-300)
            a = np.einsum("nd,nd->n", m, np.repeat(qn, c.shape[1], 0)).reshape(c.shape)
            best = np.argmin(d + turn * (1 - a), 1)
            r = np.arange(len(q))
            tri[s : s + chunk] = c[r, best]
            bary[s : s + chunk] = w.reshape(*c.shape, 3)[r, best]
            dist[s : s + chunk], agree[s : s + chunk] = d[r, best], a[r, best]
        return tri, bary, dist, agree


def sample(v: np.ndarray, f: np.ndarray, count: int, density: np.ndarray | None = None, seed: int = 0):
    """``count`` surface points with smooth normals; ``density`` (n,) scales the points per area near each vertex."""
    rng = np.random.default_rng(seed)
    area = 0.5 * np.linalg.norm(face_normals(v, f), axis=1)
    if density is not None:
        area = area * density[f].mean(1)
    pick = np.searchsorted(np.cumsum(area), rng.random(count) * area.sum())
    pick = np.minimum(pick, len(f) - 1)
    r = rng.random((count, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    w = np.c_[1 - r.sum(1), r]
    vn = vertex_normals(v, f)
    n = np.einsum("nk,nkd->nd", w, vn[f[pick]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    return np.einsum("nk,nkd->nd", w, v[f[pick]]), n
