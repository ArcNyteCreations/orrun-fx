# SPDX-License-Identifier: GPL-3.0-or-later
"""Closest-point and ray queries on a triangle mesh: the character skin (``character.skin_surface``), prop
baking (``unified.materials``) and hair growth on mesh skins (``hair.grow``).

The compiled core's ``MeshBvh`` (native/orrunfx-core/src/meshq.rs over mesh.rs's BVH, all cores) answers them;
the numpy twin here gives the same answers up to which of two equally near triangles is picked: closest points
check only the triangles a k-d tree can't rule out (centroid within the nearest vertex's distance plus the
largest triangle radius), rays test every triangle in chunks (fine for the few hundred rays a curve casts).

The sign is the closest feature's angle-weighted pseudonormal (exact for a closed mesh; an open one gets the side
it faces), so pass a welded mesh (``meshsdf.weld``). These replaced Warp's ``wp.Mesh`` queries: everything but the
simulations is off Warp.
"""

from __future__ import annotations

import numpy as np

from ..core import native
from . import meshsdf


class MeshQuery:
    """Queries on one mesh (points (n, 3), triangles (m, 3)); the BVH is built once."""

    def __init__(self, points: np.ndarray, tris: np.ndarray, use_native: bool | None = None):
        self.points = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
        self.tris = np.ascontiguousarray(tris, np.int64).reshape(-1, 3)
        if not len(self.tris):
            raise ValueError("mesh query: no triangles")
        self.native = native.wants("MeshBvh", use_native)
        if self.native:
            assert native._core is not None
            self._bvh = native._core.MeshBvh(self.points, self.tris)
        else:
            self._twin = _Twin(self.points, self.tris)

    def query(self, p: np.ndarray):
        """(signed distance, closest triangle, barycentrics (m, 3) of its corners) at points ``p`` (m, 3)."""
        p = np.ascontiguousarray(p, np.float64).reshape(-1, 3)
        if self.native:
            return self._bvh.query(p)
        return self._twin.query(p)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.query(p)[0]

    def closest(self, p: np.ndarray):
        """Closest surface points, their triangles and barycentrics."""
        _d, face, bary = self.query(p)
        return np.einsum("mk,mkc->mc", bary, self.points[self.tris[face]]), face, bary

    def ray(self, origins: np.ndarray, dirs: np.ndarray, tmax=np.inf):
        """First hits of rays o + t d, 0 <= t <= tmax, either side of a triangle: (t, triangle, barycentrics), with
        t = -1 and triangle -1 for a miss. ``dirs`` need not be unit (t is in their units)."""
        o = np.ascontiguousarray(origins, np.float64).reshape(-1, 3)
        d = np.ascontiguousarray(np.broadcast_to(np.asarray(dirs, np.float64), o.shape))
        tm = np.ascontiguousarray(np.broadcast_to(np.asarray(tmax, np.float64), (len(o),)))
        if self.native:
            return self._bvh.ray(o, d, tm)
        return self._twin.ray(o, d, tm)


class _Twin:
    def __init__(self, V: np.ndarray, T: np.ndarray):
        from scipy.spatial import cKDTree

        self.V, self.T = V, T
        self.nrm = meshsdf.pseudonormals(V, T)
        self.a, self.b, self.c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        cen = (self.a + self.b + self.c) / 3.0
        self.rmax = float(np.sqrt(max(((x - cen) ** 2).sum(1).max() for x in (self.a, self.b, self.c))))
        self.vtree = cKDTree(V)
        self.ctree = cKDTree(cen)

    def query(self, p: np.ndarray):
        n = len(p)
        out_d = np.full(n, np.nan)
        out_f = np.full(n, -1, np.int64)
        out_b = np.zeros((n, 3))
        ok = np.isfinite(p).all(1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return out_d, out_f, out_b
        q = p[idx]
        ub, _ = self.vtree.query(q)  # the nearest corner bounds the nearest point from above
        cand = self.ctree.query_ball_point(q, ub * (1 + 1e-12) + self.rmax + 1e-12)
        owner = np.repeat(np.arange(len(q)), [len(c) for c in cand])
        tri = np.concatenate([np.asarray(c, np.int64) for c in cand]) if len(owner) else np.zeros(0, np.int64)
        cl, ft = meshsdf._closest(q[owner], self.a[tri], self.b[tri], self.c[tri])
        dv = q[owner] - cl
        d2 = meshsdf._dot(dv, dv)
        # per point: the smallest d2, ties to the lowest triangle index (as the core)
        order = np.lexsort((tri, d2, owner))
        first = order[np.r_[0, np.flatnonzero(np.diff(owner[order])) + 1]]
        o, ti, f = owner[first], tri[first], ft[first]
        fn, en, vn = self.nrm
        nv = np.where((f == 0)[:, None], fn[ti],
                      np.where(((f >= 1) & (f <= 3))[:, None], en[ti, np.clip(f.astype(np.int64) - 1, 0, 2)],
                               vn[self.T[ti, np.clip(f.astype(np.int64) - 4, 0, 2)]]))
        sign = np.where(meshsdf._dot(dv[first], nv) < 0, -1.0, 1.0)
        out_d[idx[o]] = sign * np.sqrt(d2[first])
        out_f[idx[o]] = ti
        out_b[idx[o]] = _bary(self.a[ti], self.b[ti], self.c[ti], cl[first])
        return out_d, out_f, out_b

    def ray(self, o: np.ndarray, d: np.ndarray, tmax: np.ndarray, chunk: int = 4_000_000):
        n, m = len(o), len(self.T)
        t_out = np.full(n, -1.0)
        f_out = np.full(n, -1, np.int64)
        b_out = np.zeros((n, 3))
        e1, e2 = self.b - self.a, self.c - self.a
        per = max(1, chunk // m)
        for s in range(0, n, per):
            k = min(per, n - s)
            O, D = o[s:s + k, None, :], d[s:s + k, None, :]  # (k, 1, 3) against (m, 3)
            pv = np.cross(D, e2)
            det = (e1 * pv).sum(-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / det
                tv = O - self.a
                u = (tv * pv).sum(-1) * inv
                qv = np.cross(tv, e1)
                v = (D * qv).sum(-1) * inv
                t = (e2 * qv).sum(-1) * inv
            good = (det != 0) & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= tmax[s:s + k, None])
            t = np.where(good, t, np.inf)
            j = np.argmin(t, 1)  # first minimum: the lowest triangle index on a tie
            r = np.arange(k)
            hit = np.isfinite(t[r, j])
            g = s + np.flatnonzero(hit)
            jh = j[hit]
            t_out[g] = t[r, j][hit]
            f_out[g] = jh
            uu, vv = u[r, j][hit], v[r, j][hit]
            b_out[g] = np.stack([1 - uu - vv, uu, vv], 1)
        return t_out, f_out, b_out


def _bary(a, b, c, p):
    """Barycentric weights of points p on triangles (a, b, c) (all (k, 3)), as the core's ``bary``."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = meshsdf._dot(v0, v0), meshsdf._dot(v0, v1), meshsdf._dot(v1, v1)
    d20, d21 = meshsdf._dot(v2, v0), meshsdf._dot(v2, v1)
    den = d00 * d11 - d01 * d01
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
    out = np.stack([1.0 - v - w, v, w], 1)
    out[den == 0] = (1.0, 0.0, 0.0)
    return out
