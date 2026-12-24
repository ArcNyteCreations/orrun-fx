# SPDX-License-Identifier: GPL-3.0-or-later
"""Closest-point and ray queries on a triangle mesh: the character skin (``character.skin_surface``), prop
baking (``unified.materials``) and hair growth on mesh skins (``hair.grow``).

Three engines give the same answers (up to which of two equally near triangles is picked):

- ``gpu``: Slang compute on the sims' Vulkan device (``simkit``: its GPU BVH and Warp-ported mesh queries,
  float32 on a centred mesh), the found triangle refined in float64 here. Used on a hardware Vulkan adapter
  (owner, 2026-12-16), and on Mesa lavapipe when the compiled core is missing (CI test runs: about twice the
  core's time, where the numpy twin takes 65x).
- ``core``: the compiled core's ``MeshBvh`` (native/orrunfx-core/src/meshq.rs over mesh.rs's BVH, float64, all
  CPU cores): the fallback without a GPU.
- ``numpy``: the twin. Closest points check only the triangles a k-d tree can't rule out (centroid within the
  nearest vertex's distance plus the largest triangle radius); rays test every triangle in chunks (fine for the
  few hundred rays a curve casts).

``ORRUNFX_MESHQUERY=gpu|core|numpy`` forces one (tests).

The sign is the closest feature's angle-weighted pseudonormal (exact for a closed mesh; an open one gets the side
it faces), so pass a welded mesh (``meshsdf.weld``). These replaced Warp's ``wp.Mesh`` queries: everything but the
simulations is off Warp.
"""

from __future__ import annotations

import numpy as np

import os
import struct

from ..core import native
from ..core.limits import index32
from . import meshsdf

ENGINES = ("gpu", "core", "numpy")


def engine(use_native: bool | None = None, gpu: bool = True) -> str:
    """The engine new queries use: ``ORRUNFX_MESHQUERY``, else the GPU on a hardware Vulkan adapter, else the
    compiled core, else the numpy twin. ``use_native`` (tests) picks core (True) or numpy (False); ``gpu=False``
    leaves the GPU out (the fallback when it cannot take a mesh)."""
    if use_native is not None:
        return "core" if native.wants("MeshBvh", use_native) else "numpy"
    force = os.environ.get("ORRUNFX_MESHQUERY", "")
    if force in ENGINES and (gpu or force != "gpu"):
        return force
    kind = _gpu_kind() if gpu else "none"
    if kind == "vulkan":
        return "gpu"
    if native.wants("MeshBvh"):
        return "core"
    return "gpu" if kind == "lavapipe" else "numpy"


def _gpu_kind() -> str:
    try:
        from ..core import vulkan_backend

        return vulkan_backend.pick().kind
    except Exception:  # noqa: BLE001  (no slangpy or no Vulkan loader: no GPU)
        return "none"


def one_off(rp, body) -> None:
    """Record ``body(rec)``, run it once and free its command buffer now (not when the Replay closes)."""
    rec = rp.record()
    try:
        body(rec)
        rec.end()
        rec.submit()
    finally:
        rec._free()
        rp._recordings.remove(rec)


class MeshQuery:
    """Queries on one mesh (points (n, 3), triangles (m, 3)); the BVH is built once."""

    def __init__(self, points: np.ndarray, tris: np.ndarray, use_native: bool | None = None,
                 engine_: str | None = None):
        self.points = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
        self.tris = np.ascontiguousarray(tris, np.int64).reshape(-1, 3)
        if not len(self.tris):
            raise ValueError("mesh query: no triangles")
        self.engine = engine_ or engine(use_native)
        if self.engine == "gpu":
            try:
                self._impl = _Gpu(self.points, self.tris)
            except Exception:  # noqa: BLE001  (device, driver or shader trouble: picked, not forced, so fall back)
                if engine_ is not None:
                    raise
                self.engine = engine(use_native, gpu=False)
        if self.engine == "gpu":
            pass  # built above
        elif self.engine == "core":
            assert native._core is not None
            self._impl = native._core.MeshBvh(self.points, self.tris)
        else:
            self._impl = _Twin(self.points, self.tris)

    def query(self, p: np.ndarray):
        """(signed distance, closest triangle, barycentrics (m, 3) of its corners) at points ``p`` (m, 3)."""
        return self._impl.query(np.ascontiguousarray(p, np.float64).reshape(-1, 3))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.query(p)[0]

    def closest(self, p: np.ndarray):
        """Closest surface points, their triangles and barycentrics."""
        _d, face, bary = self.query(p)
        cl = np.einsum("mk,mkc->mc", bary, self.points[self.tris[np.maximum(face, 0)]])
        cl[face < 0] = np.nan  # points that were not finite
        return cl, face, bary

    def ray(self, origins: np.ndarray, dirs: np.ndarray, tmax=np.inf):
        """First hits of rays o + t d, 0 <= t <= tmax, either side of a triangle: (t, triangle, barycentrics), with
        t = -1 and triangle -1 for a miss. ``dirs`` need not be unit (t is in their units)."""
        o = np.ascontiguousarray(origins, np.float64).reshape(-1, 3)
        d = np.ascontiguousarray(np.broadcast_to(np.asarray(dirs, np.float64), o.shape))
        tm = np.ascontiguousarray(np.broadcast_to(np.asarray(tmax, np.float64), (len(o),)))
        return self._impl.ray(o, d, tm)


_SRC = r"""
import bvh;
struct P { Mesh* m; float* pts; float* dirs; float* tmax; float* out; int n; int mode; float maxd; int pad; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void mq_main(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    Mesh m = *pc.m;
    float3 p = float3(pc.pts[3 * i], pc.pts[3 * i + 1], pc.pts[3 * i + 2]);
    float* o = pc.out + 4 * i;
    if (pc.mode == 0)
    {
        MeshPointHit h = mesh_query_point_sign_normal(m, p, pc.maxd);
        o[0] = h.hit ? h.sign : 0.0; o[1] = float(h.face); o[2] = h.u; o[3] = h.v;
    }
    else
    {
        float3 d = float3(pc.dirs[3 * i], pc.dirs[3 * i + 1], pc.dirs[3 * i + 2]);
        MeshRayHit r = mesh_query_ray(m, p, d, pc.tmax[i]);
        o[0] = r.hit ? r.t : -1.0; o[1] = float(r.face); o[2] = r.u; o[3] = r.v;
    }
}
"""


class _Gpu:
    """simkit's GPU BVH over the mesh (float32, centred on its box), queries in batches; the triangle found is
    refined in float64 (closest point and barycentrics, ray parameter) so answers match the core's."""

    BATCH = 1 << 21  # one dispatch: at most 65535 groups of 64 threads

    def __init__(self, V: np.ndarray, T: np.ndarray):
        from ..simkit import device
        from ..simkit.prims import Mesh, buffer
        from ..simkit.vkreplay import Replay

        self.V, self.T = V, T
        self.a, self.b, self.c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        self.ctr = 0.5 * (V.min(0) + V.max(0))
        self.big = float(np.linalg.norm(V.max(0) - V.min(0))) * 4 + 1.0
        self.dev = dev = device.sim_device()
        self.rp = Replay(dev)
        self.mesh = Mesh(self.rp, len(T))
        self._vb = buffer(dev, 0, (V - self.ctr).astype(np.float32))
        self._ib = buffer(dev, 0, index32(T, "mesh query triangles"))
        one_off(self.rp, lambda rec: self.mesh.record_build(rec, self._vb, self._ib, len(T)))
        self.k = self.rp.kernel(dev.load_module_from_source("orrunfx_meshquery", _SRC), "mq_main")
        self._buffer = buffer
        self.nrm = meshsdf.pseudonormals(V, T)
        own = T.ravel()
        o = np.argsort(own, kind="stable")
        self.vt_tri = (o // 3).astype(np.int64)
        self.vt_start = np.searchsorted(own[o], np.arange(len(V) + 1))

    def __del__(self):
        rp = self.__dict__.get("rp")
        if rp is not None:
            try:
                rp.close()
            except Exception:  # noqa: BLE001  (interpreter shutdown)
                pass

    def _run(self, mode: int, p: np.ndarray, d=None, tm=None) -> np.ndarray:
        out = np.empty((len(p), 4), np.float32)
        for s in range(0, len(p), self.BATCH):
            q = p[s:s + self.BATCH]
            n = len(q)
            pb = self._buffer(self.dev, 0, (q - self.ctr).astype(np.float32))
            db = self._buffer(self.dev, 0, d[s:s + n].astype(np.float32)) if d is not None else pb
            tb = self._buffer(self.dev, 0, tm[s:s + n].astype(np.float32)) if tm is not None else pb
            ob = self._buffer(self.dev, 16 * n)
            pk = struct.pack("<5Q2ifi", self.mesh.info.device_address, pb.device_address, db.device_address,
                             tb.device_address, ob.device_address, n, mode, 3.0e38, 0)  # any distance hits
            one_off(self.rp, lambda rec: rec.dispatch(self.k, n, pk))
            out[s:s + n] = ob.to_numpy().view(np.float32).reshape(-1, 4)[:n]
        return out

    def query(self, p: np.ndarray, chunk: int = 16384):
        if len(p) <= chunk:
            return self._query(p)
        parts = [self._query(p[s:s + chunk]) for s in range(0, len(p), chunk)]
        return tuple(np.concatenate([x[k] for x in parts]) for k in range(3))

    def _query(self, p: np.ndarray):
        n = len(p)
        out_d = np.full(n, np.nan)
        out_f = np.full(n, -1, np.int64)
        out_b = np.zeros((n, 3))
        ok = np.isfinite(p).all(1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return out_d, out_f, out_b
        r = self._run(0, p[idx])
        hit = r[:, 0] != 0
        i, f0 = idx[hit], r[hit, 1].astype(np.int64)
        # float64 over the triangle found and every triangle sharing a corner with it: float32 can pick a near-tie
        corners = self.T[f0]  # (k, 3)
        cnt = self.vt_start[corners + 1] - self.vt_start[corners]
        own = np.repeat(np.arange(len(i)), cnt.sum(1))
        st, c1 = self.vt_start[corners].ravel(), cnt.ravel()
        tri = self.vt_tri[np.repeat(st, c1) + (np.arange(c1.sum()) - np.repeat(np.cumsum(c1) - c1, c1))]
        q = p[i][own]
        cl, ft = meshsdf._closest(q, self.a[tri], self.b[tri], self.c[tri])
        dv = q - cl
        d2 = meshsdf._dot(dv, dv)
        o = np.lexsort((tri, d2, own))
        first = o[np.r_[0, np.flatnonzero(np.diff(own[o])) + 1]]
        f, ff = tri[first], ft[first]
        fn, en, vn = self.nrm
        nv = np.where((ff == 0)[:, None], fn[f],
                      np.where(((ff >= 1) & (ff <= 3))[:, None], en[f, np.clip(ff.astype(np.int64) - 1, 0, 2)],
                               vn[self.T[f, np.clip(ff.astype(np.int64) - 4, 0, 2)]]))
        out_d[i] = np.where(meshsdf._dot(dv[first], nv) < 0, -1.0, 1.0) * np.sqrt(d2[first])
        out_f[i] = f
        out_b[i] = _bary(self.a[f], self.b[f], self.c[f], cl[first])
        return out_d, out_f, out_b

    def ray(self, o: np.ndarray, d: np.ndarray, tm: np.ndarray):
        n = len(o)
        t_out = np.full(n, -1.0)
        f_out = np.full(n, -1, np.int64)
        b_out = np.zeros((n, 3))
        with np.errstate(divide="ignore"):  # the GPU walks float32 t: cap it at a few mesh sizes along each ray
            cap = 4.0 * self.big / np.linalg.norm(d, axis=1)
        r = self._run(1, o, d, np.minimum(tm, cap))
        hit = r[:, 0] >= 0
        g, f = np.flatnonzero(hit), r[hit, 1].astype(np.int64)
        # float64 Moller-Trumbore on the triangle found (the plane parameter, then its barycentrics)
        a, e1, e2 = self.a[f], self.b[f] - self.a[f], self.c[f] - self.a[f]
        nrm = np.cross(e1, e2)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = meshsdf._dot(a - o[g], nrm) / meshsdf._dot(d[g], nrm)
        t = np.where(np.isfinite(t), t, r[hit, 0].astype(np.float64))
        x = o[g] + d[g] * t[:, None]
        t_out[g] = t
        f_out[g] = f
        b_out[g] = _bary(a, self.b[f], self.c[f], x)
        return t_out, f_out, b_out


class _Twin:
    LEAF = 8
    PAIRS = 65536

    def __init__(self, V: np.ndarray, T: np.ndarray):
        from scipy.spatial import KDTree

        self.V, self.T = V, T
        self.nrm = meshsdf.pseudonormals(V, T)
        self.a, self.b, self.c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        self.vtree = KDTree(V)
        # each corner's triangles (CSR): the nearest corner's triangles give a tight first bound
        own = T.ravel()
        o = np.argsort(own, kind="stable")
        self.vt_tri = (o // 3).astype(np.int64)
        self.vt_start = np.searchsorted(own[o], np.arange(len(V) + 1))
        self._build()

    def _build(self) -> None:
        """A median-split BVH as arrays: node boxes, children (-1 for leaves), each leaf's triangle range."""
        lo_t = np.minimum(np.minimum(self.a, self.b), self.c)
        hi_t = np.maximum(np.maximum(self.a, self.b), self.c)
        cen = 0.5 * (lo_t + hi_t)
        order = np.arange(len(self.T))
        lo, hi, kids, rng = [], [], [], []
        todo = [(0, len(order))]
        while todo:
            s, e = todo.pop()
            idx = order[s:e]
            me = len(lo)
            lo.append(lo_t[idx].min(0))
            hi.append(hi_t[idx].max(0))
            ext = cen[idx].max(0) - cen[idx].min(0)
            if e - s <= self.LEAF or ext.max() <= 0:
                kids.append((-1, -1))
                rng.append((s, e))
                continue
            ax = int(np.argmax(ext))
            m = (e - s) // 2
            part = np.argpartition(cen[idx, ax], m)
            order[s:e] = idx[part]
            kids.append((0, 0))
            rng.append((s, e))
            todo.append((s + m, e))
            todo.append((s, s + m))
            kids[me] = (-2, -2)  # filled below: children are the next two nodes made from (s, s+m), (s+m, e)
        self.lo, self.hi = np.array(lo), np.array(hi)
        rng_a = np.array(rng)
        # children by range: a node's left child starts where it does with half its triangles
        key = {(int(x), int(y)): i for i, (x, y) in enumerate(rng_a)}
        kid = np.full((len(rng_a), 2), -1, np.int64)
        for i, (k, (s, e)) in enumerate(zip(kids, rng_a)):
            if k[0] == -2:
                m = (int(e) - int(s)) // 2
                kid[i] = key[(int(s), int(s) + m)], key[(int(s) + m, int(e))]
        self.kid, self.rng, self.order = kid, rng_a, order

    @staticmethod
    def _box_d2(p, lo, hi):
        e = np.maximum(np.maximum(lo - p, 0.0), p - hi)
        return meshsdf._dot(e, e)

    def query(self, p: np.ndarray, chunk: int = 16384):
        if len(p) <= chunk:
            return self._query(p)
        parts = [self._query(p[s:s + chunk]) for s in range(0, len(p), chunk)]
        return tuple(np.concatenate([x[k] for x in parts]) for k in range(3))

    def _query(self, p: np.ndarray):
        n = len(p)
        out_d = np.full(n, np.nan)
        out_f = np.full(n, -1, np.int64)
        out_b = np.zeros((n, 3))
        ok = np.isfinite(p).all(1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return out_d, out_f, out_b
        q = p[idx]
        _, vi = self.vtree.query(q)
        # the nearest corner's triangles bound the nearest point from above (tightly: usually it is one of them)
        cnt = self.vt_start[vi + 1] - self.vt_start[vi]
        own = np.repeat(np.arange(len(q)), cnt)
        tri = self.vt_tri[np.repeat(self.vt_start[vi], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
        cl, _ft = meshsdf._closest(q[own], self.a[tri], self.b[tri], self.c[tri])
        d2 = meshsdf._dot(q[own] - cl, q[own] - cl)
        ub2 = np.full(len(q), np.inf)
        np.minimum.at(ub2, own, d2)
        best = ub2 * (1 + 1e-9) + 1e-300
        bt = np.full(len(q), np.iinfo(np.int64).max)
        bcl = np.zeros((len(q), 3))
        bft = np.zeros(len(q), np.uint8)
        # (point, node) pairs still to look at, PAIRS at a time: far from the surface many nodes stay in reach, and all of
        # them at once would take gigabytes
        todo = [(np.arange(len(q)), np.zeros(len(q), np.int64))]
        while todo:
            qi, nd = todo.pop()
            if len(qi) > self.PAIRS:
                todo += [(qi[self.PAIRS:], nd[self.PAIRS:]), (qi[:self.PAIRS], nd[:self.PAIRS])]
                continue
            keep = self._box_d2(q[qi], self.lo[nd], self.hi[nd]) <= best[qi]
            qi, nd = qi[keep], nd[keep]
            leaf = self.kid[nd, 0] < 0
            lq, ln = qi[leaf], nd[leaf]
            if len(lq):
                cnt = self.rng[ln, 1] - self.rng[ln, 0]
                own = np.repeat(lq, cnt)
                off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                tri = self.order[np.repeat(self.rng[ln, 0], cnt) + off]
                cl, ft = meshsdf._closest(q[own], self.a[tri], self.b[tri], self.c[tri])
                dv = q[own] - cl
                d2 = meshsdf._dot(dv, dv)
                # per point: the smallest d2, ties to the lowest triangle index (as the core), against the best so far
                o = np.lexsort((tri, d2, own))
                first = o[np.r_[0, np.flatnonzero(np.diff(own[o])) + 1]]
                w, dw, tw = own[first], d2[first], tri[first]
                better = (dw < best[w]) | ((dw == best[w]) & (tw < bt[w]))
                w, f = w[better], first[better]
                best[w], bt[w], bcl[w], bft[w] = d2[f], tri[f], cl[f], ft[f]
            iq, inn = qi[~leaf], nd[~leaf]
            if len(iq):
                todo.append((np.concatenate([iq, iq]), np.concatenate([self.kid[inn, 0], self.kid[inn, 1]])))
        found = bt != np.iinfo(np.int64).max
        o, ti, f = np.flatnonzero(found), bt[found], bft[found]
        fn, en, vn = self.nrm
        nv = np.where((f == 0)[:, None], fn[ti],
                      np.where(((f >= 1) & (f <= 3))[:, None], en[ti, np.clip(f.astype(np.int64) - 1, 0, 2)],
                               vn[self.T[ti, np.clip(f.astype(np.int64) - 4, 0, 2)]]))
        sign = np.where(meshsdf._dot(q[o] - bcl[o], nv) < 0, -1.0, 1.0)
        out_d[idx[o]] = sign * np.sqrt(best[o])
        out_f[idx[o]] = ti
        out_b[idx[o]] = _bary(self.a[ti], self.b[ti], self.c[ti], bcl[o])
        return out_d, out_f, out_b

    def ray(self, o: np.ndarray, d: np.ndarray, tmax: np.ndarray, chunk: int = 65536):
        if len(o) <= chunk:
            return self._ray(o, d, tmax)
        parts = [self._ray(o[s:s + chunk], d[s:s + chunk], tmax[s:s + chunk]) for s in range(0, len(o), chunk)]
        return tuple(np.concatenate([x[k] for x in parts]) for k in range(3))

    def _ray(self, o: np.ndarray, d: np.ndarray, tmax: np.ndarray):
        """First hits through the BVH, batched over (ray, node) pairs as the point query; Moller-Trumbore on the
        leaves' triangles, ties to the lowest triangle index (as the core)."""
        n = len(o)
        best = np.where(np.isfinite(tmax), tmax, np.inf).astype(np.float64)
        bt = np.full(n, np.iinfo(np.int64).max)
        bu = np.zeros(n)
        bv = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = 1.0 / d
        ok = np.isfinite(o).all(1) & np.isfinite(d).all(1)
        ri = np.flatnonzero(ok)
        nd = np.zeros(len(ri), np.int64)
        while len(ri):
            with np.errstate(invalid="ignore"):
                t0 = (self.lo[nd] - o[ri]) * inv_d[ri]
                t1 = (self.hi[nd] - o[ri]) * inv_d[ri]
                near = np.nan_to_num(np.minimum(t0, t1), nan=-np.inf).max(1)
                far = np.nan_to_num(np.maximum(t0, t1), nan=np.inf).min(1)
            keep = (far >= np.maximum(near, 0.0)) & (near <= best[ri])
            ri, nd = ri[keep], nd[keep]
            leaf = self.kid[nd, 0] < 0
            lr, ln = ri[leaf], nd[leaf]
            if len(lr):
                cnt = self.rng[ln, 1] - self.rng[ln, 0]
                own = np.repeat(lr, cnt)
                off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                tri = self.order[np.repeat(self.rng[ln, 0], cnt) + off]
                a = self.a[tri]
                e1, e2 = self.b[tri] - a, self.c[tri] - a
                D = d[own]
                pv = np.cross(D, e2)
                det = meshsdf._dot(e1, pv)
                with np.errstate(divide="ignore", invalid="ignore"):
                    inv = 1.0 / det
                    tv = o[own] - a
                    u = meshsdf._dot(tv, pv) * inv
                    qv = np.cross(tv, e1)
                    v = meshsdf._dot(D, qv) * inv
                    t = meshsdf._dot(e2, qv) * inv
                good = (det != 0) & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= best[own])
                if good.any():
                    own, tri, t, u, v = own[good], tri[good], t[good], u[good], v[good]
                    s = np.lexsort((tri, t, own))
                    first = s[np.r_[0, np.flatnonzero(np.diff(own[s])) + 1]]
                    w, tw, fw = own[first], t[first], tri[first]
                    better = (tw < best[w]) | ((tw == best[w]) & (fw < bt[w]))
                    w, f = w[better], first[better]
                    best[w], bt[w], bu[w], bv[w] = t[f], tri[f], u[f], v[f]
            ir, inn = ri[~leaf], nd[~leaf]
            ri = np.concatenate([ir, ir])
            nd = np.concatenate([self.kid[inn, 0], self.kid[inn, 1]])
        hit = bt != np.iinfo(np.int64).max
        t_out = np.where(hit, best, -1.0)
        f_out = np.where(hit, bt, -1)
        b_out = np.zeros((n, 3))
        b_out[hit] = np.stack([1 - bu[hit] - bv[hit], bu[hit], bv[hit]], 1)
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
