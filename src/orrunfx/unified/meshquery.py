# SPDX-License-Identifier: GPL-3.0-or-later
"""Closest-point and ray queries on a triangle mesh: the character skin (``character.skin_surface``), prop
baking (``unified.materials``) and hair growth on mesh skins (``hair.grow``).

Two engines give the same answers (up to which of two equally near triangles is picked):

- ``gpu``: Slang compute on the sims' Vulkan device (``simkit``: its GPU BVH and mesh queries,
  float32 on a centred mesh), the found triangle refined in float64 here. Used on a hardware Vulkan adapter
  (owner, 2026-12-16).
- ``core``: the compiled core's ``MeshBvh`` (native/orrunfx-core/src/meshq.rs over mesh.rs's BVH, float64, all
  CPU cores): the fallback without a GPU.

``ORRUNFX_MESHQUERY=gpu|core`` forces one (tests).

The sign is the closest feature's angle-weighted pseudonormal (exact for a closed mesh; an open one gets the side
it faces), so pass a welded mesh (``meshsdf.weld``).
"""

from __future__ import annotations

import numpy as np

import os
import struct

from ..core import native
from ..core.limits import index32
from . import meshsdf

ENGINES = ("gpu", "core")


def engine() -> str:
    """The engine new queries use: ``ORRUNFX_MESHQUERY``, else the GPU on a hardware Vulkan adapter, else the
    compiled core."""
    force = os.environ.get("ORRUNFX_MESHQUERY", "")
    if force in ENGINES:
        return force
    return "gpu" if _gpu_kind() == "vulkan" else "core"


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

    def __init__(self, points: np.ndarray, tris: np.ndarray, engine_: str | None = None):
        self.points = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
        self.tris = np.ascontiguousarray(tris, np.int64).reshape(-1, 3)
        if not len(self.tris):
            raise ValueError("mesh query: no triangles")
        self.engine = engine_ or engine()
        if self.engine == "gpu":
            try:
                self._impl = _Gpu(self.points, self.tris)
            except Exception:  # noqa: BLE001  (device, driver or shader trouble: picked, not forced, so fall back)
                if engine_ is not None:
                    raise
                self.engine = "core"
        if self.engine == "core":
            self._impl = native.core("MeshBvh").MeshBvh(self.points, self.tris)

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

    def winding(self, p: np.ndarray) -> np.ndarray:
        """How many times the mesh goes round each point (m, 3): 1 inside a closed one, 0 outside; small holes do little harm.
        The compiled core only."""
        return self._core().winding(np.ascontiguousarray(p, np.float64).reshape(-1, 3))

    def cut(self, some: np.ndarray, folded: bool = False) -> np.ndarray:
        """Which triangles (t,) cut through one of the triangles ``some``, those of ``some`` that are cut included; as near as
        touching counts, and triangles that share a corner are passed over. ``folded``: they count too, where an edge goes
        through a triangle that has neither of its ends, as in one folded onto the next. The compiled core only."""
        return self._core().cut(np.ascontiguousarray(some, np.int64), folded)

    def _core(self):
        if self.engine != "core":
            raise ValueError('winding and cut need MeshQuery(..., "core")')
        return self._impl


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
