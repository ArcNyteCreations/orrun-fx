"""N3: surface-glued radiance caches for the real-time viewport.

Irradiance is cached on the surfaces themselves, not in a world-space grid: every Gaussian (each skin
surfel, each splat) owns a cache entry, and every triangle owns a small grid of cells in its own
barycentric coordinates. Because an entry is addressed by the primitive it belongs to, it moves with that
primitive: skin that deforms, a garment that drapes or an animated mesh carries its lighting along, with
no world-space grid to rebuild and no lighting leaking across thin parts (a lip doesn't light the other
lip through a voxel). That is the bold part of N3 ("skin-glued light caches", idea C of the design page).

How the viewport uses it (``Renderer(cache=True)``):
- every frame, ``Renderer.update_cache()`` sends a few rays from every entry (both sides of a two-sided
  surface): next-event estimation for direct light, plus one cosine ray whose hit reads the cache there,
  so bounces build up over frames. Entries keep an exponential moving average.
- the camera path shades its first hit fully (BSDF, NEE, MIS); where its next bounce lands on a diffuse
  surface it reads the cache (albedo / pi x irradiance) and stops, so a path costs about three rays
  instead of eight bounces, and the indirect light is smooth instead of noisy.
Glossy, glass, metal and hair hits keep tracing, so reflections stay exact.
"""

from __future__ import annotations

import numpy as np
import warp as wp

CACHE_CELLS = 1 << 18  # target number of triangle cells (both sides counted once)
MAX_RES = 64
ALPHA_MIN = 0.03  # moving-average weight once an entry has settled (about 30 frames of memory)


@wp.struct
class CacheData:
    """Entry k, side s lives at e[2 k + s]. Triangle t's cells start at entry tri_off[t], a tri_res x
    tri_res square of which the cells with i + j < res cover the triangle; Gaussian g is entry g_base + g."""
    e: wp.array(dtype=wp.vec3)
    cnt: wp.array(dtype=float)
    ei: wp.array(dtype=wp.vec3)  # indirect part of e (N3c: the camera's hit reads it directly)
    su: wp.array(dtype=float)  # N3c: unshadowed / shadowed direct light (luminance), moving averages
    ss: wp.array(dtype=float)
    l: wp.array(dtype=wp.vec3)  # N3b: light leaving a subsurface entry (walk from it, cache at the exit)
    lcnt: wp.array(dtype=float)
    tri_off: wp.array(dtype=int)
    tri_res: wp.array(dtype=int)
    g_base: int
    on: int


@wp.func
def tri_cell(x: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, res: int) -> int:
    """Cell (i, j) of point x in a triangle split into res^2 cells along barycentrics (b, c), as i res + j."""
    v0 = b - a
    v1 = c - a
    v2 = x - a
    d00 = wp.dot(v0, v0)
    d01 = wp.dot(v0, v1)
    d11 = wp.dot(v1, v1)
    d20 = wp.dot(v2, v0)
    d21 = wp.dot(v2, v1)
    den = wp.max(d00 * d11 - d01 * d01, 1.0e-30)
    bb = wp.clamp((d11 * d20 - d01 * d21) / den, 0.0, 1.0)
    bc = wp.clamp((d00 * d21 - d01 * d20) / den, 0.0, 1.0)
    i = wp.min(int(bb * float(res)), res - 1)
    j = wp.min(int(bc * float(res)), res - 1)
    if i + j > res - 1:
        j = res - 1 - i
    return i * res + j


@wp.func
def cache_entry(cd: CacheData, kind: int, prim: int, x: wp.vec3, d: wp.vec3, ng: wp.vec3,
                verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
                g_rt: wp.array(dtype=wp.mat33), g_surfel: wp.array(dtype=int)) -> int:
    """Index into cd.e for a hit of ray direction d (kind 1 triangle with geometric normal ng, kind 2
    Gaussian); -1 = no entry (hair)."""
    if kind == 1:
        side = int(0)
        if wp.dot(ng, d) > 0.0:
            side = 1
        a = verts[tris[prim, 0]]
        b = verts[tris[prim, 1]]
        c = verts[tris[prim, 2]]
        k = cd.tri_off[prim] + tri_cell(x, a, b, c, cd.tri_res[prim])
        return 2 * k + side
    sf = g_surfel[prim]
    if sf == 3:
        return -1
    side = int(0)
    if sf >= 1:
        rt = g_rt[prim]
        if wp.dot(wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2]), d) > 0.0:
            side = 1
    return 2 * (cd.g_base + prim) + side


class GluedCache:
    """Builds the cache layout for a Renderer's scene: per-triangle cell grids sized by area, one entry
    per Gaussian, and the list of entries the update kernel walks (cells inside their triangle)."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray, n_scene_tris: int, n_gauss: int,
                 g_surfel: np.ndarray, device, cells: int = CACHE_CELLS):
        tris = tris[:n_scene_tris]
        e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
        e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        total = max(float(area.sum()), 1e-12)
        # res^2 / 2 cells per triangle, about ``cells`` in all
        res = np.clip(np.round(np.sqrt(2.0 * area / total * cells)), 1, MAX_RES).astype(np.int32)
        size = res.astype(np.int64) ** 2
        off = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
        n_tri_entries = int(size.sum())
        self.n_entries = n_tri_entries + int(n_gauss)
        # update sites: (prim, cell) for every valid cell; prim < 0 = Gaussian -1 - g
        prims, cellv, sides = [], [], []
        for r in np.unique(res):
            sel = np.nonzero(res == r)[0]
            ii, jj = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
            ok = (ii + jj) <= r - 1
            cell = (ii * r + jj)[ok]
            prims.append(np.repeat(sel, len(cell)))
            cellv.append(np.tile(cell, len(sel)))
            sides.append(np.full(len(sel) * len(cell), 2, dtype=np.int32))
        if n_gauss:
            prims.append(-1 - np.arange(n_gauss))
            cellv.append(np.zeros(n_gauss, dtype=np.int64))
            sides.append(np.where(g_surfel == 2, 1, 2).astype(np.int32))  # closed shells: outside only
        site_prim = np.concatenate(prims) if prims else np.zeros(0, dtype=np.int64)
        site_cell = np.concatenate(cellv) if cellv else np.zeros(0, dtype=np.int64)
        site_sides = np.concatenate(sides) if sides else np.zeros(0, dtype=np.int32)
        # one update thread per (site, side)
        rep = np.repeat(np.arange(len(site_prim)), site_sides)
        side = np.concatenate([np.arange(s) for s in site_sides]) if len(site_sides) else np.zeros(0, int)
        self.n_threads = int(len(rep))
        self.np_prim, self.np_cell, self.np_side = site_prim[rep], site_cell[rep], side
        self.sss_threads = 0
        dev = device
        self.u_prim = wp.array(site_prim[rep].astype(np.int32), dtype=int, device=dev)
        self.u_cell = wp.array(site_cell[rep].astype(np.int32), dtype=int, device=dev)
        self.u_side = wp.array(side.astype(np.int32), dtype=int, device=dev)
        cd = CacheData()
        cd.e = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.cnt = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.ei = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.su = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.ss = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.l = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.lcnt = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.tri_off = wp.array((off if len(off) else np.zeros(1, np.int64)).astype(np.int32), dtype=int, device=dev)
        cd.tri_res = wp.array((res if len(res) else np.ones(1, np.int32)).astype(np.int32), dtype=int, device=dev)
        cd.g_base = n_tri_entries
        cd.on = 1
        self.data = cd
        self.frames = 0

    def set_subsurface(self, tri_sss: np.ndarray, g_sss: np.ndarray, device) -> None:
        """Entries (outside face only) of subsurface surfaces, for the N3b walk update."""
        p, side = self.np_prim, self.np_side
        is_s = np.zeros(len(p), dtype=bool)
        t = p >= 0
        if len(tri_sss):
            is_s[t] = tri_sss[p[t]]
        if len(g_sss):
            is_s[~t] = g_sss[-1 - p[~t]]
        sel = np.nonzero(is_s & (side == 0))[0]
        self.sss_threads = int(len(sel))
        self.s_prim = wp.array(p[sel].astype(np.int32), dtype=int, device=device)
        self.s_cell = wp.array(self.np_cell[sel].astype(np.int32), dtype=int, device=device)

    def reset(self) -> None:
        self.data.e.zero_()
        self.data.cnt.zero_()
        self.data.ei.zero_()
        self.data.su.zero_()
        self.data.ss.zero_()
        self.data.l.zero_()
        self.data.lcnt.zero_()
        self.frames = 0


def disabled(device) -> CacheData:
    cd = CacheData()
    cd.e = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.cnt = wp.zeros(2, dtype=float, device=device)
    cd.ei = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.su = wp.zeros(2, dtype=float, device=device)
    cd.ss = wp.zeros(2, dtype=float, device=device)
    cd.l = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.lcnt = wp.zeros(2, dtype=float, device=device)
    cd.tri_off = wp.zeros(1, dtype=int, device=device)
    cd.tri_res = wp.ones(1, dtype=int, device=device)
    cd.g_base = 0
    cd.on = 0
    return cd


__all__ = ["ALPHA_MIN", "CacheData", "GluedCache", "cache_entry", "disabled", "tri_cell"]
