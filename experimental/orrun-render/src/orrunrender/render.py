"""R1 hybrid path tracer: polygon meshes and Gaussian splats in one traversal (NVIDIA Warp).

How a ray finds the first thing it hits
- Triangles live in a Warp mesh BVH (``wp.Mesh``); the nearest triangle comes from ``mesh_query_ray``.
- Every Gaussian lives in a second Warp BVH as the box around its 3-sigma ellipsoid (``wp.Bvh``).
  The ray visits each Gaussian whose box it crosses before the nearest triangle.
- A Gaussian is a *stochastic surface*: the ray stops at it with probability equal to its opacity at
  the point of the ray closest to its centre (in its own scaled frame, as in 3DGRT). The nearest
  accepted Gaussian wins. Because each Gaussian is accepted independently, "nearest accepted" gives the
  same expected image as compositing them front to back in sorted order, without sorting.
- Shadow rays don't need a random choice: their transmittance is the exact product of (1 - alpha)
  over the Gaussians they cross, and zero if a triangle blocks them.
- 2D surfels (third scale 0) are discs: the ray meets their plane, and alpha falls off with the
  distance from the centre in the disc's own axes. This is exact and matches a Cycles disc mesh whose
  shader mixes a Transparent BSDF by the same alpha.

Light transport (R1): unidirectional path tracing, two-sided Lambertian surfaces, two-sided emissive
triangles, a constant environment, next-event estimation on emissive triangles with multiple
importance sampling (power heuristic), and Russian roulette from the fourth bounce on.
``max_bounces`` counts like Cycles' "Max Bounces": 0 is direct light only.
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

from . import hair as hair_mod
from . import principled as principled_mod
from .cache import (ALPHA_MIN, CREASE_COS, CacheData, GluedCache, cache_entry, cache_nodes_kernel, field_smooth, node_weights,
                    splat_smooth_e)
from .cache import disabled as cache_disabled
from . import skin as skin_mod
from . import spectral as sp
from .volume import VolEvent, VolTree, hg_eval, hg_sample, vol_col4, vol_k4, vol_run, vol_shadow
from . import volume as volume_mod
from .principled import PMat, closures_eval, closures_sample, closures_setup, safe_div4
from .field_gpu import FILTER as FIELD_FILTER
from .field_gpu import LOD_PX as FIELD_LOD_PX
from .field_gpu import SEAM as FIELD_SEAM
from .field_gpu import SHELL_PIX, shell_moved, shell_point
from .field_gpu import (NO_LOD, FieldShade, FieldTree, FieldUpload, colour_texels, field_normals, texel_linear, field_shade, field_trace_lod, shade_colour,
                        shade_skin_a, shade_skin_b,
                        shade_occlusion, shade_roughmetal)
from .principled import c4 as rgb4
from .hair import capsule_hit, capsule_inside, capsule_normal, hair_eval, hair_frame, hair_sample
from .scene import CUTOFF_SIGMA, Scene

CUTOFF_M2 = CUTOFF_SIGMA * CUTOFF_SIGMA
RAY_EPS = 1.0e-4
TIE_SLACK = 1.000001  # trace keeps visiting boxes that start exactly at the nearest hit (exact ties)
PI = math.pi


@wp.struct
class Hit:
    t: float
    kind: int  # 0 miss, 1 triangle, 2 Gaussian, 3 field (prim = the field instance)
    prim: int
    normal: wp.vec3  # unit geometric normal (not yet flipped toward the ray)
    fb: int  # field hits (FR2): brick row, in-brick cells and local normal, where the tiles are read
    fp: wp.vec3
    fn: wp.vec3
    fg: wp.vec3  # FR3: field hits' geometric normal (the surface actually hit; ``normal`` is the smooth one)
    fl: int  # FR5: the level a field hit was traced at (0 unless the viewport's levels of detail are on)
    fm: wp.mat33  # FR9: field hits' local -> world normal map (FieldHit.nm; carries a shell's map)
    ftet: int  # FR9: the shell tet a field hit came through (-1: none), for its motion


@wp.struct
class SplatTree:
    """S2: the splats as chunks, one ``wp.Bvh`` per chunk under a top-level ``wp.Bvh`` over the chunks' boxes.
    Splat ``gi`` of chunk ``c`` is row ``base[c] + local`` of every per-splat array, so a chunk can be swapped
    in or out (its rows rewritten, its own BVH rebuilt) without touching the others; the top level is rebuilt
    over a few thousand boxes. Each BVH stays far under Warp's 2^31 item limit."""
    tlas: wp.uint64
    blas: wp.array(dtype=wp.uint64)  # per chunk: its BVH id
    base: wp.array(dtype=int)  # per chunk: its first row
    n: int  # chunks
    fld: FieldTree  # FR1: the unified-field instances ride along, so every trace and shadow ray sees them
    vol: VolTree  # FR6: the scene's participating medium (n = 0: none)


@wp.func
def gaussian_t_m2(o: wp.vec3, d: wp.vec3, pos: wp.vec3, rt: wp.mat33, inv_s: wp.vec3, surfel: int) -> wp.vec2:
    """Distance along the ray to the Gaussian's response peak, and the squared Mahalanobis distance there.
    Returns t < 0 for a miss. A hair capsule (surfel 3, inv_s = half length, radius, radius) reports
    Mahalanobis 0, so it stops a ray with probability equal to its opacity."""
    if surfel == 3:
        t = capsule_hit(o, d, pos, wp.vec3(rt[0, 0], rt[0, 1], rt[0, 2]), inv_s[0], inv_s[1])
        return wp.vec2(t, 0.0)
    if surfel >= 1:
        n = wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
        denom = wp.dot(d, n)
        if wp.abs(denom) < 1.0e-12:
            return wp.vec2(-1.0, 1.0e30)
        t = wp.dot(pos - o, n) / denom
        x = o + t * d - pos
        u = wp.dot(x, wp.vec3(rt[0, 0], rt[0, 1], rt[0, 2])) * inv_s[0]
        v = wp.dot(x, wp.vec3(rt[1, 0], rt[1, 1], rt[1, 2])) * inv_s[1]
        return wp.vec2(t, u * u + v * v)
    ol = wp.cw_mul(rt * (o - pos), inv_s)
    dl = wp.cw_mul(rt * d, inv_s)
    dd = wp.dot(dl, dl)
    t = -wp.dot(ol, dl) / dd
    p = ol + t * dl
    return wp.vec2(t, wp.dot(p, p))


@wp.func
def gaussian_normal(x: wp.vec3, pos: wp.vec3, rt: wp.mat33, inv_s: wp.vec3, surfel: int, d: wp.vec3) -> wp.vec3:
    if surfel == 3:
        return capsule_normal(x, pos, wp.vec3(rt[0, 0], rt[0, 1], rt[0, 2]), inv_s[0])
    if surfel >= 1:
        return wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
    # gradient of the Mahalanobis distance: Sigma^-1 (x - mu); falls back to facing the ray at the centre
    p = wp.cw_mul(rt * (x - pos), inv_s)
    g = wp.transpose(rt) * wp.cw_mul(p, inv_s)
    if wp.length_sq(g) < 1.0e-20:
        return -d
    return wp.normalize(g)


@wp.func
def inside_fibre(x: wp.vec3, skip_g: int, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33),
                 g_inv_s: wp.array(dtype=wp.vec3), g_surfel: wp.array(dtype=int)) -> int:
    """Is x inside the hair capsule the ray left from? The hair BSDF already carried light through the whole
    fibre, so the inside of the next segment's cap (which overlaps this one at a joint) must not catch it."""
    if skip_g < 0:
        return 0
    if g_surfel[skip_g] != 3:
        return 0
    rt = g_rt[skip_g]
    s = g_inv_s[skip_g]
    return capsule_inside(x, g_pos[skip_g], wp.vec3(rt[0, 0], rt[0, 1], rt[0, 2]), s[0], s[1])


vec8f = wp.types.vector(length=8, dtype=float)
vec8i = wp.types.vector(length=8, dtype=int)


@wp.struct
class ChunkBatch:
    c: vec8i  # chunk ids, ascending
    n: int


@wp.func
def chunks_after(gbvh: SplatTree, o: wp.vec3, d: wp.vec3, lim: float, done: int) -> ChunkBatch:
    """The (up to) 8 smallest chunk ids above ``done`` whose box the ray meets before ``lim``. The callers walk
    the chunks in such batches instead of querying a chunk's BVH inside the top-level query: a BVH query nested
    in another one crashed on CUDA (illegal address, Warp 1.20) though it ran on CPU."""
    b = ChunkBatch()
    b.c = vec8i(2147483647)
    b.n = 0
    cq = wp.bvh_query_ray(gbvh.tlas, o, d)
    c = int(0)
    while wp.bvh_query_next(cq, c, lim):
        if c > done and c < b.c[7]:
            k = int(7)  # insert, keeping c ascending, the largest falls off
            for _s in range(7):
                if k > 0:
                    if b.c[k - 1] > c:
                        b.c[k] = b.c[k - 1]
                        k -= 1
            b.c[k] = c
            if b.n < 8:
                b.n += 1
    return b


@wp.func
def trace_chunk(h: Hit, blas: wp.uint64, base: int, o: wp.vec3, d: wp.vec3, skip_g: int, seed: int,
          g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
          g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), tmax: float, leaving: int, t_min: float) -> Hit:
    gq = wp.bvh_query_ray(blas, o, d)
    li = int(0)
    while wp.bvh_query_next(gq, li, h.t * TIE_SLACK):
        gi = base + li
        if gi == skip_g:
            continue
        sf = g_surfel[gi]
        if sf == 3 and leaving == 1:  # subsurface walks don't see hair
            continue
        if sf >= 1 and sf <= 2 and (leaving == 1 or sf == 2):
            rt = g_rt[gi]
            facing = wp.dot(d, wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2]))
            if leaving == 1 and facing <= 0.0:
                continue
            if leaving == 0 and facing >= 0.0:  # shell surfels are seen from outside only
                continue
        tm = gaussian_t_m2(o, d, g_pos[gi], g_rt[gi], g_inv_s[gi], g_surfel[gi])
        if sf == 3 and tm[0] > 0.0 and inside_fibre(o + tm[0] * d, skip_g, g_pos, g_rt, g_inv_s, g_surfel) == 1:
            continue
        # an exact tie (hair segments share their end caps) goes to the lower index, so the hit doesn't
        # depend on the order the BVHs hand candidates out
        if tm[0] > t_min and (tm[0] < h.t or (tm[0] == h.t and h.kind == 2 and gi < h.prim)) and tm[1] < CUTOFF_M2:
            alpha = g_op[gi] * wp.exp(-0.5 * tm[1])
            rs = wp.rand_init(seed, gi)
            if wp.randf(rs) < alpha:
                h.t = tm[0]
                h.kind = 2
                h.prim = gi
    return h


@wp.func  # a thin wrapper: inlined, so the struct isn't copied twice
def trace(mesh: wp.uint64, gbvh: SplatTree, o: wp.vec3, d: wp.vec3, skip_g: int, seed: int,
          g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
          g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), tmax: float, leaving: int) -> Hit:
    """:func:`trace_lod` with field level 0 everywhere."""
    return trace_lod(mesh, gbvh, o, d, skip_g, seed, g_pos, g_rt, g_inv_s, g_op, g_surfel, tmax, leaving, NO_LOD)


@wp.func(inline=False)
def trace_lod(mesh: wp.uint64, gbvh: SplatTree, o: wp.vec3, d: wp.vec3, skip_g: int, seed: int,
              g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
              g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), tmax: float, leaving: int,
              lod: wp.vec4) -> Hit:
    """Nearest accepted hit before ``tmax`` (a splat is accepted with probability = its opacity there).
    With ``leaving`` = 1 (subsurface walks) a surfel only counts
    when the ray crosses it from its back to its front, i.e. leaves the shell: a skin of overlapping
    surfels is several discs deep, and a walk must not stop at the next disc behind the one it entered."""
    h = Hit()
    h.t = tmax
    h.kind = 0
    h.prim = -1
    h.fb = -1
    h.fl = 0
    h.ftet = -1
    q = wp.mesh_query_ray(mesh, o, d, tmax)
    if q.result:
        h.t = q.t
        h.kind = 1
        h.prim = q.face
        h.normal = q.normal
    # A walk inside a shell must see a crossing however close it is (its steps can be far below
    # RAY_EPS in fine media such as skin); its start surfel is excluded by skip_g instead.
    t_min = RAY_EPS
    if leaving == 1:
        t_min = 0.0
    fh = field_trace_lod(gbvh.fld, o, d, t_min, h.t, lod)
    if fh.inst >= 0:
        h.t = fh.t
        h.kind = 3
        h.prim = fh.inst
        h.normal = fh.normal
        h.fb = fh.b
        h.fp = fh.p
        h.fn = fh.nl
        h.fg = fh.ng
        h.fl = fh.lvl
        h.fm = fh.nm
        h.ftet = fh.tet
    done = int(-1)
    more = int(1)
    while more == 1:
        cb = chunks_after(gbvh, o, d, h.t * TIE_SLACK, done)
        for k in range(cb.n):  # a dynamic loop: range(8) would unroll the chunk walk 8 times
            if k < 8:
                c = cb.c[k]
                h = trace_chunk(h, gbvh.blas[c], gbvh.base[c], o, d, skip_g, seed, g_pos, g_rt, g_inv_s, g_op, g_surfel, tmax, leaving, t_min)
        more = 0
        if cb.n == 8:
            more = 1
            done = cb.c[7]
    return h




@wp.struct
class Peel:
    t: vec8f  # the nearest PEEL_LAYERS splats along the ray (t ascending), their coverage there
    a: vec8f
    g: vec8i
    n: int


@wp.func
def peel_splats_chunk(pk: Peel, blas: wp.uint64, base: int, o: wp.vec3, d: wp.vec3, skip_g: int, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3), g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), tmax: float) -> Peel:
    gq = wp.bvh_query_ray(blas, o, d)
    li = int(0)
    while wp.bvh_query_next(gq, li, tmax):
        gi = base + li
        if gi == skip_g:
            continue
        sf = g_surfel[gi]
        if sf == 2:
            rt = g_rt[gi]
            if wp.dot(d, wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])) >= 0.0:  # shells are seen from outside only
                continue
        tm = gaussian_t_m2(o, d, g_pos[gi], g_rt[gi], g_inv_s[gi], sf)
        if sf == 3 and tm[0] > 0.0 and inside_fibre(o + tm[0] * d, skip_g, g_pos, g_rt, g_inv_s, g_surfel) == 1:
            continue
        last = PEEL_LAYERS - 1  # ties (shared hair caps) ordered by row, as in trace
        if tm[0] > RAY_EPS and tm[0] < tmax and (tm[0] < pk.t[last] or (tm[0] == pk.t[last] and gi < pk.g[last])) \
                and tm[1] < CUTOFF_M2:
            al = g_op[gi] * wp.exp(-0.5 * tm[1])
            if al > PEEL_EPS:
                k = int(PEEL_LAYERS - 1)  # insert, keeping t ascending
                for _s in range(PEEL_LAYERS - 1):
                    if k > 0:
                        if pk.t[k - 1] > tm[0] or (pk.t[k - 1] == tm[0] and pk.g[k - 1] > gi):
                            pk.t[k] = pk.t[k - 1]
                            pk.a[k] = pk.a[k - 1]
                            pk.g[k] = pk.g[k - 1]
                            k -= 1
                pk.t[k] = tm[0]
                pk.a[k] = wp.min(al, 1.0)
                pk.g[k] = gi
                if pk.n < PEEL_LAYERS:
                    pk.n += 1
    return pk


@wp.func(inline=False)
def peel_splats(mesh: wp.uint64, gbvh: SplatTree, o: wp.vec3, d: wp.vec3, skip_g: int,
                g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
                g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), lod: wp.vec4) -> Peel:
    """N3d: the nearest splats (coverage above PEEL_EPS) in front of the first triangle, in one BVH pass."""
    pk = Peel()
    pk.t = vec8f(1.0e30)
    pk.a = vec8f(0.0)
    pk.g = vec8i(-1)
    pk.n = 0
    tmax = float(1.0e30)
    q = wp.mesh_query_ray(mesh, o, d, tmax)
    if q.result:
        tmax = q.t
    tmax = field_trace_lod(gbvh.fld, o, d, RAY_EPS, tmax, lod).t
    done = int(-1)
    more = int(1)
    while more == 1:
        cb = chunks_after(gbvh, o, d, tmax, done)
        for k in range(cb.n):  # a dynamic loop: range(8) would unroll the chunk walk 8 times
            if k < 8:
                c = cb.c[k]
                pk = peel_splats_chunk(pk, gbvh.blas[c], gbvh.base[c], o, d, skip_g, g_pos, g_rt, g_inv_s, g_op, g_surfel, tmax)
        more = 0
        if cb.n == 8:
            more = 1
            done = cb.c[7]
    return pk


@wp.func
def transmittance_chunk(tr: float, blas: wp.uint64, base: int, o: wp.vec3, d: wp.vec3, dist: float, skip_g: int, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3), g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int)) -> float:
    gq = wp.bvh_query_ray(blas, o, d)
    li = int(0)
    while wp.bvh_query_next(gq, li, dist):
        gi = base + li
        if gi == skip_g:
            continue
        if g_surfel[gi] == 2:
            rt = g_rt[gi]
            if wp.dot(d, wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])) >= 0.0:
                continue
        tm = gaussian_t_m2(o, d, g_pos[gi], g_rt[gi], g_inv_s[gi], g_surfel[gi])
        if g_surfel[gi] == 3 and tm[0] > 0.0 and inside_fibre(o + tm[0] * d, skip_g, g_pos, g_rt, g_inv_s, g_surfel) == 1:
            continue
        if tm[0] > RAY_EPS and tm[0] < dist and tm[1] < CUTOFF_M2:
            tr = tr * (1.0 - g_op[gi] * wp.exp(-0.5 * tm[1]))
    return tr


@wp.func  # a thin wrapper: inlined, so the struct isn't copied twice
def transmittance(mesh: wp.uint64, gbvh: SplatTree, o: wp.vec3, d: wp.vec3, dist: float, skip_g: int,
                  g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
                  g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int)) -> float:
    return transmittance_lod(mesh, gbvh, o, d, dist, skip_g, g_pos, g_rt, g_inv_s, g_op, g_surfel, NO_LOD)


@wp.func(inline=False)
def transmittance_lod(mesh: wp.uint64, gbvh: SplatTree, o: wp.vec3, d: wp.vec3, dist: float, skip_g: int,
                      g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
                      g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), lod: wp.vec4) -> float:
    q = wp.mesh_query_ray(mesh, o, d, dist)
    if q.result:
        return 0.0
    if field_trace_lod(gbvh.fld, o, d, RAY_EPS, dist, lod).inst >= 0:
        return 0.0
    tr = float(1.0)
    done = int(-1)
    more = int(1)
    while more == 1:
        cb = chunks_after(gbvh, o, d, dist, done)
        for k in range(cb.n):  # a dynamic loop: range(8) would unroll the chunk walk 8 times
            if k < 8:
                c = cb.c[k]
                tr = transmittance_chunk(tr, gbvh.blas[c], gbvh.base[c], o, d, dist, skip_g, g_pos, g_rt, g_inv_s, g_op, g_surfel)
        more = 0
        if cb.n == 8:
            more = 1
            done = cb.c[7]
    return tr


@wp.func
def hit_ng(h: Hit) -> wp.vec3:
    """The normal a cache lookup tells the hit's side by: a field hit's geometric normal (the surface actually
    crossed, FR3), else ``h.normal`` (a triangle's geometric normal)."""
    if h.kind == 3:
        return h.fg
    return h.normal


@wp.func
def hit_mat(h: Hit, tri_mat: wp.array(dtype=int), fld: FieldTree) -> int:
    """The scene material of a triangle (kind 1) or field (kind 3) hit."""
    if h.kind == 3:
        return fld.inst_mat[h.prim]
    return tri_mat[h.prim]


@wp.func
def onb_cosine(n: wp.vec3, u1: float, u2: float) -> wp.vec3:
    r = wp.sqrt(u1)
    phi = 2.0 * PI * u2
    x = r * wp.cos(phi)
    y = r * wp.sin(phi)
    z = wp.sqrt(wp.max(0.0, 1.0 - u1))
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    t = wp.normalize(wp.cross(a, n))
    b = wp.cross(n, t)
    return x * t + y * b + z * n


@wp.func
def sample_light(u: float, cdf: wp.array(dtype=float), n: int) -> int:
    lo = int(0)
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


LOCAL_LIGHTS_MAX = 64


@wp.struct
class LightPick:
    tri: int
    pmf: float


@wp.func
def light_weight(x: wp.vec3, n: wp.vec3, li: int, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
                 tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> float:
    """How much light triangle ``li`` is likely to send to point ``x`` (normal ``n``): its power over the
    squared distance, cut to a tenth when it is behind the surface. Zero only for a one-sided emitter
    (negative ``tri_light_pmf``) that faces away from x, which cannot light x at all."""
    a = verts[tris[li, 0]]
    b = verts[tris[li, 1]]
    c = (a + b + verts[tris[li, 2]]) / 3.0
    v = c - x
    d2 = wp.max(wp.dot(v, v), tri_area[li])
    hemi = float(1.0)
    if wp.dot(v, n) <= 0.0:
        hemi = 0.1
    pmf = tri_light_pmf[li]
    if pmf < 0.0:  # one-sided emitter (lamp): nothing reaches x from behind it
        pmf = -pmf
        if wp.dot(wp.cross(b - a, verts[tris[li, 2]] - a), v) >= 0.0:
            return 0.0
    return pmf * hemi / d2


@wp.struct
class LightTree:
    """N2b light tree over the emissive triangles (Conty Estevez and Kulla 2018, as Cycles): a binary
    BVH whose nodes carry bounds and summed power. Node k's children are child_a[k], child_b[k]; a leaf
    stores -1 - light index in child_a. parent[k] = -1 at the root; leaf_of[light] = its leaf node;
    light_of_tri[tri] = light index or -1."""
    lo: wp.array(dtype=wp.vec3)
    hi: wp.array(dtype=wp.vec3)
    power: wp.array(dtype=float)
    child_a: wp.array(dtype=int)
    child_b: wp.array(dtype=int)
    parent: wp.array(dtype=int)
    leaf_of: wp.array(dtype=int)
    light_of_tri: wp.array(dtype=int)


@wp.func
def node_importance(lt: LightTree, k: int, x: wp.vec3, n: wp.vec3, light_tri: wp.array(dtype=int),
                    verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
                    tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> float:
    """How much light node k may send to (x, n): power over squared distance, times the best cosine the
    receiver can see over the node's bounding sphere (floored like ``light_weight``). A leaf uses the
    exact per-triangle ``light_weight``."""
    a = lt.child_a[k]
    if a < 0:
        return light_weight(x, n, light_tri[-1 - a], verts, tris, tri_area, tri_light_pmf)
    lo = lt.lo[k]
    hi = lt.hi[k]
    c = (lo + hi) * 0.5
    r = wp.length(hi - lo) * 0.5
    v = c - x
    d2 = wp.dot(v, v)
    if d2 <= r * r:
        return lt.power[k] / wp.max(r * r, 1.0e-12)
    dist = wp.sqrt(d2)
    cos_t = wp.clamp(wp.dot(n, v) / dist, -1.0, 1.0)
    theta = wp.acos(cos_t) - wp.asin(wp.min(r / dist, 1.0))
    cos_b = float(1.0)
    if theta > 0.0:
        cos_b = wp.cos(wp.min(theta, PI))
    return lt.power[k] * wp.max(cos_b, 0.1) / d2


@wp.func
def pick_light(u: float, x: wp.vec3, n: wp.vec3, light_tri: wp.array(dtype=int), lt: LightTree,
               n_lights: int, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
               tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> LightPick:
    """Choose an emissive triangle for next-event estimation. Up to LOCAL_LIGHTS_MAX lights, exactly by
    ``light_weight`` at the shading point; beyond that, down the light tree (each step picks a child by
    its importance and reuses the rest of ``u``)."""
    lp = LightPick()
    if n_lights > LOCAL_LIGHTS_MAX:
        k = int(0)
        pmf = float(1.0)
        uu = u
        while lt.child_a[k] >= 0:
            a = lt.child_a[k]
            b = lt.child_b[k]
            wa = node_importance(lt, a, x, n, light_tri, verts, tris, tri_area, tri_light_pmf)
            wb = node_importance(lt, b, x, n, light_tri, verts, tris, tri_area, tri_light_pmf)
            pa = float(0.5)
            if wa + wb > 0.0:
                pa = wa / (wa + wb)
            if uu < pa:
                uu = uu / pa
                pmf = pmf * pa
                k = a
            else:
                uu = (uu - pa) / wp.max(1.0 - pa, 1.0e-12)
                pmf = pmf * (1.0 - pa)
                k = b
            uu = wp.min(uu, 0.99999994)
        lp.tri = light_tri[-1 - lt.child_a[k]]
        lp.pmf = pmf
        return lp
    total = float(0.0)
    for k in range(n_lights):
        total += light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
    lp.tri = light_tri[n_lights - 1]
    lp.pmf = 0.0
    if total <= 0.0:
        return lp
    target = u * total
    acc = float(0.0)
    lp.pmf = light_weight(x, n, lp.tri, verts, tris, tri_area, tri_light_pmf) / total
    for k in range(n_lights):
        w = light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
        acc += w
        if target < acc:
            lp.tri = light_tri[k]
            lp.pmf = w / total
            return lp
    return lp


@wp.func
def light_pmf(x: wp.vec3, n: wp.vec3, li: int, light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
              verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
              tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> float:
    """The probability that ``pick_light`` at (x, n) chooses triangle ``li`` (for MIS on BSDF hits)."""
    if n_lights > LOCAL_LIGHTS_MAX:
        k = lt.leaf_of[lt.light_of_tri[li]]
        pmf = float(1.0)
        while lt.parent[k] >= 0:
            q = lt.parent[k]
            a = lt.child_a[q]
            b = lt.child_b[q]
            wa = node_importance(lt, a, x, n, light_tri, verts, tris, tri_area, tri_light_pmf)
            wb = node_importance(lt, b, x, n, light_tri, verts, tris, tri_area, tri_light_pmf)
            pa = float(0.5)
            if wa + wb > 0.0:
                pa = wa / (wa + wb)
            if k == a:
                pmf = pmf * pa
            else:
                pmf = pmf * (1.0 - pa)
            k = q
        return pmf
    total = float(0.0)
    for k in range(n_lights):
        total += light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
    if total <= 0.0:
        return 0.0
    return light_weight(x, n, li, verts, tris, tri_area, tri_light_pmf) / total


@wp.struct
class Lamps:
    """Lamps (orrunrender.scene.Lamp) beyond plain emissive triangles. Point, spot and area lamps are
    emissive meshes; per material, ``spot_a`` = (beam direction, cos of half the cone; < -1.5 = no spot)
    and ``spot_b`` = (lamp centre, Cycles' spot_smooth). The sun is a cone of directions: ``sun_dir``
    points at it, ``sun_cos`` = cos of its half angle, ``sun_rgb`` its radiance (spectral: emit4 of
    sun_kind, sun_c, sun_k), ``sun_pdf`` = 1 / its solid angle, ``p_sun`` the chance NEE picks it.
    Lamp meshes live in their own BVH: a ray picks up their light where it crosses them (front side)
    and goes on, as Cycles' lights do."""
    spot_a: wp.array(dtype=wp.vec4)
    spot_b: wp.array(dtype=wp.vec4)
    sun_on: int
    sun_dir: wp.vec3
    sun_cos: float
    sun_pdf: float
    p_sun: float
    sun_rgb: wp.vec3
    sun_kind: int
    sun_c: wp.vec3
    sun_k: float
    sun_lg: int
    mesh: wp.uint64   # the point/spot/area lamp triangles, kept out of the scene BVH (Cycles: lamps
    base: int         # neither block rays nor cast shadows); their global triangle index = face + base
    n: int


@wp.struct
class LampSample:
    o: wp.vec3     # shadow ray origin
    wi: wp.vec3
    dist: float
    pdf: float     # solid-angle pdf including the pick; 0 = no sample
    m: int         # emitting material, -1 = the sun
    f: float       # spot falloff (1 for everything else)


@wp.func
def spot_factor(lamps: Lamps, m: int, x: wp.vec3) -> float:
    """Cycles' spot cone: smoothstep((cos angle to the beam - cos half angle) * spot_smooth), the angle
    taken from the lamp centre to the receiver."""
    a = lamps.spot_a[m]
    if a[3] < -1.5:
        return 1.0
    b = lamps.spot_b[m]
    v = wp.normalize(x - wp.vec3(b[0], b[1], b[2]))
    t = (wp.dot(v, wp.vec3(a[0], a[1], a[2])) - a[3]) * b[3]
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@wp.func
def sample_cone(axis: wp.vec3, cos_max: float, u1: float, u2: float) -> wp.vec3:
    cos_t = 1.0 - u1 * (1.0 - cos_max)
    sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * PI * u2
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(axis[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    t = wp.normalize(wp.cross(a, axis))
    b = wp.cross(axis, t)
    return t * (sin_t * wp.cos(phi)) + b * (sin_t * wp.sin(phi)) + axis * cos_t


@wp.func
def sample_lamp(ul: wp.vec4, origin: wp.vec3, back: wp.vec3, n_side: wp.vec3, n_pick: wp.vec3,
                light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int, verts: wp.array(dtype=wp.vec3),
                tris: wp.array(dtype=int, ndim=2), tri_area: wp.array(dtype=float),
                tri_light_pmf: wp.array(dtype=float), tri_mat: wp.array(dtype=int), lamps: Lamps) -> LampSample:
    """One next-event sample: the sun (chance p_sun) or an emissive triangle picked by ``pick_light`` at
    (origin, n_pick). The shadow ray starts at ``back`` instead of ``origin`` when the light lies behind
    ``n_side`` (refraction through a mesh; pass n_side = 0 to never switch)."""
    ls = LampSample()
    ls.pdf = 0.0
    ls.f = 1.0
    ls.m = -1
    ls.o = origin
    u = ul[2]
    ps = float(0.0)
    use_sun = int(0)
    if lamps.sun_on != 0:
        ps = lamps.p_sun
        if u < ps:
            use_sun = 1
            u = u / ps
        else:
            u = wp.min((u - ps) / (1.0 - ps), 0.99999994)
    if use_sun == 1:
        wi = sample_cone(lamps.sun_dir, lamps.sun_cos, ul[0], ul[1])
        if wp.dot(wi, n_side) < 0.0:
            ls.o = back
        ls.wi = wi
        ls.dist = 1.0e20
        ls.pdf = ps * lamps.sun_pdf
        return ls
    if n_lights == 0:
        return ls
    lpick = pick_light(u, origin, n_pick, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf)
    if lpick.pmf <= 0.0:
        return ls
    li = lpick.tri
    a = verts[tris[li, 0]]
    b = verts[tris[li, 1]]
    c = verts[tris[li, 2]]
    r1 = wp.sqrt(ul[0])
    r2 = ul[1]
    y = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2)
    if wp.dot(y - origin, n_side) < 0.0:
        ls.o = back
    wi = y - ls.o
    dist = wp.length(wi)
    if dist <= 0.0:
        return ls
    wi = wi / dist
    nl = wp.normalize(wp.cross(b - a, c - a))
    cos_l = wp.dot(nl, wi)
    if tri_light_pmf[li] < 0.0:
        if cos_l >= 0.0:  # behind a one-sided lamp
            return ls
    cos_l = wp.abs(cos_l)
    if cos_l <= 1.0e-8:
        return ls
    m = tri_mat[li]
    f = spot_factor(lamps, m, ls.o)
    if f <= 0.0:
        return ls
    ls.wi = wi
    ls.dist = dist
    ls.m = m
    ls.f = f
    ls.pdf = lpick.pmf * (1.0 - ps) / tri_area[li] * dist * dist / cos_l
    return ls


@wp.func
def sample_tri(ul: wp.vec4, origin: wp.vec3, back: wp.vec3, n_side: wp.vec3, n_pick: wp.vec3,
               light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int, verts: wp.array(dtype=wp.vec3),
               tris: wp.array(dtype=int, ndim=2), tri_area: wp.array(dtype=float),
               tri_light_pmf: wp.array(dtype=float), tri_mat: wp.array(dtype=int), lamps: Lamps) -> LampSample:
    """``sample_lamp`` for scenes without lamps (emissive triangles only): less code in the kernel."""
    ls = LampSample()
    ls.pdf = 0.0
    ls.f = 1.0
    ls.m = -1
    ls.o = origin
    if n_lights == 0:
        return ls
    lpick = pick_light(ul[2], origin, n_pick, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf)
    if lpick.pmf <= 0.0:
        return ls
    li = lpick.tri
    a = verts[tris[li, 0]]
    b = verts[tris[li, 1]]
    c = verts[tris[li, 2]]
    r1 = wp.sqrt(ul[0])
    r2 = ul[1]
    y = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2)
    if wp.dot(y - origin, n_side) < 0.0:
        ls.o = back
    wi = y - ls.o
    dist = wp.length(wi)
    if dist <= 0.0:
        return ls
    wi = wi / dist
    cos_l = wp.abs(wp.dot(wp.normalize(wp.cross(b - a, c - a)), wi))
    if cos_l <= 1.0e-8:
        return ls
    ls.wi = wi
    ls.dist = dist
    ls.m = tri_mat[li]
    ls.pdf = lpick.pmf / tri_area[li] * dist * dist / cos_l
    return ls


@wp.func
def lamp_le(ls: LampSample, mat_emit: wp.array(dtype=wp.vec3), lamps: Lamps) -> wp.vec3:
    if ls.m < 0:
        return lamps.sun_rgb
    return mat_emit[ls.m] * ls.f


@wp.func
def sun_mis(bounce: int, pdf_bsdf: float, lamps: Lamps) -> float:
    """MIS weight of a BSDF ray that reached the sun (power heuristic against its NEE pdf)."""
    if bounce == 0:
        return 1.0
    pl = lamps.p_sun * lamps.sun_pdf
    return pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pl * pl)


@wp.func
def lamp_lg(m: int, mat_lg: wp.array(dtype=int), lamps: Lamps) -> int:
    if m < 0:
        return lamps.sun_lg
    return mat_lg[m]


def build_light_tree(centroids: np.ndarray, lo: np.ndarray, hi: np.ndarray, power: np.ndarray, n_tris: int,
                     light_tris: np.ndarray, device) -> LightTree:
    """Binary tree over lights (rows of the arrays), split at the power-weighted median of the longest
    axis of the centroids' box. Returns the device struct."""
    n = len(power)
    nodes_lo, nodes_hi, nodes_p, ca, cb, par = [], [], [], [], [], []
    leaf_of = np.zeros(max(n, 1), dtype=np.int32)

    def new_node(parent: int) -> int:
        nodes_lo.append(np.zeros(3))
        nodes_hi.append(np.zeros(3))
        nodes_p.append(0.0)
        ca.append(0)
        cb.append(0)
        par.append(parent)
        return len(ca) - 1

    stack = [(np.arange(n), new_node(-1))]
    while stack:
        idx, k = stack.pop()
        nodes_lo[k] = lo[idx].min(0)
        nodes_hi[k] = hi[idx].max(0)
        nodes_p[k] = float(power[idx].sum())
        if len(idx) == 1:
            ca[k], cb[k] = -1 - int(idx[0]), -1
            leaf_of[idx[0]] = k
            continue
        cen = centroids[idx]
        axis = int(np.argmax(cen.max(0) - cen.min(0)))
        order = idx[np.argsort(cen[:, axis], kind="stable")]
        cum = np.cumsum(power[order])
        half = int(np.searchsorted(cum, cum[-1] * 0.5)) + 1 if cum[-1] > 0 else len(order) // 2
        half = min(max(half, 1), len(order) - 1)
        a, b = new_node(k), new_node(k)
        ca[k], cb[k] = a, b
        stack.append((order[:half], a))
        stack.append((order[half:], b))
    lt = LightTree()
    lt.lo = wp.array(np.array(nodes_lo, dtype=np.float32), dtype=wp.vec3, device=device)
    lt.hi = wp.array(np.array(nodes_hi, dtype=np.float32), dtype=wp.vec3, device=device)
    lt.power = wp.array(np.array(nodes_p, dtype=np.float32), dtype=float, device=device)
    lt.child_a = wp.array(np.array(ca, dtype=np.int32), dtype=int, device=device)
    lt.child_b = wp.array(np.array(cb, dtype=np.int32), dtype=int, device=device)
    lt.parent = wp.array(np.array(par, dtype=np.int32), dtype=int, device=device)
    lt.leaf_of = wp.array(leaf_of, dtype=int, device=device)
    lot = np.full(max(n_tris, 1), -1, dtype=np.int32)
    lot[light_tris[:n]] = np.arange(n, dtype=np.int32)
    lt.light_of_tri = wp.array(lot, dtype=int, device=device)
    return lt


# ------------------------------------------------------------------ subsurface scattering (R3)
#
# Random-walk subsurface scattering, written to match Cycles' "Random Walk" method (Chiang, Kutz and
# Burley 2016, with the van de Hulst albedo mapping and the Dwivedi guided walk of Cycles 3.0+), so the
# two can be compared pixel for pixel on meshes. What is new is the boundary: the walk ends at the first
# surface that ``trace`` accepts, and that includes Gaussians. A closed shell of surfels (the splat skin)
# therefore holds the walk exactly like a closed mesh does, and a surfel of opacity alpha lets a walk
# through with probability 1 - alpha.
#
# Every walk carries four channels (vec4): the four hero wavelengths in spectral renders, or R, G, B and
# an unused fourth channel with zero throughput in RGB renders (it is then never sampled).

SSS_MAX_STEPS = 256
# RGB renders of biophysical skin use one wavelength per channel, chosen to best match the spectral
# render's sRGB over the skin presets (worst error 8% red, 10% green, 18% blue on very dark skin).
# Spectral renders are the reference: they use the real coefficients at each hero wavelength.
RATIO_SAMPLES = 4  # N3c: unshadowed light samples per camera hit
PEEL_LAYERS = 8  # N3d: splats the camera ray composites before it path-traces on (Peel holds 8)
PEEL_EPS = 1.0e-3  # ... counting only splats that cover more than this
@wp.struct
class GBuf:
    """Per-pixel first hit of the frame's first camera path, for the denoiser (``Renderer(gbuffer=True)``):
    world position, shading normal facing the camera (zero = the ray left the scene or hit a lamp: not
    filtered) and the albedo the denoiser divides out (one for lamps and misses)."""
    pos: wp.array(dtype=wp.vec3)
    nrm: wp.array(dtype=wp.vec3)
    alb: wp.array(dtype=wp.vec3)
    ins: wp.array(dtype=int)  # FR4: the field instance the point belongs to (-1 = static), for its motion
    prv: wp.array(dtype=wp.vec3)  # FR9: a shell-carried point's position at the previous frame (ins = SHELL_PIX)
    on: int


def gbuf_alloc(npix: int, device, on: bool) -> GBuf:
    g = GBuf()
    n = max(int(npix), 1) if on else 1
    g.pos = wp.zeros(n, dtype=wp.vec3, device=device)
    g.nrm = wp.zeros(n, dtype=wp.vec3, device=device)
    g.alb = wp.zeros(n, dtype=wp.vec3, device=device)
    g.ins = wp.full(n, -1, dtype=int, device=device)
    g.prv = wp.zeros(n, dtype=wp.vec3, device=device)
    g.on = int(on)
    return g


YOUNG_CNT = 8  # N9: update paths go on past cache entries with fewer updates than this (0 = off)
SPREAD_MIN_OPACITY = 0.99  # N9: surfels at least this opaque are lit where the camera sees them
YOUNG_DEPTH = 4  # ... for at most this many extra bounces
CLAMP_INDIRECT = 10.0  # FR4: viewport firefly clamp, as Cycles' default "Clamp Indirect" (luminance)
CACHE_RAYS = 4  # N8: update rays per cache entry and side each frame (4 settles cornell's lamp-gap speckles)
STILL_CACHE_WEIGHT = 2  # still camera: the cached image counts as this many full paths per pixel
SKIN_RGB_NM = wp.constant(wp.vec3(625.0, 535.0, 445.0))
SSS_MIN_ALPHA = 0.2
SSS_GUIDED_FRACTION = 0.5  # Cycles' heuristic for isotropic scattering: 1 - max(0.5, |g|^(1/8))
INV_4PI = 1.0 / (4.0 * math.pi)
INV_2PI = 1.0 / (2.0 * math.pi)


@wp.struct
class Walk:
    ok: int
    x: wp.vec3  # exit point
    n: wp.vec3  # outward normal at the exit point
    kind: int  # what was hit at the exit: 1 triangle, 2 Gaussian, 3 field
    prim: int
    beta: wp.vec4
    d: wp.vec3  # walk direction when it crossed the boundary
    fb: int  # FR4: a field exit's brick row, brick cells and local normal (its facing cache entry), and its
    fp: wp.vec3  # geometric normal (the surface actually crossed)
    fn: wp.vec3
    fg: wp.vec3


@wp.func
def vdh_alpha(c: float) -> float:
    """Single-scattering albedo that gives multiple-scattering albedo ``c`` (van de Hulst, as in Cycles,
    isotropic phase function)."""
    cc = wp.clamp(c, 0.0, 1.0)
    s = 4.20863 * cc - wp.sqrt(9.59217 + 41.6808 * cc + 17.7126 * cc * cc) + 4.09712
    return wp.clamp(1.0 - s * s, 0.0, 0.999999)


@wp.func
def exp4(v: wp.vec4) -> wp.vec4:
    return wp.vec4(wp.exp(v[0]), wp.exp(v[1]), wp.exp(v[2]), wp.exp(v[3]))


@wp.func
def max4(v: wp.vec4) -> float:
    return wp.max(wp.max(v[0], v[1]), wp.max(v[2], v[3]))


@wp.func
def onb_t(n: wp.vec3) -> wp.vec3:
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    return wp.normalize(wp.cross(a, n))


@wp.func
def direction_from_cosine(n: wp.vec3, cos_t: float, u: float) -> wp.vec3:
    sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * PI * u
    t = onb_t(n)
    b = wp.cross(n, t)
    return wp.normalize((sin_t * wp.cos(phi)) * t + (sin_t * wp.sin(phi)) * b + cos_t * n)


@wp.func
def ggx_vndf(wi: wp.vec3, alpha: float, u1: float, u2: float) -> wp.vec3:
    """A GGX microfacet normal sampled from the distribution of visible normals (Heitz 2018), local frame."""
    vh = wp.normalize(wp.vec3(alpha * wi[0], alpha * wi[1], wi[2]))
    lensq = vh[0] * vh[0] + vh[1] * vh[1]
    t1 = wp.vec3(1.0, 0.0, 0.0)
    if lensq > 0.0:
        t1 = wp.vec3(-vh[1], vh[0], 0.0) / wp.sqrt(lensq)
    t2 = wp.cross(vh, t1)
    r = wp.sqrt(u1)
    phi = 2.0 * PI * u2
    p1 = r * wp.cos(phi)
    p2 = r * wp.sin(phi)
    sh = 0.5 * (1.0 + vh[2])
    p2 = (1.0 - sh) * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1)) + sh * p2
    nh = p1 * t1 + p2 * t2 + wp.sqrt(wp.max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh
    return wp.normalize(wp.vec3(alpha * nh[0], alpha * nh[1], wp.max(1.0e-7, nh[2])))


@wp.func
def sss_entry(n: wp.vec3, wi: wp.vec3, ior: float, rough: float, u1: float, u2: float) -> wp.vec3:
    """Direction into the material through a rough dielectric boundary (Cycles' refractive entry bounce:
    direction only, no Fresnel weight). ``n`` faces the viewer, ``wi`` points to the viewer. Returns a
    zero vector when the sample does not go into the surface."""
    cos_ni = wp.dot(n, wi)
    if cos_ni <= 0.0:
        return wp.vec3(0.0)
    tx = onb_t(n)
    ty = wp.cross(n, tx)
    a = wp.clamp(rough, 0.0, 1.0)
    li = wp.vec3(wp.dot(tx, wi), wp.dot(ty, wi), cos_ni)
    lh = ggx_vndf(li, wp.max(a, 1.0e-4), u1, u2)
    hh = lh[0] * tx + lh[1] * ty + lh[2] * n
    neta = 1.0 / wp.clamp(ior, 1.01, 3.8)
    cos_hi = wp.dot(hh, wi)
    arg = 1.0 - neta * neta * (1.0 - cos_hi * cos_hi)
    if arg < 0.0:
        return wp.vec3(0.0)
    nk = neta * cos_hi - wp.max(wp.sqrt(arg), 1.0e-7)
    wo = -(neta * wi) + nk * hh
    if wp.dot(n, wo) >= 0.0:
        return wp.vec3(0.0)
    return wp.normalize(wo)


@wp.func
def walk_pdf(sigma_t: wp.vec4, t: float, hit: int) -> wp.vec4:
    tr = exp4(-sigma_t * t)
    if hit == 1:
        return tr
    return wp.cw_mul(sigma_t, tr)


@wp.func(inline=False)
def sss_walk(mesh: wp.uint64, gbvh: SplatTree,
             g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
             g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int),
             p0: wp.vec3, n0: wp.vec3, d0: wp.vec3, skip0: int,
             sigma_t: wp.vec4, ss_albedo: wp.vec4, beta_in: wp.vec4, seed: int) -> Walk:
    """Random walk from ``p0`` (on the surface, outward normal ``n0``) into direction ``d0`` until the
    walk crosses a surface again. Cycles' estimator: spectral MIS over the channels (balance heuristic)
    and MIS between classic and Dwivedi-guided sampling (forward and, once the far side of a thin part is
    seen, backward)."""
    res = Walk()
    res.ok = 0
    rng = wp.rand_init(seed, 3079)  # off the caller's chain (see orrunrender.hair.hair_sample)
    thr = beta_in
    alpha = ss_albedo
    for i in range(4):
        if alpha[i] < SSS_MIN_ALPHA:
            thr[i] = thr[i] * alpha[i] / SSS_MIN_ALPHA
            alpha[i] = SSS_MIN_ALPHA
    sigma_s = wp.cw_mul(sigma_t, alpha)
    a_max = max4(alpha)
    dl = 1.0 / wp.sqrt(1.0 - wp.pow(a_max, 2.44294 - 0.0215813 * a_max + 0.578637 / a_max))
    if dl <= 1.0 + 1.0e-6:
        return res
    phase_log = wp.log((dl + 1.0) / (dl - 1.0))
    sig_min = wp.min(wp.min(sigma_t[0], sigma_t[1]), wp.min(sigma_t[2], sigma_t[3]))
    rp = p0
    rd = d0
    have_opp = int(0)
    opp_dist = float(0.0)
    for step in range(SSS_MAX_STEPS):
        # pick the channel that sets the free-flight distance
        wch = wp.vec4(wp.abs(thr[0] * alpha[0]), wp.abs(thr[1] * alpha[1]),
                      wp.abs(thr[2] * alpha[2]), wp.abs(thr[3] * alpha[3]))
        wsum = wch[0] + wch[1] + wch[2] + wch[3]
        if wsum <= 0.0:
            return res
        ch_pdf = wch / wsum
        uc = wp.randf(rng)
        ch = int(3)
        acc = float(0.0)
        for k in range(3):
            acc += ch_pdf[k]
            if uc < acc and ch == 3:
                ch = k
        sample_sigma = sigma_t[ch]
        back_frac = float(0.0)
        fwd_fac = float(0.0)
        back_fac = float(0.0)
        fwd_str = float(1.0)
        back_str = float(1.0)
        guided = int(0)
        if step > 0:
            if wp.randf(rng) < SSS_GUIDED_FRACTION:
                guided = 1
            guide_back = int(0)
            if have_opp == 1:
                xx = wp.clamp(wp.dot(rp - p0, -n0), 0.0, opp_dist)
                back_frac = 1.0 / (1.0 + wp.exp((opp_dist - 2.0 * xx) / dl))
                if wp.randf(rng) < back_frac:
                    guide_back = 1
            u1 = wp.randf(rng)
            u2 = wp.randf(rng)
            cos_t = float(0.0)
            if guided == 1:
                cos_t = dl - (dl + 1.0) * wp.exp(-u1 * phase_log)
                if guide_back == 1:
                    cos_t = -cos_t
                rd = direction_from_cosine(n0, cos_t, u2)
            else:
                z = 1.0 - 2.0 * u1
                r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
                phi = 2.0 * PI * u2
                rd = wp.vec3(r * wp.cos(phi), r * wp.sin(phi), z)
                cos_t = wp.dot(rd, n0)
            fwd_fac = INV_2PI / ((dl - cos_t) * phase_log) / INV_4PI
            back_fac = INV_2PI / ((dl + cos_t) * phase_log) / INV_4PI
            fwd_str = 1.0 - cos_t / dl
            back_str = 1.0 + cos_t / dl
            if guided == 1:
                if guide_back == 1:
                    sample_sigma = sample_sigma * back_str
                else:
                    sample_sigma = sample_sigma * fwd_str
        t = -wp.log(wp.max(1.0 - wp.randf(rng), 1.0e-12)) / sample_sigma
        tmax = t
        skip = int(-1)
        if step == 0:
            tmax = wp.max(t, 10.0 / sig_min)
            skip = skip0
        h = trace(mesh, gbvh, rp, rd, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, tmax, 1)
        hit = int(0)
        if h.kind != 0:
            hit = 1
        if step == 0:
            if hit == 1:
                have_opp = 1
                opp_dist = wp.dot(rp + h.t * rd - p0, -n0)
                if h.t >= t:
                    hit = 0
        if hit == 1:
            t = h.t
        rp = rp + t * rd
        tr = exp4(-sigma_t * t)
        pdf = walk_pdf(sigma_t, t, hit)
        if step > 0:
            gpdf = walk_pdf(sigma_t * fwd_str, t, hit)
            if have_opp == 1:
                bpdf = walk_pdf(sigma_t * back_str, t, hit)
                gpdf = gpdf * (fwd_fac * (1.0 - back_frac)) + bpdf * (back_fac * back_frac)
            else:
                gpdf = gpdf * fwd_fac
            pdf = pdf * (1.0 - SSS_GUIDED_FRACTION) + gpdf * SSS_GUIDED_FRACTION
        num = tr
        if hit == 0:
            num = wp.cw_mul(sigma_s, tr)
        thr = wp.cw_mul(thr, num) * (1.0 / wp.dot(ch_pdf, pdf))
        if hit == 1:
            nn = h.normal
            if h.kind == 2:
                nn = gaussian_normal(rp, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], rd)
            if wp.dot(nn, rd) < 0.0:
                nn = -nn
            res.ok = 1
            res.x = rp
            res.n = nn
            res.kind = h.kind
            res.prim = h.prim
            res.beta = thr
            res.d = rd
            res.fb = h.fb
            res.fp = h.fp
            res.fn = h.fn
            res.fg = h.fg
            return res
        if max4(thr) < 1.0e-6:
            return res
    return res


@wp.func
def skin_table(tab: wp.array(dtype=wp.vec3), lam: float) -> wp.vec3:
    x = wp.clamp(lam - 360.0, 0.0, 469.999)
    i = int(x)
    f = x - float(i)
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@wp.func
def skin_coef(lam: float, ska: wp.vec4, skb: wp.vec3, tab_a: wp.array(dtype=wp.vec3),
              tab_b: wp.array(dtype=wp.vec3)) -> wp.vec3:
    """N1 biophysical skin at one wavelength: (epidermis absorption, dermis extinction, dermis
    single-scattering albedo). ska = (melanin, eumelanin share, blood, oxygenation),
    skb = (epidermis thickness, scattering multiplier, on). Tables: see orrunrender.skin.tables."""
    a = skin_table(tab_a, lam)  # baseline, eumelanin, pheomelanin
    b = skin_table(tab_b, lam)  # oxy blood, deoxy blood, dermal reduced scattering
    mel = ska[1] * a[1] + (1.0 - ska[1]) * a[2]
    epi = ska[0] * mel + (1.0 - ska[0]) * a[0]
    derm = ska[2] * (ska[3] * b[0] + (1.0 - ska[3]) * b[1]) + (1.0 - ska[2]) * a[0]
    musp = skb[1] * b[2]
    st = derm + musp
    return wp.vec3(epi, st, musp / st)


# ------------------------------------------------------------------ N2: low-discrepancy sampler
# Owen-scrambled Sobol (Burley, "Practical Hash-based Owen Scrambling", JCGT 2020): four Sobol dimensions
# per call, the sample index shuffled and every dimension scrambled by hash, so each pixel and each use
# (camera, every bounce's light and BSDF choice) gets its own decorrelated, still stratified sequence.
# Directions for dimensions 1-3 from Joe and Kuo's table (new-joe-kuo-6.21201).

def _sobol_directions() -> np.ndarray:
    dirs = np.zeros((4, 32), dtype=np.uint64)
    dirs[0] = [1 << (31 - i) for i in range(32)]
    for d, (sdeg, a, m0) in enumerate(((1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1])), start=1):
        m = list(m0)
        for k in range(sdeg, 32):
            v = m[k - sdeg] ^ (m[k - sdeg] << sdeg)
            for j in range(1, sdeg):
                if (a >> (sdeg - 1 - j)) & 1:
                    v ^= m[k - j] << j
            m.append(v)
        dirs[d] = [(m[k] << (31 - k)) & 0xFFFFFFFF for k in range(32)]
    return dirs.astype(np.uint32).ravel()


SOBOL_DIRECTIONS = _sobol_directions()


@wp.func
def reverse_bits(x: wp.uint32) -> wp.uint32:
    x = ((x >> wp.uint32(1)) & wp.uint32(0x55555555)) | ((x & wp.uint32(0x55555555)) << wp.uint32(1))
    x = ((x >> wp.uint32(2)) & wp.uint32(0x33333333)) | ((x & wp.uint32(0x33333333)) << wp.uint32(2))
    x = ((x >> wp.uint32(4)) & wp.uint32(0x0F0F0F0F)) | ((x & wp.uint32(0x0F0F0F0F)) << wp.uint32(4))
    x = ((x >> wp.uint32(8)) & wp.uint32(0x00FF00FF)) | ((x & wp.uint32(0x00FF00FF)) << wp.uint32(8))
    return (x >> wp.uint32(16)) | (x << wp.uint32(16))


@wp.func
def nested_uniform_scramble(x: wp.uint32, seed: wp.uint32) -> wp.uint32:
    x = reverse_bits(x)
    x = x + seed  # Laine-Karras style permutation, Burley's constants
    x = x ^ (x * wp.uint32(0x6C50B47C))
    x = x ^ (x * wp.uint32(0xB82F1E52))
    x = x ^ (x * wp.uint32(0xC7AFE638))
    x = x ^ (x * wp.uint32(0x8D22F6E6))
    return reverse_bits(x)


@wp.func
def hash_combine(seed: wp.uint32, v: wp.uint32) -> wp.uint32:
    return seed ^ (v + (seed << wp.uint32(6)) + (seed >> wp.uint32(2)))


@wp.func
def hash_u32(x: wp.uint32) -> wp.uint32:
    x = x ^ (x >> wp.uint32(16))
    x = x * wp.uint32(0x7FEB352D)
    x = x ^ (x >> wp.uint32(15))
    x = x * wp.uint32(0x846CA68B)
    return x ^ (x >> wp.uint32(16))


@wp.func
def sobol_u32(index: wp.uint32, dim: int, dirs: wp.array(dtype=wp.uint32)) -> wp.uint32:
    r = wp.uint32(0)
    i = index
    b = int(0)
    while i != wp.uint32(0):
        if (i & wp.uint32(1)) != wp.uint32(0):
            r = r ^ dirs[dim * 32 + b]
        i = i >> wp.uint32(1)
        b += 1
    return r


@wp.func
def u32_to_unit(x: wp.uint32) -> float:
    return wp.min(float(x >> wp.uint32(8)) * (1.0 / 16777216.0), 0.99999994)


SOBOL_BLOCK = 16  # sample indices are shuffled within aligned blocks of this many points, per use


@wp.func
def permute_block(i: wp.uint32, mask: wp.uint32, p: wp.uint32) -> wp.uint32:
    """Kensler's hashed permutation of 0..mask (mask = 2^k - 1): a different shuffle for every p."""
    i = i ^ p
    i = i * wp.uint32(0xE170893D)
    i = i ^ (p >> wp.uint32(16))
    i = i ^ ((i & mask) >> wp.uint32(4))
    i = i ^ (p >> wp.uint32(8))
    i = i * wp.uint32(0x0929EB3F)
    i = i ^ (p >> wp.uint32(23))
    i = i ^ ((i & mask) >> wp.uint32(1))
    i = i * (wp.uint32(1) | (p >> wp.uint32(27)))
    i = i * wp.uint32(0x6935FA69)
    i = i ^ ((i & mask) >> wp.uint32(11))
    i = i * wp.uint32(0x74DCB303)
    i = i ^ ((i & mask) >> wp.uint32(2))
    i = i * wp.uint32(0x9E501CC3)
    i = i ^ ((i & mask) >> wp.uint32(2))
    i = i * wp.uint32(0xC860A3DF)
    i = i & mask
    i = i ^ (i >> wp.uint32(5))
    return (i + p) & mask


@wp.func
def sample4(index: int, seed: wp.uint32, dirs: wp.array(dtype=wp.uint32)) -> wp.vec4:
    """Four stratified numbers in [0, 1) for sample ``index`` of the sequence named ``seed`` (one pixel, one
    use): Sobol dimensions 0-3, Owen-scrambled per dimension, with the sample index shuffled by a random
    permutation inside each aligned block of SOBOL_BLOCK points (PBRT's padded Sobol, made progressive).

    N2a shuffled the index with a nested (Owen) scramble instead, as Burley 2020 and Cycles do. Two uses of
    one pixel then see the same Sobol point under two nested scrambles, so their first numbers are tied by
    a fixed bijection per pixel (always in the same half, or always in opposite halves, ...): estimators
    whose weight depends on the random numbers (hair) picked up a bias across bounces (+0.7% in a white
    furnace of 25 fibres). A plain permutation within a block keeps every block of 16 a (0, 4, 2)-net in
    dimensions 0 and 1, and pairs the uses at random."""
    ui = wp.uint32(index)
    blk = wp.uint32(SOBOL_BLOCK)
    b = ui / blk
    i = (b ^ (hash_u32(seed + wp.uint32(0x2545F491)) >> wp.uint32(8))) * blk + permute_block(ui % blk, blk - wp.uint32(1), hash_u32(seed ^ (b * wp.uint32(0x9E3779B9))))
    # each dimension's scramble seed is hashed on its own: N2a combined one seed with four constants
    # without hashing, so the lowest seed bits (which flip the top output bit) were shared, and every point
    # had u0 and u2 in the same half and u1 in the other one
    return wp.vec4(u32_to_unit(nested_uniform_scramble(sobol_u32(i, 0, dirs), hash_u32(seed ^ wp.uint32(0x9E3779B9)))),
                   u32_to_unit(nested_uniform_scramble(sobol_u32(i, 1, dirs), hash_u32(seed ^ wp.uint32(0x3C6EF372)))),
                   u32_to_unit(nested_uniform_scramble(sobol_u32(i, 2, dirs), hash_u32(seed ^ wp.uint32(0xDAA66D2B)))),
                   u32_to_unit(nested_uniform_scramble(sobol_u32(i, 3, dirs), hash_u32(seed ^ wp.uint32(0x78DDE6E4)))))


@wp.func
def stream_seed(pix: int, seed: int, use: int) -> wp.uint32:
    """The sequence for one pixel and one use: 0 camera, 1 + 2 * bounce lights, 2 + 2 * bounce BSDF."""
    return hash_u32(hash_combine(hash_u32(wp.uint32(pix) ^ hash_u32(wp.uint32(seed) + wp.uint32(0x51ED27))),
                                 wp.uint32(use)))


# Light passes (Blender's names): every contribution is also filed by where it came from. Bounce 0 is
# what the camera sees directly: emission -> Emit, sky -> Env. Light that reached the first surface
# straight from its source is direct, the rest indirect. A subsurface walk is not a bounce, so light
# entering skin straight from a lamp is direct, as in Cycles. Past the camera, light is split into
# diffuse, glossy and transmission by the first surface's BSDF, as Cycles does (light_passes.h): direct
# light there by each closure's share of the evaluated BSDF, everything later by the shares of the
# direction the path took (``wd``, ``wg``; transmission is what is left). PASS_* index ``passes``.
PASS_EMIT = 0
PASS_ENV = 1
PASS_DIFF_DIR = 2
PASS_DIFF_IND = 3
PASS_GLOSS_DIR = 4
PASS_GLOSS_IND = 5
PASS_TRANS_DIR = 6
PASS_TRANS_IND = 7
PASS_VOL_DIR = 8  # FR6: light scattered first in a volume (Cycles' VolumeDir / VolumeInd); deposits flag it by wd[0] < 0
PASS_VOL_IND = 9
N_LIGHT_PASSES = 10
LIGHT_PASS_NAMES = ("emit", "env", "diff_direct", "diff_indirect", "gloss_direct", "gloss_indirect",
                    "trans_direct", "trans_indirect", "volume_direct", "volume_indirect")
PASS_INDIRECT = PASS_DIFF_IND  # ``src`` for deposits that are always past the first surface


@wp.func
def snap(x: float) -> float:
    if x < 1.0e-4:  # float rounding of 1 - wd - wg, not light
        return 0.0
    return x


@wp.func
def split3(c: wp.vec3, wd: wp.vec3, wg: wp.vec3) -> wp.mat33:
    """Rows: the diffuse, glossy and transmission parts of ``c``. They add up to ``c`` exactly; the float
    rounding left over goes to the largest part, so a pass with no closure gets no stray light."""
    a = wp.vec3(snap(wd[0]), snap(wd[1]), snap(wd[2]))
    b = wp.vec3(snap(wg[0]), snap(wg[1]), snap(wg[2]))
    t = wp.vec3(1.0) - wd - wg
    t = wp.vec3(snap(t[0]), snap(t[1]), snap(t[2]))
    cd = wp.cw_mul(c, a)
    cg = wp.cw_mul(c, b)
    ct = wp.cw_mul(c, t)
    r = c - cd - cg - ct
    sa = a[0] + a[1] + a[2]
    sb = b[0] + b[1] + b[2]
    st = t[0] + t[1] + t[2]
    if sa >= sb and sa >= st:
        cd = cd + r
    elif sb >= st:
        cg = cg + r
    else:
        ct = ct + r
    return wp.mat33(cd[0], cd[1], cd[2], cg[0], cg[1], cg[2], ct[0], ct[1], ct[2])


@wp.func
def deposit(c: wp.vec3, bounce: int, src: int, group: int, wd: wp.vec3, wg: wp.vec3, pix: int, npix: int,
            passes: wp.array(dtype=wp.vec3), lg: wp.array(dtype=wp.vec3)):
    if npix == 0:  # passes off (Renderer(passes=False)): no extra memory traffic
        return
    if bounce == 0:
        passes[src * npix + pix] = passes[src * npix + pix] + c
    else:
        k = int(1)
        if bounce == 1:
            k = 0
        if wd[0] < -0.5:  # the path scattered first in a volume
            i = (PASS_VOL_DIR + k) * npix + pix
            passes[i] = passes[i] + c
            if group >= 0:
                lg[group * npix + pix] = lg[group * npix + pix] + c
            return
        sp = split3(c, wd, wg)
        i = (PASS_DIFF_DIR + k) * npix + pix
        passes[i] = passes[i] + sp[0]
        i = (PASS_GLOSS_DIR + k) * npix + pix
        passes[i] = passes[i] + sp[1]
        i = (PASS_TRANS_DIR + k) * npix + pix
        passes[i] = passes[i] + sp[2]
    if group >= 0:
        lg[group * npix + pix] = lg[group * npix + pix] + c


@wp.func
def v3(v: wp.vec4) -> wp.vec3:
    return wp.vec3(v[0], v[1], v[2])


def _make_render_kernel(HAIR: bool, SSS: bool, PASSES: bool, MAT: bool, CACHE: bool = False,
                        LAMPS: bool = True, VOLS: bool = False):
    """render_kernel specialised for one scene's features: code for hair, subsurface and render
    passes that the scene does not use is left out at compile time (wp.static), which keeps the
    kernel small enough for the GPU to keep more paths in flight."""
    SMOOTH = CACHE  # N7 smooth cache read at the camera's hit (cache.node_weights)
    VOL = VOLS and not CACHE  # FR6 volumes: film paths only (the cached viewport doesn't see them yet)
    @wp.kernel(module="unique", module_options={"enable_backward": False})
    def render_kernel(
        mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
        tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
        mat_albedo: wp.array(dtype=wp.vec3), mat_emit: wp.array(dtype=wp.vec3),
        light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
        gbvh: SplatTree, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
        g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
        mat_sss: wp.array(dtype=float), mat_sss_r: wp.array(dtype=wp.vec3), mat_sss_ior: wp.array(dtype=float),
        mat_sss_rough: wp.array(dtype=float), g_sss: wp.array(dtype=float), g_sss_r: wp.array(dtype=wp.vec3),
        g_sss_ior: float, g_sss_rough: float,
        mat_ska: wp.array(dtype=wp.vec4), mat_skb: wp.array(dtype=wp.vec3), g_ska: wp.array(dtype=wp.vec4),
        g_skb: wp.array(dtype=wp.vec3), skin_ta: wp.array(dtype=wp.vec3), skin_tb: wp.array(dtype=wp.vec3),
        env: wp.vec3, cam_pos: wp.vec3, cam_right: wp.vec3, cam_up: wp.vec3, cam_fwd: wp.vec3,
        tan_half: float, width: int, height: int, max_bounces: int, sample0: int, n_samples: int, seed: int,
        accum: wp.array(dtype=wp.vec3), passes: wp.array(dtype=wp.vec3), lg: wp.array(dtype=wp.vec3),
        mat_lg: wp.array(dtype=int), env_lg: int, use_passes: int, dirs: wp.array(dtype=wp.uint32),
        g_hair: wp.array(dtype=wp.vec4), g_hair2: wp.array(dtype=wp.vec3), hair_e: wp.array(dtype=float, ndim=3),
        mat_pidx: wp.array(dtype=int), g_mat: wp.array(dtype=int), pmats: wp.array(dtype=PMat),
        p_spec: wp.array(dtype=wp.vec3), p_coat: wp.array(dtype=wp.vec3), p_sheen: wp.array(dtype=wp.vec3),
        p_tab: wp.array(dtype=float), lamps: Lamps, cache: CacheData, gb: GBuf, clamp_ind: float,
        lod_spread: float,
    ):
        pix = wp.tid()
        px = pix % width
        py = pix // width
        npix = width * height * use_passes
        aspect = float(height) / float(width)
        total = wp.vec3(0.0)
        gb_done = int(1)
        if wp.static(CACHE):
            gb_done = 1 - gb.on
        for s in range(n_samples):
            rng = wp.rand_init(seed, (sample0 + s) * width * height + pix)
            si = sample0 + s
            cs = sample4(si, stream_seed(pix, seed, 0), dirs)
            sx = (float(px) + cs[0]) / float(width) * 2.0 - 1.0
            sy = 1.0 - (float(py) + cs[1]) / float(height) * 2.0
            d = wp.normalize(cam_fwd + cam_right * (sx * tan_half) + cam_up * (sy * tan_half * aspect))
            o = cam_pos
            beta = wp.vec3(1.0)
            pw_d = wp.vec3(1.0)  # light-pass split of the path (deposit): diffuse unless the first surface says
            pw_g = wp.vec3(0.0)
            radiance = wp.vec3(0.0)
            skip = int(-1)
            pdf_bsdf = float(0.0)
            n_prev = wp.vec3(0.0, 0.0, 1.0)
            peeled = int(0)
            # denoiser G-buffer (orrunrender.denoise): a miss unless something is hit below. Peeled splats
            # mix their albedo in by coverage; position and normal are those of the median-depth layer
            gb_pos = int(1 - gb_done)
            gb_a = wp.vec3(0.0)
            if gb_done == 0:
                gb.pos[pix] = cam_pos + d * 1.0e6
                gb.nrm[pix] = wp.vec3(0.0)
                gb.ins[pix] = -1
                gb.alb[pix] = wp.vec3(1.0)
            # N3d splat peeling: the camera ray composites the splats in front, nearest first, each with
            # its own coverage x its cached light, instead of picking one at random by opacity (the
            # coverage noise of translucent and soft-edged splats); it stops at the first splat the
            # cache can't shade (hair, subsurface, Principled), or once less than 1% gets through
            # FR5: the field's levels of detail (cached viewport frames only): the camera ray's footprint grows by
            # lod_spread (the pixel's angle) per unit distance; rays after the first hit keep its footprint, and the
            # level of a coarse field hit for that instance (field_trace_lod)
            lod = NO_LOD
            if wp.static(CACHE):
                if lod_spread > 0.0:
                    lod = wp.vec4(0.0, lod_spread, wp.randf(rng), -1.0)
            tpk = float(1.0)
            gb_px = wp.vec3(0.0)  # N10: coverage-weighted position of the peeled splats
            gb_pw = float(0.0)
            if wp.static(CACHE):
                pk = peel_splats(mesh, gbvh, o, d, skip, g_pos, g_rt, g_inv_s, g_op, g_surfel, lod)
                o0 = o
                for layer in range(pk.n):
                    gp = pk.g[layer]
                    if g_surfel[gp] == 3 or g_sss[gp] > 0.0 or g_skb[gp][2] > 0.0:
                        break
                    if wp.static(MAT):
                        if g_mat[gp] >= 0:
                            break
                    xp = o0 + pk.t[layer] * d
                    cp = cache_entry(cache, 2, gp, xp, d, wp.vec3(0.0, 0.0, 1.0), verts, tris, g_rt, g_surfel, -1, wp.vec3(0.0), wp.vec3(0.0))
                    if cp < 0:
                        break
                    if cache.cnt[cp] < 4.0:
                        break
                    ap = pk.a[layer]
                    if gb_done == 0:
                        gb_a += g_albedo[gp] * (tpk * ap)
                        gb_px += xp * (tpk * ap)
                        gb_pw += tpk * ap
                        if gb_pos == 1 and tpk * (1.0 - ap) < 0.5:
                            gnp = gaussian_normal(xp, g_pos[gp], g_rt[gp], g_inv_s[gp], g_surfel[gp], d)
                            if wp.dot(gnp, d) > 0.0:
                                gnp = -gnp
                            gb.pos[pix] = xp
                            gb.nrm[pix] = gnp
                            gb_pos = 0
                    cep = cache.e[cp]
                    if wp.static(SMOOTH):  # N8: smooth read over the neighbouring surfels
                        if cache.g_k > 0:
                            cep = splat_smooth_e(cache, gp, cp, xp, d, g_pos, g_rt, g_inv_s)
                    c = wp.cw_mul(g_albedo[gp], cep) * (tpk * ap / PI)
                    radiance += c
                    if wp.static(PASSES):
                        deposit(c, 1, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                    tpk = tpk * (1.0 - ap)
                    o = xp
                    skip = gp
                    if tpk < 0.01:
                        peeled = 1
                        break
                beta = beta * tpk
                if gb_done == 0 and peeled == 1:
                    gb.alb[pix] = gb_a / wp.max(1.0 - tpk, 1.0e-6)
                    gb_done = 1
            vcol = wp.vec4(0.0)
            vk = wp.vec4(0.0)
            if wp.static(VOL):
                vcol = vol_col4(gbvh.vol, wp.vec4(0.0), 0)
                vk = vol_k4(gbvh.vol, wp.vec4(0.0), 0)
            rad_d = wp.vec3(0.0)  # FR4 firefly clamp: the light found by the end of the first hit (never clamped)
            got_ind = int(0)
            for bounce in range(max_bounces + 2):
                if peeled == 1:
                    break
                if wp.static(CACHE):
                    if bounce == 1:
                        rad_d = radiance
                        got_ind = 1
                h = trace_lod(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0, lod)
                if wp.static(CACHE):
                    if lod[1] > 0.0 or lod[0] > 0.0:
                        if h.kind != 0:
                            self_lv = float(-1.0)
                            if h.kind == 3:
                                self_lv = float(h.prim * 64 + h.fl)
                            lod = wp.vec4(lod[0] + lod[1] * h.t, 0.0, lod[2], self_lv)
                ul = sample4(si, stream_seed(pix, seed, 1 + 2 * bounce), dirs)  # light point (dims 0-1, the stratified pair), light pick
                ub = sample4(si, stream_seed(pix, seed, 2 + 2 * bounce), dirs)  # BSDF direction (2), subsurface choice
                vev = VolEvent()
                vev.kind = 0
                vt = float(0.0)
                if wp.static(LAMPS):
                    if lamps.n > 0 and bounce > 0:  # lamp meshes add their light where a ray crosses one; not to camera rays (Cycles)
                        tl = float(1.0e30)
                        if h.kind != 0:
                            tl = h.t
                        lq = wp.mesh_query_ray(lamps.mesh, o, d, tl)
                        if lq.result and wp.dot(lq.normal, d) < 0.0:
                            if wp.static(VOL):  # FR6: the medium in front of the lamp first
                                vev = vol_run(gbvh.vol, o, d, 0.0, lq.t, vcol, vk, wp.vec4(0.0), 0, 0, wp.randi(rng), wp.vec4(beta[0], beta[1], beta[2], beta[1]))
                                vt = lq.t
                                beta = v3(vev.beta)
                                if wp.static(PASSES):
                                    deposit(v3(vev.le), bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                                radiance += v3(vev.le)
                            lp = lq.face + lamps.base
                            lm = tri_mat[lp]
                            c = wp.cw_mul(beta, mat_emit[lm]) * spot_factor(lamps, lm, o)
                            if vev.kind != 0:
                                c = c * 0.0
                            if bounce > 0:
                                cos_l = wp.abs(wp.dot(lq.normal, d))
                                pdf_l = (1.0 - lamps.p_sun * float(lamps.sun_on)) * light_pmf(o, n_prev, lp, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[lp] * lq.t * lq.t / wp.max(cos_l, 1.0e-8)
                                c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l))
                            radiance += c
                            if wp.static(PASSES):
                                deposit(c, bounce, PASS_EMIT, mat_lg[lm], pw_d, pw_g, pix, npix, passes, lg)
                if wp.static(VOL):
                    if vev.kind == 0:
                        tmx = float(1.0e30)
                        if h.kind != 0:
                            tmx = h.t
                        vev = vol_run(gbvh.vol, o, d, vt, tmx, vcol, vk, wp.vec4(0.0), 0, 0, wp.randi(rng), wp.vec4(beta[0], beta[1], beta[2], beta[1]))
                        beta = v3(vev.beta)
                        if wp.static(PASSES):
                            deposit(v3(vev.le), bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                        radiance += v3(vev.le)
                    if vev.kind == 2:
                        break
                    if vev.kind == 1:  # FR6: scattered in the medium: light sampling with the phase function, then a new direction
                        if bounce == max_bounces + 1:
                            break
                        xs = o + vev.t * d
                        if bounce == 0:  # its light goes to the volume passes (deposit)
                            pw_d = wp.vec3(-1.0)
                            pw_g = wp.vec3(0.0)
                        if n_lights > 0 or lamps.sun_on != 0:
                            ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, xs, xs, wp.vec3(0.0), wp.vec3(0.0), light_tri, lt, n_lights, verts, tris,
                                                 tri_area, tri_light_pmf, tri_mat, lamps)
                            if ls.pdf > 0.0:
                                tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1,
                                                   g_pos, g_rt, g_inv_s, g_op, g_surfel)
                                if tr > 0.0:
                                    ph = hg_eval(gbvh.vol.g, wp.dot(d, ls.wi))
                                    vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                    w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ph * ph)
                                    c = wp.cw_mul(wp.cw_mul(beta, v3(vtr)), lamp_le(ls, mat_emit, lamps)) * (ph * tr * w / ls.pdf)
                                    radiance += c
                                    if wp.static(PASSES):
                                        deposit(c, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                        nd = hg_sample(gbvh.vol.g, d, ub[0], ub[1])
                        pdf_bsdf = hg_eval(gbvh.vol.g, wp.dot(d, nd))
                        if bounce >= 3:
                            p = wp.min(wp.max(beta[0], wp.max(beta[1], beta[2])), 0.95)
                            if wp.randf(rng) >= p:
                                break
                            beta = beta / p
                        o = xs
                        d = nd
                        skip = int(-1)
                        n_prev = wp.vec3(0.0)
                        continue
                if h.kind == 0:
                    if wp.static(CACHE):
                        # N10: the sky seen through the faint edge of translucent splats (coverage under a
                        # half) keeps the splats' light, so it must move with them: their position, not
                        # the sky's (the denoiser's history dragged a splat sheet's soft edge 20 px across
                        # the sky as the camera turned: the hybrid scene's worst frame)
                        if gb_done == 0 and gb_pw > 0.0:
                            gb.pos[pix] = gb_px / gb_pw
                    c = wp.cw_mul(beta, env)
                    radiance += c
                    if wp.static(PASSES):
                        deposit(c, bounce, PASS_ENV, env_lg, pw_d, pw_g, pix, npix, passes, lg)
                    if wp.static(LAMPS):
                        if lamps.sun_on != 0 and bounce > 0 and wp.dot(d, lamps.sun_dir) >= lamps.sun_cos:
                            c = wp.cw_mul(beta, lamps.sun_rgb) * sun_mis(bounce, pdf_bsdf, lamps)
                            radiance += c
                            if wp.static(PASSES):
                                deposit(c, bounce, PASS_EMIT, lamps.sun_lg, pw_d, pw_g, pix, npix, passes, lg)
                    break
                x = o + h.t * d
                albedo = wp.vec3(0.0)
                fs = FieldShade()
                fs.ok = 0
                if h.kind != 2:
                    m = hit_mat(h, tri_mat, gbvh.fld)
                    le = mat_emit[m]
                    if wp.length_sq(le) > 0.0:
                        c = wp.cw_mul(beta, le)
                        if bounce > 0:
                            cos_l = wp.abs(wp.dot(h.normal, d))
                            pdf_l = (1.0 - lamps.p_sun * float(lamps.sun_on)) * light_pmf(o, n_prev, h.prim, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
                            c = c * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l))
                        radiance += c
                        if wp.static(PASSES):
                            deposit(c, bounce, PASS_EMIT, mat_lg[m], pw_d, pw_g, pix, npix, passes, lg)
                    albedo = mat_albedo[m]
                    if h.kind == 3:  # FR2: the field's tiles
                        fs = field_shade(gbvh.fld, h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                        albedo = shade_colour(gbvh.fld, fs, albedo)
                else:
                    albedo = g_albedo[h.prim]
                if bounce == max_bounces + 1:
                    break
                n = h.normal
                if h.kind == 2:
                    n = gaussian_normal(x, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], d)
                if wp.dot(n, d) > 0.0:
                    n = -n
                ng = n  # the geometric normal toward the ray: new rays start on its side
                if h.kind == 3:  # FR3: leave on the side of the surface hit; shade with the smooth or tile normal
                    fnr = field_normals(h.fg, h.normal, fs, d)
                    ng = fnr.ng
                    n = fnr.n
                if wp.static(CACHE):
                    if gb_done == 0:
                        if gb_pos == 1:
                            gb.pos[pix] = x
                            gb.nrm[pix] = n
                            if h.kind == 3:
                                gb.ins[pix] = h.prim
                                if h.ftet >= 0:  # FR9: a posed body moves point by point
                                    gb.ins[pix] = SHELL_PIX
                                    gb.prv[pix] = shell_moved(gbvh.fld, h.ftet, x, 1)
                        ga = albedo
                        if h.kind == 1:
                            if wp.length_sq(mat_emit[tri_mat[h.prim]]) > 0.0:
                                ga = wp.vec3(1.0)  # lamps keep their light: nothing to divide out, and no
                                if gb_pos == 1:  # normal, so the filter leaves them alone like the sky
                                    gb.nrm[pix] = wp.vec3(0.0)
                        gb.alb[pix] = gb_a + ga * tpk
                        gb_done = 1
                cur_skip = int(-1)
                origin = x + ng * RAY_EPS
                if h.kind == 2:
                    cur_skip = h.prim
                    origin = x
                # N3 glued cache: past the first hit, a diffuse surface gives its cached light and the path ends
                if wp.static(CACHE):
                    if bounce >= 1:
                        ce = cache_entry(cache, h.kind, h.prim, x, d, hit_ng(h), verts, tris, g_rt, g_surfel, h.fb, h.fp, h.fn)
                        dif = albedo
                        if wp.static(MAT):
                            cpid = int(-1)
                            if h.kind != 2:
                                cpid = mat_pidx[hit_mat(h, tri_mat, gbvh.fld)]
                            elif g_mat[h.prim] >= 0:
                                cpid = mat_pidx[g_mat[h.prim]]
                            if cpid >= 0:
                                cpm = pmats[cpid]
                                crough = cpm.roughness
                                cmetal = cpm.metallic
                                if fs.ok == 1:  # FR4: a field hit's roughmetal tiles decide, not the material's values
                                    crm = shade_roughmetal(gbvh.fld, fs, cpm.roughness, cpm.metallic)
                                    crough = crm[0]
                                    cmetal = crm[1]
                                if cmetal > 0.5 or cpm.transmission > 0.5 or crough < 0.4:
                                    ce = -1
                                dif = albedo * (1.0 - cmetal)
                        if ce >= 0:
                            c = wp.cw_mul(wp.cw_mul(beta, dif), cache.e[ce]) * (1.0 / PI)
                            radiance += c
                            if wp.static(PASSES):
                                deposit(c, 2, PASS_INDIRECT, -1, pw_d, pw_g, pix, npix, passes, lg)
                            break
                # hair capsule: Huang 2022 near-field microfacet hair (orrunrender.hair), pdf 1 for MIS as Cycles
                if wp.static(HAIR):
                    if h.kind == 2:
                        if g_surfel[h.prim] == 3:
                            rtm = g_rt[h.prim]
                            cov = float(1.0e9)
                            if bounce == 0:  # camera rays see a pixel's width of the fibre; later bounces use far field
                                cov = h.t * tan_half / float(width) / g_inv_s[h.prim][1]
                            hp = g_hair[h.prim]
                            hq = g_hair2[h.prim]
                            sig_h = wp.vec4(hp[0], hp[1], hp[2], hp[0])
                            fr = hair_frame(wp.vec3(rtm[0, 0], rtm[0, 1], rtm[0, 2]), n, -d, cov, sig_h, hp[3], hq[2])
                            if bounce == 0:  # hair is a glossy closure in Cycles' passes
                                pw_g = pw_d
                                pw_d = pw_d * 0.0
                            if n_lights > 0 or lamps.sun_on != 0:
                                ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, origin, wp.vec3(0.0), wp.vec3(0.0), light_tri, lt, n_lights, verts, tris,
                                                     tri_area, tri_light_pmf, tri_mat, lamps)
                                if ls.pdf > 0.0:
                                    tr = transmittance_lod(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                                       g_pos, g_rt, g_inv_s, g_op, g_surfel, lod)
                                    if tr > 0.0:
                                        fv = hair_eval(fr, ls.wi, hair_e, wp.randi(rng))
                                        w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + 1.0)
                                        vtr = wp.vec4(1.0)
                                        if wp.static(VOL):
                                            vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                        c = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, v3(vtr)), wp.vec3(fv[0], fv[1], fv[2])), lamp_le(ls, mat_emit, lamps)) * (tr * w / ls.pdf)
                                        radiance += c
                                        deposit(c, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                            hs = hair_sample(fr, ub, hair_e, wp.randi(rng))
                            if hs.ok == 0:
                                break
                            beta = wp.cw_mul(beta, wp.vec3(hs.w[0], hs.w[1], hs.w[2]))
                            pdf_bsdf = 1.0
                            if bounce >= 3:
                                p = wp.min(wp.max(beta[0], wp.max(beta[1], beta[2])), 0.95)
                                if wp.randf(rng) >= p:
                                    break
                                beta = beta / p
                            o = origin
                            d = hs.wo
                            skip = cur_skip
                            n_prev = wp.vec3(0.0)
                            continue
                # Principled BSDF v2 (orrunrender.principled): NEE over every closure, then one closure is
                # sampled; picking the subsurface closure hands over to the random walk below
                force_sss = int(0)
                walked = int(0)
                if wp.static(MAT):
                    pid = int(-1)
                    sssw = float(0.0)
                    if h.kind != 2:
                        pid = mat_pidx[hit_mat(h, tri_mat, gbvh.fld)]
                        sssw = mat_sss[hit_mat(h, tri_mat, gbvh.fld)]
                    else:
                        gm = g_mat[h.prim]
                        if gm >= 0 and g_surfel[h.prim] != 3:
                            pid = mat_pidx[gm]
                            sssw = g_sss[h.prim]
                    if pid >= 0:
                        pm = pmats[pid]
                        if fs.ok == 1:
                            rmv = shade_roughmetal(gbvh.fld, fs, pm.roughness, pm.metallic)
                            pm.roughness = rmv[0]
                            pm.metallic = rmv[1]
                        back = int(0)
                        if h.kind != 2:
                            if wp.dot(h.normal, d) > 0.0:
                                back = 1
                        cl = closures_setup(pm, rgb4(albedo), rgb4(p_spec[pid]), rgb4(p_coat[pid]), rgb4(p_sheen[pid]), sssw,
                                            n, -d, back, p_tab)
                        n_pick = n
                        if pm.transmission > 0.0:
                            n_pick = wp.vec3(0.0)
                        if n_lights > 0 or lamps.sun_on != 0:
                            n_side = wp.vec3(0.0)
                            if h.kind != 2:
                                n_side = ng  # the shadow ray's side: the geometric one (normal tiles bend n)
                            ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, x - ng * RAY_EPS, n_side, n_pick, light_tri, lt, n_lights, verts, tris,
                                                 tri_area, tri_light_pmf, tri_mat, lamps)
                            if ls.pdf > 0.0:
                                ev = closures_eval(cl, ls.wi)
                                if ev.f[0] + ev.f[1] + ev.f[2] + ev.f[3] > 0.0:
                                    tr = transmittance_lod(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                                       g_pos, g_rt, g_inv_s, g_op, g_surfel, lod)
                                    if tr > 0.0:
                                        w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ev.pdf * ev.pdf)
                                        vtr = wp.vec4(1.0)
                                        if wp.static(VOL):
                                            vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                        c = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, v3(vtr)), wp.vec3(ev.f[0], ev.f[1], ev.f[2])), lamp_le(ls, mat_emit, lamps)) * (tr * w / ls.pdf)
                                        radiance += c
                                        if wp.static(PASSES):
                                            pnd = pw_d  # at the first surface: each closure's share of this light (Cycles' BsdfEval split)
                                            png = pw_g
                                            if bounce == 0:
                                                pnd = v3(safe_div4(ev.f_d, ev.f))
                                                png = v3(safe_div4(ev.f_g, ev.f))
                                            deposit(c, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pnd, png, pix, npix, passes, lg)
                        bs = closures_sample(cl, ub)
                        if bs.ok == 0:
                            break
                        if fs.ok == 1:
                            if bs.refract == 0 and bs.sss == 0 and wp.dot(bs.wo, ng) <= 0.0:
                                break  # a lobe around a tile-bent normal went under the surface: that share is lost
                            if gbvh.fld.ao == 1:  # occlusion tiles: less indirect light (glTF)
                                beta = beta * shade_occlusion(gbvh.fld, fs)
                        beta = wp.cw_mul(beta, wp.vec3(bs.w[0], bs.w[1], bs.w[2]))
                        if bounce == 0:
                            pw_d = v3(bs.pd)
                            pw_g = v3(bs.pg)
                        if bs.sss == 1:
                            force_sss = 1
                        else:
                            pdf_bsdf = bs.pdf
                            if bounce >= 3:
                                p = wp.min(wp.max(beta[0], wp.max(beta[1], beta[2])), 0.95)
                                if wp.randf(rng) >= p:
                                    break
                                beta = beta / p
                            o = origin
                            if bs.refract == 1 and h.kind != 2:
                                o = x - ng * RAY_EPS
                            d = bs.wo
                            skip = cur_skip
                            n_prev = n_pick
                            continue
                # subsurface: walk inside, then leave through a diffuse exit (weight 1; colour comes from the walk)
                sss_w = float(0.0)
                rad = wp.vec3(1.0)
                ior = float(1.4)
                rough = float(1.0)
                ska = wp.vec4(0.0)
                skb = wp.vec3(0.0)
                if h.kind != 2:
                    mi = hit_mat(h, tri_mat, gbvh.fld)
                    sss_w = mat_sss[mi]
                    rad = mat_sss_r[mi]
                    ior = mat_sss_ior[mi]
                    rough = mat_sss_rough[mi]
                    ska = mat_ska[mi]
                    skb = mat_skb[mi]
                    if h.kind == 3 and skb[2] > 0.0:  # FR6: per-surface skin from the store's skin tiles
                        ska = shade_skin_a(gbvh.fld, fs, ska)
                        skb = shade_skin_b(gbvh.fld, fs, skb)
                else:
                    sss_w = g_sss[h.prim]
                    rad = g_sss_r[h.prim]
                    ior = g_sss_ior
                    rough = g_sss_rough
                    ska = g_ska[h.prim]
                    skb = g_skb[h.prim]
                if skb[2] > 0.0:
                    sss_w = 1.0
                if wp.static(SSS):
                    if sss_w > 0.0:
                        if ub[2] < sss_w or force_sss == 1:
                            # N3b: the cache knows what light leaves this bit of skin; no walk per pixel
                            if wp.static(CACHE):
                                cse = cache_entry(cache, h.kind, h.prim, x, d, hit_ng(h), verts, tris, g_rt, g_surfel, h.fb, h.fp, h.fn)
                                # (camera hits only: the entries learn the light leaving them toward the camera)
                                if cse >= 0 and cache.lcnt[cse] > 0.0 and bounce == 0:
                                    lv = cache.l[cse]
                                    if wp.static(SMOOTH):  # N7: the camera sees the smooth (node) read
                                        if bounce == 0 and h.kind == 1:
                                            nwl = node_weights(cache, h.prim, x, d, h.normal, verts, tris)
                                            l0 = cache.n_l[nwl.k0]
                                            l1 = cache.n_l[nwl.k1]
                                            l2 = cache.n_l[nwl.k2]
                                            if l0[0] >= 0.0 and l1[0] >= 0.0 and l2[0] >= 0.0:
                                                lv = l0 * nwl.w0 + l1 * nwl.w1 + l2 * nwl.w2
                                        if bounce == 0 and h.kind == 3 and cache.f_smooth == 1:  # FR4: skin exit light on facings
                                            frl = field_smooth(cache, gbvh.fld, h.prim, h.fb, h.fp, h.fn)
                                            if frl.lw > 0.0:
                                                lv = frl.l
                                    c = wp.cw_mul(beta, lv)
                                    radiance += c
                                    if wp.static(PASSES):
                                        deposit(c, bounce + 1, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                                    break
                            wo = sss_entry(n, -d, ior, rough, wp.randf(rng), wp.randf(rng))
                            if wp.length_sq(wo) == 0.0:
                                break
                            p_in = x - ng * RAY_EPS
                            skip_in = int(-1)
                            if h.kind == 2:
                                p_in = x
                                skip_in = h.prim
                            sig = wp.vec4(1.0 / rad[0], 1.0 / rad[1], 1.0 / rad[2], 1.0 / rad[0])
                            a4 = wp.vec4(vdh_alpha(albedo[0]), vdh_alpha(albedo[1]), vdh_alpha(albedo[2]), vdh_alpha(albedo[0]))
                            epi4 = wp.vec4(0.0)
                            if skb[2] > 0.0:  # biophysical skin, RGB preview: one wavelength per channel
                                c0 = skin_coef(SKIN_RGB_NM[0], ska, skb, skin_ta, skin_tb)
                                c1 = skin_coef(SKIN_RGB_NM[1], ska, skb, skin_ta, skin_tb)
                                c2 = skin_coef(SKIN_RGB_NM[2], ska, skb, skin_ta, skin_tb)
                                sig = wp.vec4(c0[1], c1[1], c2[1], c0[1])
                                a4 = wp.vec4(c0[2], c1[2], c2[2], c0[2])
                                epi4 = wp.vec4(c0[0], c1[0], c2[0], c0[0]) * skb[0]
                            t_in = exp4(-epi4 / wp.max(wp.abs(wp.dot(wo, n)), 0.2))
                            beta = wp.cw_mul(beta, wp.vec3(t_in[0], t_in[1], t_in[2]))
                            if h.kind == 1:  # start just under the surface: well inside one mean free path
                                p_in = x - n * wp.min(RAY_EPS, 0.01 / max4(sig))
                            if h.kind == 3:  # FR6: the field's inside is its negative distance; step under ng
                                p_in = x - ng * wp.min(RAY_EPS, 0.01 / max4(sig))
                            wk = sss_walk(mesh, gbvh, g_pos, g_rt, g_inv_s, g_op, g_surfel, p_in, n, wo, skip_in,
                                          sig, a4, wp.vec4(beta[0], beta[1], beta[2], 0.0), wp.randi(rng))
                            if wk.ok == 0:
                                break
                            t_out = exp4(-epi4 / wp.max(wp.abs(wp.dot(wk.d, wk.n)), 0.2))
                            beta = wp.vec3(wk.beta[0] * t_out[0], wk.beta[1] * t_out[1], wk.beta[2] * t_out[2])
                            x = wk.x
                            n = wk.n
                            ng = n
                            albedo = wp.vec3(1.0)
                            walked = 1
                            origin = x + n * RAY_EPS
                            cur_skip = int(-1)
                            if wk.kind == 2:
                                origin = x
                                cur_skip = wk.prim
                            # N3: where the walk comes out, the cache already holds the light falling there
                            if wp.static(CACHE):
                                ngx = n
                                if wk.kind == 1:
                                    ta = verts[tris[wk.prim, 0]]
                                    ngx = wp.normalize(wp.cross(verts[tris[wk.prim, 1]] - ta, verts[tris[wk.prim, 2]] - ta))
                                if wk.kind == 3:
                                    ngx = wk.fg
                                cx = cache_entry(cache, wk.kind, wk.prim, x, -n, ngx, verts, tris, g_rt, g_surfel, wk.fb, wk.fp, wk.fn)
                                if cx >= 0:
                                    c = wp.cw_mul(beta, cache.e[cx]) * (1.0 / PI)
                                    radiance += c
                                    if wp.static(PASSES):
                                        deposit(c, bounce + 1, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                                    break
                # N3c glued ratio estimator: at the camera's hit, direct light = the cache's shadowed/unshadowed
                # ratio for this spot x several unshadowed light samples (no shadow ray)
                ratio = float(-1.0)
                cei = wp.vec3(0.0)
                if wp.static(CACHE):
                    if bounce == 0 and walked == 0:
                        cr = cache_entry(cache, h.kind, h.prim, x, d, hit_ng(h), verts, tris, g_rt, g_surfel, h.fb, h.fp, h.fn)
                        if cr >= 0:
                            if cache.cnt[cr] >= 4.0:
                                ratio = 0.0  # no light has reached this spot yet: nothing to scale
                                if cache.su[cr] > 0.0:
                                    ratio = wp.min(cache.ss[cr] / cache.su[cr], 1.0)
                                cei = cache.ei[cr]
                                if wp.static(SMOOTH):
                                    # N7: a triangle's cells are read through its lattice nodes, linearly,
                                    # shared at the mesh's vertices: no flat cells or seams in view
                                    if h.kind == 1:
                                        nw = node_weights(cache, h.prim, x, d, h.normal, verts, tris)
                                        s0 = cache.n_su[nw.k0]
                                        s1 = cache.n_su[nw.k1]
                                        s2 = cache.n_su[nw.k2]
                                        if s0 >= 0.0 and s1 >= 0.0 and s2 >= 0.0:
                                            sun = s0 * nw.w0 + s1 * nw.w1 + s2 * nw.w2
                                            ssn = cache.n_ss[nw.k0] * nw.w0 + cache.n_ss[nw.k1] * nw.w1 + cache.n_ss[nw.k2] * nw.w2
                                            ratio = 0.0
                                            if sun > 0.0:
                                                ratio = wp.min(ssn / sun, 1.0)
                                            cei = cache.n_e[nw.k0] * nw.w0 + cache.n_e[nw.k1] * nw.w1 + cache.n_e[nw.k2] * nw.w2
                                    if h.kind == 3 and cache.f_smooth == 1:  # FR4: the facing entries around the hit, bilinear
                                        frd = field_smooth(cache, gbvh.fld, h.prim, h.fb, h.fp, h.fn)
                                        if frd.w > 0.0:
                                            ratio = 0.0
                                            if frd.su > 0.0:
                                                ratio = wp.min(frd.ss / frd.su, 1.0)
                                            cei = frd.ei
                    if ratio >= 0.0 and (n_lights > 0 or lamps.sun_on != 0):
                        cd_acc = wp.vec3(0.0)
                        for kk in range(RATIO_SAMPLES):
                            ulk = wp.vec4(wp.mod(ul[0] + float(kk) * 0.7548777, 1.0), wp.mod(ul[1] + float(kk) * 0.5698403, 1.0),
                                          wp.mod(ul[2] + float(kk) * 0.6180340, 1.0), ul[3])
                            lsk = wp.static(sample_lamp if LAMPS else sample_tri)(ulk, origin, origin, wp.vec3(0.0), n, light_tri, lt, n_lights, verts, tris,
                                                                                tri_area, tri_light_pmf, tri_mat, lamps)
                            cos_k = wp.dot(n, lsk.wi)
                            if lsk.pdf > 0.0 and cos_k > 0.0:
                                pdf_bk = cos_k / PI
                                wk2 = lsk.pdf * lsk.pdf / (lsk.pdf * lsk.pdf + pdf_bk * pdf_bk)
                                cd_acc += lamp_le(lsk, mat_emit, lamps) * (cos_k / PI * wk2 / lsk.pdf)
                        c = wp.cw_mul(wp.cw_mul(beta, albedo), cd_acc) * (ratio / float(RATIO_SAMPLES))
                        radiance += c
                        if wp.static(PASSES):
                            deposit(c, bounce + 1, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                    if ratio >= 0.0:  # and the cached indirect light here: the path ends at the camera's hit
                        c = wp.cw_mul(wp.cw_mul(beta, albedo), cei) * (1.0 / PI)
                        radiance += c
                        if wp.static(PASSES):
                            deposit(c, 2, PASS_INDIRECT, -1, pw_d, pw_g, pix, npix, passes, lg)
                        break
                # next-event estimation on an emissive triangle
                if (n_lights > 0 or lamps.sun_on != 0) and ratio < 0.0:
                    ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, origin, wp.vec3(0.0), n, light_tri, lt, n_lights, verts, tris,
                                         tri_area, tri_light_pmf, tri_mat, lamps)
                    cos_x = wp.dot(n, ls.wi)
                    if ls.pdf > 0.0 and cos_x > 0.0:
                        tr = transmittance_lod(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                           g_pos, g_rt, g_inv_s, g_op, g_surfel, lod)
                        if tr > 0.0:
                            pdf_b = cos_x / PI
                            w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b)
                            vtr = wp.vec4(1.0)
                            if wp.static(VOL):
                                vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                            c = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, v3(vtr)), albedo), lamp_le(ls, mat_emit, lamps)) * (cos_x / PI * tr * w / ls.pdf)
                            radiance += c
                            if wp.static(PASSES):
                                deposit(c, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                # cosine-sampled diffuse bounce (f cos / pdf = albedo)
                nd = onb_cosine(n, ub[0], ub[1])
                if wp.dot(nd, ng) <= 0.0:  # a normal tile bent the lobe under the surface: that share is lost
                    break
                pdf_bsdf = wp.max(wp.dot(n, nd), 1.0e-8) / PI
                beta = wp.cw_mul(beta, albedo)
                if fs.ok == 1 and gbvh.fld.ao == 1:
                    beta = beta * shade_occlusion(gbvh.fld, fs)
                if bounce >= 3:
                    p = wp.min(wp.max(beta[0], wp.max(beta[1], beta[2])), 0.95)
                    if wp.randf(rng) >= p:
                        break
                    beta = beta / p
                o = origin
                d = nd
                skip = cur_skip
                n_prev = n
            if wp.static(CACHE):
                # FR4 (FR2 judges): the viewport's firefly clamp. Light found past the first hit (glossy bounces that
                # trace on, young entries, paths past a mirror) is cut to clamp_ind in luminance, as Cycles' "Clamp
                # Indirect": a rare bright path is one white pixel for many frames in a 1-spp image and the denoiser
                # smears it. Only the cached viewport frame (and so the denoiser's input) is clamped; film renders and
                # render_unbiased use the plain kernel and stay unbiased.
                # (not with render passes: they are deposited unclamped above and must add up to the image)
                if got_ind == 1 and clamp_ind > 0.0 and use_passes == 0:
                    ind = radiance - rad_d
                    li = 0.2126 * ind[0] + 0.7152 * ind[1] + 0.0722 * ind[2]
                    if li > clamp_ind:
                        radiance = rad_d + ind * (clamp_ind / li)
            total += radiance
            gb_done = 1  # one G-buffer sample per pixel: the frame's first
        accum[pix] = accum[pix] + total
    return render_kernel



# ------------------------------------------------------------------ spectral (R2)

@wp.func
def table_lookup(tab: wp.array(dtype=float), lam: float) -> float:
    x = wp.clamp(lam - 360.0, 0.0, 469.999)
    i = int(x)
    f = x - float(i)
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@wp.func
def table_lookup3(tab: wp.array(dtype=wp.vec3), lam: float) -> wp.vec3:
    x = wp.clamp(lam - 360.0, 0.0, 469.999)
    i = int(x)
    f = x - float(i)
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@wp.func
def sigmoid_poly(c: wp.vec3, lam: float) -> float:
    if c[2] > 1.0e5:
        return 1.0
    if c[2] < -1.0e5:
        return 0.0
    t = (lam - 360.0) / 470.0
    x = (c[0] * t + c[1]) * t + c[2]
    return 0.5 + x / (2.0 * wp.sqrt(1.0 + x * x))


@wp.func
def refl4(c: wp.vec3, lam: wp.vec4) -> wp.vec4:
    return wp.vec4(sigmoid_poly(c, lam[0]), sigmoid_poly(c, lam[1]), sigmoid_poly(c, lam[2]), sigmoid_poly(c, lam[3]))


@wp.func
def field_refl4(fld: FieldTree, fs: FieldShade, lam: wp.vec4) -> wp.vec4:
    """FR2: a field hit's reflectance at four wavelengths: the spectra of the colour texels it reads, blended with
    the bilinear (and facing) weights, so the blend is a real spectrum whose colour is the RGB read's."""
    tx = colour_texels(fld, fs)
    out = wp.vec4(0.0)
    lin = wp.vec3(0.0)
    for k in range(4):
        if tx.w0[k] > 0.0:
            out += refl4(fld.tex_coef[tx.i0[k]], lam) * tx.w0[k]
            lin += texel_linear(fld, tx.i0[k]) * tx.w0[k]
        if tx.w1[k] > 0.0:
            out += refl4(fld.tex_coef[tx.i1[k]], lam) * tx.w1[k]
            lin += texel_linear(fld, tx.i1[k]) * tx.w1[k]
    # The tiles are fitted for a bilinear read in sRGB, which the RGB path does; blending the texels' spectra is
    # a read in linear light (3.7 dB worse on the FR2 bench). Add the difference as three smooth basis spectra
    # (the uplifted primaries), so the spectrum's colour is the RGB read's.
    dc = fld.sp_minv * (shade_colour(fld, fs, wp.vec3(0.0)) - lin)
    out += refl4(fld.sp_basis[0], lam) * dc[0] + refl4(fld.sp_basis[1], lam) * dc[1] + refl4(fld.sp_basis[2], lam) * dc[2]
    return wp.vec4(wp.clamp(out[0], 0.0, 1.0), wp.clamp(out[1], 0.0, 1.0), wp.clamp(out[2], 0.0, 1.0),
                   wp.clamp(out[3], 0.0, 1.0))


@wp.func
def planck(lam_nm: float, temp: float) -> float:
    lam = lam_nm * 1.0e-9
    # 2 h c^2 = 1.19104e-16, h c / k = 1.438777e-2
    return 1.19104e-16 / (lam * lam * lam * lam * lam) / (wp.exp(1.438777e-2 / (lam * temp)) - 1.0)


@wp.func
def emit1(kind: int, c: wp.vec3, k: float, temp: float, lam: float, d65: wp.array(dtype=float)) -> float:
    if kind == 1:
        return k * sigmoid_poly(c, lam) * table_lookup(d65, lam)  # k includes the D65 normalisation
    if kind == 2:
        return k * planck(lam, temp)  # k includes the blackbody normalisation
    return 0.0


@wp.func
def emit4(kind: int, c: wp.vec3, k: float, temp: float, lam: wp.vec4, d65: wp.array(dtype=float)) -> wp.vec4:
    return wp.vec4(emit1(kind, c, k, temp, lam[0], d65), emit1(kind, c, k, temp, lam[1], d65),
                   emit1(kind, c, k, temp, lam[2], d65), emit1(kind, c, k, temp, lam[3], d65))


@wp.func
def lamp_le4(ls: LampSample, mat_ekind: wp.array(dtype=int), mat_ec: wp.array(dtype=wp.vec3),
             mat_ek: wp.array(dtype=float), mat_et: wp.array(dtype=float), lamps: Lamps, lam: wp.vec4,
             d65: wp.array(dtype=float)) -> wp.vec4:
    if ls.m < 0:
        return emit4(lamps.sun_kind, lamps.sun_c, lamps.sun_k, 0.0, lam, d65)
    m = ls.m
    return emit4(mat_ekind[m], mat_ec[m], mat_ek[m], mat_et[m], lam, d65) * ls.f


@wp.func
def xyz_of(c: wp.vec4, lam: wp.vec4, cmf: wp.array(dtype=wp.vec3)) -> wp.vec3:
    """XYZ estimate of one hero-wavelength sample: mean over the four of L * cmf / pdf (pdf = 1/470 nm)."""
    xyz = wp.vec3(0.0)
    for k in range(4):
        xyz += table_lookup3(cmf, lam[k]) * c[k]
    return xyz * (470.0 / 4.0)


@wp.func
def deposit4(c: wp.vec4, lam: wp.vec4, cmf: wp.array(dtype=wp.vec3), bounce: int, src: int, group: int,
             wd: wp.vec4, wg: wp.vec4, pix: int, npix: int, passes: wp.array(dtype=wp.vec3),
             lg: wp.array(dtype=wp.vec3)):
    """``deposit`` for the spectral kernel: the diffuse / glossy / transmission split is per wavelength, so
    each part goes to XYZ on its own."""
    if npix == 0:
        return
    if bounce == 0:
        passes[src * npix + pix] = passes[src * npix + pix] + xyz_of(c, lam, cmf)
    else:
        k = int(1)
        if bounce == 1:
            k = 0
        if wd[0] < -0.5:  # the path scattered first in a volume
            i = (PASS_VOL_DIR + k) * npix + pix
            passes[i] = passes[i] + xyz_of(c, lam, cmf)
            if group >= 0:
                lg[group * npix + pix] = lg[group * npix + pix] + xyz_of(c, lam, cmf)
            return
        # split per wavelength (rounding as split3), then to XYZ; the transmission part is what is left
        # of the whole sample's XYZ so the three still add up to it
        a = wp.vec4(snap(wd[0]), snap(wd[1]), snap(wd[2]), snap(wd[3]))
        b = wp.vec4(snap(wg[0]), snap(wg[1]), snap(wg[2]), snap(wg[3]))
        t = wp.vec4(1.0) - wd - wg
        xd = xyz_of(wp.cw_mul(c, a), lam, cmf)
        xg = xyz_of(wp.cw_mul(c, b), lam, cmf)
        xa = xyz_of(c, lam, cmf)
        xt = xa - xd - xg
        if snap(t[0]) + snap(t[1]) + snap(t[2]) + snap(t[3]) == 0.0:
            if b[0] + b[1] + b[2] + b[3] > a[0] + a[1] + a[2] + a[3]:
                xg = xa - xd
            else:
                xd = xa - xg
            xt = wp.vec3(0.0)
        i = (PASS_DIFF_DIR + k) * npix + pix
        passes[i] = passes[i] + xd
        i = (PASS_GLOSS_DIR + k) * npix + pix
        passes[i] = passes[i] + xg
        i = (PASS_TRANS_DIR + k) * npix + pix
        passes[i] = passes[i] + xt
    if group >= 0:
        lg[group * npix + pix] = lg[group * npix + pix] + xyz_of(c, lam, cmf)


EU_A, EU_K = hair_mod.EU_LAW
PH_A, PH_K = hair_mod.PHEO_LAW


@wp.func
def hair_pigment4(lam: wp.vec4, a: float, k: float) -> wp.vec4:
    """A melanin's absorption per unit fibre radius at four wavelengths (power law through Cycles' RGB)."""
    return wp.vec4(a * wp.pow(lam[0] / 560.0, -k), a * wp.pow(lam[1] / 560.0, -k), a * wp.pow(lam[2] / 560.0, -k),
                   a * wp.pow(lam[3] / 560.0, -k))


def _make_render_spectral_kernel(HAIR: bool, SSS: bool, PASSES: bool, MAT: bool, LAMPS: bool = True,
                                 VOL: bool = False):
    """render_spectral_kernel specialised for one scene's features: code for hair, subsurface and render
    passes that the scene does not use is left out at compile time (wp.static), which keeps the
    kernel small enough for the GPU to keep more paths in flight."""
    @wp.kernel(module="unique", module_options={"enable_backward": False})
    def render_spectral_kernel(
        mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
        tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
        mat_refl: wp.array(dtype=wp.vec3), mat_ekind: wp.array(dtype=int), mat_ec: wp.array(dtype=wp.vec3),
        mat_ek: wp.array(dtype=float), mat_et: wp.array(dtype=float),
        light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
        gbvh: SplatTree, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
        g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_refl: wp.array(dtype=wp.vec3),
        mat_sss: wp.array(dtype=float), mat_sss_rc: wp.array(dtype=wp.vec3), mat_sss_rk: wp.array(dtype=float),
        mat_sss_ior: wp.array(dtype=float), mat_sss_rough: wp.array(dtype=float),
        g_sss: wp.array(dtype=float), g_sss_rc: wp.array(dtype=wp.vec3), g_sss_rk: wp.array(dtype=float),
        g_sss_ior: float, g_sss_rough: float,
        mat_ska: wp.array(dtype=wp.vec4), mat_skb: wp.array(dtype=wp.vec3), g_ska: wp.array(dtype=wp.vec4),
        g_skb: wp.array(dtype=wp.vec3), skin_ta: wp.array(dtype=wp.vec3), skin_tb: wp.array(dtype=wp.vec3),
        env_kind: int, env_c: wp.vec3, env_k: float, d65: wp.array(dtype=float), cmf: wp.array(dtype=wp.vec3),
        cam_pos: wp.vec3, cam_right: wp.vec3, cam_up: wp.vec3, cam_fwd: wp.vec3,
        tan_half: float, width: int, height: int, max_bounces: int, sample0: int, n_samples: int, seed: int,
        accum: wp.array(dtype=wp.vec3), passes: wp.array(dtype=wp.vec3), lg: wp.array(dtype=wp.vec3),
        mat_lg: wp.array(dtype=int), env_lg: int, use_passes: int, dirs: wp.array(dtype=wp.uint32),
        g_hair: wp.array(dtype=wp.vec4), g_hair2: wp.array(dtype=wp.vec3), hair_e: wp.array(dtype=float, ndim=3),
        mat_pidx: wp.array(dtype=int), g_mat: wp.array(dtype=int), pmats: wp.array(dtype=PMat),
        p_spec: wp.array(dtype=wp.vec3), p_coat: wp.array(dtype=wp.vec3), p_sheen: wp.array(dtype=wp.vec3),
        p_tab: wp.array(dtype=float), lamps: Lamps,
    ):
        """Like render_kernel, but every path carries four wavelengths (hero-wavelength sampling) and the
        result is CIE XYZ."""
        pix = wp.tid()
        px = pix % width
        py = pix // width
        npix = width * height * use_passes
        aspect = float(height) / float(width)
        total = wp.vec3(0.0)
        for s in range(n_samples):
            rng = wp.rand_init(seed, (sample0 + s) * width * height + pix)
            si = sample0 + s
            cs = sample4(si, stream_seed(pix, seed, 0), dirs)
            sx = (float(px) + cs[0]) / float(width) * 2.0 - 1.0
            sy = 1.0 - (float(py) + cs[1]) / float(height) * 2.0
            u0 = cs[2]
            lam = wp.vec4(360.0 + 470.0 * u0, 360.0 + 470.0 * wp.mod(u0 + 0.25, 1.0),
                          360.0 + 470.0 * wp.mod(u0 + 0.5, 1.0), 360.0 + 470.0 * wp.mod(u0 + 0.75, 1.0))
            d = wp.normalize(cam_fwd + cam_right * (sx * tan_half) + cam_up * (sy * tan_half * aspect))
            o = cam_pos
            beta = wp.vec4(1.0)
            pw_d = wp.vec4(1.0)  # light-pass split of the path per wavelength (deposit4)
            pw_g = wp.vec4(0.0)
            radiance = wp.vec4(0.0)
            skip = int(-1)
            pdf_bsdf = float(0.0)
            n_prev = wp.vec3(0.0, 0.0, 1.0)
            vcol = wp.vec4(0.0)
            vk = wp.vec4(0.0)
            if wp.static(VOL):
                vcol = vol_col4(gbvh.vol, lam, 1)
                vk = vol_k4(gbvh.vol, lam, 1)
            for bounce in range(max_bounces + 2):
                h = trace(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0)
                ul = sample4(si, stream_seed(pix, seed, 1 + 2 * bounce), dirs)  # light point (dims 0-1, the stratified pair), light pick
                ub = sample4(si, stream_seed(pix, seed, 2 + 2 * bounce), dirs)  # BSDF direction (2), subsurface choice
                vev = VolEvent()
                vev.kind = 0
                vt = float(0.0)
                if wp.static(LAMPS):
                    if lamps.n > 0 and bounce > 0:  # (Cycles: lamps are not seen by camera rays) lamp meshes (see the RGB kernel)
                        tl = float(1.0e30)
                        if h.kind != 0:
                            tl = h.t
                        lq = wp.mesh_query_ray(lamps.mesh, o, d, tl)
                        if lq.result and wp.dot(lq.normal, d) < 0.0:
                            if wp.static(VOL):  # FR6: the medium in front of the lamp first
                                vev = vol_run(gbvh.vol, o, d, 0.0, lq.t, vcol, vk, lam, 1, 0, wp.randi(rng), beta)
                                vt = lq.t
                                beta = vev.beta
                                if wp.static(PASSES):
                                    deposit4(vev.le, lam, cmf, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                                radiance += vev.le
                            lp = lq.face + lamps.base
                            lm = tri_mat[lp]
                            c4 = wp.cw_mul(beta, emit4(mat_ekind[lm], mat_ec[lm], mat_ek[lm], mat_et[lm], lam, d65))
                            c4 = c4 * spot_factor(lamps, lm, o)
                            if vev.kind != 0:
                                c4 = c4 * 0.0
                            if bounce > 0:
                                cos_l = wp.abs(wp.dot(lq.normal, d))
                                pdf_l = (1.0 - lamps.p_sun * float(lamps.sun_on)) * light_pmf(o, n_prev, lp, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[lp] * lq.t * lq.t / wp.max(cos_l, 1.0e-8)
                                c4 = c4 * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l))
                            radiance += c4
                            if wp.static(PASSES):
                                deposit4(c4, lam, cmf, bounce, PASS_EMIT, mat_lg[lm], pw_d, pw_g, pix, npix, passes, lg)
                if wp.static(VOL):
                    if vev.kind == 0:
                        tmx = float(1.0e30)
                        if h.kind != 0:
                            tmx = h.t
                        vev = vol_run(gbvh.vol, o, d, vt, tmx, vcol, vk, lam, 1, 0, wp.randi(rng), beta)
                        beta = vev.beta
                        if wp.static(PASSES):
                            deposit4(vev.le, lam, cmf, bounce, PASS_EMIT, -1, pw_d, pw_g, pix, npix, passes, lg)
                        radiance += vev.le
                    if vev.kind == 2:
                        break
                    if vev.kind == 1:  # FR6: scattered in the medium: light sampling with the phase function, then a new direction
                        if bounce == max_bounces + 1:
                            break
                        xs = o + vev.t * d
                        if bounce == 0:  # its light goes to the volume passes (deposit4)
                            pw_d = wp.vec4(-1.0)
                            pw_g = wp.vec4(0.0)
                        if n_lights > 0 or lamps.sun_on != 0:
                            ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, xs, xs, wp.vec3(0.0), wp.vec3(0.0), light_tri, lt, n_lights, verts, tris,
                                                 tri_area, tri_light_pmf, tri_mat, lamps)
                            if ls.pdf > 0.0:
                                tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1,
                                                   g_pos, g_rt, g_inv_s, g_op, g_surfel)
                                if tr > 0.0:
                                    ph = hg_eval(gbvh.vol.g, wp.dot(d, ls.wi))
                                    vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                    w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ph * ph)
                                    c4 = wp.cw_mul(wp.cw_mul(beta, vtr), lamp_le4(ls, mat_ekind, mat_ec, mat_ek, mat_et, lamps, lam, d65)) * (ph * tr * w / ls.pdf)
                                    radiance += c4
                                    if wp.static(PASSES):
                                        deposit4(c4, lam, cmf, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                        nd = hg_sample(gbvh.vol.g, d, ub[0], ub[1])
                        pdf_bsdf = hg_eval(gbvh.vol.g, wp.dot(d, nd))
                        if bounce >= 3:
                            p = wp.min(wp.max(wp.max(beta[0], beta[1]), wp.max(beta[2], beta[3])), 0.95)
                            if wp.randf(rng) >= p:
                                break
                            beta = beta / p
                        o = xs
                        d = nd
                        skip = int(-1)
                        n_prev = wp.vec3(0.0)
                        continue
                if h.kind == 0:
                    c4 = wp.cw_mul(beta, emit4(env_kind, env_c, env_k, 0.0, lam, d65))
                    radiance += c4
                    if wp.static(PASSES):
                        deposit4(c4, lam, cmf, bounce, PASS_ENV, env_lg, pw_d, pw_g, pix, npix, passes, lg)
                    if wp.static(LAMPS):
                        if lamps.sun_on != 0 and bounce > 0 and wp.dot(d, lamps.sun_dir) >= lamps.sun_cos:
                            c4 = wp.cw_mul(beta, emit4(lamps.sun_kind, lamps.sun_c, lamps.sun_k, 0.0, lam, d65))
                            c4 = c4 * sun_mis(bounce, pdf_bsdf, lamps)
                            radiance += c4
                            if wp.static(PASSES):
                                deposit4(c4, lam, cmf, bounce, PASS_EMIT, lamps.sun_lg, pw_d, pw_g, pix, npix, passes, lg)
                    break
                x = o + h.t * d
                albedo = wp.vec4(0.0)
                fs = FieldShade()
                fs.ok = 0
                if h.kind != 2:
                    m = hit_mat(h, tri_mat, gbvh.fld)
                    if mat_ekind[m] != 0:
                        le = emit4(mat_ekind[m], mat_ec[m], mat_ek[m], mat_et[m], lam, d65)
                        c4 = wp.cw_mul(beta, le)
                        if bounce > 0:
                            cos_l = wp.abs(wp.dot(h.normal, d))
                            pdf_l = (1.0 - lamps.p_sun * float(lamps.sun_on)) * light_pmf(o, n_prev, h.prim, light_tri, lt, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
                            c4 = c4 * (pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l))
                        radiance += c4
                        if wp.static(PASSES):
                            deposit4(c4, lam, cmf, bounce, PASS_EMIT, mat_lg[m], pw_d, pw_g, pix, npix, passes, lg)
                    albedo = refl4(mat_refl[m], lam)
                    if h.kind == 3:  # FR2: the field's tiles, a spectrum per texel blended like the RGB read
                        fs = field_shade(gbvh.fld, h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)
                        if fs.ok == 1 and gbvh.fld.inst_r[h.prim][0] > 0:
                            albedo = field_refl4(gbvh.fld, fs, lam)
                else:
                    albedo = refl4(g_refl[h.prim], lam)
                if bounce == max_bounces + 1:
                    break
                n = h.normal
                if h.kind == 2:
                    n = gaussian_normal(x, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], d)
                if wp.dot(n, d) > 0.0:
                    n = -n
                ng = n  # the geometric normal toward the ray: new rays start on its side
                if h.kind == 3:  # FR3: leave on the side of the surface hit; shade with the smooth or tile normal
                    fnr = field_normals(h.fg, h.normal, fs, d)
                    ng = fnr.ng
                    n = fnr.n
                cur_skip = int(-1)
                origin = x + ng * RAY_EPS
                if h.kind == 2:
                    cur_skip = h.prim
                    origin = x
                # hair capsule: Huang 2022 near-field microfacet hair (orrunrender.hair), pdf 1 for MIS as Cycles
                if wp.static(HAIR):
                    if h.kind == 2:
                        if g_surfel[h.prim] == 3:
                            rtm = g_rt[h.prim]
                            cov = float(1.0e9)
                            if bounce == 0:  # camera rays see a pixel's width of the fibre; later bounces use far field
                                cov = h.t * tan_half / float(width) / g_inv_s[h.prim][1]
                            hp = g_hair[h.prim]
                            hq = g_hair2[h.prim]
                            sig_h = hq[0] * hair_pigment4(lam, EU_A, EU_K) + hq[1] * hair_pigment4(lam, PH_A, PH_K)
                            fr = hair_frame(wp.vec3(rtm[0, 0], rtm[0, 1], rtm[0, 2]), n, -d, cov, sig_h, hp[3], hq[2])
                            if bounce == 0:  # hair is a glossy closure in Cycles' passes
                                pw_g = pw_d
                                pw_d = pw_d * 0.0
                            if n_lights > 0 or lamps.sun_on != 0:
                                ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, origin, wp.vec3(0.0), wp.vec3(0.0), light_tri, lt, n_lights, verts, tris,
                                                     tri_area, tri_light_pmf, tri_mat, lamps)
                                if ls.pdf > 0.0:
                                    tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                                       g_pos, g_rt, g_inv_s, g_op, g_surfel)
                                    if tr > 0.0:
                                        fv = hair_eval(fr, ls.wi, hair_e, wp.randi(rng))
                                        w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + 1.0)
                                        vtr = wp.vec4(1.0)
                                        if wp.static(VOL):
                                            vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                        c4 = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, vtr), fv), lamp_le4(ls, mat_ekind, mat_ec, mat_ek, mat_et, lamps, lam, d65)) * (tr * w / ls.pdf)
                                        radiance += c4
                                        deposit4(c4, lam, cmf, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                            hs = hair_sample(fr, ub, hair_e, wp.randi(rng))
                            if hs.ok == 0:
                                break
                            beta = wp.cw_mul(beta, hs.w)
                            pdf_bsdf = 1.0
                            if bounce >= 3:
                                p = wp.min(wp.max(wp.max(beta[0], beta[1]), wp.max(beta[2], beta[3])), 0.95)
                                if wp.randf(rng) >= p:
                                    break
                                beta = beta / p
                            o = origin
                            d = hs.wo
                            skip = cur_skip
                            n_prev = wp.vec3(0.0)
                            continue
                # Principled BSDF v2 (orrunrender.principled): NEE over every closure, then one closure is
                # sampled; picking the subsurface closure hands over to the random walk below
                force_sss = int(0)
                if wp.static(MAT):
                    pid = int(-1)
                    sssw = float(0.0)
                    if h.kind != 2:
                        pid = mat_pidx[hit_mat(h, tri_mat, gbvh.fld)]
                        sssw = mat_sss[hit_mat(h, tri_mat, gbvh.fld)]
                    else:
                        gm = g_mat[h.prim]
                        if gm >= 0 and g_surfel[h.prim] != 3:
                            pid = mat_pidx[gm]
                            sssw = g_sss[h.prim]
                    if pid >= 0:
                        pm = pmats[pid]
                        if fs.ok == 1:
                            rmv = shade_roughmetal(gbvh.fld, fs, pm.roughness, pm.metallic)
                            pm.roughness = rmv[0]
                            pm.metallic = rmv[1]
                        back = int(0)
                        if h.kind != 2:
                            if wp.dot(h.normal, d) > 0.0:
                                back = 1
                        cl = closures_setup(pm, albedo, refl4(p_spec[pid], lam), refl4(p_coat[pid], lam), refl4(p_sheen[pid], lam), sssw,
                                            n, -d, back, p_tab)
                        n_pick = n
                        if pm.transmission > 0.0:
                            n_pick = wp.vec3(0.0)
                        if n_lights > 0 or lamps.sun_on != 0:
                            n_side = wp.vec3(0.0)
                            if h.kind != 2:
                                n_side = ng  # the shadow ray's side: the geometric one (normal tiles bend n)
                            ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, x - ng * RAY_EPS, n_side, n_pick, light_tri, lt, n_lights, verts, tris,
                                                 tri_area, tri_light_pmf, tri_mat, lamps)
                            if ls.pdf > 0.0:
                                ev = closures_eval(cl, ls.wi)
                                if ev.f[0] + ev.f[1] + ev.f[2] + ev.f[3] > 0.0:
                                    tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                                       g_pos, g_rt, g_inv_s, g_op, g_surfel)
                                    if tr > 0.0:
                                        w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + ev.pdf * ev.pdf)
                                        vtr = wp.vec4(1.0)
                                        if wp.static(VOL):
                                            vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                                        c4 = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, vtr), ev.f), lamp_le4(ls, mat_ekind, mat_ec, mat_ek, mat_et, lamps, lam, d65)) * (tr * w / ls.pdf)
                                        radiance += c4
                                        if wp.static(PASSES):
                                            pnd = pw_d
                                            png = pw_g
                                            if bounce == 0:
                                                pnd = safe_div4(ev.f_d, ev.f)
                                                png = safe_div4(ev.f_g, ev.f)
                                            deposit4(c4, lam, cmf, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pnd, png, pix, npix, passes, lg)
                        bs = closures_sample(cl, ub)
                        if bs.ok == 0:
                            break
                        if fs.ok == 1:
                            if bs.refract == 0 and bs.sss == 0 and wp.dot(bs.wo, ng) <= 0.0:
                                break  # a lobe around a tile-bent normal went under the surface: that share is lost
                            if gbvh.fld.ao == 1:  # occlusion tiles: less indirect light (glTF)
                                beta = beta * shade_occlusion(gbvh.fld, fs)
                        beta = wp.cw_mul(beta, bs.w)
                        if bounce == 0:
                            pw_d = bs.pd
                            pw_g = bs.pg
                        if bs.sss == 1:
                            force_sss = 1
                        else:
                            pdf_bsdf = bs.pdf
                            if bounce >= 3:
                                p = wp.min(wp.max(wp.max(beta[0], beta[1]), wp.max(beta[2], beta[3])), 0.95)
                                if wp.randf(rng) >= p:
                                    break
                                beta = beta / p
                            o = origin
                            if bs.refract == 1 and h.kind != 2:
                                o = x - ng * RAY_EPS
                            d = bs.wo
                            skip = cur_skip
                            n_prev = n_pick
                            continue
                # subsurface: walk inside, then leave through a diffuse exit (weight 1; colour comes from the walk)
                sss_w = float(0.0)
                rc = wp.vec3(0.0)
                rk = float(1.0)
                ior = float(1.4)
                rough = float(1.0)
                ska = wp.vec4(0.0)
                skb = wp.vec3(0.0)
                if h.kind != 2:
                    mi = hit_mat(h, tri_mat, gbvh.fld)
                    sss_w = mat_sss[mi]
                    rc = mat_sss_rc[mi]
                    rk = mat_sss_rk[mi]
                    ior = mat_sss_ior[mi]
                    rough = mat_sss_rough[mi]
                    ska = mat_ska[mi]
                    skb = mat_skb[mi]
                    if h.kind == 3 and skb[2] > 0.0:  # FR6: per-surface skin from the store's skin tiles
                        ska = shade_skin_a(gbvh.fld, fs, ska)
                        skb = shade_skin_b(gbvh.fld, fs, skb)
                else:
                    sss_w = g_sss[h.prim]
                    rc = g_sss_rc[h.prim]
                    rk = g_sss_rk[h.prim]
                    ior = g_sss_ior
                    rough = g_sss_rough
                    ska = g_ska[h.prim]
                    skb = g_skb[h.prim]
                if skb[2] > 0.0:
                    sss_w = 1.0
                if wp.static(SSS):
                    if sss_w > 0.0:
                        if ub[2] < sss_w or force_sss == 1:
                            wo = sss_entry(n, -d, ior, rough, wp.randf(rng), wp.randf(rng))
                            if wp.length_sq(wo) == 0.0:
                                break
                            p_in = x - ng * RAY_EPS
                            skip_in = int(-1)
                            if h.kind == 2:
                                p_in = x
                                skip_in = h.prim
                            r4 = refl4(rc, lam) * rk
                            sig = wp.vec4(1.0 / wp.max(r4[0], 1.0e-9), 1.0 / wp.max(r4[1], 1.0e-9),
                                          1.0 / wp.max(r4[2], 1.0e-9), 1.0 / wp.max(r4[3], 1.0e-9))
                            a4 = wp.vec4(vdh_alpha(albedo[0]), vdh_alpha(albedo[1]), vdh_alpha(albedo[2]), vdh_alpha(albedo[3]))
                            epi4 = wp.vec4(0.0)
                            if skb[2] > 0.0:  # biophysical skin: real coefficients at each hero wavelength
                                c0 = skin_coef(lam[0], ska, skb, skin_ta, skin_tb)
                                c1 = skin_coef(lam[1], ska, skb, skin_ta, skin_tb)
                                c2 = skin_coef(lam[2], ska, skb, skin_ta, skin_tb)
                                c3 = skin_coef(lam[3], ska, skb, skin_ta, skin_tb)
                                sig = wp.vec4(c0[1], c1[1], c2[1], c3[1])
                                a4 = wp.vec4(c0[2], c1[2], c2[2], c3[2])
                                epi4 = wp.vec4(c0[0], c1[0], c2[0], c3[0]) * skb[0]
                            beta = wp.cw_mul(beta, exp4(-epi4 / wp.max(wp.abs(wp.dot(wo, n)), 0.2)))
                            if h.kind == 1:  # start just under the surface: well inside one mean free path
                                p_in = x - n * wp.min(RAY_EPS, 0.01 / max4(sig))
                            if h.kind == 3:  # FR6: the field's inside is its negative distance; step under ng
                                p_in = x - ng * wp.min(RAY_EPS, 0.01 / max4(sig))
                            wk = sss_walk(mesh, gbvh, g_pos, g_rt, g_inv_s, g_op, g_surfel, p_in, n, wo, skip_in,
                                          sig, a4, beta, wp.randi(rng))
                            if wk.ok == 0:
                                break
                            beta = wp.cw_mul(wk.beta, exp4(-epi4 / wp.max(wp.abs(wp.dot(wk.d, wk.n)), 0.2)))
                            x = wk.x
                            n = wk.n
                            ng = n
                            albedo = wp.vec4(1.0)
                            origin = x + n * RAY_EPS
                            cur_skip = int(-1)
                            if wk.kind == 2:
                                origin = x
                                cur_skip = wk.prim
                if n_lights > 0 or lamps.sun_on != 0:
                    ls = wp.static(sample_lamp if LAMPS else sample_tri)(ul, origin, origin, wp.vec3(0.0), n, light_tri, lt, n_lights, verts, tris,
                                         tri_area, tri_light_pmf, tri_mat, lamps)
                    cos_x = wp.dot(n, ls.wi)
                    if ls.pdf > 0.0 and cos_x > 0.0:
                        tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), cur_skip,
                                           g_pos, g_rt, g_inv_s, g_op, g_surfel)
                        if tr > 0.0:
                            pdf_b = cos_x / PI
                            w = ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pdf_b * pdf_b)
                            vtr = wp.vec4(1.0)
                            if wp.static(VOL):
                                vtr = vol_shadow(gbvh.vol, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), vcol, vk, wp.randi(rng))
                            c4 = wp.cw_mul(wp.cw_mul(wp.cw_mul(beta, vtr), albedo), lamp_le4(ls, mat_ekind, mat_ec, mat_ek, mat_et, lamps, lam, d65)) * (cos_x / PI * tr * w / ls.pdf)
                            radiance += c4
                            if wp.static(PASSES):
                                deposit4(c4, lam, cmf, bounce + 1, PASS_EMIT, lamp_lg(ls.m, mat_lg, lamps), pw_d, pw_g, pix, npix, passes, lg)
                nd = onb_cosine(n, ub[0], ub[1])
                if wp.dot(nd, ng) <= 0.0:  # a normal tile bent the lobe under the surface: that share is lost
                    break
                pdf_bsdf = wp.max(wp.dot(n, nd), 1.0e-8) / PI
                beta = wp.cw_mul(beta, albedo)
                if fs.ok == 1 and gbvh.fld.ao == 1:
                    beta = beta * shade_occlusion(gbvh.fld, fs)
                if bounce >= 3:
                    p = wp.min(wp.max(wp.max(beta[0], beta[1]), wp.max(beta[2], beta[3])), 0.95)
                    if wp.randf(rng) >= p:
                        break
                    beta = beta / p
                o = origin
                d = nd
                skip = cur_skip
                n_prev = n
            total += xyz_of(radiance, lam, cmf)
        accum[pix] = accum[pix] + total
    return render_spectral_kernel



@functools.lru_cache(maxsize=None)
def kernel_for(spectral: bool, hair: bool, sss: bool, passes: bool, mat: bool = False, cache: bool = False,
               lamps: bool = True, vol: bool = False):
    """The path-tracing kernel for one combination of features (compiled once, then cached)."""
    if spectral:
        if cache:
            raise NotImplementedError("the glued cache is RGB only for now (the real-time viewport)")
        return _make_render_spectral_kernel(bool(hair), bool(sss), bool(passes), bool(mat), bool(lamps), bool(vol))
    return _make_render_kernel(bool(hair), bool(sss), bool(passes), bool(mat), bool(cache), bool(lamps), bool(vol))


@wp.kernel
def _blend_kernel(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), wa: float, wb: float,
                  out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = a[i] * wa + b[i] * wb


@wp.func
def surface_diffuse(kind: int, prim: int, tri_mat: wp.array(dtype=int), mat_albedo: wp.array(dtype=wp.vec3),
                    g_albedo: wp.array(dtype=wp.vec3), mat_pidx: wp.array(dtype=int), g_mat: wp.array(dtype=int),
                    pmats: wp.array(dtype=PMat), fld: FieldTree, h: Hit) -> wp.vec3:
    """The diffuse colour the cache update shades a hit with (Principled: base x (1 - metallic) x
    (1 - transmission)); mirrors and glass give their light through the camera path instead. Field hits read
    their tiles (FR2)."""
    alb = wp.vec3(0.0)
    pid = int(-1)
    fs = FieldShade()
    fs.ok = 0
    if kind == 1 or kind == 3:
        m = int(0)
        if kind == 3:
            m = fld.inst_mat[prim]
        else:
            m = tri_mat[prim]
        alb = mat_albedo[m]
        pid = mat_pidx[m]
        if kind == 3:
            fs = field_shade(fld, prim, h.fb, h.fp, h.fn, h.normal, h.fm)
            alb = shade_colour(fld, fs, alb)
    else:
        alb = g_albedo[prim]
        if g_mat[prim] >= 0:
            pid = mat_pidx[g_mat[prim]]
    if pid >= 0:
        pm = pmats[pid]
        metal = pm.metallic
        if fs.ok == 1:
            metal = shade_roughmetal(fld, fs, pm.roughness, pm.metallic)[1]
        alb = alb * ((1.0 - metal) * (1.0 - pm.transmission))
    return alb


@wp.struct
class FieldSite:
    x: wp.vec3  # world point of a field entry's surface sample
    n: wp.vec3  # world unit normal
    o: wp.vec3  # ray origin: off the surface by a 20th of a cell (the sample is within 0.02 cell of it)
    off: float  # that 20th of a cell (a walk into the surface starts this far under it)
    patch: float  # the entry's patch size, world units


@wp.func
def field_site(cd: CacheData, fld: FieldTree, inst: int, b: int, j: int) -> FieldSite:
    """Sample ``j`` of a brick-facing entry (brick row ``b``) of field instance ``inst``, in world space."""
    c = fld.inst_cell[inst]
    m = cd.f_m[inst]
    nl = cd.f_s_n[j]
    r = FieldSite()
    r.x = wp.transform_point(m, fld.b_lo[b] + cd.f_s_p[j] * c)
    mi = fld.inst_inv[inst]
    gw = wp.vec3(mi[0, 0] * nl[0] + mi[1, 0] * nl[1] + mi[2, 0] * nl[2],
                 mi[0, 1] * nl[0] + mi[1, 1] * nl[1] + mi[2, 1] * nl[2],
                 mi[0, 2] * nl[0] + mi[1, 2] * nl[1] + mi[2, 2] * nl[2])
    r.n = wp.normalize(gw)
    cw = wp.length(wp.transform_vector(m, nl * c))  # a cell, measured along the normal in world units
    patch = cw
    sh = fld.inst_shell[inst]
    if sh >= 0:  # FR9: the entry is glued to the rest bricks; its site follows the posed shell
        sp = shell_point(fld, sh, r.x)
        if sp.tet >= 0:
            na = wp.transpose(sp.a) * r.n
            ln = wp.length(na)
            if ln > 0.0:
                r.x = sp.x
                r.n = na / ln
                cw = cw / ln  # a rest length along the normal, posed (skin stretches in its plane)
                patch = patch / wp.max(wp.pow(wp.abs(wp.determinant(sp.a)), 1.0 / 3.0), 1.0e-6)
    r.off = 0.05 * cw
    r.o = r.x + r.n * wp.max(RAY_EPS, r.off)
    r.patch = patch * 8.0 / float(wp.max(cd.f_res, 1))
    return r


@wp.kernel
def cache_update_kernel(
    mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
    tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
    mat_albedo: wp.array(dtype=wp.vec3), mat_emit: wp.array(dtype=wp.vec3),
    light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
    gbvh: SplatTree, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
    mat_pidx: wp.array(dtype=int), g_mat: wp.array(dtype=int), pmats: wp.array(dtype=PMat),
    env: wp.vec3, lamps: Lamps, cache: CacheData,
    u_prim: wp.array(dtype=int), u_cell: wp.array(dtype=int), u_side: wp.array(dtype=int),
    seed: int, rays: int, alpha_min: float, young_cnt: int, view_w: int, cam_pos: wp.vec3, field_sites: int,
):
    """One frame of N3 cache updates: per entry and side, ``rays`` x (NEE + one cosine ray that reads the
    cache where it lands), blended into the entry's moving average. N9: the cosine path traces on (NEE +
    another bounce, up to YOUNG_DEPTH) past young entries and through the layer gaps of opaque splat
    surfaces; with ``view_w`` the rays start at a point spread over the entry (disc or cell), weighted
    by how visible that point is toward the camera (one point per update, or per ray with view_w 2)."""
    tid = wp.tid()
    p = u_prim[tid]
    side = u_side[tid]
    x = wp.vec3(0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    skip = int(-1)
    k = int(0)
    ta = wp.vec3(0.0)
    tb = wp.vec3(0.0)
    tc = wp.vec3(0.0)
    ci = float(0.0)
    cj = float(0.0)
    cres = float(1.0)
    # FR4 (field_sites = 1): site = (instance u_prim, store-local entry u_cell) of a brick-facing entry; its update
    # rays start at its surface samples (one picked per ray), so it holds the light of its own patch of surface
    f_s0 = int(0)
    f_ns = int(0)
    f_sg = int(0)
    fsite = FieldSite()
    if field_sites == 1:
        f_sg = cache.f_soff[p] + u_cell[tid]
        f_s0 = cache.f_s_off[f_sg]
        f_ns = cache.f_s_off[f_sg + 1] - f_s0
        k = cache.f_base + cache.f_ibase[p] + u_cell[tid]
        fsite = field_site(cache, gbvh.fld, p, cache.f_brick[f_sg], f_s0)
        x = fsite.x
        n = fsite.n
    elif p >= 0:
        a = verts[tris[p, 0]]
        b = verts[tris[p, 1]]
        c = verts[tris[p, 2]]
        res = cache.tri_res[p]
        cell = u_cell[tid]
        i = cell // res
        j = cell - i * res
        ta = a
        tb = b
        tc = c
        ci = float(i)
        cj = float(j)
        cres = float(res)
        # the cell's lower-left third point, not a random point: cells straddle what no camera path
        # reaches (the hidden side of a lamp just under a ceiling), and averaging those in leaks light
        # (N9: with view_w the rays spread over the cell instead and count by what the camera sees)
        x = a + (b - a) * ((float(i) + 0.3333333) / float(res)) + (c - a) * ((float(j) + 0.3333333) / float(res))
        n = wp.normalize(wp.cross(b - a, c - a))
        k = cache.tri_off[p] + cell
    else:
        g = -1 - p
        rt = g_rt[g]
        x = g_pos[g]
        n = wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
        skip = g
        k = cache.g_base + g
    if side == 1:
        n = -n
    origin = x + n * RAY_EPS
    if field_sites == 1:
        origin = fsite.o
    if skip >= 0:
        origin = x
        if g_surfel[skip] == 1:
            # a two-sided surfel's centre sits just under its overlapping neighbours on any convex
            # surface (a splat sphere), so rays from it would be shadowed by them (hybrid: the lit top
            # of the splat sphere read 80% dark): start a little above, a tenth of its size
            isg = g_inv_s[skip]
            origin = x + n * (0.1 / wp.max(wp.min(isg[0], isg[1]), 1.0e-12))
    rng = wp.rand_init(seed, tid)
    e = wp.vec3(0.0)
    ei = wp.vec3(0.0)
    su = float(0.0)
    ss = float(0.0)
    wsum = float(0.0)
    # N9: a two-sided surfel is lit as the camera sees it. Overlapping discs on a curved splat surface
    # shade each other: where a disc lies under its neighbours, light and the view are both partly
    # blocked (the reference sees a splat sphere 41% darker than a mesh sphere). So each ray starts at a
    # point spread over the disc like its opacity, and counts by how much of that point the discs above
    # it leave visible (transmittance along the normal, a few disc sizes): the entry holds the light at
    # the visible part of the disc, not at a point lifted above its neighbours (N3c, PR 232).
    spread = int(0)
    ax = wp.vec3(0.0)
    ay = wp.vec3(0.0)
    reach = float(0.0)
    near0 = float(0.0)
    if skip >= 0 and view_w != 0:
        # opaque discs only: on the translucent sheet of the hybrid scene this made the sheet 10% dark
        # (measured; the overlap shading is a property of closed opaque splat surfaces)
        if g_surfel[skip] == 1 and g_op[skip] >= SPREAD_MIN_OPACITY:
            spread = 1
            rts = g_rt[skip]
            iss = g_inv_s[skip]
            ax = wp.vec3(rts[0, 0], rts[0, 1], rts[0, 2]) / wp.max(iss[0], 1.0e-12)
            ay = wp.vec3(rts[1, 0], rts[1, 1], rts[1, 2]) / wp.max(iss[1], 1.0e-12)
            reach = 4.0 * CUTOFF_SIGMA / wp.max(wp.min(iss[0], iss[1]), 1.0e-12)
            near0 = 0.5 * reach
    if p >= 0 and view_w != 0 and field_sites == 0:
        spread = 2
        reach = 3.0 * wp.max(wp.length(tb - ta), wp.length(tc - ta)) / cres
    if field_sites == 1:
        spread = 3
        reach = 3.0 * fsite.patch
    wr = float(1.0)
    for _r in range(rays):
        er = wp.vec3(0.0)
        eir = wp.vec3(0.0)
        sur = float(0.0)
        ssr = float(0.0)
        # one point (and one visibility ray) per entry and frame, shared by its rays (view_w 2: one per
        # ray): the moving average spreads the points over the frames, and costs less
        if spread == 1 and (_r == 0 or view_w == 2):
            gu = wp.randn(rng)
            gv = wp.randn(rng)
            for _t in range(4):  # keep the point on the disc (inside the cutoff)
                if gu * gu + gv * gv >= CUTOFF_M2:
                    gu = wp.randn(rng)
                    gv = wp.randn(rng)
            if gu * gu + gv * gv >= CUTOFF_M2:
                gu = 0.0
                gv = 0.0
            origin = x + ax * gu + ay * gv
            # (a floor keeps an entry that is covered everywhere at its plain average)
            wv = cam_pos - origin  # seen from the camera (head-on where the side faces away), as N7's skin
            wv = wv / wp.max(wp.length(wv), 1.0e-30)
            if wp.dot(wv, n) <= 0.0:
                wv = n
            wr = wp.max(transmittance(mesh, gbvh, origin, wv, reach, skip, g_pos, g_rt, g_inv_s, g_op, g_surfel), 1.0e-3)
        if spread == 2 and (_r == 0 or view_w == 2):
            # a point spread evenly over the cell (cells on the diagonal are half squares), weighted by
            # whether a triangle or splat within a few cell sizes hides it from the camera: a ceiling cell half
            # over the 5 mm gap above a lamp holds the light of its visible half, not of the gap (N9)
            fu = wp.randf(rng)
            fv = wp.randf(rng)
            if ci + cj >= cres - 1.0 and fu + fv > 1.0:
                fu = 1.0 - fu
                fv = 1.0 - fv
            origin = ta + (tb - ta) * ((ci + fu) / cres) + (tc - ta) * ((cj + fv) / cres) + n * RAY_EPS
            wv = cam_pos - origin
            wv = wv / wp.max(wp.length(wv), 1.0e-30)
            if wp.dot(wv, n) <= 0.0:
                wv = n
            wr = wp.max(transmittance(mesh, gbvh, origin, wv, reach, -1, g_pos, g_rt, g_inv_s, g_op, g_surfel), 1.0e-3)
        if spread == 3:
            # a sample of the patch for every ray (the samples are the patch: no fixed point to start from), weighted
            # by whether the camera sees it within a few patches, as a triangle cell's (N9) when view_w is on
            fsite = field_site(cache, gbvh.fld, p, cache.f_brick[f_sg], f_s0 + wp.randi(rng) % wp.max(f_ns, 1))
            x = fsite.x
            n = fsite.n
            origin = fsite.o
            wr = 1.0
            if view_w != 0:
                wv = cam_pos - origin
                wv = wv / wp.max(wp.length(wv), 1.0e-30)
                if wp.dot(wv, n) <= 0.0:
                    wv = n
                wr = wp.max(transmittance(mesh, gbvh, origin, wv, reach, -1, g_pos, g_rt, g_inv_s, g_op, g_surfel), 1.0e-3)
        ul = wp.vec4(wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng))
        ls = sample_lamp(ul, origin, origin, wp.vec3(0.0), n, light_tri, lt, n_lights, verts, tris,
                         tri_area, tri_light_pmf, tri_mat, lamps)
        cos_x = wp.dot(n, ls.wi)
        if ls.pdf > 0.0 and cos_x > 0.0:
            tr = transmittance(mesh, gbvh, ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), skip,
                               g_pos, g_rt, g_inv_s, g_op, g_surfel)
            un = lamp_le(ls, mat_emit, lamps) * (cos_x / ls.pdf)
            lum = 0.2126 * un[0] + 0.7152 * un[1] + 0.0722 * un[2]
            sur = lum
            ssr = lum * tr
            if tr > 0.0:
                er = un * tr
        # the cosine ray reads the cache where it lands. N9: while that entry is young (fewer than
        # young_cnt updates) its light is still too dark (bounces arrive one update at a time, and the
        # running mean keeps the early dark reads for ~30 frames), so the path goes on instead: NEE
        # there and one more cosine bounce, up to YOUNG_DEPTH times. Every entry ages together, so this
        # only costs while the cache warms up (and for entries that were just reset); the layer gaps of
        # opaque splat surfaces below keep tracing every frame. cnt and e of other entries are read while
        # this launch writes them (as before N9): a path may see an entry one update older or newer.
        po = origin
        pskip = skip
        pn = n
        thr = wp.vec3(1.0)
        near = near0
        for depth in range(YOUNG_DEPTH + 1):
            dd = onb_cosine(pn, wp.randf(rng), wp.randf(rng))
            h = trace(mesh, gbvh, po, dd, pskip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0)
            if h.kind == 0:
                eir += wp.cw_mul(thr, env) * PI
                break
            xh = po + h.t * dd
            ce = cache_entry(cache, h.kind, h.prim, xh, dd, hit_ng(h), verts, tris, g_rt, g_surfel, h.fb, h.fp, h.fn)
            if ce < 0 and h.kind != 3:
                break
            # FR4: an outside field hit reads its brick-facing entry like any other; ce < 0 on the field means an
            # inside hit or a brick with no entries, which is traced on like a young entry's
            dif = surface_diffuse(h.kind, h.prim, tri_mat, mat_albedo, g_albedo, mat_pidx, g_mat, pmats, gbvh.fld, h)
            # N9: a surfel hit just over a surfel (a neighbour overlapping it) is the gap between the
            # layers of one splat surface, which the neighbour's cached sides don't hold (its inner side is
            # the dark inside of the shape): trace on through the layers there too
            layer = int(0)
            if spread == 1 and h.kind == 2 and h.t < near:
                if g_surfel[h.prim] == 1:
                    layer = 1
            if ce < 0:
                pass  # a field hit with no entry: light it below (NEE) and trace on; at the last depth the NEE ends it
            elif (cache.cnt[ce] >= float(young_cnt) and layer == 0) or depth == YOUNG_DEPTH:
                eir += wp.cw_mul(thr, wp.cw_mul(dif, cache.e[ce]))
                break
            thr = wp.cw_mul(thr, dif)
            if wp.max(wp.max(thr[0], thr[1]), thr[2]) <= 0.0:
                break
            nh = h.normal
            if h.kind == 2:
                # N10: trace() gives a normal for triangles only; with the zero normal every path that went
                # on past a splat (young entries, the layer gaps of a splat sphere) found no light at all,
                # so the light bouncing between overlapping discs was missing (hybrid sphere red -12%)
                nh = gaussian_normal(xh, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], dd)
            if wp.dot(nh, dd) > 0.0:
                nh = -nh
            pn = nh
            pskip = int(-1)
            po = xh + nh * RAY_EPS
            near = float(0.0)
            if h.kind == 2:
                pskip = h.prim
                po = xh
                if layer == 1:
                    ish = g_inv_s[h.prim]
                    near = 2.0 * CUTOFF_SIGMA / wp.max(wp.min(ish[0], ish[1]), 1.0e-12)
                elif g_surfel[h.prim] == 1:  # as above: start above the overlapping neighbours
                    ish = g_inv_s[h.prim]
                    po = xh + nh * (0.1 / wp.max(wp.min(ish[0], ish[1]), 1.0e-12))
            uh = wp.vec4(wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng))
            lh = sample_lamp(uh, po, po, wp.vec3(0.0), nh, light_tri, lt, n_lights, verts, tris,
                             tri_area, tri_light_pmf, tri_mat, lamps)
            cos_h = wp.dot(nh, lh.wi)
            if lh.pdf > 0.0 and cos_h > 0.0:
                trh = transmittance(mesh, gbvh, lh.o, lh.wi, lh.dist * (1.0 - 1.0e-4), pskip,
                                    g_pos, g_rt, g_inv_s, g_op, g_surfel)
                if trh > 0.0:
                    eir += wp.cw_mul(thr, lamp_le(lh, mat_emit, lamps)) * (cos_h * trh / lh.pdf)
        e += er * wr
        ei += eir * wr
        su += sur * wr
        ss += ssr * wr
        wsum += wr
    # moving averages of the weighted sums and of the weight, kept as their ratio: an update whose
    # points were all hidden counts for little instead of as much as one that saw the disc (N9)
    idx = 2 * k + side
    cnt = cache.cnt[idx] + 1.0
    w = wp.max(1.0 / cnt, alpha_min)
    inv = 1.0 / float(rays)
    old = cache.wt[idx] * (1.0 - w)
    den = old + wsum * inv * w
    cache.e[idx] = (cache.e[idx] * old + (e + ei) * (inv * w)) / den
    cache.ei[idx] = (cache.ei[idx] * old + ei * (inv * w)) / den
    cache.su[idx] = (cache.su[idx] * old + su * (inv * w)) / den
    cache.ss[idx] = (cache.ss[idx] * old + ss * (inv * w)) / den
    cache.wt[idx] = den
    cache.cnt[idx] = cnt


@wp.kernel
def cache_sss_kernel(
    mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
    tri_mat: wp.array(dtype=int), mat_albedo: wp.array(dtype=wp.vec3),
    gbvh: SplatTree, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
    mat_sss_r: wp.array(dtype=wp.vec3), mat_sss_ior: wp.array(dtype=float), mat_sss_rough: wp.array(dtype=float),
    g_sss_r: wp.array(dtype=wp.vec3), g_sss_ior: float, g_sss_rough: float,
    mat_ska: wp.array(dtype=wp.vec4), mat_skb: wp.array(dtype=wp.vec3), g_ska: wp.array(dtype=wp.vec4),
    g_skb: wp.array(dtype=wp.vec3), skin_ta: wp.array(dtype=wp.vec3), skin_tb: wp.array(dtype=wp.vec3),
    cache: CacheData, s_prim: wp.array(dtype=int), s_cell: wp.array(dtype=int),
    seed: int, walks: int, alpha_min: float, cam_pos: wp.vec3, field_sites: int,
):
    """N3b: the light leaving each subsurface entry. A walk starts at the entry (seen from the camera, N7), wanders
    inside, and where it comes out the irradiance cache says what light falls there; the entry keeps a
    moving average. Camera rays that hit skin then read this instead of walking per pixel."""
    tid = wp.tid()
    p = s_prim[tid]
    x = wp.vec3(0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    kind = int(1)
    prim = p
    k = int(0)
    albedo = wp.vec3(0.0)
    rad = wp.vec3(1.0)
    ior = float(1.4)
    rough = float(1.0)
    ska = wp.vec4(0.0)
    skb = wp.vec3(0.0)
    # FR4 (field_sites = 1): site = (instance s_prim, store-local entry s_cell); walks start at its samples
    f_s0 = int(0)
    f_ns = int(0)
    f_sg = int(0)
    fsite = FieldSite()
    if field_sites == 1:
        kind = 3
        f_sg = cache.f_soff[p] + s_cell[tid]
        f_s0 = cache.f_s_off[f_sg]
        f_ns = cache.f_s_off[f_sg + 1] - f_s0
        k = cache.f_base + cache.f_ibase[p] + s_cell[tid]
        fsite = field_site(cache, gbvh.fld, p, cache.f_brick[f_sg], f_s0)
        x = fsite.x
        n = fsite.n
        mi = gbvh.fld.inst_mat[p]
        albedo = mat_albedo[mi]
        rad = mat_sss_r[mi]
        ior = mat_sss_ior[mi]
        rough = mat_sss_rough[mi]
        ska = mat_ska[mi]
        skb = mat_skb[mi]
    elif p >= 0:
        a = verts[tris[p, 0]]
        b = verts[tris[p, 1]]
        c = verts[tris[p, 2]]
        res = cache.tri_res[p]
        cell = s_cell[tid]
        i = cell // res
        j = cell - i * res
        x = a + (b - a) * ((float(i) + 0.3333333) / float(res)) + (c - a) * ((float(j) + 0.3333333) / float(res))
        n = wp.normalize(wp.cross(b - a, c - a))
        k = cache.tri_off[p] + cell
        mi = tri_mat[p]
        albedo = mat_albedo[mi]
        rad = mat_sss_r[mi]
        ior = mat_sss_ior[mi]
        rough = mat_sss_rough[mi]
        ska = mat_ska[mi]
        skb = mat_skb[mi]
    else:
        prim = -1 - p
        kind = 2
        rt = g_rt[prim]
        x = g_pos[prim]
        n = wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
        k = cache.g_base + prim
        albedo = g_albedo[prim]
        rad = g_sss_r[prim]
        ior = g_sss_ior
        rough = g_sss_rough
        ska = g_ska[prim]
        skb = g_skb[prim]
    rng = wp.rand_init(seed, tid)
    sig = wp.vec4(1.0 / rad[0], 1.0 / rad[1], 1.0 / rad[2], 1.0 / rad[0])
    a4 = wp.vec4(vdh_alpha(albedo[0]), vdh_alpha(albedo[1]), vdh_alpha(albedo[2]), vdh_alpha(albedo[0]))
    epi4 = wp.vec4(0.0)
    if skb[2] > 0.0:  # biophysical skin, RGB preview (as the camera kernel)
        c0 = skin_coef(SKIN_RGB_NM[0], ska, skb, skin_ta, skin_tb)
        c1 = skin_coef(SKIN_RGB_NM[1], ska, skb, skin_ta, skin_tb)
        c2 = skin_coef(SKIN_RGB_NM[2], ska, skb, skin_ta, skin_tb)
        sig = wp.vec4(c0[1], c1[1], c2[1], c0[1])
        a4 = wp.vec4(c0[2], c1[2], c2[2], c0[2])
        epi4 = wp.vec4(c0[0], c1[0], c2[0], c0[0]) * skb[0]
    lo = wp.vec3(0.0)
    # N7: entered as the camera sees it. Light leaving skin depends on the view angle (a thin ear lets
    # less through at a grazing view than head-on), and the viewport only shows each entry from the
    # camera, so the entry walks in from the camera's direction (head-on where it faces away from the
    # camera; no visibility test: a hidden entry facing the camera is entered at the camera's angle too)
    wv = cam_pos - x
    wv = wv / wp.max(wp.length(wv), 1.0e-30)
    if wp.dot(wv, n) <= 0.0:
        wv = n
    for _w in range(walks):
        if field_sites == 1:  # a sample of the patch per walk, entered from the camera's side as above
            fsite = field_site(cache, gbvh.fld, p, cache.f_brick[f_sg], f_s0 + wp.randi(rng) % wp.max(f_ns, 1))
            x = fsite.x
            n = fsite.n
            wv = cam_pos - x
            wv = wv / wp.max(wp.length(wv), 1.0e-30)
            if wp.dot(wv, n) <= 0.0:
                wv = n
        wo = sss_entry(n, wv, ior, rough, wp.randf(rng), wp.randf(rng))
        if wp.length_sq(wo) == 0.0:
            continue
        p_in = x - n * wp.min(RAY_EPS, 0.01 / max4(sig))
        skip_in = int(-1)
        if kind == 2:
            p_in = x
            skip_in = prim
        if kind == 3:  # under the sample's own surface error (0.02 cell), still well inside a mean free path
            p_in = x - n * fsite.off
        t_in = exp4(-epi4 / wp.max(wp.abs(wp.dot(wo, n)), 0.2))
        wk = sss_walk(mesh, gbvh, g_pos, g_rt, g_inv_s, g_op, g_surfel, p_in, n, wo, skip_in,
                      sig, a4, wp.vec4(t_in[0], t_in[1], t_in[2], 0.0), wp.randi(rng))
        if wk.ok == 0:
            continue
        t_out = exp4(-epi4 / wp.max(wp.abs(wp.dot(wk.d, wk.n)), 0.2))
        ngx = wk.n
        if wk.kind == 1:
            ta = verts[tris[wk.prim, 0]]
            ngx = wp.normalize(wp.cross(verts[tris[wk.prim, 1]] - ta, verts[tris[wk.prim, 2]] - ta))
        if wk.kind == 3:
            ngx = wk.fg
        cx = cache_entry(cache, wk.kind, wk.prim, wk.x, -wk.n, ngx, verts, tris, g_rt, g_surfel, wk.fb, wk.fp, wk.fn)
        if cx >= 0:
            bw = wp.vec3(wk.beta[0] * t_out[0], wk.beta[1] * t_out[1], wk.beta[2] * t_out[2])
            lo += wp.cw_mul(bw, cache.e[cx]) * (1.0 / PI)
    lo = lo / float(walks)
    idx = 2 * k
    cnt = cache.lcnt[idx] + 1.0
    w = wp.max(1.0 / cnt, alpha_min)
    cache.l[idx] = cache.l[idx] * (1.0 - w) + lo * w
    cache.lcnt[idx] = cnt


def _skin_arrays(skins, unit_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-material or per-Gaussian biophysical skin parameters for the kernels (zeros = not skin)."""
    a = np.zeros((max(len(skins), 1), 4), dtype=np.float32)
    b = np.zeros((max(len(skins), 1), 3), dtype=np.float32)
    for i, p in enumerate(skins):
        if p is None:
            continue
        a[i] = (p.melanin, p.eumelanin, p.blood, p.oxygenation)
        b[i] = (p.epidermis_mm * 1e-3 / unit_scale, p.scatter, 1.0)
    return a, b


def radius_spectra(radius_rgb) -> tuple[np.ndarray, np.ndarray]:
    """Subsurface mean free paths (n, 3 RGB) as smooth spectra: sigmoid-polynomial coefficients of the
    radius divided by its largest channel, and that largest channel (spectral renders only)."""
    r = np.atleast_2d(np.asarray(radius_rgb, dtype=np.float64))
    k = r.max(axis=1)
    return sp.uplift(r / k[:, None]), k


CHUNK_LEAF = 4  # splats per BVH leaf in a chunk's BVH (Warp's leaf_size): CPU groom 1.7x faster than 1, BVH ~4x smaller


def _merge_runs(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for r, m in sorted(x for x in runs if x[1] > 0):
        if out and out[-1][0] + out[-1][1] == r:
            out[-1][1] += m
        else:
            out.append([r, m])
    return [(r, m) for r, m in out]


@dataclass
class _Chunk:
    row: int  # first row
    n: int  # rows
    bvh: wp.Bvh
    lo: np.ndarray  # its box
    hi: np.ndarray
    hair: int  # hair rows


# S2: the per-splat arrays a Renderer keeps (Renderer._splat_rows makes their rows), by attribute name
_ROW_DTYPES = {"g_pos": wp.vec3, "g_rt": wp.mat33, "g_inv_s": wp.vec3, "g_op": float, "g_surfel": int,
               "g_albedo": wp.vec3, "g_lo": wp.vec3, "g_hi": wp.vec3, "g_mat": int, "g_hair": wp.vec4,
               "g_hair2": wp.vec3, "g_ska": wp.vec4, "g_skb": wp.vec3, "g_sss": float, "g_sss_r": wp.vec3,
               "g_sss_rc": wp.vec3, "g_sss_rk": float, "g_refl": wp.vec3}


@dataclass
class RenderStats:
    samples: int
    seconds: float
    device: str

    @property
    def samples_per_second(self) -> float:
        return self.samples / self.seconds if self.seconds > 0 else 0.0


class Renderer:
    """Uploads a Scene once and renders it progressively.

    ``spectral=False`` (R1) renders linear Rec.709 RGB, like Cycles. ``spectral=True`` (R2) carries four
    wavelengths per path and accumulates CIE XYZ; ``image(space)`` then gives linear sRGB or ACEScg."""

    def __init__(self, scene: Scene, device: str | None = None, spectral: bool = False, passes: bool = False,
                 cache: bool = False, cache_cells: int | None = None, splat_smooth: bool = True,
                 young_cnt: int = YOUNG_CNT, view_weighted: int = 1, splat_capacity: int | None = None,
                 field_normals: str = "smooth", field_seam: float = FIELD_SEAM, field_ao: bool = False,
                 field_filter: str = FIELD_FILTER, field_cache_cells: int | None = None,
                 clamp_indirect: float = CLAMP_INDIRECT, field_lod: bool = False, field_lod_px: float = FIELD_LOD_PX):
        wp.init()
        if field_normals not in ("smooth", "cell"):
            raise ValueError("field_normals is 'smooth' (central difference, the default) or 'cell' (faceted)")
        for f in scene.fields:  # checked again here: materials can change after add_field
            fm = scene.materials[f.material]
            if fm.is_emissive:
                raise ValueError(f"field {f.name}: field surfaces can't be lights yet; use a mesh or a lamp")
        # FR4: the cached viewport frame's firefly clamp (luminance of light past the first hit; 0 = off)
        self.clamp_indirect = float(clamp_indirect)
        # FR5: cached (viewport) frames trace each field instance at the level whose cell matches the pixel footprint
        # (dithered between two levels); full paths, render passes' film frames and the cache's own updates stay at 0
        self.field_lod = bool(field_lod)
        self.view_weighted = int(view_weighted)  # N9: cache entries lit where the camera sees them (2: a point per ray)
        self.young_cnt = int(young_cnt)  # N9: cache updates trace on past younger entries (0 = off)
        self._src = scene  # the caller's scene: its camera is the one rendered, even when moved later
        lamp_geo = scene.with_lamp_geometry()
        scene = lamp_geo.scene  # point, spot and area lamps are emissive meshes from here on
        self._scene = scene
        self.spectral = bool(spectral)
        self.device = wp.get_device(device)
        dev = self.device
        verts, tris, mats = scene.merged_triangles()
        if len(tris) == 0:  # Warp needs at least one triangle: a tiny one far away that nothing reaches
            verts = np.array([[1e6, 1e6, 1e6], [1e6 + 1e-3, 1e6, 1e6], [1e6, 1e6 + 1e-3, 1e6]])
            tris = np.array([[0, 1, 2]])
            mats = np.zeros(1, dtype=np.int32)
        self.verts = wp.array(verts.astype(np.float32), dtype=wp.vec3, device=dev)
        self.tris = wp.array(tris.astype(np.int32), dtype=int, device=dev)
        # lamp triangles (appended last by with_lamp_geometry) get their own BVH, see Lamps
        is_lamp = np.isin(mats, sorted(lamp_geo.one_sided))
        self.lamp_base = int(len(tris) - is_lamp.sum())
        if not is_lamp[self.lamp_base:].all():
            raise AssertionError("lamp triangles must come last")
        scene_tris = tris[:self.lamp_base]
        if len(scene_tris) == 0:  # a scene of lamps only: the far-away dummy triangle again
            verts = np.concatenate([verts, [[1e6, 1e6, 1e6], [1e6 + 1e-3, 1e6, 1e6], [1e6, 1e6 + 1e-3, 1e6]]])
            n0 = len(verts) - 3
            scene_tris = np.array([[n0, n0 + 1, n0 + 2]])
            self.verts = wp.array(verts.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mesh = wp.Mesh(points=self.verts, indices=wp.array(scene_tris.astype(np.int32).ravel(), dtype=int, device=dev))
        lamp_tris = tris[self.lamp_base:] if is_lamp.any() else scene_tris
        self.lamp_mesh = wp.Mesh(points=self.verts, indices=wp.array(lamp_tris.astype(np.int32).ravel(), dtype=int,
                                                                     device=dev))
        self.n_lamp_tris = int(is_lamp.sum())
        e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
        e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        albedo = np.array([m.albedo for m in scene.materials], dtype=np.float32)
        emit = np.array([sp.emission_rgb(m) for m in scene.materials], dtype=np.float32)
        lum = emit @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        power = area * lum[mats]
        light_idx = np.nonzero(power > 0)[0]
        pmf = np.zeros(len(tris), dtype=np.float32)
        if len(light_idx):
            pmf[light_idx] = power[light_idx] / power[light_idx].sum()
            cdf = np.cumsum(pmf[light_idx]).astype(np.float32)
            cdf[-1] = 1.0
        else:
            light_idx, cdf = np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float32)
        self.n_lights = int((power > 0).sum())
        self.tri_mat = wp.array(mats.astype(np.int32), dtype=int, device=dev)
        self.tri_area = wp.array(np.maximum(area, 1e-20).astype(np.float32), dtype=float, device=dev)
        # one-sided emitters (lamps) are marked by a negative pmf (see light_weight); the tree keeps |pmf|
        signed = np.where(is_lamp, -pmf, pmf).astype(np.float32)
        self.tri_pmf = wp.array(signed, dtype=float, device=dev)
        self.mat_albedo = wp.array(albedo, dtype=wp.vec3, device=dev)
        self.mat_emit = wp.array(emit, dtype=wp.vec3, device=dev)
        self.light_tri = wp.array(light_idx.astype(np.int32), dtype=int, device=dev)
        self.light_cdf = wp.array(cdf, dtype=float, device=dev)
        # N2b light tree (used above LOCAL_LIGHTS_MAX lights)
        lv = verts[tris[light_idx]] if len(light_idx) else np.zeros((1, 3, 3))
        self.light_tree = build_light_tree(lv.mean(1), lv.min(1), lv.max(1), pmf[light_idx].astype(np.float64)
                                           if self.n_lights else np.ones(1), len(tris),
                                           light_idx.astype(np.int64), dev)
        ms = scene.materials
        self.mat_sss = wp.array(np.array([m.subsurface for m in ms], dtype=np.float32), dtype=float, device=dev)
        sss_r = np.array([m.subsurface_radius for m in ms], dtype=np.float64)
        self.mat_sss_r = wp.array(sss_r.astype(np.float32), dtype=wp.vec3, device=dev)
        # Principled materials: their subsurface closure enters through the node's specular IOR and roughness
        sss_ior = np.array([m.subsurface_ior for m in ms], dtype=np.float32)
        sss_rough = np.array([m.subsurface_roughness for m in ms], dtype=np.float32)
        pidx = np.full(len(ms), -1, dtype=np.int32)
        pms: list = []
        for i, m in enumerate(ms):
            if m.bsdf is not None:
                pidx[i] = len(pms)
                pms.append(m.bsdf)
                sss_ior[i] = principled_mod.specular_eta(m.bsdf)
                sss_rough[i] = m.bsdf.roughness ** 2
        self.mat_sss_ior = wp.array(sss_ior, dtype=float, device=dev)
        self.mat_sss_rough = wp.array(sss_rough, dtype=float, device=dev)
        self.n_principled = len(pms)
        self.mat_pidx = wp.array(pidx, dtype=int, device=dev)
        self.pmats = wp.array([principled_mod.pmat(b) for b in pms] or [principled_mod.pmat(None)],
                              dtype=principled_mod.PMat, device=dev)
        tints = [np.array([getattr(b, k) for b in pms] or [(1.0, 1.0, 1.0)], dtype=np.float64)
                 for k in ("specular_tint", "coat_tint", "sheen_tint")]
        if self.spectral:  # the spectral kernel takes reflectance spectra (sigmoid coefficients)
            tints = [sp.uplift(t) for t in tints]
        self.p_spec, self.p_coat, self.p_sheen = (wp.array(t.astype(np.float32), dtype=wp.vec3, device=dev)
                                                  for t in tints)
        self.p_tab = wp.array(principled_mod.tables(), dtype=float, device=dev)
        us = float(getattr(scene, "unit_scale", 1.0))
        ska, skb = _skin_arrays([m.skin for m in ms], us)
        self.mat_ska = wp.array(ska, dtype=wp.vec4, device=dev)
        self.mat_skb = wp.array(skb, dtype=wp.vec3, device=dev)
        tab = skin_mod.tables(us)
        self.skin_ta = wp.array(np.ascontiguousarray(tab[:, 0:3]), dtype=wp.vec3, device=dev)
        self.skin_tb = wp.array(np.ascontiguousarray(tab[:, 3:6]), dtype=wp.vec3, device=dev)
        if self.spectral:
            rc, rk = radius_spectra(sss_r)
            self.mat_sss_rc = wp.array(rc.astype(np.float32), dtype=wp.vec3, device=dev)
            self.mat_sss_rk = wp.array(rk.astype(np.float32), dtype=float, device=dev)
        if self.spectral:
            self._upload_spectral(dev)

        g = scene.gaussians
        if g is None or len(g) == 0:  # one invisible Gaussian far away keeps the kernel signature simple
            g = None
            self.g_sss_ior, self.g_sss_rough = 1.4, 1.0
        else:
            self.g_sss_ior, self.g_sss_rough = float(g.subsurface_ior), float(g.subsurface_roughness)
        self.n_gaussians = 0 if g is None else len(g)
        rows = self._splat_rows(g)
        pos, rt, surfel, g_sss, gskb = rows["g_pos"], rows["g_rt"], rows["g_surfel"], rows["g_sss"], rows["g_skb"]
        # S2: every per-splat array has room for ``splat_capacity`` rows; rows past the scene's are free for
        # chunks swapped in later (swap_chunks)
        n_g = len(pos)
        cap = max(n_g, int(splat_capacity or 0))
        self.splat_capacity = cap
        for name, arr in rows.items():
            full = np.zeros((cap,) + arr.shape[1:], arr.dtype)
            full[:n_g] = arr
            setattr(self, name, wp.array(full, dtype=_ROW_DTYPES[name], device=dev))
        self.n_hair = int((surfel == 3).sum())
        self.hair_e = wp.array(hair_mod.energy_table(), dtype=float, device=dev)
        sizes = [n_g] if g is None or g.chunks is None else [int(k) for k in g.chunks]
        if min(sizes, default=0) < 0 or sum(sizes) != n_g:
            raise ValueError(f"Gaussians.chunks must be row counts adding up to {n_g}, got {sum(sizes)}")
        # handle -> _Chunk; the BVHs hold views of g_lo/g_hi rows, the boxes come from the host rows
        self._chunks: dict[int, _Chunk] = {}
        self._next_handle = 0
        self._free = [(n_g, cap - n_g)] if cap > n_g else []  # free row runs (start, rows)
        # stands in when every chunk is swapped out: a box nothing reaches
        far = wp.array(np.full((1, 3), 1e30, np.float32), dtype=wp.vec3, device=dev)
        self._empty = (far, wp.Bvh(far, far))
        self._dummy = 0 if g is None else -1  # the invisible stand-in Gaussian's chunk, if any
        row = 0
        for k in sizes:
            if k:
                self._add_chunk(row, k, rows["g_lo"][row:row + k], rows["g_hi"][row:row + k],
                                int((surfel[row:row + k] == 3).sum()))
            row += k
        # FR1: unified-field instances (their BVHs and bricks); the splat tree carries them to every trace
        # FR2: tiles; field_seam 1 = hard facing pick (field_tiles.seam_weight), field_ao: occlusion tiles darken
        # indirect light (glTF's meaning; off by default: the path tracer finds the occlusion of the shape itself)
        # FR3: field_filter, how tiles are read between texels (field_gpu.FILTERS)
        vols = getattr(scene, "volumes", [])
        self.vol_tree = volume_mod.upload(vols[0] if vols else None, float(getattr(scene, "unit_scale", 1.0)), dev)
        self.has_vol = bool(vols)
        self.fields = FieldUpload(scene.fields, dev, smooth=field_normals == "smooth", seam=field_seam, ao=field_ao,
                                  spectral=spectral, filt=field_filter,
                                  unit_scale=float(getattr(scene, "unit_scale", 1.0)),
                                  lod=self.field_lod, lod_px=field_lod_px)
        self._build_tlas()
        # FR4: where each field instance is now and where it was at the last render (the G-buffer's motion)
        self._f_now = np.array([np.vstack([np.asarray(f.matrix, np.float64)[:3], [0, 0, 0, 1]]) for f in scene.fields]
                               ).reshape(-1, 4, 4)
        self._f_last = self._f_now.copy()
        self._sh_last = [sh.posed_shell for sh in self.fields.shells]  # FR9: the shells at the last cached render
        self._unbiased = False
        self.field_prev = wp.array(np.tile(np.eye(4, dtype=np.float32), (max(len(scene.fields), 1), 1, 1)),
                                   dtype=wp.mat44, device=dev)

        cam = scene.camera
        self.width, self.height = int(cam.width), int(cam.height)
        npix = self.width * self.height
        self.accum = wp.zeros(npix, dtype=wp.vec3, device=dev)
        # light passes and light groups (orrunrender.aov writes them out under Blender's names)
        self.light_groups = scene.light_groups()
        self.use_passes = int(bool(passes))
        self.sobol_dirs = wp.array(SOBOL_DIRECTIONS, dtype=wp.uint32, device=dev)
        self.passes = wp.zeros(N_LIGHT_PASSES * npix, dtype=wp.vec3, device=dev)
        self.lg = wp.zeros(max(len(self.light_groups), 1) * npix, dtype=wp.vec3, device=dev)
        gidx = {g: i for i, g in enumerate(self.light_groups)}
        self.mat_lg = wp.array(np.array([gidx.get(m.lightgroup, -1) for m in scene.materials], dtype=np.int32),
                               dtype=int, device=dev)
        self.env_lg = int(gidx.get(scene.environment_lightgroup, -1))
        # features this scene uses: the kernel is compiled without the others (see _make_render_kernel)
        self.has_sss = bool((self.mat_sss.numpy() > 0).any() or (skb[:, 2] > 0).any() or (g_sss > 0).any()
                            or (gskb[:, 2] > 0).any())
        self.lamps = self._upload_lamps(lamp_geo, dev, gidx)
        # N3 glued radiance cache (orrunrender.cache), for the real-time viewport
        self.use_cache = bool(cache)
        if self.use_cache:
            kw = {} if cache_cells is None else {"cells": int(cache_cells)}
            if field_cache_cells is not None:
                kw["field_cells"] = int(field_cache_cells)
            # FR4: the field's entries are glued to its brick facings (cache.FieldCache)
            self.cache = GluedCache(verts, tris, self.lamp_base, self.n_gaussians, surfel, dev, fields=self.fields, **kw)
            self.cache_data = self.cache.data
            if splat_smooth and g is not None and len(g):  # N8: neighbours for the splat smooth read
                self.cache.set_splats(pos, rt, g.scales[:, 0], surfel, dev)
            if self.has_sss:
                mat_s = (self.mat_sss.numpy() > 0) | (self.mat_skb.numpy()[:, 2] > 0)
                tri_s = mat_s[mats[:self.lamp_base]] if self.lamp_base else np.zeros(0, bool)
                g_s = (((g_sss > 0) | (gskb[:, 2] > 0)) & (surfel != 3))[:self.n_gaussians]
                self.cache.set_subsurface(tri_s, g_s, dev)
                self.cache.set_field_subsurface(np.array([bool(mat_s[f.material]) for f in scene.fields], bool), dev)
        else:
            self.cache = None
            self.cache_data = cache_disabled(dev)
        # the cached viewport frame also writes a G-buffer for the denoiser (orrunrender.denoise)
        self.gbuf = gbuf_alloc(npix, dev, self.use_cache)
        self.kernel = kernel_for(self.spectral, self.n_hair > 0, self.has_sss, bool(self.use_passes),
                                 self.n_principled > 0, self.use_cache,
                                 bool(lamp_geo.one_sided or lamp_geo.sun is not None), self.has_vol)
        self.lamps_on = bool(lamp_geo.one_sided or lamp_geo.sun is not None)
        # still camera with the cache: full (uncached) paths, kept apart (render_unbiased)
        self.u_sum = wp.zeros(npix if self.use_cache else 1, dtype=wp.vec3, device=dev)
        self.u_samples = 0
        self.samples = 0
        self.seconds = 0.0

    # -- S2: splats as chunks ----------------------------------------------------------------------------------
    def _splat_rows(self, g) -> dict[str, np.ndarray]:
        """The rows of every per-splat array (_ROW_DTYPES) for Gaussians ``g``; None = one invisible Gaussian."""
        if g is None:
            pos = np.array([[1e6, 1e6, 1e6]])
            rt = np.eye(3)[None]
            inv_s = np.ones((1, 3))
            op = np.zeros(1)
            surfel = np.zeros(1, dtype=np.int32)
            alb = np.zeros((1, 3))
            g_sss, g_sss_r = np.zeros(1), np.ones((1, 3))
            lo, hi = pos - 1e-3, pos + 1e-3
        else:
            pos = g.positions
            rt = np.transpose(g.rotation_matrices(), (0, 2, 1))  # rows are the local axes
            surfel = g.is_surfel.astype(np.int32)
            inv_s = 1.0 / np.where(g.scales > 0, g.scales, 1.0)
            inv_s[surfel == 1, 2] = 0.0
            # surfels with subsurface form a closed, outward-facing shell (the skin): mark them one-sided
            surfel[(surfel == 1) & ((g.subsurface > 0) | (g.shell > 0))] = 2
            hr = g.is_hair
            surfel[hr] = 3  # capsules: inv_s carries (half length, radius, radius)
            inv_s[hr] = g.scales[hr]
            op, alb = g.opacities, g.albedos
            g_sss, g_sss_r = g.subsurface, g.subsurface_radius
            lo, hi = g.bounds()
        n_g = len(pos)
        hp = np.zeros((n_g, 4))
        hq = np.zeros((n_g, 3))
        if g is not None and g.hair is not None:
            hr = g.is_hair
            hrows = g.hair[hr]
            hp[hr, :3] = hair_mod.sigma_rgb(hrows)
            hp[hr, 3] = hrows[:, 2]
            hq[hr, :2] = hair_mod.pigments(hrows)
            hq[hr, 2] = hrows[:, 4]
        gm = np.full(n_g, -1, dtype=np.int32) if g is None else g.material.astype(np.int32)
        if g is None or g.skin is None:
            g_skin_list = [None] * n_g
        else:
            g_skin_list = [None if np.isnan(r[0]) else skin_mod.SkinParams(*r) for r in g.skin]
        gska, gskb = _skin_arrays(g_skin_list, float(getattr(self._scene, "unit_scale", 1.0)))
        f32 = np.float32
        rows = {"g_pos": pos.astype(f32), "g_rt": rt.astype(f32), "g_inv_s": inv_s.astype(f32),
                "g_op": np.asarray(op, f32), "g_surfel": surfel.astype(np.int32), "g_albedo": alb.astype(f32),
                "g_lo": lo.astype(f32), "g_hi": hi.astype(f32), "g_mat": gm, "g_hair": hp.astype(f32),
                "g_hair2": hq.astype(f32), "g_ska": np.asarray(gska, f32), "g_skb": np.asarray(gskb, f32),
                "g_sss": np.asarray(g_sss, f32), "g_sss_r": np.asarray(g_sss_r, f32)}
        if self.spectral:
            used = g_sss > 0  # only Gaussians with subsurface need a radius spectrum
            rc = np.zeros((n_g, 3))
            rk = np.ones(n_g)
            if used.any():
                rc[used], rk[used] = radius_spectra(g_sss_r[used])
            rows["g_sss_rc"], rows["g_sss_rk"] = rc.astype(f32), rk.astype(f32)
            rows["g_refl"] = (sp.uplift(alb) if g is not None else np.zeros((1, 3))).astype(f32)
        return rows

    def _add_chunk(self, row: int, n: int, lo: np.ndarray, hi: np.ndarray, hair: int) -> int:
        """Register rows [row, row + n) as one chunk with its own BVH; returns its handle."""
        bvh = wp.Bvh(self.g_lo[row:row + n], self.g_hi[row:row + n], leaf_size=CHUNK_LEAF)
        h = self._next_handle
        self._next_handle += 1
        self._chunks[h] = _Chunk(row, n, bvh, lo.min(axis=0), hi.max(axis=0), hair)
        return h

    def _build_tlas(self) -> None:
        """The top level: one box per chunk. Rebuilt whenever chunks come or go (a few thousand boxes)."""
        dev = self.device
        items = list(self._chunks.values())
        if items:
            lo = np.array([c.lo for c in items], np.float32)
            hi = np.array([c.hi for c in items], np.float32)
            blas = [c.bvh.id for c in items]
            base = [c.row for c in items]
        else:  # every chunk swapped out: one far box over an empty-handed BVH
            lo = hi = np.full((1, 3), 1e30, np.float32)
            blas, base = [self._empty[1].id], [0]
        self._tlas_lo = wp.array(lo, dtype=wp.vec3, device=dev)
        self._tlas_hi = wp.array(hi, dtype=wp.vec3, device=dev)
        self._tlas = wp.Bvh(self._tlas_lo, self._tlas_hi)
        t = SplatTree()
        t.tlas = self._tlas.id
        t.blas = wp.array(np.array(blas, dtype=np.uint64), dtype=wp.uint64, device=dev)
        t.base = wp.array(np.array(base, dtype=np.int32), dtype=int, device=dev)
        t.n = len(blas)
        t.fld = self.fields.tree
        t.vol = self.vol_tree
        self.gtree = t
        self.n_hair = sum(c.hair for c in items)

    @property
    def chunks(self) -> dict[int, tuple[int, int]]:
        """The resident chunks: handle -> (first row, rows)."""
        return {h: (c.row, c.n) for h, c in self._chunks.items()}

    def swap_chunks(self, remove=(), add=()) -> list[int]:
        """S2 streaming: drop the chunks ``remove`` (handles) and bring in ``add`` (Gaussians, one chunk each)
        without rebuilding anything else: each new chunk's rows are written into free rows and get their own BVH;
        only the top level is rebuilt. Returns the new chunks' handles (none for an empty chunk). Raises
        MemoryError, changing nothing, when the new chunks don't fit the free rows of ``splat_capacity``.
        Accumulated samples are dropped (the scene changed). ``scene.gaussians`` keeps the set the Renderer was
        made with; ``n_gaussians`` counts the resident splats. Not with the cache yet (its update sites and
        smooth-read neighbours are built once for the scene's rows)."""
        if self.cache is not None:
            raise NotImplementedError("swap_chunks with cache=True: the glued cache is built once per scene")
        remove, add = list(remove), [g for g in add if len(g)]
        free = _merge_runs(self._free + [(self._chunks[h].row, self._chunks[h].n) for h in remove])
        places = []  # first fit, checked before anything changes
        for g in add:
            k = next((i for i, (_r, m) in enumerate(free) if m >= len(g)), None)
            if k is None:
                raise MemoryError(f"no run of {len(g)} free splat rows (capacity {self.splat_capacity}, "
                                  f"{sum(m for _r, m in free)} free in {len(free)} runs)")
            row, m = free[k]
            free[k] = (row + len(g), m - len(g))
            places.append(row)
        for h in remove:
            del self._chunks[h]
        self._free = [(r, m) for r, m in free if m > 0]
        had_hair = self.n_hair > 0
        handles = []
        for g, row in zip(add, places):
            n = len(g)
            rows = self._splat_rows(g)
            for name, arr in rows.items():
                getattr(self, name)[row:row + n].assign(arr)
            hair = int((rows["g_surfel"] == 3).sum())
            handles.append(self._add_chunk(row, n, rows["g_lo"], rows["g_hi"], hair))
            sss = bool((rows["g_sss"] > 0).any() or (rows["g_skb"][:, 2] > 0).any())
            if (hair and not had_hair) or (sss and not self.has_sss):  # a feature the kernel was built without
                had_hair = had_hair or hair > 0
                self.has_sss = self.has_sss or sss
                self.kernel = kernel_for(self.spectral, had_hair, self.has_sss, bool(self.use_passes),
                                         self.n_principled > 0, self.use_cache, self.lamps_on, self.has_vol)
        self._build_tlas()
        self.n_gaussians = sum(c.n for h, c in self._chunks.items() if h != self._dummy)  # resident splats
        self.accum.zero_()
        self.samples = 0
        self.u_sum.zero_()
        self.u_samples = 0
        return handles

    def _upload_lamps(self, geo, dev, gidx: dict) -> Lamps:
        n = len(self.scene.materials)
        sa = np.zeros((n, 4), dtype=np.float32)
        sa[:, 3] = -2.0
        sb = np.zeros((n, 4), dtype=np.float32)
        for m, (direction, cos_half, smooth, centre) in geo.spot.items():
            sa[m] = (*direction, cos_half)
            sb[m] = (*centre, min(smooth, 1e30))
        la = Lamps()
        la.spot_a = wp.array(sa, dtype=wp.vec4, device=dev)
        la.spot_b = wp.array(sb, dtype=wp.vec4, device=dev)
        sun = geo.sun
        la.sun_on = int(sun is not None)
        if sun is None:
            sun = {"dir": (0.0, 0.0, 1.0), "cos": 1.0, "pdf": 0.0, "rgb": (0.0, 0.0, 0.0), "lightgroup": ""}
        la.sun_dir = wp.vec3(*map(float, sun["dir"]))
        la.sun_cos = float(sun["cos"])
        la.sun_pdf = float(sun["pdf"])
        la.p_sun = 0.5 if self.n_lights > 0 else 1.0
        rgb = np.asarray(sun["rgb"], dtype=np.float64)
        la.sun_rgb = wp.vec3(*map(float, rgb))
        la.sun_kind, la.sun_c, la.sun_k = 0, wp.vec3(0.0), 0.0
        if rgb.max() > 0:
            c, k = sp.emitter_spectrum_params(rgb)
            la.sun_kind, la.sun_c, la.sun_k = 1, wp.vec3(*map(float, c[0])), float(k[0] * sp.d65_norm())
        la.sun_lg = int(gidx.get(sun["lightgroup"], -1))
        la.mesh = self.lamp_mesh.id
        la.base = self.lamp_base
        la.n = self.n_lamp_tris
        return la

    def _upload_spectral(self, dev) -> None:
        mats = self.scene.materials
        refl = sp.uplift([m.albedo for m in mats])
        kind = np.zeros(len(mats), dtype=np.int32)
        ec = np.zeros((len(mats), 3))
        ek = np.zeros(len(mats))
        et = np.zeros(len(mats))
        for i, m in enumerate(mats):
            if not m.is_emissive:
                continue
            if m.blackbody_k > 0:
                kind[i], et[i] = 2, m.blackbody_k
                ek[i] = max(m.emission) * sp.blackbody_norm(m.blackbody_k)
            else:
                c, k = sp.emitter_spectrum_params(m.emission)
                kind[i], ec[i], ek[i] = 1, c[0], k[0] * sp.d65_norm()
        self.mat_refl = wp.array(refl.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mat_ekind = wp.array(kind, dtype=int, device=dev)
        self.mat_ec = wp.array(ec.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mat_ek = wp.array(ek.astype(np.float32), dtype=float, device=dev)
        self.mat_et = wp.array(et.astype(np.float32), dtype=float, device=dev)
        env = np.asarray(self.scene.environment, dtype=np.float64)
        if env.max() > 0:
            c, k = sp.emitter_spectrum_params(env)
            self.env_spec = (1, wp.vec3(*c[0]), float(k[0] * sp.d65_norm()))
        else:
            self.env_spec = (0, wp.vec3(0.0), 0.0)
        _, cmf, d65 = sp.tables()
        self.d65 = wp.array(d65.astype(np.float32), dtype=float, device=dev)
        self.cmf = wp.array(cmf.astype(np.float32), dtype=wp.vec3, device=dev)

    def reset(self) -> None:
        self.u_sum.zero_()
        self.u_samples = 0
        self.accum.zero_()
        self.passes.zero_()
        self.lg.zero_()
        self.samples = 0
        self.seconds = 0.0

    @property
    def scene(self) -> Scene:
        """The uploaded scene. With lamps it is a copy (lamps as meshes), so its cameras follow the caller's
        scene: moving ``scene.camera`` there moves the view here too (N8: before, a scene with lamps kept
        rendering the camera it was built with)."""
        s = self._scene
        if s is not self._src:
            s.camera, s.camera_prev, s.camera_next = self._src.camera, self._src.camera_prev, self._src.camera_next
        return s

    def move_field(self, i: int, matrix) -> None:
        """FR4: move field instance ``i`` (3x4 or 4x4 local-to-world). Its bricks, tiles and cache entries move with
        it (they are addressed through the brick, not the world), so the cache keeps its light; the next
        ``render`` writes the motion since the last one into the G-buffer (``field_prev``), and the denoiser
        reprojects through it instead of dropping its history. Samples accumulated so far show the old place, so they
        are dropped (``reset``), as ``swap_chunks`` does; the caller's scene gets the new matrix too."""
        if not 0 <= int(i) < len(self._f_now):
            raise IndexError(f"field instance {i}: the scene has {len(self._f_now)}")
        m = np.eye(4)
        m[:3, :] = np.asarray(matrix, dtype=np.float64)[:3]
        self.fields.set_matrix(int(i), m)
        self._f_now[i] = m
        for sc in {id(self._scene): self._scene, id(self._src): self._src}.values():
            sc.fields[i].matrix = m[:3].copy()
        self.reset()
        if self.cache is not None and self.cache.field is not None:
            self.cache.data.f_m.assign(self._f_now.astype(np.float32))

    def pose_shell(self, k: int, verts, normals=None) -> None:
        """FR9: shell ``k`` (``FieldUpload.shells``, in scene order) takes a new pose: the skin sheet's posed
        vertices (and normals; default from the posed triangles). Its bricks, tiles and cache entries stay glued to
        the rest store, so the cache keeps its light; the next ``render`` writes each point's motion since the last
        one into the G-buffer, so the denoiser keeps its history. Samples so far are dropped (``reset``)."""
        if not 0 <= int(k) < len(self.fields.shells):
            raise IndexError(f"shell {k}: the scene has {len(self.fields.shells)}")
        sh = self.fields.shells[int(k)]
        was = sh.posed, sh.posed_normals
        sh.pose(verts, normals)
        try:
            self.fields.set_shell(int(k), prev=self._sh_last[int(k)])
        except ValueError:  # a refused (folded) pose leaves the shell as it was drawn
            sh.posed, sh.posed_normals = was
            raise
        self.gtree.fld = self.fields.tree
        self.reset()

    def motion_to_prev(self) -> np.ndarray:
        """Per field instance, world now -> world at the previous ``render`` (4x4); identity for still ones."""
        return np.einsum("nij,njk->nik", self._f_last, np.linalg.inv(self._f_now)) if len(self._f_now) else np.zeros((0, 4, 4))

    def render(self, spp: int, seed: int = 0, chunk: int = 16, _image: bool = True) -> np.ndarray | None:
        """Adds ``spp`` samples per pixel and returns the running mean as an (h, w, 3) float32 image,
        row 0 at the top."""
        if len(self._f_now) and self.gbuf.on and not self._unbiased:
            # FR4: the motion since the last cached render (the one that writes the G-buffer the denoiser reads)
            self.field_prev.assign(self.motion_to_prev().astype(np.float32))
            self._f_last = self._f_now.copy()
            for k, sh in enumerate(self.fields.shells):  # FR9: posed bodies move point by point
                self.fields.set_shell_prev(k, self._sh_last[k])
                self._sh_last[k] = sh.posed_shell
        cam = self.scene.camera
        pos, right, up, fwd = cam.basis()
        tan_half = math.tan(math.radians(cam.fov_deg) / 2)
        px = 2.0 * tan_half / max(self.width, 1)
        if self.fields.tree.px_angle != px:  # FR6: footprint fade of the relief follows the camera
            self.fields.tree.px_angle = px
            self.gtree.fld = self.fields.tree
        # FR5: field levels of detail in cached (viewport) frames only; full paths and film frames trace level 0
        lod_spread = (2.0 * tan_half / self.width if self.field_lod and self.cache is not None and not self._unbiased
                      and not self.use_passes else 0.0)
        done = 0
        t0 = time.perf_counter()
        while done < spp:
            n = min(chunk, spp - done)
            cam_args = [wp.vec3(*pos), wp.vec3(*right), wp.vec3(*up), wp.vec3(*fwd), tan_half, self.width,
                        self.height, int(self.scene.max_bounces), self.samples + done, n, int(seed), self.accum,
                        self.passes, self.lg, self.mat_lg, self.env_lg, self.use_passes, self.sobol_dirs,
                        self.g_hair, self.g_hair2, self.hair_e, self.mat_pidx, self.g_mat, self.pmats, self.p_spec,
                        self.p_coat, self.p_sheen, self.p_tab, self.lamps]
            if self.spectral:
                wp.launch(self.kernel, dim=self.width * self.height, device=self.device, inputs=[
                    self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                    self.mat_refl, self.mat_ekind, self.mat_ec, self.mat_ek, self.mat_et,
                    self.light_tri, self.light_tree, self.n_lights,
                    self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_refl,
                    self.mat_sss, self.mat_sss_rc, self.mat_sss_rk, self.mat_sss_ior, self.mat_sss_rough,
                    self.g_sss, self.g_sss_rc, self.g_sss_rk, self.g_sss_ior, self.g_sss_rough,
                    self.mat_ska, self.mat_skb, self.g_ska, self.g_skb, self.skin_ta, self.skin_tb,
                    *self.env_spec, self.d65, self.cmf, *cam_args])
            else:
                wp.launch(self.kernel, dim=self.width * self.height, device=self.device, inputs=[
                    self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                    self.mat_albedo, self.mat_emit, self.light_tri, self.light_tree, self.n_lights,
                    self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                    self.mat_sss, self.mat_sss_r, self.mat_sss_ior, self.mat_sss_rough,
                    self.g_sss, self.g_sss_r, self.g_sss_ior, self.g_sss_rough,
                    self.mat_ska, self.mat_skb, self.g_ska, self.g_skb, self.skin_ta, self.skin_tb,
                    wp.vec3(*self.scene.environment), *cam_args, self.cache_data, self.gbuf, float(self.clamp_indirect),
                    float(lod_spread)])
            done += n
        wp.synchronize_device(self.device)
        self.seconds += time.perf_counter() - t0
        self.samples += spp
        return self.image() if _image else None

    def render_unbiased(self, spp: int = 1, seed: int = 0, chunk: int = 16) -> np.ndarray:
        """Still camera with the cache: adds ``spp`` full paths per pixel that never read the cache
        (as cache=False), kept apart from the cached samples; ``image()`` hands over from the cached
        image to them (_still_blend), so a still view converges to the unbiased image instead of
        stopping at the cache's bias. The cache needs no updates while the view is still."""
        if self.cache is None:
            raise RuntimeError("render_unbiased needs a Renderer made with cache=True")
        kern, accum, n0 = self.kernel, self.accum, self.samples
        self.kernel = kernel_for(False, self.n_hair > 0, self.has_sss, False, self.n_principled > 0, False,
                                 self.lamps_on, self.has_vol)
        self.accum, self.samples = self.u_sum, self.u_samples
        self._unbiased = True
        try:
            self.render(spp, seed=seed, chunk=chunk, _image=False)
            self.u_samples = self.samples
        finally:
            self.kernel, self.accum, self.samples = kern, accum, n0
            self._unbiased = False
        return self.image()

    def _still_blend(self) -> np.ndarray:
        """The still frame: the cached image counts as STILL_CACHE_WEIGHT full paths per pixel, so it
        hides the noise of the first full paths and its bias fades as K / (K + n). Measured on CPU
        (README, "Still camera"): a control variate on the cache gave no less noise, and weights
        estimated from the image itself were biased or never let go of the cache."""
        return self.frame_device().numpy().reshape(self.height, self.width, 3).astype(np.float64)

    def frame_device(self) -> wp.array:
        """FR5: the running mean on the device (one wp.vec3 a pixel, row 0 at the top, linear Rec.709; the still
        blend when full paths have been added), for the viewport's display transform: no read back."""
        n = self.u_samples
        k = float(STILL_CACHE_WEIGHT) if self.samples and n else 0.0
        if getattr(self, "_blend_buf", None) is None:
            self._blend_buf = wp.zeros(self.width * self.height, dtype=wp.vec3, device=self.device)
        if n == 0 and self.samples == 0:
            self._blend_buf.zero_()
            return self._blend_buf
        if n == 0:  # the cached mean alone
            wa, wb = 1.0 / self.samples, 0.0
        else:  # blended on the device, one read back (two read backs at 1080p cost more than the frame)
            wa, wb = k / ((k + n) * max(self.samples, 1)), 1.0 / (k + n)
        wp.launch(_blend_kernel, dim=self.width * self.height, device=self.device,
                  inputs=[self.accum, self.u_sum, wa, wb, self._blend_buf])
        return self._blend_buf

    def update_cache(self, rays: int = CACHE_RAYS, seed: int | None = None) -> float:
        """One frame of N3 cache updates (``rays`` NEE + cosine rays per entry and side); returns seconds.
        Call it once per viewport frame; the cache follows moving and deforming surfaces by itself."""
        if self.cache is None:
            raise RuntimeError("this Renderer was made without cache=True")
        c = self.cache
        t0 = time.perf_counter()
        if c.n_threads:
            wp.launch(cache_update_kernel, dim=c.n_threads, device=self.device, inputs=[
                self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                self.mat_albedo, self.mat_emit, self.light_tri, self.light_tree, self.n_lights,
                self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                self.mat_pidx, self.g_mat, self.pmats, wp.vec3(*self.scene.environment), self.lamps,
                c.data, c.u_prim, c.u_cell, c.u_side, int(c.frames if seed is None else seed) + 7919, int(rays),
                float(ALPHA_MIN), int(self.young_cnt), int(self.view_weighted), wp.vec3(*self.scene.camera.basis()[0]), 0])
        fc = c.field
        if fc is not None and fc.n_sites:  # FR4: the field's brick-facing entries
            if getattr(self, "_f_side", None) is None:  # field entries are one-sided: side 0 (outside) only
                self._f_side = wp.zeros(fc.n_sites, dtype=int, device=self.device)
            wp.launch(cache_update_kernel, dim=fc.n_sites, device=self.device, inputs=[
                self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                self.mat_albedo, self.mat_emit, self.light_tri, self.light_tree, self.n_lights,
                self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                self.mat_pidx, self.g_mat, self.pmats, wp.vec3(*self.scene.environment), self.lamps,
                c.data, fc.u_inst, fc.u_ent, self._f_side, int(c.frames if seed is None else seed) + 15485863, int(rays),
                float(ALPHA_MIN), int(self.young_cnt), int(self.view_weighted), wp.vec3(*self.scene.camera.basis()[0]), 1])
        if c.sss_threads:
            wp.launch(cache_sss_kernel, dim=c.sss_threads, device=self.device, inputs=[
                self.mesh.id, self.verts, self.tris, self.tri_mat, self.mat_albedo,
                self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                self.mat_sss_r, self.mat_sss_ior, self.mat_sss_rough, self.g_sss_r, self.g_sss_ior, self.g_sss_rough,
                self.mat_ska, self.mat_skb, self.g_ska, self.g_skb, self.skin_ta, self.skin_tb,
                c.data, c.s_prim, c.s_cell, int(c.frames if seed is None else seed) + 104729, int(rays),
                float(ALPHA_MIN), wp.vec3(*self.scene.camera.basis()[0]), 0])
        if c.f_sss_threads:  # FR4: N3b on the field's brick facings
            wp.launch(cache_sss_kernel, dim=c.f_sss_threads, device=self.device, inputs=[
                self.mesh.id, self.verts, self.tris, self.tri_mat, self.mat_albedo,
                self.gtree, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                self.mat_sss_r, self.mat_sss_ior, self.mat_sss_rough, self.g_sss_r, self.g_sss_ior, self.g_sss_rough,
                self.mat_ska, self.mat_skb, self.g_ska, self.g_skb, self.skin_ta, self.skin_tb,
                c.data, c.fs_inst, c.fs_ent, int(c.frames if seed is None else seed) + 179424673, int(rays),
                float(ALPHA_MIN), wp.vec3(*self.scene.camera.basis()[0]), 1])
        if c.n_nodes:  # N7: the smooth read's lattice nodes, from this frame's cells
            wp.launch(cache_nodes_kernel, dim=2 * c.n_nodes, device=self.device, inputs=[
                self.verts, self.tris, c.data, c.nd_tri, c.nd_ij, c.nd_mate, c.v_off, c.v_tris, float(CREASE_COS)])
        wp.synchronize_device(self.device)
        c.frames += 1
        return time.perf_counter() - t0

    def render_for(self, seconds: float, seed: int = 0, chunk: int = 4) -> np.ndarray:
        """Renders until ``seconds`` of wall time have passed (equal-time comparisons)."""
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.render(chunk, seed=seed, chunk=chunk)
        return self.image()

    def image(self, space: str = "srgb") -> np.ndarray:
        """The running mean, (h, w, 3) float32, row 0 at the top, in linear ``srgb`` (Rec.709),
        ``acescg`` or ``xyz``."""
        if self.u_samples:
            img = self._still_blend()
        else:
            img = self.accum.numpy().reshape(self.height, self.width, 3).astype(np.float64) / max(self.samples, 1)
        xyz = img if self.spectral else img @ sp.SRGB_TO_XYZ.T
        if not self.spectral and space == "srgb":
            return img.astype(np.float32)
        return sp.xyz_to(xyz, space)

    def _to_space(self, img: np.ndarray, space: str) -> np.ndarray:
        xyz = img if self.spectral else img @ sp.SRGB_TO_XYZ.T
        if not self.spectral and space == "srgb":
            return img.astype(np.float32)
        return sp.xyz_to(xyz, space)

    def light_passes(self, space: str = "srgb") -> dict[str, np.ndarray]:
        """Running means of the light passes (``Renderer(passes=True)``; zeros otherwise), (h, w, 3) each,
        same colour space rule as ``image``:
        ``emit`` and ``env`` (seen directly by the camera), then ``diff_``, ``gloss_`` and ``trans_``
        ``direct`` / ``indirect`` (light on the first surface, its colour included, split by that
        surface's closures as Cycles does). They add up to ``image``."""
        npix = self.width * self.height
        raw = self.passes.numpy().reshape(N_LIGHT_PASSES, self.height, self.width, 3).astype(np.float64)
        raw /= max(self.samples, 1)
        names = LIGHT_PASS_NAMES
        return {k: self._to_space(raw[i], space) for i, k in enumerate(names)} if npix else {}

    def light_group_images(self, space: str = "srgb") -> dict[str, np.ndarray]:
        """Running mean per light group (``Material.lightgroup``, ``Scene.environment_lightgroup``)."""
        if not self.light_groups:
            return {}
        raw = self.lg.numpy().reshape(len(self.light_groups), self.height, self.width, 3).astype(np.float64)
        raw /= max(self.samples, 1)
        return {g: self._to_space(raw[i], space) for i, g in enumerate(self.light_groups)}

    @property
    def stats(self) -> RenderStats:
        return RenderStats(self.samples, self.seconds, str(self.device))


def render(scene: Scene, spp: int = 64, seed: int = 0, device: str | None = None, spectral: bool = False) -> np.ndarray:
    return Renderer(scene, device=device, spectral=spectral).render(spp, seed=seed)
