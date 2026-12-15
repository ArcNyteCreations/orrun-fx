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

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

from . import field_gpu as FG
from .field_gpu import APRON3, KEY_Y, FieldTree, find_brick, sample_brick_e, smooth_gradient

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

CACHE_CELLS = 1 << 18  # target number of triangle cells (both sides counted once)
MAX_RES = 64
SPLAT_K = 8  # N8: neighbours per surfel for the splat smooth read
SPLAT_REACH = 3.0  # ... searched within this many of the surfel's own scale
CREASE_COS = 0.8  # N7: nodes are shared only between faces within ~37 degrees of each other
ALPHA_MIN = 0.03  # moving-average weight once an entry has settled (about 30 frames of memory)
# FR4: entries glued to the unified field's brick facings
FIELD_CELLS = 1 << 18  # target number of field entries (all instances); sets the facing resolution
FIELD_RES = (8, 4, 2, 1)  # entries a side of a brick facing, the finest that fits FIELD_CELLS (8 = one per cell)
FIELD_GAP = 2.0  # cells: samples of one brick facing further apart than this along its axis are two sheets
FIELD_PLANE_TOL = 2.0  # cells (at least): the smooth read skips entries whose patch lies this far off the hit's plane


@wp.struct
class CacheData:
    """Entry k, side s lives at e[2 k + s]. Triangle t's cells start at entry tri_off[t], a tri_res x
    tri_res square of which the cells with i + j < res cover the triangle; Gaussian g is entry g_base + g."""
    e: wp.array(dtype=wp.vec3)
    cnt: wp.array(dtype=float)
    wt: wp.array(dtype=float)  # N9: moving average of the update weight (a surfel's visible share)
    ei: wp.array(dtype=wp.vec3)  # indirect part of e (N3c: the camera's hit reads it directly)
    su: wp.array(dtype=float)  # N3c: unshadowed / shadowed direct light (luminance), moving averages
    ss: wp.array(dtype=float)
    l: wp.array(dtype=wp.vec3)  # N3b: light leaving a subsurface entry (walk from it, cache at the exit)
    lcnt: wp.array(dtype=float)
    tri_off: wp.array(dtype=int)
    tri_res: wp.array(dtype=int)
    g_base: int
    on: int
    # N7 smooth read: the cells resampled to the lattice nodes (i, j), i + j <= res, of each triangle (node
    # k, side s at 2 k + s from tri_noff[t]); a node on a mesh vertex is shared with the triangles around it
    n_e: wp.array(dtype=wp.vec3)  # node copies of ei, l, su, ss (the camera's hit reads these)
    n_l: wp.array(dtype=wp.vec3)
    n_su: wp.array(dtype=float)
    n_ss: wp.array(dtype=float)
    tri_noff: wp.array(dtype=int)
    # N8 smooth read of splats: each surfel's nearest surfels (g_k per row, -1 = none), glued like the entries
    g_nbr: wp.array(dtype=int, ndim=2)
    g_k: int
    # FR4 field entries, glued to level-0 brick facings (FieldCache). Entry k = f_base + f_ibase[inst] + s, where s
    # is the store-local entry: a brick facing's R x R entries start at f_slot[6 b + facing] (-1 = none), and a
    # second sheet of the same facing (past f_split[6 b + facing] cells along its axis) has the next R x R
    f_base: int
    f_res: int
    f_smooth: int  # 1: the camera reads facing entries bilinearly (field_smooth); 0: its own entry
    f_ibase: wp.array(dtype=int)  # per instance: its first entry, from f_base
    f_soff: wp.array(dtype=int)  # per instance: its store's first entry in the per-store arrays below
    f_slot: wp.array(dtype=int)  # per brick row x 6 facings: store-local first entry
    f_split: wp.array(dtype=float)  # per brick row x 6: the depth (cells, along the facing's axis) between sheets
    f_cen: wp.array(dtype=wp.vec3)  # per store entry: mean of its surface samples (its brick's cells)
    f_brick: wp.array(dtype=int)  # per store entry: its brick row
    f_s_off: wp.array(dtype=int)  # per store entry (+1): its surface samples (CSR) ...
    f_s_p: wp.array(dtype=wp.vec3)  # ... in its brick's cells
    f_s_n: wp.array(dtype=wp.vec3)  # ... and their local unit normals
    f_m: wp.array(dtype=wp.mat44)  # per instance: local -> world (update rays start in world space)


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
def tri_bary(x: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec2:
    """Barycentrics (b, c) of x in triangle abc, clamped into the triangle."""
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
    if bb + bc > 1.0:
        sc = 1.0 / (bb + bc)
        bb = bb * sc
        bc = bc * sc
    return wp.vec2(bb, bc)


@wp.func
def node_index(i: int, j: int, res: int) -> int:
    """Lattice node (i, j), i + j <= res, numbered row by row (row i holds res + 1 - i nodes)."""
    return i * (res + 1) - (i * (i - 1)) / 2 + j


@wp.struct
class NodeW:
    """Three lattice nodes (entry indices into the n_* arrays) and their linear weights."""
    k0: int
    k1: int
    k2: int
    w0: float
    w1: float
    w2: float


@wp.func
def node_weights(cd: CacheData, prim: int, x: wp.vec3, d: wp.vec3, ng: wp.vec3,
                 verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2)) -> NodeW:
    """The smooth (piecewise-linear) read of triangle prim at x, seen along d: the lattice sub-triangle
    holding x and x's weights in it."""
    side = int(0)
    if wp.dot(ng, d) > 0.0:
        side = 1
    a = verts[tris[prim, 0]]
    b = verts[tris[prim, 1]]
    c = verts[tris[prim, 2]]
    res = cd.tri_res[prim]
    bc2 = tri_bary(x, a, b, c)
    fx = bc2[0] * float(res)
    fy = bc2[1] * float(res)
    i0 = wp.min(int(fx), res - 1)
    j0 = wp.min(int(fy), res - 1 - i0)
    s = fx - float(i0)
    t = fy - float(j0)
    base = cd.tri_noff[prim]
    r = NodeW()
    if s + t <= 1.0 or i0 + j0 + 2 > res:
        r.k0 = 2 * (base + node_index(i0, j0, res)) + side
        r.k1 = 2 * (base + node_index(i0 + 1, j0, res)) + side
        r.k2 = 2 * (base + node_index(i0, j0 + 1, res)) + side
        r.w1 = wp.clamp(s, 0.0, 1.0)
        r.w2 = wp.clamp(t, 0.0, 1.0 - r.w1)
        r.w0 = 1.0 - r.w1 - r.w2
    else:
        r.k0 = 2 * (base + node_index(i0 + 1, j0 + 1, res)) + side
        r.k1 = 2 * (base + node_index(i0 + 1, j0, res)) + side
        r.k2 = 2 * (base + node_index(i0, j0 + 1, res)) + side
        r.w0 = s + t - 1.0
        r.w1 = 1.0 - t
        r.w2 = 1.0 - s
    return r


@wp.func
def splat_smooth_e(cd: CacheData, g: int, ce: int, xp: wp.vec3, d: wp.vec3, g_pos: wp.array(dtype=wp.vec3),
                   g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3)) -> wp.vec3:
    """N8: the camera's read of surfel g's cache at xp (entry ce): a Gaussian-weighted mean over g and its
    nearest surfels (Shepard interpolation, width = g's own scale), each on the side d sees, so a splat
    surface shows smooth light instead of one flat value per splat."""
    h = 1.0 / wp.max(g_inv_s[g][0], 1.0e-12)
    inv2h2 = 0.5 / (h * h)
    w0 = wp.exp(-wp.length_sq(xp - g_pos[g]) * inv2h2)
    acc = cd.e[ce] * w0
    wsum = w0
    for k in range(cd.g_k):
        j = cd.g_nbr[g, k]
        if j < 0:
            break
        rt = g_rt[j]
        side = int(0)
        if wp.dot(wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2]), d) > 0.0:
            side = 1
        idx = 2 * (cd.g_base + j) + side
        if cd.cnt[idx] >= 4.0:
            w = wp.exp(-wp.length_sq(xp - g_pos[j]) * inv2h2)
            acc += cd.e[idx] * w
            wsum += w
    if wsum < 1.0e-12:
        return cd.e[ce]
    return acc / wsum


# -- FR4: entries glued to brick facings ----------------------------------------------------------------------------
@wp.func
def facing_pick(nl: wp.vec3, second: int) -> int:
    """The brick facing (2 axis + 1 if negative) of local normal ``nl``: its dominant axis (``second`` = 1: the next
    one), as FR2's tile pick (field_gpu.field_shade) and the entry layout (FieldCache) choose it."""
    ax = wp.vec3(wp.abs(nl[0]), wp.abs(nl[1]), wp.abs(nl[2]))
    a0 = int(0)
    if ax[1] > ax[a0]:
        a0 = 1
    if ax[2] > ax[a0]:
        a0 = 2
    if second == 1:
        a1 = (a0 + 1) % 3
        a2 = (a0 + 2) % 3
        if ax[a2] > ax[a1] or (ax[a2] == ax[a1] and a2 < a1):
            a1 = a2
        a0 = a1
    f = 2 * a0
    if nl[a0] < 0.0:
        f += 1
    return f


@wp.func
def facing_uv(f: int, p: wp.vec3) -> wp.vec2:
    """In-facing coords of brick-cell point ``p`` (the tiles' axes: x:(y,z) y:(x,z) z:(x,y)), in cells."""
    a = f // 2
    if a == 0:
        return wp.vec2(p[1], p[2])
    if a == 1:
        return wp.vec2(p[0], p[2])
    return wp.vec2(p[0], p[1])


@wp.func
def facing_base(cd: CacheData, b: int, f: int, depth: float) -> int:
    """Store-local first entry of brick row ``b``'s facing ``f`` at ``depth`` cells along its axis; -1 = none."""
    s = cd.f_slot[6 * b + f]
    if s >= 0 and depth > cd.f_split[6 * b + f]:
        s += cd.f_res * cd.f_res
    return s


@wp.func
def field_slot(cd: CacheData, b: int, p: wp.vec3, nl: wp.vec3) -> int:
    """Store-local entry of a field point (brick row ``b``, brick cells ``p``, local unit normal ``nl``): its
    dominant facing's, else the second facing's (as the tiles fall back); -1 if the brick has neither."""
    f = facing_pick(nl, 0)
    s = facing_base(cd, b, f, p[f // 2])
    if s < 0:
        f = facing_pick(nl, 1)
        s = facing_base(cd, b, f, p[f // 2])
    if s < 0:
        return -1
    r = cd.f_res
    uv = facing_uv(f, p) * (float(r) / 8.0)
    iu = wp.clamp(int(wp.floor(uv[0])), 0, r - 1)
    iv = wp.clamp(int(wp.floor(uv[1])), 0, r - 1)
    return s + iv * r + iu


@wp.func
def field_entry(cd: CacheData, inst: int, b: int, p: wp.vec3, nl: wp.vec3, ng: wp.vec3, d: wp.vec3) -> int:
    """Index into cd.e of a field hit seen along ``d`` (outside only: field surfaces are closed); -1 = none."""
    if cd.f_res == 0 or b < 0 or wp.dot(ng, d) > 0.0:
        return -1
    s = field_slot(cd, b, p, nl)
    if s < 0:
        return -1
    return 2 * (cd.f_base + cd.f_ibase[inst] + s)


@wp.func
def cache_entry(cd: CacheData, kind: int, prim: int, x: wp.vec3, d: wp.vec3, ng: wp.vec3,
                verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
                g_rt: wp.array(dtype=wp.mat33), g_surfel: wp.array(dtype=int),
                fb: int, fp: wp.vec3, fn: wp.vec3) -> int:
    """Index into cd.e for a hit of ray direction d (kind 1 triangle with geometric normal ng, kind 2
    Gaussian, kind 3 field: instance prim, brick row fb, brick cells fp, local normal fn); -1 = no entry
    (hair, a field brick with no entries, the inside of a field surface)."""
    if kind == 3:
        return field_entry(cd, prim, fb, fp, fn, ng, d)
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


@wp.struct
class FieldRead:
    """The smooth read of the field entries around a camera hit (``field_smooth``); ``w`` = 0: none settled."""
    w: float
    su: float
    ss: float
    ei: wp.vec3
    lw: float
    l: wp.vec3


@wp.func
def _nb_row(fld: FieldTree, inst: int, b: int, o: wp.vec3) -> int:
    """Row of the brick at offset ``o`` (each -1, 0 or 1 bricks) from row ``b``; -1 = absent."""
    if o[0] == 0.0 and o[1] == 0.0 and o[2] == 0.0:
        return b
    n = int(wp.abs(o[0]) + wp.abs(o[1]) + wp.abs(o[2]))
    if n == 1:
        for k in range(3):
            if o[k] > 0.0:
                return fld.b_nb[b * 6 + 2 * k]
            if o[k] < 0.0:
                return fld.b_nb[b * 6 + 2 * k + 1]
    ky = wp.int64(KEY_Y)
    return find_brick(fld, inst, fld.b_key[b] + (wp.int64(int(o[0])) * ky + wp.int64(int(o[1]))) * ky + wp.int64(int(o[2])))


@wp.func
def field_smooth(cd: CacheData, fld: FieldTree, inst: int, b: int, p: wp.vec3, nl: wp.vec3) -> FieldRead:
    """FR4 smooth read (the field's N7): the settled entries of the hit's facing around ``p``, bilinear between their
    patch centres and across brick borders (the neighbour brick's same facing), so no flat patches or seams show.
    An entry whose samples lie off the hit's tangent plane (another sheet, the far side of a thin part) is left out,
    so light does not leak through: the reason the cache is glued to the surface and not to a grid."""
    out = FieldRead()
    f = facing_pick(nl, 0)
    if facing_base(cd, b, f, p[f // 2]) < 0:
        f = facing_pick(nl, 1)
    a = f // 2
    ua = (a + 1) % 3  # in-facing axes as facing_uv orders them
    va = (a + 2) % 3
    if a == 1:
        ua = 0
        va = 2
    r = cd.f_res
    pc = 8.0 / float(r)  # an entry's patch, in cells
    uv = facing_uv(f, p) / pc - wp.vec2(0.5, 0.5)
    i0 = int(wp.floor(uv[0]))
    j0 = int(wp.floor(uv[1]))
    fu = uv[0] - float(i0)
    fv = uv[1] - float(j0)
    tol = wp.max(FIELD_PLANE_TOL, 0.5 * pc)
    base = cd.f_ibase[inst]
    soff = cd.f_soff[inst]
    for k in range(4):
        i = i0 + (k & 1)
        j = j0 + (k >> 1)
        w = fu
        if (k & 1) == 0:
            w = 1.0 - fu
        if (k >> 1) == 0:
            w = w * (1.0 - fv)
        else:
            w = w * fv
        if w <= 0.0:
            continue
        # which brick holds patch (i, j): its own, or the neighbour along the facing's in-plane axes
        o = wp.vec3(0.0)
        ii = i
        jj = j
        if i < 0:
            o[ua] = -1.0
            ii = i + r
        elif i >= r:
            o[ua] = 1.0
            ii = i - r
        if j < 0:
            o[va] = -1.0
            jj = j + r
        elif j >= r:
            o[va] = 1.0
            jj = j - r
        bn = _nb_row(fld, inst, b, o)
        if bn < 0:
            continue
        pn = p - o * 8.0
        s = facing_base(cd, bn, f, pn[a])
        if s < 0:
            continue
        s = s + jj * r + ii
        if wp.abs(wp.dot(cd.f_cen[soff + s] - pn, nl)) > tol:
            continue
        idx = 2 * (cd.f_base + base + s)
        if cd.cnt[idx] >= 4.0:
            out.w += w
            out.su += cd.su[idx] * w
            out.ss += cd.ss[idx] * w
            out.ei += cd.ei[idx] * w
        if cd.lcnt[idx] > 0.0:
            out.lw += w
            out.l += cd.l[idx] * w
    if out.w > 0.0:
        out.su = out.su / out.w
        out.ss = out.ss / out.w
        out.ei = out.ei / out.w
    if out.lw > 0.0:
        out.l = out.l / out.lw
    return out


@wp.kernel
def field_samples_kernel(fld: FieldTree, inst: int, row0: int, ok: wp.array(dtype=int), sp: wp.array(dtype=wp.vec3),
                         sn: wp.array(dtype=wp.vec3)):
    """One surface sample per level-0 cell the surface crosses: the cell centre taken onto the surface by Newton
    steps on the store's distance (sharp-edge cells by their planes), kept if it lands in its own cell, so the
    samples cover the surface about evenly; with its smooth local normal (the renderer's own)."""
    tid = wp.tid()
    b = row0 + tid // 512
    c = tid % 512
    cx = c % 8
    cy = (c // 8) % 8
    cz = c // 64
    ok[tid] = 0
    base = b * APRON3
    lo = float(1.0e30)
    hi = float(-1.0e30)
    for k in range(8):
        v = float(fld.apron[base + (cx + (k & 1)) + FG.APRON * (cy + ((k >> 1) & 1)) + FG.APRON * FG.APRON * (cz + ((k >> 2) & 1))])
        lo = wp.min(lo, v)
        hi = wp.max(hi, v)
    if lo > 0.0 or hi < 0.0:
        return
    p = wp.vec3(float(cx) + 0.5, float(cy) + 0.5, float(cz) + 0.5)
    for _it in range(8):
        dist = sample_brick_e(fld, b, p)
        g = smooth_gradient(fld, inst, b, p)
        g2 = wp.dot(g, g)
        if g2 <= 1.0e-12:
            return
        p = p - g * (dist / g2)
    if wp.abs(sample_brick_e(fld, b, p)) > 0.02:
        return
    lo3 = wp.vec3(float(cx), float(cy), float(cz))
    for k in range(3):
        if p[k] < lo3[k] or p[k] >= lo3[k] + 1.0:
            return
    g = smooth_gradient(fld, inst, b, p)
    if wp.length(g) <= 0.0:
        return
    ok[tid] = 1
    sp[tid] = p
    sn[tid] = wp.normalize(g)


def _sheets(depth: np.ndarray, key: np.ndarray, n: int) -> np.ndarray:
    """Per brick facing (``key`` = 6 row + facing of each sample), the depth between two sheets: the middle of the
    widest gap between its samples' depths if wider than FIELD_GAP, else +inf (one sheet). A third sheet in one
    brick facing (rare at 8 cells) joins the nearer."""
    split = np.full(n, np.inf, np.float32)
    if not len(key):
        return split
    o = np.lexsort((depth, key))
    k, dd = key[o], depth[o]
    same = k[1:] == k[:-1]
    gap = np.where(same, dd[1:] - dd[:-1], -1.0)
    best = np.full(n, -1.0)
    np.maximum.at(best, k[1:], gap)
    hit = same & (gap == best[k[1:]]) & (gap > FIELD_GAP)
    split[k[1:][hit]] = 0.5 * (dd[1:][hit] + dd[:-1][hit])
    return split


class FieldCache:
    """FR4: the field's cache entries, glued to level-0 brick facings. Each level-0 cell the surface crosses gives a
    surface sample (``field_samples_kernel``); a sample belongs to its brick's dominant facing (as the tiles), and
    each brick facing holds R x R entries (one per patch of 8/R cells), twice where two sheets of the same facing
    pass through the brick. An entry's update rays start at its samples, so it holds the light of its own bit of
    surface; instances of one store share the layout and each has its own entries. Entries are addressed through
    the brick, so they move with the instance (and, FR9, with a posed body's rest store)."""

    def __init__(self, upload, device, cells: int = FIELD_CELLS, res: int | None = None):
        t = upload.tree
        dev = device
        self.n_inst = int(t.n)
        n_rows = int(getattr(upload, "n_rows", upload.n_bricks))  # FR5: coarse rows too (they have no entries)
        inst_base = t.inst_base.numpy() if self.n_inst else np.zeros(0, np.int32)
        inst_nb = t.inst_nb.numpy() if self.n_inst else np.zeros(0, np.int32)
        stores: dict[int, int] = {}  # first row -> store index
        rep, rows0, nrows = [], [], []
        for i in range(self.n_inst):
            r0 = int(inst_base[i])
            if r0 not in stores:
                stores[r0] = len(rep)
                rep.append(i)
                rows0.append(r0)
                nrows.append(int(inst_nb[i]))
        # surface samples of every store
        samp = []
        for st in range(len(rep)):
            n = nrows[st] * 512
            ok = wp.zeros(max(n, 1), dtype=int, device=dev)
            sp = wp.zeros(max(n, 1), dtype=wp.vec3, device=dev)
            sn = wp.zeros(max(n, 1), dtype=wp.vec3, device=dev)
            if n:
                wp.launch(field_samples_kernel, dim=n, device=dev, inputs=[t, rep[st], rows0[st], ok, sp, sn])
            keep = np.nonzero(ok.numpy()[:n])[0]
            samp.append((rows0[st] + keep // 512, sp.numpy()[keep].astype(np.float64), sn.numpy()[keep].astype(np.float64)))
        # facing of each sample, sheets per brick facing, then the resolution that fits the budget
        lay = []
        n_face_entries = 0  # R x R units over all instances
        uses = np.zeros(len(rep), np.int64)
        for i in range(self.n_inst):
            uses[stores[int(inst_base[i])]] += 1
        for st, (row, p, nrm) in enumerate(samp):
            ax = np.abs(nrm)
            a0 = np.argmax(ax, axis=1)  # first maximum, as facing_pick's strict compare
            f = 2 * a0 + (nrm[np.arange(len(nrm)), a0] < 0)
            depth = p[np.arange(len(p)), a0]
            key = 6 * row + f
            split = _sheets(depth, key, 6 * n_rows)
            layer = (depth > split[key]).astype(np.int64)
            used = np.zeros(6 * n_rows, np.int64)
            np.maximum.at(used, key, layer + 1)  # sheets in each brick facing (0, 1, 2)
            lay.append((f, key, layer, split, used))
            n_face_entries += int(used.sum()) * int(uses[st])
        if res is None:
            res = next((r for r in FIELD_RES if n_face_entries * r * r <= cells), FIELD_RES[-1])
        self.res = int(res) if n_face_entries else 0
        r = max(self.res, 1)
        rr = r * r
        slot = np.full(6 * max(n_rows, 1), -1, np.int64)
        split_all = np.full(6 * max(n_rows, 1), np.inf, np.float32)
        cen_all, brick_all, sp_all, sn_all, cnt_all = [], [], [], [], []
        store_first, store_n = [], []
        total = 0
        for st, ((row, p, nrm), (f, key, layer, split, used)) in enumerate(zip(samp, lay)):
            r0, nr = rows0[st], nrows[st]
            keys = np.arange(6 * r0, 6 * (r0 + nr))
            u = used[keys]
            first = np.concatenate([[0], np.cumsum(u * rr)[:-1]]) if len(u) else np.zeros(0, np.int64)
            slot[keys] = np.where(u > 0, first, -1)
            split_all[keys] = split[keys]
            n_ent = int(u.sum()) * rr
            uv = np.where((f // 2 == 0)[:, None], p[:, [1, 2]], np.where((f // 2 == 1)[:, None], p[:, [0, 2]], p[:, [0, 1]]))
            iuv = np.clip(np.floor(uv * (r / 8.0)).astype(np.int64), 0, r - 1)
            ent = slot[key] + layer * rr + iuv[:, 1] * r + iuv[:, 0]
            o = np.argsort(ent, kind="stable")
            cnt = np.bincount(ent, minlength=n_ent)
            cen = np.zeros((n_ent, 3))
            for k in range(3):
                cen[:, k] = np.bincount(ent, weights=p[:, k], minlength=n_ent)
            cen /= np.maximum(cnt, 1)[:, None]
            brick = np.zeros(n_ent, np.int64)
            brick[ent] = row
            # entries with no samples: centred on their patch, never updated, never read (cnt stays 0)
            empty = cnt == 0
            cen[empty] = np.nan
            cen_all.append(cen)
            brick_all.append(brick)
            cnt_all.append(cnt)
            sp_all.append(p[o])
            sn_all.append(nrm[o])
            store_first.append(total)
            store_n.append(n_ent)
            total += n_ent
        cnt_cat = np.concatenate(cnt_all) if cnt_all else np.zeros(0, np.int64)
        s_off = np.concatenate([[0], np.cumsum(cnt_cat)]).astype(np.int32)
        ibase, soff = [], []
        acc = 0
        for i in range(self.n_inst):
            st = stores[int(inst_base[i])]
            ibase.append(acc)
            soff.append(store_first[st])
            acc += store_n[st]
        self.n_entries = int(acc)
        # update sites: (instance, store-local entry) of every entry with samples
        si, se = [], []
        for i in range(self.n_inst):
            st = stores[int(inst_base[i])]
            e = np.nonzero(cnt_all[st] > 0)[0]
            si.append(np.full(len(e), i, np.int32))
            se.append(e.astype(np.int32))
        self.np_inst = np.concatenate(si) if si else np.zeros(0, np.int32)
        self.np_ent = np.concatenate(se) if se else np.zeros(0, np.int32)
        self.n_sites = int(len(self.np_inst))
        self.n_samples = int(s_off[-1])
        self.u_inst = wp.array(self.np_inst if self.n_sites else np.zeros(1, np.int32), dtype=int, device=dev)
        self.u_ent = wp.array(self.np_ent if self.n_sites else np.zeros(1, np.int32), dtype=int, device=dev)
        cen_cat = np.concatenate(cen_all) if cen_all else np.zeros((0, 3))
        self.cen = cen_cat
        self.arrays = {
            "f_ibase": wp.array(np.array(ibase or [0], np.int32), dtype=int, device=dev),
            "f_soff": wp.array(np.array(soff or [0], np.int32), dtype=int, device=dev),
            "f_slot": wp.array(slot.astype(np.int32), dtype=int, device=dev),
            "f_split": wp.array(np.minimum(split_all, 3.0e38).astype(np.float32), dtype=float, device=dev),
            "f_cen": wp.array(np.nan_to_num(cen_cat, nan=1.0e30).astype(np.float32) if len(cen_cat) else np.zeros((1, 3), np.float32),
                              dtype=wp.vec3, device=dev),
            "f_brick": wp.array(np.concatenate(brick_all).astype(np.int32) if brick_all and total else np.zeros(1, np.int32),
                                dtype=int, device=dev),
            "f_s_off": wp.array(s_off, dtype=int, device=dev),
            "f_s_p": wp.array(np.concatenate(sp_all).astype(np.float32) if self.n_samples else np.zeros((1, 3), np.float32),
                              dtype=wp.vec3, device=dev),
            "f_s_n": wp.array(np.concatenate(sn_all).astype(np.float32) if self.n_samples else np.zeros((1, 3), np.float32),
                              dtype=wp.vec3, device=dev),
        }
        self.f_m = field_matrices(upload, dev)


def field_matrices(upload, device) -> wp.array:
    """Per instance local -> world (the inverse of the tree's world -> local), for update rays."""
    if not upload.tree.n:
        return wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)
    inv = upload.tree.inst_inv.numpy().astype(np.float64)
    return wp.array(np.linalg.inv(inv).astype(np.float32), dtype=wp.mat44, device=device)


def _no_field(cd: CacheData, device) -> None:
    cd.f_base = 0
    cd.f_res = 0
    cd.f_smooth = 1
    cd.f_ibase = wp.zeros(1, dtype=int, device=device)
    cd.f_soff = wp.zeros(1, dtype=int, device=device)
    cd.f_slot = wp.full(6, -1, dtype=int, device=device)
    cd.f_split = wp.zeros(6, dtype=float, device=device)
    cd.f_cen = wp.zeros(1, dtype=wp.vec3, device=device)
    cd.f_brick = wp.zeros(1, dtype=int, device=device)
    cd.f_s_off = wp.zeros(2, dtype=int, device=device)
    cd.f_s_p = wp.zeros(1, dtype=wp.vec3, device=device)
    cd.f_s_n = wp.zeros(1, dtype=wp.vec3, device=device)
    cd.f_m = wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device)


@wp.kernel
def splat_knn_kernel(grid: wp.uint64, pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3),
                     reach: wp.array(dtype=float), k_max: int, crease: float,
                     out: wp.array(dtype=int, ndim=2), dist2: wp.array(dtype=float, ndim=2)):
    """Up to k_max nearest surfels of each surfel within its reach whose plane agrees (|n.n'| > crease);
    surfels with a zero normal (3D Gaussians, hair) get none and are not picked."""
    g = wp.tid()
    n = nrm[g]
    if wp.length_sq(n) == 0.0:
        return
    p = pos[g]
    r2 = reach[g] * reach[g]
    q = wp.hash_grid_query(grid, p, reach[g])
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if j != g:
            nj = nrm[j]
            dd = wp.length_sq(pos[j] - p)
            if dd < r2 and wp.abs(wp.dot(n, nj)) > crease:
                if dd < dist2[g, k_max - 1]:  # insert, keeping the row sorted by distance
                    m = k_max - 1
                    while m > 0 and dist2[g, m - 1] > dd:
                        dist2[g, m] = dist2[g, m - 1]
                        out[g, m] = out[g, m - 1]
                        m -= 1
                    dist2[g, m] = dd
                    out[g, m] = j


def splat_neighbours(pos: np.ndarray, rot: np.ndarray, scale: np.ndarray, surfel: np.ndarray, device,
                     k: int = SPLAT_K) -> wp.array:
    """N8: the nearest surfels of every surfel (rows of k, -1 padded), on the device. rot: (n, 3, 3) with
    the surfel normal in row 2 (the renderer's g_rt); scale: the surfel's in-plane scale."""
    n = len(pos)
    out = wp.full((max(n, 1), k), -1, dtype=int, device=device)
    if n == 0:
        return out
    flat = (surfel == 1) | (surfel == 2)
    nrm = np.where(flat[:, None], rot[:, 2, :], 0.0).astype(np.float32)
    reach = (SPLAT_REACH * scale).astype(np.float32)
    cell = float(max(np.median(reach[flat]) if flat.any() else 1.0, 1.0e-6))
    dims = int(np.clip(np.cbrt(n), 8, 128))
    grid = wp.HashGrid(dims, dims, dims, device=device)
    wpos = wp.array(pos.astype(np.float32), dtype=wp.vec3, device=device)
    grid.build(wpos, cell)
    d2 = wp.full((n, k), 1.0e30, dtype=float, device=device)
    wp.launch(splat_knn_kernel, dim=n, device=device, inputs=[
        grid.id, wpos, wp.array(nrm, dtype=wp.vec3, device=device), wp.array(reach, dtype=float, device=device),
        int(k), float(CREASE_COS), out, d2])
    return out


@wp.func
def _tri_n(verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2), t: int) -> wp.vec3:
    a = verts[tris[t, 0]]
    return wp.cross(verts[tris[t, 1]] - a, verts[tris[t, 2]] - a)


@wp.struct
class NodeAcc:
    e: wp.vec3
    l: wp.vec3
    su: float
    ss: float
    w: float
    wl: float


@wp.func
def _acc_cell(cd: CacheData, acc: NodeAcc, idx: int, w: float) -> NodeAcc:
    r = acc
    if cd.cnt[idx] >= 4.0:
        r.e = r.e + cd.ei[idx] * w
        r.su = r.su + cd.su[idx] * w
        r.ss = r.ss + cd.ss[idx] * w
        r.w = r.w + w
    if cd.lcnt[idx] > 0.0:
        r.l = r.l + cd.l[idx] * w
        r.wl = r.wl + w
    return r


@wp.func
def _acc_node_cells(cd: CacheData, acc: NodeAcc, t: int, i: int, j: int, res: int, side: int) -> NodeAcc:
    """The (up to four) cells of triangle t touching its lattice node (i, j)."""
    r = acc
    for di in range(2):
        for dj in range(2):
            ci = i - 1 + di
            cj = j - 1 + dj
            if ci >= 0 and cj >= 0 and ci + cj <= res - 1:
                r = _acc_cell(cd, r, 2 * (cd.tri_off[t] + ci * res + cj) + side, 1.0)
    return r


@wp.kernel
def cache_nodes_kernel(verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2), cd: CacheData,
                       nd_tri: wp.array(dtype=int), nd_ij: wp.array(dtype=int), nd_mate: wp.array(dtype=int),
                       v_off: wp.array(dtype=int), v_tris: wp.array(dtype=int), crease_cos: float):
    """N7: resample the cells to lattice nodes (average of the cells touching the node). A node on a mesh
    vertex averages the corner cells of every triangle around that vertex whose normal is within the
    crease angle, by area, so the smooth read is continuous across triangles of one smooth surface."""
    tid = wp.tid()
    node = tid / 2
    side = tid - 2 * node
    t = nd_tri[node]
    ij = nd_ij[node]
    res = cd.tri_res[t]
    i = ij / 4096
    j = ij - i * 4096
    acc = NodeAcc()
    corner = int(-1)
    if i == 0 and j == 0:
        corner = 0
    elif i == res and j == 0:
        corner = 1
    elif i == 0 and j == res:
        corner = 2
    if corner >= 0:
        nt = _tri_n(verts, tris, t)
        nt = nt / wp.max(wp.length(nt), 1.0e-30)
        v = tris[t, corner]
        for q in range(v_off[v], v_off[v + 1]):
            u = v_tris[q]
            nu = _tri_n(verts, tris, u)
            au = wp.length(nu)
            if au > 0.0 and wp.dot(nu, nt) >= crease_cos * au:
                ru = cd.tri_res[u]
                cu = int(0)
                if tris[u, 1] == v:
                    cu = (ru - 1) * ru
                elif tris[u, 2] == v:
                    cu = ru - 1
                acc = _acc_cell(cd, acc, 2 * (cd.tri_off[u] + cu) + side, au / float(ru * ru))
    else:
        acc = _acc_node_cells(cd, acc, t, i, j, res, side)
        m = nd_mate[node]
        mt = int(-1)
        if m >= 0:
            mt = nd_tri[m]
            nt = _tri_n(verts, tris, t)
            nm = _tri_n(verts, tris, mt)
            if wp.dot(nt, nm) < crease_cos * wp.length(nt) * wp.length(nm):  # folded since the build
                mt = -1
        if mt >= 0:  # inside an edge: the triangle across it adds its cells, so the edge has no seam
            mij = nd_ij[m]
            mi = mij / 4096
            acc = _acc_node_cells(cd, acc, mt, mi, mij - mi * 4096, cd.tri_res[mt], side)
    out = 2 * (cd.tri_noff[t] + node_index(i, j, res)) + side
    if acc.w > 0.0:
        cd.n_e[out] = acc.e / acc.w
        cd.n_su[out] = acc.su / acc.w
        cd.n_ss[out] = acc.ss / acc.w
    else:
        cd.n_e[out] = wp.vec3(0.0)
        cd.n_su[out] = -1.0  # no settled cell here: the reader falls back to the cell
        cd.n_ss[out] = 0.0
    if acc.wl > 0.0:
        cd.n_l[out] = acc.l / acc.wl
    else:
        cd.n_l[out] = wp.vec3(-1.0)


class GluedCache:
    """Builds the cache layout for a Renderer's scene: per-triangle cell grids sized by area, one entry
    per Gaussian, and the list of entries the update kernel walks (cells inside their triangle)."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray, n_scene_tris: int, n_gauss: int,
                 g_surfel: np.ndarray, device, cells: int = CACHE_CELLS, fields=None,
                 field_cells: int = FIELD_CELLS, field_res: int | None = None):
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
        # FR4: the field's entries come after the triangles' and the Gaussians'
        self.field = None if fields is None or not fields.tree.n else FieldCache(fields, device, field_cells, field_res)
        n_field = self.field.n_entries if self.field is not None else 0
        self.n_entries = n_tri_entries + int(n_gauss) + n_field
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
        self.f_sss_threads = 0
        self.np_prim, self.np_cell, self.np_side = site_prim[rep], site_cell[rep], side
        self.sss_threads = 0
        dev = device
        self.u_prim = wp.array(site_prim[rep].astype(np.int32), dtype=int, device=dev)
        self.u_cell = wp.array(site_cell[rep].astype(np.int32), dtype=int, device=dev)
        self.u_side = wp.array(side.astype(np.int32), dtype=int, device=dev)
        cd = CacheData()
        cd.e = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.cnt = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.wt = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.ei = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.su = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.ss = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.l = wp.zeros(max(2 * self.n_entries, 2), dtype=wp.vec3, device=dev)
        cd.lcnt = wp.zeros(max(2 * self.n_entries, 2), dtype=float, device=dev)
        cd.tri_off = wp.array((off if len(off) else np.zeros(1, np.int64)).astype(np.int32), dtype=int, device=dev)
        cd.tri_res = wp.array((res if len(res) else np.ones(1, np.int32)).astype(np.int32), dtype=int, device=dev)
        cd.g_base = n_tri_entries
        cd.on = 1
        # N7 lattice nodes: (res + 1)(res + 2) / 2 per triangle, and the triangles around each vertex
        nn = (res.astype(np.int64) + 1) * (res.astype(np.int64) + 2) // 2
        noff = np.concatenate([[0], np.cumsum(nn)[:-1]]).astype(np.int64)
        self.n_nodes = int(nn.sum())
        nt, nij = [], []
        for r in np.unique(res):
            sel = np.nonzero(res == r)[0]
            ii, jj = np.meshgrid(np.arange(r + 1), np.arange(r + 1), indexing="ij")
            ok = (ii + jj) <= r
            code = (ii * 4096 + jj)[ok]  # row by row, as node_index numbers them
            nt.append(np.repeat(sel, len(code)))
            nij.append(np.tile(code, len(sel)))
        nd_tri = np.concatenate(nt) if nt else np.zeros(0, np.int64)
        nd_ij = np.concatenate(nij) if nij else np.zeros(0, np.int64)
        o = np.argsort(nd_tri, kind="stable")  # node n of the kernel = node n of the n_* arrays
        nd_tri, nd_ij = nd_tri[o], nd_ij[o]
        nd_mate = self._edge_mates(verts, tris, res, noff, nd_tri, nd_ij)
        flat = tris.reshape(-1)
        order = np.argsort(flat, kind="stable")
        v_tris = (order // 3).astype(np.int32)
        counts = np.bincount(flat, minlength=len(verts))
        v_off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        z = lambda n, dt: wp.zeros(max(2 * n, 2), dtype=dt, device=dev)  # noqa: E731
        cd.n_e = z(self.n_nodes, wp.vec3)
        cd.n_l = z(self.n_nodes, wp.vec3)
        cd.n_su = z(self.n_nodes, float)
        cd.n_ss = z(self.n_nodes, float)
        cd.n_su.fill_(-1.0)  # nothing settled yet: the reader uses the cells
        cd.n_l.fill_(wp.vec3(-1.0))
        cd.tri_noff = wp.array((noff if len(noff) else np.zeros(1, np.int64)).astype(np.int32), dtype=int, device=dev)
        cd.g_nbr = wp.full((1, 1), -1, dtype=int, device=dev)  # set_splats fills it in
        cd.g_k = 0
        _no_field(cd, dev)
        if self.field is not None:
            fc = self.field
            cd.f_base = n_tri_entries + int(n_gauss)
            cd.f_res = fc.res
            for name, arr in fc.arrays.items():
                setattr(cd, name, arr)
            cd.f_m = fc.f_m
        self.nd_tri = wp.array(nd_tri.astype(np.int32), dtype=int, device=dev)
        self.nd_ij = wp.array(nd_ij.astype(np.int32), dtype=int, device=dev)
        self.nd_mate = wp.array(nd_mate.astype(np.int32), dtype=int, device=dev)
        self.v_off = wp.array(v_off, dtype=int, device=dev)
        self.v_tris = wp.array(v_tris if len(v_tris) else np.zeros(1, np.int32), dtype=int, device=dev)
        self.data = cd
        self.frames = 0

    @staticmethod
    def _edge_mates(verts, tris, res, noff, nd_tri, nd_ij) -> np.ndarray:
        """For each node inside a triangle edge, the number of the matching node of the triangle across
        that edge; -1 where there is none (different cell counts, a crease, a boundary edge or one shared
        by more than two triangles)."""
        mate = np.full(len(nd_tri), -1, dtype=np.int64)
        if not len(tris):
            return mate
        nrm = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for t in range(len(tris)):
            for e in range(3):
                u, w = int(tris[t, e]), int(tris[t, (e + 1) % 3])
                edges.setdefault((min(u, w), max(u, w)), []).append((t, e))

        def node_at(t, e, k, r):
            """Node k / r of the way along local edge e (0: v0 -> v1, 1: v1 -> v2, 2: v2 -> v0)."""
            i, j = ((k, 0), (r - k, k), (0, r - k))[e]
            return noff[t] + i * (r + 1) - (i * (i - 1)) // 2 + j

        pairs = [(a, b) for lst in edges.values() if len(lst) == 2 for a, b in [lst]]
        for (ta, ea), (tb, eb) in pairs:
            r = int(res[ta])
            if r < 2 or r != int(res[tb]) or float(nrm[ta] @ nrm[tb]) < CREASE_COS:
                continue
            same = int(tris[ta, ea]) == int(tris[tb, eb])  # both edges run from the same vertex
            for k in range(1, r):
                na = node_at(ta, ea, k, r)
                nb = node_at(tb, eb, k if same else r - k, r)
                mate[na] = nb
                mate[nb] = na
        return mate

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

    def set_field_subsurface(self, inst_sss: np.ndarray, device) -> None:
        """FR4: the field entries (sites) of subsurface instances, for the N3b walk update on brick facings."""
        fc = self.field
        sel = np.zeros(0, np.int64) if fc is None else np.nonzero(np.asarray(inst_sss, bool)[fc.np_inst])[0]
        self.f_sss_threads = int(len(sel))
        z = np.zeros(1, np.int32)
        self.fs_inst = wp.array(fc.np_inst[sel] if len(sel) else z, dtype=int, device=device)
        self.fs_ent = wp.array(fc.np_ent[sel] if len(sel) else z, dtype=int, device=device)

    def set_splats(self, pos: np.ndarray, rot: np.ndarray, scale: np.ndarray, surfel: np.ndarray, device) -> None:
        """N8: neighbour lists for the splat smooth read (splat_smooth_e). Built once: like the entries
        they belong to the surfels, so they follow a deforming splat surface."""
        if len(pos):
            self.data.g_nbr = splat_neighbours(pos, rot, scale, surfel, device)
            self.data.g_k = int(self.data.g_nbr.shape[1])

    def reset(self) -> None:
        self.data.e.zero_()
        self.data.cnt.zero_()
        self.data.wt.zero_()
        self.data.ei.zero_()
        self.data.su.zero_()
        self.data.ss.zero_()
        self.data.l.zero_()
        self.data.lcnt.zero_()
        self.data.n_e.zero_()
        self.data.n_l.fill_(wp.vec3(-1.0))
        self.data.n_su.fill_(-1.0)
        self.data.n_ss.zero_()
        self.frames = 0


def disabled(device) -> CacheData:
    cd = CacheData()
    cd.e = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.cnt = wp.zeros(2, dtype=float, device=device)
    cd.wt = wp.zeros(2, dtype=float, device=device)
    cd.ei = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.su = wp.zeros(2, dtype=float, device=device)
    cd.ss = wp.zeros(2, dtype=float, device=device)
    cd.l = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.lcnt = wp.zeros(2, dtype=float, device=device)
    cd.tri_off = wp.zeros(1, dtype=int, device=device)
    cd.tri_res = wp.ones(1, dtype=int, device=device)
    cd.n_e = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.n_l = wp.zeros(2, dtype=wp.vec3, device=device)
    cd.n_su = wp.zeros(2, dtype=float, device=device)
    cd.n_ss = wp.zeros(2, dtype=float, device=device)
    cd.tri_noff = wp.zeros(1, dtype=int, device=device)
    cd.g_nbr = wp.full((1, 1), -1, dtype=int, device=device)
    cd.g_k = 0
    cd.g_base = 0
    cd.on = 0
    _no_field(cd, device)
    return cd


__all__ = ["ALPHA_MIN", "CacheData", "FieldCache", "FieldRead", "GluedCache", "field_entry", "field_slot", "field_smooth", "NodeW", "cache_entry", "cache_nodes_kernel", "disabled",
           "node_weights", "splat_neighbours", "splat_smooth_e", "tri_bary", "tri_cell"]
