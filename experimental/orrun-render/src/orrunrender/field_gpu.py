"""FR1: the unified field as a primitive of the Warp path tracer.

The CPU reference (:mod:`orrunrender.field`) defines what a field hit is: the first zero of the trilinear distance
of level 0 along the ray. This module does the same on the GPU, as a third primitive next to triangles and splats:

- **Two levels, like the S2 splat chunks.** A top-level ``wp.Bvh`` holds one box per *instance* (a brick store under
  a 3x4 local-to-world transform; several instances can share one store). Each store has its own ``wp.Bvh`` over its
  level-0 brick boxes in local space. The ray is taken into the instance's space with the inverse transform (its
  direction is not renormalised, so ``t`` is the same number in both spaces). Instances are visited in batches of 8
  (:func:`boxes_after`), never with one BVH query nested in another (that crashed on CUDA, see ``chunks_after``).
- **Bricks upload with their +1 apron** (9^3 corner distances per brick, in cells, float16: 1458 bytes a brick, plus 12 bytes of
  position and 24 of face-neighbour rows).
  The apron's 9th layer is the neighbour brick's first, or the coarser level's value where the neighbour is
  absent, exactly as :meth:`field.BrickSet.apron` builds it, so a brick never looks at another brick.
- **Cell walk and root.** In each brick the ray's cells are walked by a 3D DDA; a cell whose eight corners share a
  sign is skipped; in a cell with a sign change the distance along the ray is a cubic, sampled at four points,
  split at its extrema, and the first bracketed root is refined by bisection, as the CPU reference does.
- **Normals** (``FieldTree.smooth``): 1 (the default) = central difference of the trilinear field half a cell
  each side, read across brick faces through each brick's six face neighbours (one-sided where there is none);
  0 = the trilinear gradient of the hit cell, which shows the cells as facets.

Field materials are ordinary scene materials (one per instance). Field surfaces are not light sources, and
subsurface on the field is phase FR6 (``Scene.add_field`` refuses both).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from . import field as F

APRON = F.BRICK + 1  # corners per side with the +1 apron
APRON3 = APRON * APRON * APRON
ROOT_STEPS = 22  # bisection steps on [0, 1] of a cell crossing: 2^-22 of a cell
TIE_SLACK = 1.000001
EDGE_COS_LO = 0.9945  # cos 6 deg: below this angle between smooth and cell normal, the smooth one
EDGE_COS_HI = 0.9781  # cos 12 deg: past this, the cell's own (an edge the stencil straddles)
vec8i = wp.types.vector(length=8, dtype=int)


@wp.struct
class FieldTree:
    tlas: wp.uint64  # BVH over the instances' world boxes
    n: int  # instances (0 = the scene has no field)
    inst_bvh: wp.array(dtype=wp.uint64)  # per instance: its store's brick BVH (local space)
    inst_base: wp.array(dtype=int)  # per instance: its store's first brick row
    inst_inv: wp.array(dtype=wp.mat44)  # per instance: world -> local
    inst_mat: wp.array(dtype=int)  # per instance: scene material
    inst_cell: wp.array(dtype=float)  # per instance: its store's level-0 cell (local units)
    b_lo: wp.array(dtype=wp.vec3)  # per brick: local lower corner
    apron: wp.array(dtype=wp.float16)  # per brick: 729 corner distances in cells, x fastest
    b_nb: wp.array(dtype=int)  # per brick: its 6 face neighbours' rows (+x, -x, +y, -y, +z, -z), -1 = absent
    smooth: int  # 1 central-difference normals (default), 0 trilinear gradient of the hit cell


@wp.struct
class FieldHit:
    t: float
    inst: int  # -1 = no hit
    normal: wp.vec3  # unit world normal (outward, i.e. along the distance gradient)


@wp.struct
class _Batch:
    c: vec8i
    n: int


@wp.func
def boxes_after(tlas: wp.uint64, o: wp.vec3, d: wp.vec3, lim: float, done: int) -> _Batch:
    """The (up to) 8 smallest item ids above ``done`` whose box the ray meets before ``lim``."""
    b = _Batch()
    b.c = vec8i(2147483647)
    b.n = 0
    q = wp.bvh_query_ray(tlas, o, d)
    c = int(0)
    while wp.bvh_query_next(q, c, lim):
        if c > done and c < b.c[7]:
            k = int(7)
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
def _corner(a: wp.array(dtype=wp.float16), base: int, x: int, y: int, z: int) -> float:
    return float(a[base + x + APRON * y + APRON * APRON * z])


@wp.func
def _tri(c000: float, c100: float, c010: float, c110: float, c001: float, c101: float, c011: float, c111: float,
         w: wp.vec3) -> float:
    x = w[0]
    y = w[1]
    z = w[2]
    c00 = c000 * (1.0 - x) + c100 * x
    c10 = c010 * (1.0 - x) + c110 * x
    c01 = c001 * (1.0 - x) + c101 * x
    c11 = c011 * (1.0 - x) + c111 * x
    return (c00 * (1.0 - y) + c10 * y) * (1.0 - z) + (c01 * (1.0 - y) + c11 * y) * z


@wp.func
def sample_brick(a: wp.array(dtype=wp.float16), b: int, p: wp.vec3) -> float:
    """Trilinear distance (cells) at brick-cell coords ``p`` (clamped to the brick, [0, 8]^3)."""
    base = b * APRON3
    q = wp.vec3(wp.clamp(p[0], 0.0, 8.0), wp.clamp(p[1], 0.0, 8.0), wp.clamp(p[2], 0.0, 8.0))
    ix = wp.min(int(wp.floor(q[0])), 7)
    iy = wp.min(int(wp.floor(q[1])), 7)
    iz = wp.min(int(wp.floor(q[2])), 7)
    w = q - wp.vec3(float(ix), float(iy), float(iz))
    return _tri(_corner(a, base, ix, iy, iz), _corner(a, base, ix + 1, iy, iz), _corner(a, base, ix, iy + 1, iz),
                _corner(a, base, ix + 1, iy + 1, iz), _corner(a, base, ix, iy, iz + 1),
                _corner(a, base, ix + 1, iy, iz + 1), _corner(a, base, ix, iy + 1, iz + 1),
                _corner(a, base, ix + 1, iy + 1, iz + 1), w)


@wp.func
def cell_gradient(a: wp.array(dtype=wp.float16), b: int, cx: int, cy: int, cz: int, w: wp.vec3) -> wp.vec3:
    """Gradient of the trilinear distance inside cell (cx, cy, cz) at weights ``w`` (the faceted normal)."""
    base = b * APRON3
    c000 = _corner(a, base, cx, cy, cz)
    c100 = _corner(a, base, cx + 1, cy, cz)
    c010 = _corner(a, base, cx, cy + 1, cz)
    c110 = _corner(a, base, cx + 1, cy + 1, cz)
    c001 = _corner(a, base, cx, cy, cz + 1)
    c101 = _corner(a, base, cx + 1, cy, cz + 1)
    c011 = _corner(a, base, cx, cy + 1, cz + 1)
    c111 = _corner(a, base, cx + 1, cy + 1, cz + 1)
    x = w[0]
    y = w[1]
    z = w[2]
    gx = ((c100 - c000) * (1.0 - y) * (1.0 - z) + (c110 - c010) * y * (1.0 - z) + (c101 - c001) * (1.0 - y) * z
          + (c111 - c011) * y * z)
    gy = ((c010 - c000) * (1.0 - x) * (1.0 - z) + (c110 - c100) * x * (1.0 - z) + (c011 - c001) * (1.0 - x) * z
          + (c111 - c101) * x * z)
    gz = ((c001 - c000) * (1.0 - x) * (1.0 - y) + (c101 - c100) * x * (1.0 - y) + (c011 - c010) * (1.0 - x) * y
          + (c111 - c110) * x * y)
    return wp.vec3(gx, gy, gz)


@wp.func
def sample_near(a: wp.array(dtype=wp.float16), nb: wp.array(dtype=int), b: int, p: wp.vec3, k: int) -> wp.vec2:
    """Trilinear distance at brick-cell coords ``p`` that may lie past brick ``b``'s faces along axis ``k`` only,
    read from the face neighbour there, or (no neighbour) at ``p`` clamped to ``b``. Returns (distance, the
    coordinate along ``k`` actually read, in ``b``'s frame)."""
    q = p
    bb = b
    x = p[k]
    if p[k] > 8.0:
        j = nb[b * 6 + 2 * k]
        if j >= 0:
            bb = j
            q[k] = p[k] - 8.0
        else:
            x = 8.0
    elif p[k] < 0.0:
        j = nb[b * 6 + 2 * k + 1]
        if j >= 0:
            bb = j
            q[k] = p[k] + 8.0
        else:
            x = 0.0
    return wp.vec2(sample_brick(a, bb, q), x)


@wp.func
def smooth_gradient(a: wp.array(dtype=wp.float16), nb: wp.array(dtype=int), b: int, p: wp.vec3) -> wp.vec3:
    """Central difference of the trilinear distance half a cell each side of ``p`` (brick-cell coords), reading
    across the brick's faces from its face neighbours (one-sided where a neighbour is absent): the same normal as
    the CPU reference's ``BrickSet.gradient``."""
    g = wp.vec3(0.0)
    for k in range(3):
        pa = p
        pb = p
        pa[k] = p[k] - 0.5
        pb[k] = p[k] + 0.5
        fa = sample_near(a, nb, b, pa, k)
        fb = sample_near(a, nb, b, pb, k)
        g[k] = (fb[0] - fa[0]) / wp.max(fb[1] - fa[1], 1.0e-6)
    return g


@wp.func
def _cubic(g0: float, g1: float, g2: float, g3: float, s: float) -> float:
    # g(s) through samples at s = 0, 1/3, 2/3, 1 (exact: a trilinear along a line is a cubic)
    k0 = g0
    k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3
    k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3
    k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3
    return k0 + s * (k1 + s * (k2 + s * k3))


@wp.func
def _bisect(g0: float, g1: float, g2: float, g3: float, lo: float, hi: float) -> float:
    """Root of the cubic in [lo, hi] (its ends have opposite signs) by bisection, then one secant step."""
    flo = _cubic(g0, g1, g2, g3, lo)
    neg = flo < 0.0
    a = lo
    b = hi
    for _i in range(ROOT_STEPS):
        m = 0.5 * (a + b)
        if (_cubic(g0, g1, g2, g3, m) < 0.0) == neg:
            a = m
        else:
            b = m
    fa = _cubic(g0, g1, g2, g3, a)
    fb = _cubic(g0, g1, g2, g3, b)
    if fa != fb:
        return wp.clamp(a - fa * (b - a) / (fb - fa), a, b)
    return 0.5 * (a + b)


@wp.func
def first_root(c000: float, c100: float, c010: float, c110: float, c001: float, c101: float, c011: float,
               c111: float, pa: wp.vec3, pb: wp.vec3) -> float:
    """First s in [0, 1] where the cell's trilinear distance changes sign along pa + s (pb - pa); -1 if none."""
    e = pb - pa
    g0 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, pa)
    g1 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (1.0 / 3.0))
    g2 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, pa + e * (2.0 / 3.0))
    g3 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, pb)
    k1 = -5.5 * g0 + 9.0 * g1 - 4.5 * g2 + g3
    k2 = 9.0 * g0 - 22.5 * g1 + 18.0 * g2 - 4.5 * g3
    k3 = -4.5 * g0 + 13.5 * g1 - 13.5 * g2 + 4.5 * g3
    # extrema: roots of 3 k3 s^2 + 2 k2 s + k1 inside (0, 1), ascending
    r0 = float(2.0)
    r1 = float(2.0)
    qa = 3.0 * k3
    qb = 2.0 * k2
    if wp.abs(qa) > 1.0e-12 * (wp.abs(qb) + wp.abs(k1)):
        disc = qb * qb - 4.0 * qa * k1
        if disc >= 0.0:
            sq = wp.sqrt(disc)
            x0 = (-qb - sq) / (2.0 * qa)
            x1 = (-qb + sq) / (2.0 * qa)
            r0 = wp.min(x0, x1)
            r1 = wp.max(x0, x1)
    elif wp.abs(qb) > 0.0:
        r0 = -k1 / qb
    lo = float(0.0)
    glo = g0
    for j in range(3):
        hi = float(1.0)
        if j == 0:
            hi = r0
        elif j == 1:
            hi = r1
        if j < 2 and (hi <= lo or hi >= 1.0):
            continue
        ghi = _cubic(g0, g1, g2, g3, hi)
        if (glo < 0.0) != (ghi < 0.0):
            return _bisect(g0, g1, g2, g3, lo, hi)
        lo = hi
        glo = ghi
    return -1.0


@wp.struct
class _BrickHit:
    t: float
    p: wp.vec3  # brick-cell coords of the hit
    cell: wp.vec3  # the hit cell (as floats)


@wp.func
def walk_brick(a: wp.array(dtype=wp.float16), b: int, o: wp.vec3, d: wp.vec3, tn: float, tf: float) -> _BrickHit:
    """3D DDA over brick ``b``'s cells for the ray o + t d (brick-cell coords) between tn and tf: the first
    crossing (t = -1 if none)."""
    r = _BrickHit()
    r.t = -1.0
    base = b * APRON3
    eps = 1.0e-4 / wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.max(wp.abs(d[2]), 1.0e-20))  # 1e-4 cell
    p = o + d * (tn + eps)
    cx = wp.clamp(int(wp.floor(p[0])), 0, 7)
    cy = wp.clamp(int(wp.floor(p[1])), 0, 7)
    cz = wp.clamp(int(wp.floor(p[2])), 0, 7)
    sx = int(1)
    sy = int(1)
    sz = int(1)
    if d[0] < 0.0:
        sx = -1
    if d[1] < 0.0:
        sy = -1
    if d[2] < 0.0:
        sz = -1
    t = tn
    steps = int(0)
    while steps < 3 * F.BRICK + 1:
        steps += 1
        tx = float(1.0e30)
        ty = float(1.0e30)
        tz = float(1.0e30)
        if d[0] != 0.0:
            tx = (float(cx + wp.max(sx, 0)) - o[0]) / d[0]
        if d[1] != 0.0:
            ty = (float(cy + wp.max(sy, 0)) - o[1]) / d[1]
        if d[2] != 0.0:
            tz = (float(cz + wp.max(sz, 0)) - o[2]) / d[2]
        t_exit = wp.min(wp.min(tx, ty), wp.min(tz, tf))
        c000 = _corner(a, base, cx, cy, cz)
        c100 = _corner(a, base, cx + 1, cy, cz)
        c010 = _corner(a, base, cx, cy + 1, cz)
        c110 = _corner(a, base, cx + 1, cy + 1, cz)
        c001 = _corner(a, base, cx, cy, cz + 1)
        c101 = _corner(a, base, cx + 1, cy, cz + 1)
        c011 = _corner(a, base, cx, cy + 1, cz + 1)
        c111 = _corner(a, base, cx + 1, cy + 1, cz + 1)
        mn = wp.min(wp.min(wp.min(c000, c100), wp.min(c010, c110)), wp.min(wp.min(c001, c101), wp.min(c011, c111)))
        mx = wp.max(wp.max(wp.max(c000, c100), wp.max(c010, c110)), wp.max(wp.max(c001, c101), wp.max(c011, c111)))
        if mn < 0.0 and mx >= 0.0 and t_exit > t:
            cf = wp.vec3(float(cx), float(cy), float(cz))
            pa = o + d * t - cf
            pb = o + d * t_exit - cf
            s = first_root(c000, c100, c010, c110, c001, c101, c011, c111, pa, pb)
            if s >= 0.0:
                r.t = t + s * (t_exit - t)
                w = o + d * r.t - cf
                r.p = cf + wp.vec3(wp.clamp(w[0], 0.0, 1.0), wp.clamp(w[1], 0.0, 1.0), wp.clamp(w[2], 0.0, 1.0))
                r.cell = cf
                return r
        if t_exit >= tf:
            return r
        if tx <= ty and tx <= tz:
            cx += sx
            if cx < 0 or cx > 7:
                return r
        elif ty <= tz:
            cy += sy
            if cy < 0 or cy > 7:
                return r
        else:
            cz += sz
            if cz < 0 or cz > 7:
                return r
        t = t_exit
    return r


@wp.func
def _instance(fh: FieldHit, fld: FieldTree, i: int, o: wp.vec3, d: wp.vec3, tmin: float) -> FieldHit:
    m = fld.inst_inv[i]
    ol = wp.transform_point(m, o)
    dl = wp.transform_vector(m, d)
    c = fld.inst_cell[i]
    base = fld.inst_base[i]
    inv_c = 1.0 / c
    dc = dl * inv_c
    q = wp.bvh_query_ray(fld.inst_bvh[i], ol, dl)
    li = int(0)
    best_b = int(-1)
    best_p = wp.vec3(0.0)
    best_cell = wp.vec3(0.0)
    while wp.bvh_query_next(q, li, fh.t * TIE_SLACK):
        b = base + li
        oc = (ol - fld.b_lo[b]) * inv_c
        # slab test on [0, 8]^3 in brick-cell coords
        tn = tmin
        tf = fh.t
        for k in range(3):
            if dc[k] != 0.0:
                t0 = (0.0 - oc[k]) / dc[k]
                t1 = (8.0 - oc[k]) / dc[k]
                tn = wp.max(tn, wp.min(t0, t1))
                tf = wp.min(tf, wp.max(t0, t1))
            elif oc[k] < 0.0 or oc[k] > 8.0:
                tf = -1.0
        if tn < tf:
            bh = walk_brick(fld.apron, b, oc, dc, tn, tf)
            if bh.t >= 0.0 and bh.t < fh.t:
                fh.t = bh.t
                fh.inst = i
                best_b = b
                best_p = bh.p
                best_cell = bh.cell
    if best_b >= 0 and fh.inst == i:
        g = cell_gradient(fld.apron, best_b, int(best_cell[0]), int(best_cell[1]), int(best_cell[2]),
                          best_p - best_cell)
        if fld.smooth == 1:
            gs = smooth_gradient(fld.apron, fld.b_nb, best_b, best_p)
            # where the smooth normal leaves the hit cell's own normal by more than a facet's worth, the stencil
            # straddles a sharp edge: keep the cell's normal there (blended, so no seam shows)
            lc = wp.length(g)
            ls = wp.length(gs)
            if lc > 0.0 and ls > 0.0:
                c = wp.dot(g, gs) / (lc * ls)
                w = wp.clamp((c - EDGE_COS_HI) / (EDGE_COS_LO - EDGE_COS_HI), 0.0, 1.0)
                w = w * w * (3.0 - 2.0 * w)
                g = g / lc * (1.0 - w) + gs / ls * w
        # local -> world normal: the inverse transpose of local-to-world = the transpose of world-to-local
        gw = wp.vec3(m[0, 0] * g[0] + m[1, 0] * g[1] + m[2, 0] * g[2],
                     m[0, 1] * g[0] + m[1, 1] * g[1] + m[2, 1] * g[2],
                     m[0, 2] * g[0] + m[1, 2] * g[1] + m[2, 2] * g[2])
        ln = wp.length(gw)
        if ln > 0.0:
            fh.normal = gw / ln
        else:
            fh.normal = -wp.normalize(d)
    return fh


@wp.func
def field_trace(fld: FieldTree, o: wp.vec3, d: wp.vec3, tmin: float, tmax: float) -> FieldHit:
    """Nearest field crossing in (tmin, tmax) along o + t d (``inst`` = -1 if none)."""
    fh = FieldHit()
    fh.t = tmax
    fh.inst = -1
    if fld.n == 0:
        return fh
    done = int(-1)
    more = int(1)
    while more == 1:
        cb = boxes_after(fld.tlas, o, d, fh.t * TIE_SLACK, done)
        for k in range(cb.n):  # dynamic loop, as in trace
            if k < 8:
                fh = _instance(fh, fld, cb.c[k], o, d, tmin)
        more = 0
        if cb.n == 8:
            more = 1
            done = cb.c[7]
    return fh


# -- upload --------------------------------------------------------------------------------------------------
class FieldUpload:
    """The scene's field instances on one device (keeps the BVHs and arrays alive)."""

    def __init__(self, instances, device, smooth: bool = True):
        dev = device
        self.tree = FieldTree()
        self.tree.smooth = 1 if smooth else 0
        self._keep = []
        stores: dict[int, tuple[int, object, int]] = {}  # id(BrickSet) -> (first row, bvh, store index)
        lo_all, apr_all, nb_all = [], [], []
        rows = 0
        for inst in instances:
            bs = inst.bricks
            if id(bs) in stores:
                continue
            c = bs.cell_at(0)
            lv = bs.levels[0]
            blo = bs.origin + lv.coord * (F.BRICK * c)
            a = bs.apron(0)  # [brick, x, y, z] metres
            flat = np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(len(lv), -1) / c  # x fastest, in cells
            lo32 = blo.astype(np.float32)
            hi32 = (blo + F.BRICK * c).astype(np.float32)
            blo_w = wp.array(lo32, dtype=wp.vec3, device=dev)
            bhi_w = wp.array(hi32, dtype=wp.vec3, device=dev)
            bvh = wp.Bvh(blo_w, bhi_w)
            self._keep += [blo_w, bhi_w, bvh]
            stores[id(bs)] = (rows, bvh, c, blo.min(axis=0), (blo + F.BRICK * c).max(axis=0))
            lo_all.append(lo32)
            nbr = np.full((len(lv), 6), -1, np.int64)
            for k in range(3):
                e = np.zeros(3, np.int64)
                e[k] = 1
                nbr[:, 2 * k] = lv.find(lv.coord + e)
                nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
            nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
            apr_all.append(flat.astype(np.float16))
            rows += len(lv)
        n = len(instances)
        self.n_bricks = rows
        if n == 0:
            far = wp.array(np.full((1, 3), 1e30, np.float32), dtype=wp.vec3, device=dev)
            self._keep.append(far)
            empty = wp.Bvh(far, far)
            self._keep.append(empty)
            t = self.tree
            t.tlas = empty.id
            t.n = 0
            t.inst_bvh = wp.array(np.array([empty.id], np.uint64), dtype=wp.uint64, device=dev)
            t.inst_base = wp.zeros(1, dtype=int, device=dev)
            t.inst_inv = wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=dev)
            t.inst_mat = wp.zeros(1, dtype=int, device=dev)
            t.inst_cell = wp.ones(1, dtype=float, device=dev)
            t.b_lo = wp.zeros(1, dtype=wp.vec3, device=dev)
            t.apron = wp.zeros(APRON3, dtype=wp.float16, device=dev)
            t.b_nb = wp.full(6, -1, dtype=int, device=dev)
            self.nbytes = 0
            return
        inv, wlo, whi, bvh_ids, base, mat, cell = [], [], [], [], [], [], []
        for inst in instances:
            row, bvh, c, slo, shi = stores[id(inst.bricks)]
            m = np.eye(4)
            m[:3, :] = inst.matrix
            inv.append(np.linalg.inv(m))
            corners = np.array([[x, y, z] for x in (slo[0], shi[0]) for y in (slo[1], shi[1]) for z in (slo[2], shi[2])])
            cw = corners @ m[:3, :3].T + m[:3, 3]
            wlo.append(cw.min(0))
            whi.append(cw.max(0))
            bvh_ids.append(bvh.id)
            base.append(row)
            mat.append(inst.material)
            cell.append(c)
        t = self.tree
        self._tlo = wp.array(np.array(wlo, np.float32), dtype=wp.vec3, device=dev)
        self._thi = wp.array(np.array(whi, np.float32), dtype=wp.vec3, device=dev)
        self._tlas = wp.Bvh(self._tlo, self._thi)
        t.tlas = self._tlas.id
        t.n = n
        t.inst_bvh = wp.array(np.array(bvh_ids, np.uint64), dtype=wp.uint64, device=dev)
        t.inst_base = wp.array(np.array(base, np.int32), dtype=int, device=dev)
        t.inst_inv = wp.array(np.array(inv, np.float32), dtype=wp.mat44, device=dev)
        t.inst_mat = wp.array(np.array(mat, np.int32), dtype=int, device=dev)
        t.inst_cell = wp.array(np.array(cell, np.float32), dtype=float, device=dev)
        t.b_lo = wp.array(np.concatenate(lo_all), dtype=wp.vec3, device=dev)
        apr = np.concatenate(apr_all).ravel()
        t.apron = wp.array(apr, dtype=wp.float16, device=dev)
        t.b_nb = wp.array(np.concatenate(nb_all).ravel(), dtype=int, device=dev)
        self.nbytes = int(apr.nbytes + rows * (12 + 24))


# -- a kernel to test the primitive on its own -------------------------------------------------------------
@wp.kernel
def _field_rays_kernel(fld: FieldTree, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), tmin: float,
                       tmax: float, t_out: wp.array(dtype=float), inst_out: wp.array(dtype=int),
                       n_out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    fh = field_trace(fld, o[i], d[i], tmin, tmax)
    t_out[i] = fh.t
    inst_out[i] = fh.inst
    n_out[i] = fh.normal


def trace_rays(up: FieldUpload, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30, device=None):
    """Field hits of a batch of rays on the device (for tests and benches): ``(t (inf = miss), instance, normal)``."""
    dev = wp.get_device(device)
    o = wp.array(np.asarray(origins, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    d = wp.array(np.asarray(dirs, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    n = o.shape[0]
    t = wp.zeros(n, dtype=float, device=dev)
    k = wp.zeros(n, dtype=int, device=dev)
    nn = wp.zeros(n, dtype=wp.vec3, device=dev)
    wp.launch(_field_rays_kernel, dim=n, inputs=[up.tree, o, d, float(tmin), float(tmax), t, k, nn], device=dev)
    tt = t.numpy().astype(np.float64)
    kk = k.numpy()
    tt[kk < 0] = np.inf
    return tt, kk, nn.numpy().astype(np.float64)
