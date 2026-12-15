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

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

from . import field as F
from . import field_tiles as FT
from . import recipe as recipe_mod

APRON = F.BRICK + 1  # corners per side with the +1 apron
APRON3 = APRON * APRON * APRON
ROOT_STEPS = 22  # bisection steps on [0, 1] of a cell crossing: 2^-22 of a cell
TIE_SLACK = 1.000001
SMOOTH_H = 0.5  # FR3: the smooth normal's stencil, cells each side (field.SMOOTH_H)
SMOOTH_H_EDGE = 0.15  # ... where it touches a sharp-edge cell (field.SMOOTH_H_EDGE)
EDGE_COS_LO = 0.9945  # cos 6 deg: below this angle between smooth and cell normal, the smooth one
EDGE_COS_HI = 0.9781  # cos 12 deg: past this, the cell's own (an edge the stencil straddles)
vec8i = wp.types.vector(length=8, dtype=int)
MAX_LEVELS = 8  # FR5: levels per store the viewport can trace (level 0 + 7 coarser: 128x the cell)
LOD_PX = 1.0  # FR5: a level is used while its cell is at most this many ray footprints (dithered between two)
NO_LOD = wp.constant(wp.vec4(0.0, 0.0, 0.0, -1.0))  # field_trace_lod: level 0 everywhere
vec8f = wp.types.vector(length=8, dtype=float)
SEAM = 1.0  # FR2 default facing pick (field_tiles.seam_weight); chosen by the seam measurement
CHANNELS = ("colour", "roughmetal", "occlusion", "normal")  # the order of inst_r / inst_t0
# FR6 float channels (tile channel 4 + k): biophysical skin, then the detail recipe (orrunrender.recipe)
FCHANNELS = ("skin_epi", "skin_derm", "ridge_phase", "ridge_depth", "pores", "tension_dir", "relief")
RECIPE_CH = FCHANNELS[2:]
NF = 8  # float channel slots an instance (f_r / f_t0 rows)
RECIPE_STEPS = 64  # march steps per cell of a displaced brick
RECIPE_MIN_STEP = 0.02  # cells
RECIPE_FD_MM = 0.004  # the relief normal's central-difference step
RIDGE_MM = 0.45  # nominal friction-ridge period, for the footprint fade
FILTERS = {name: k for k, name in enumerate(FT.FILTERS)}  # FieldTree.filt
FILTER = FT.FILTER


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
    # FR2 surface tiles (orrunrender.field_tiles); tile numbers are per store, texel bases per instance
    b_mask: wp.array(dtype=int)  # per brick: 6-bit facing mask
    b_tfirst: wp.array(dtype=int)  # per brick: its first tile (in its store)
    b_key: wp.array(dtype=wp.int64)  # per brick: packed brick coords (21 bits an axis, offset 2^20)
    lk_key: wp.array(dtype=wp.int64)  # per store, the keys sorted (rows inst_base .. + inst_nb) ...
    lk_row: wp.array(dtype=int)  # ... and the brick row of each
    inst_nb: wp.array(dtype=int)  # per instance: its store's brick count
    inst_r: wp.array(dtype=wp.vec4i)  # per instance: tile r of colour, roughmetal, occlusion, normal (0 = none)
    inst_t0: wp.array(dtype=wp.vec4i)  # per instance: first texel of its store in each channel's atlas
    inst_nax: wp.array(dtype=int)  # per instance: 1 = normal tiles in the facing's axes ("normal-axis", FR3)
    tex_col: wp.array(dtype=wp.uint8)  # colour texels, RGBA8 (sRGB-encoded, as BC7 decodes)
    tex_coef: wp.array(dtype=wp.vec3)  # spectral uplift coefficients of each colour texel (spectral renders)
    tex_rm: wp.array(dtype=wp.float16)  # roughness, metallic (0..1) a texel
    tex_ao: wp.array(dtype=wp.float16)  # occlusion (0..1)
    tex_nrm: wp.array(dtype=wp.float16)  # facing-frame normal x, y (-1..1)
    # FR6 float channels (FCHANNELS), the physical values: 3 half floats a texel in tex_f3, except ridge_phase
    # (cycles, which need float32) in tex_ph
    f_r: wp.array(dtype=int)  # NF per instance: tile r of each float channel (0 = none)
    f_t0: wp.array(dtype=int)  # NF per instance: first texel of its store's tiles in its atlas
    tex_f3: wp.array(dtype=wp.float16)
    tex_ph: wp.array(dtype=float)
    mm_unit: float  # scene units per millimetre (1e-3 / Scene.unit_scale): skin and recipe values are in mm
    px_angle: float  # FR6: radians per pixel of the camera (0 = off): relief finer than a pixel's footprint fades
    # FR6 relief displacement (orrunrender.recipe): per brick (depth bound in cells, slope bound); per instance its
    # store's singular points (first, count) into sg_p / sg_n (store-local) and sg_s (spiral sign)
    b_dh: wp.array(dtype=wp.vec2)
    inst_sg: wp.array(dtype=wp.vec2i)
    sg_p: wp.array(dtype=wp.vec3)
    sg_n: wp.array(dtype=wp.vec3)
    sg_s: wp.array(dtype=float)
    sp_basis: wp.array(dtype=wp.vec3)  # spectral: uplift coefficients of the primaries (field_refl4's correction)
    sp_minv: wp.mat33  # ... and the inverse of their RGB matrix
    seam: float  # 1 = hard facing pick; below 1 the second facing blends in past q = seam (field_tiles)
    ao: int  # 1 = occlusion tiles darken indirect light (glTF's meaning); 0 = read but not applied
    filt: int  # FR3 tile filter: 0 bilinear clamped to the tile (FR2), 1 bilinear, 2 cubic B-spline,
    # 3 Catmull-Rom; 1-3 read across brick borders from the neighbour's tile of the same facing (no seams)
    # FR3 sharp edges: per brick (first record, count) into the edge records, sorted by cell; per record its cell
    # (z*64 + y*8 + x), header (plane count | concave << 2) and 3 planes (unit normal, offset in cells from the
    # cell centre)
    b_edge: wp.array(dtype=wp.vec2i)
    e_cell: wp.array(dtype=int)
    e_head: wp.array(dtype=int)
    e_pl: wp.array(dtype=wp.vec4)
    # FR5 level of detail (viewport only): the coarser levels of each store as extra brick rows after every store's
    # level 0 (no tiles, no edge records: shading reads level 0), each level with its own brick BVH and sorted keys
    lod: int  # 1 = camera rays pick a level by their footprint (``Renderer(field_lod=True)``); 0 = level 0 only
    lod_px: float  # footprint (world) per level cell at which a ray steps one level coarser
    b_lvl: wp.array(dtype=int)  # per brick row: its level
    inst_nlv: wp.array(dtype=int)  # per instance: levels uploaded (1 = level 0 only)
    inst_scale: wp.array(dtype=float)  # per instance: world length of a local unit (cube root of |det|)
    inst_lo: wp.array(dtype=wp.vec3)  # per instance: its store's local box (the footprint's entry distance)
    inst_hi: wp.array(dtype=wp.vec3)
    lv_bvh: wp.array(dtype=wp.uint64)  # per instance x MAX_LEVELS: the level's brick BVH (local) ...
    lv_base: wp.array(dtype=int)  # ... its first row (also into lk_key / lk_row) ...
    lv_nb: wp.array(dtype=int)  # ... and its brick count
    # FR6 hero instances (bricks version 2, C1): per instance its priority (0 plain), cover box (local), band
    # (local units), smallest scale (local distance -> world) and store origin; the hero instances' numbers
    inst_hero: wp.array(dtype=int)
    inst_clo: wp.array(dtype=wp.vec3)
    inst_chi: wp.array(dtype=wp.vec3)
    inst_band: wp.array(dtype=float)
    inst_smin: wp.array(dtype=float)
    inst_org: wp.array(dtype=wp.vec3)
    heroes: wp.array(dtype=int)
    n_hero: int
    # ... and, for their point reads, each store's coarser levels (a level-0 miss falls to them, as BrickSet.sample):
    # per instance (first entry, count) into the level table; per entry its keys' range, cell, dense-top box
    inst_cl: wp.array(dtype=wp.vec2i)
    lv_kb: wp.array(dtype=wp.vec2i)  # first key, count
    lv_cell: wp.array(dtype=wp.vec2)  # cell, band edge distance (band x cell)
    lv_t0: wp.array(dtype=wp.vec3i)  # dense top: lowest and highest corner (cells), t0 > t1 = not dense
    lv_t1: wp.array(dtype=wp.vec3i)
    cl_key: wp.array(dtype=wp.int64)
    cl_row: wp.array(dtype=int)
    cl_apr: wp.array(dtype=wp.float16)
    # FR9 shells (orrunrender.shell): instances carried by a posed prism-tet shell are traced through it. Per
    # instance its shell (-1 = none); per shell its posed-tet BVH (world), first tet row and its instances (first,
    # count) in sh_inst; per tet its 4 shell-vertex rows, the map posed world -> rest world (rest = A x + b) and the
    # relief footprint scale cbrt|det A|; per shell vertex its posed position and blended map (shading normals)
    inst_shell: wp.array(dtype=int)
    n_shell: int
    sh_bvh: wp.array(dtype=wp.uint64)
    sh_tet0: wp.array(dtype=int)
    sh_ib: wp.array(dtype=wp.vec2i)
    sh_inst: wp.array(dtype=int)
    tet_v: wp.array(dtype=wp.vec4i)
    tet_a: wp.array(dtype=wp.mat33)
    tet_b: wp.array(dtype=wp.vec3)
    tet_s: wp.array(dtype=float)
    sv_x: wp.array(dtype=wp.vec3)
    sv_a: wp.array(dtype=wp.mat33)
    sv_prev: wp.array(dtype=wp.vec3)  # the shell vertices at the previous and next frame (motion vectors)
    sv_next: wp.array(dtype=wp.vec3)
    sh_rbvh: wp.array(dtype=wp.uint64)  # per shell: its rest tets' BVH (rest world), and the rest shell vertices:
    rv_x: wp.array(dtype=wp.vec3)  # rest points (cache sites) find their tet and follow its posed corners


@wp.struct
class FieldHit:
    t: float
    inst: int  # -1 = no hit
    normal: wp.vec3  # unit world normal (outward, i.e. along the distance gradient)
    b: int  # the hit brick's row
    p: wp.vec3  # the hit in the brick's cells (local, [0, 8]^3)
    lvl: int  # FR5: the level traced (b and p are always level 0's when a level-0 brick is there)
    nl: wp.vec3  # the local (store-space) normal, unit
    ng: wp.vec3  # FR3: unit world normal of the surface actually hit (the hit cell's trilinear gradient, or the
    # active plane of a sharp-edge cell): new rays leave on its side; ``normal`` is the shading normal
    nm: wp.mat33  # FR9: local (store) normal -> world normal (unnormalised), for normal tiles: the transpose of the
    # instance's world -> local, times a shell's blended map at the hit
    tet: int  # FR9: the shell tet hit (-1: not through a shell)
    fps: float  # FR9: relief footprint scale of the walk (rest units per world unit; 1 off shells) ...
    t0: float  # ... and the ray distance before the walk's origin (a shell tet's walk starts at its entry)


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


@wp.func(inline=False)
def sample_any(fld: FieldTree, inst: int, b: int, p: wp.vec3) -> wp.vec2:
    """Distance (cells) at brick-cell coords ``p`` of brick row ``b`` that may lie in any of its 26 neighbours
    (a face neighbour by its row, others by key), edge cells by their planes; with no brick there, ``p`` clamped
    into ``b``. Second slot: 1 in a sharp-edge cell."""
    ox = int(wp.floor(p[0] * 0.125))
    oy = int(wp.floor(p[1] * 0.125))
    oz = int(wp.floor(p[2] * 0.125))
    if ox == 0 and oy == 0 and oz == 0:
        return sample_brick_ef(fld, b, p)
    n = wp.abs(ox) + wp.abs(oy) + wp.abs(oz)
    j = int(-1)
    if n == 1:
        k = int(0)
        sgn = ox
        if oy != 0:
            k = 1
            sgn = oy
        elif oz != 0:
            k = 2
            sgn = oz
        if sgn > 0:
            j = fld.b_nb[b * 6 + 2 * k]
        else:
            j = fld.b_nb[b * 6 + 2 * k + 1]
    else:
        ky = wp.int64(KEY_Y)
        j = find_brick_lv(fld, inst, fld.b_lvl[b], fld.b_key[b] + (wp.int64(ox) * ky + wp.int64(oy)) * ky + wp.int64(oz))
    if j >= 0:
        return sample_brick_ef(fld, j, p - wp.vec3(8.0 * float(ox), 8.0 * float(oy), 8.0 * float(oz)))
    # no brick there (a sparse store's diagonal gap; a U1 store keeps every brick within 1.8 cells, so a stencil
    # 0.87 cells from the surface never lands in one): the brick's field extended linearly past its face, a
    # better stand-in for the coarser level the CPU reference reads than the clamped (constant) value
    q = wp.vec3(wp.clamp(p[0], 0.0, 8.0), wp.clamp(p[1], 0.0, 8.0), wp.clamp(p[2], 0.0, 8.0))
    ix = wp.min(int(wp.floor(q[0])), 7)
    iy = wp.min(int(wp.floor(q[1])), 7)
    iz = wp.min(int(wp.floor(q[2])), 7)
    g = cell_gradient(fld.apron, b, ix, iy, iz, q - wp.vec3(float(ix), float(iy), float(iz)))
    return wp.vec2(sample_brick_e(fld, b, q) + wp.dot(g, p - q), 0.0)


@wp.func(inline=False)
def smooth_gradient(fld: FieldTree, inst: int, b: int, p: wp.vec3) -> wp.vec3:
    """FR3 smooth normal: the gradient from the field at the 8 corners of a cube SMOOTH_H cells each side of ``p``
    (brick-cell coords), read across brick borders, sharp-edge cells by their planes: the CPU reference's
    ``BrickSet.gradient``. FR1's central difference half a cell each side carried the 8-bit distances'
    rounding in its 6 samples; the 8 cube corners average more of it (U0 smooth object, against the true normals:
    median 0.44 -> 0.28 deg, p99 1.17 -> 1.09; SciFi Helmet's FR2 store against its face normals: median 4.3 -> 2.8
    deg). Where a corner lands in a sharp-edge cell the cube shrinks to SMOOTH_H_EDGE, so the normal doesn't
    round over the crease (SciFi Helmet close-up, pixels next to edge cells against the mesh's faces: p50 1.95 ->
    0.92 deg, p90 18.6 -> 9.7)."""
    g = wp.vec3(0.0)
    edge = float(0.0)
    for k in range(8):
        s = wp.vec3(float(2 * (k & 1) - 1), float(2 * ((k >> 1) & 1) - 1), float(2 * ((k >> 2) & 1) - 1))
        v = sample_any(fld, inst, b, p + s * SMOOTH_H)
        g += s * v[0]
        edge += v[1]
    if edge == 0.0:
        return g * (1.0 / (8.0 * SMOOTH_H))
    g = wp.vec3(0.0)
    for k in range(8):
        s = wp.vec3(float(2 * (k & 1) - 1), float(2 * ((k >> 1) & 1) - 1), float(2 * ((k >> 2) & 1) - 1))
        g += s * sample_any(fld, inst, b, p + s * SMOOTH_H_EDGE)[0]
    return g * (1.0 / (8.0 * SMOOTH_H_EDGE))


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


@wp.func
def edge_find(fld: FieldTree, b: int, cx: int, cy: int, cz: int) -> int:
    """The edge record of cell (cx, cy, cz) of brick row ``b`` (binary search in its records), -1 if none."""
    be = fld.b_edge[b]
    if be[1] == 0:
        return -1
    key = cx + 8 * cy + 64 * cz
    lo = be[0]
    hi = be[0] + be[1] - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        k = fld.e_cell[mid]
        if k == key:
            return mid
        if k < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@wp.func
def _plane(fld: FieldTree, e: int, k: int, rel: wp.vec3) -> float:
    pl = fld.e_pl[3 * e + k]
    return pl[0] * rel[0] + pl[1] * rel[1] + pl[2] * rel[2] - pl[3]


@wp.func
def edge_planes_value(fld: FieldTree, e: int, rel: wp.vec3) -> wp.vec2:
    """(max (convex) or min (concave) of edge record ``e``'s planes, active plane) at ``rel``: the distance on
    and inside the surface, and piecewise linear, which the root solve needs."""
    h = fld.e_head[e]
    cnt = wp.max(h & 3, 1)
    concave = (h >> 2) & 1
    best = _plane(fld, e, 0, rel)
    kb = int(0)
    for k in range(1, 3):
        if k < cnt:
            v = _plane(fld, e, k, rel)
            if (concave == 1 and v < best) or (concave == 0 and v > best):
                best = v
                kb = k
    return wp.vec2(best, float(kb))


@wp.func
def edge_value(fld: FieldTree, e: int, rel: wp.vec3) -> wp.vec2:
    """(distance in cells, active plane) of edge record ``e`` at ``rel`` (cells from the cell centre)."""
    h = fld.e_head[e]
    cnt = wp.max(h & 3, 1)
    concave = (h >> 2) & 1
    best = _plane(fld, e, 0, rel)
    kb = int(0)
    for k in range(1, 3):
        if k < cnt:
            v = _plane(fld, e, k, rel)
            if (concave == 1 and v < best) or (concave == 0 and v > best):
                best = v
                kb = k
    if (best > 0.0) == (concave == 1):  # inside the surface: the max (min) of the planes is exact
        return wp.vec2(best, float(kb))
    sg = float(1.0)  # outside the planes' solid: the true distance to it (U1's edge_distance since c785811)
    if concave == 1:
        sg = -1.0
    return wp.vec2(sg * solid_distance(fld, e, cnt, rel, sg), float(kb))


@wp.func
def _pn(fld: FieldTree, e: int, k: int) -> wp.vec3:
    pl = fld.e_pl[3 * e + k]
    return wp.vec3(pl[0], pl[1], pl[2])


@wp.func(inline=False)
def solid_distance(fld: FieldTree, e: int, cnt: int, rel: wp.vec3, sg: float) -> float:
    """Distance from ``rel`` (outside) to the solid where every plane value times ``sg`` is <= 0: the nearest
    valid face, edge or corner (the CPU reference's ``field._solid_distance``)."""
    ev = wp.vec3(0.0)
    for k in range(3):
        if k < cnt:
            ev[k] = sg * _plane(fld, e, k, rel)
    best = float(1.0e30)
    for k in range(3):
        if k < cnt:
            if ev[k] > 0.0:
                ok = int(1)
                for j in range(3):
                    if j != k and j < cnt:
                        if ev[j] - ev[k] * wp.dot(_pn(fld, e, j), _pn(fld, e, k)) > 1.0e-6:
                            ok = 0
                if ok == 1:
                    best = wp.min(best, ev[k])
    for i in range(3):
        for j in range(3):
            if i < j and j < cnt:
                c = wp.dot(_pn(fld, e, i), _pn(fld, e, j))
                den = 1.0 - c * c
                if den > 1.0e-6:
                    a = (ev[i] - c * ev[j]) / den
                    b = (ev[j] - c * ev[i]) / den
                    if a > 0.0 and b > 0.0:
                        ok = int(1)
                        for k in range(3):
                            if k != i and k != j and k < cnt:
                                if ev[k] - a * wp.dot(_pn(fld, e, i), _pn(fld, e, k)) - b * wp.dot(_pn(fld, e, j), _pn(fld, e, k)) > 1.0e-6:
                                    ok = 0
                        if ok == 1:
                            best = wp.min(best, wp.sqrt(wp.max(a * ev[i] + b * ev[j], 0.0)))
    if best >= 1.0e30 and cnt == 3:
        nm = wp.matrix_from_rows(_pn(fld, e, 0), _pn(fld, e, 1), _pn(fld, e, 2))
        if wp.abs(wp.determinant(nm)) > 1.0e-9:
            best = wp.length(wp.inverse(nm) * ev)
    if best >= 1.0e30:
        best = ev[0]
        for k in range(3):
            if k < cnt:
                best = wp.max(best, ev[k])
    return best


@wp.func(inline=False)
def edge_root(fld: FieldTree, e: int, pa: wp.vec3, pb: wp.vec3) -> wp.vec2:
    """First s in [0, 1] where edge record ``e``'s distance changes sign along pa + s (pb - pa) (cells from the
    cell centre) and the plane active there; s = -1 if none. Linear between plane crossings: exact."""
    h = fld.e_head[e]
    cnt = wp.max(h & 3, 1)
    ab = pb - pa
    # crossings of plane pairs inside (0, 1), sorted (unused ones stay at 2)
    c0 = float(2.0)
    c1 = float(2.0)
    c2 = float(2.0)
    for i in range(3):
        for j in range(3):
            if i < j and j < cnt:
                ai = _plane(fld, e, i, pa)
                aj = _plane(fld, e, j, pa)
                pli = fld.e_pl[3 * e + i]
                plj = fld.e_pl[3 * e + j]
                bi = pli[0] * ab[0] + pli[1] * ab[1] + pli[2] * ab[2]
                bj = plj[0] * ab[0] + plj[1] * ab[1] + plj[2] * ab[2]
                if bi != bj:
                    x = (aj - ai) / (bi - bj)
                    if x > 0.0 and x < 1.0:
                        if x < c0:
                            c2 = c1
                            c1 = c0
                            c0 = x
                        elif x < c1:
                            c2 = c1
                            c1 = x
                        else:
                            c2 = wp.min(c2, x)
    lo = float(0.0)
    flo = edge_planes_value(fld, e, pa)[0]
    for j in range(4):
        hi = float(1.0)
        if j == 0:
            hi = c0
        elif j == 1:
            hi = c1
        elif j == 2:
            hi = c2
        if hi <= 1.0 and hi > lo:
            fhi = edge_planes_value(fld, e, pa + ab * hi)[0]
            if (flo < 0.0) != (fhi < 0.0):
                x = lo
                if flo != fhi:
                    x = lo + (hi - lo) * flo / (flo - fhi)
                k = edge_planes_value(fld, e, pa + ab * (0.5 * (lo + hi)))[1]
                return wp.vec2(x, k)
            lo = hi
            flo = fhi
    return wp.vec2(-1.0, 0.0)


@wp.func
def sample_brick_ef(fld: FieldTree, b: int, p: wp.vec3) -> wp.vec2:
    """``sample_brick`` with the brick's sharp-edge cells read from their planes (the U1 store's distance), and
    1 in the second slot where ``p`` is in an edge cell."""
    if fld.b_edge[b][1] > 0:
        q = wp.vec3(wp.clamp(p[0], 0.0, 8.0), wp.clamp(p[1], 0.0, 8.0), wp.clamp(p[2], 0.0, 8.0))
        ix = wp.min(int(wp.floor(q[0])), 7)
        iy = wp.min(int(wp.floor(q[1])), 7)
        iz = wp.min(int(wp.floor(q[2])), 7)
        e = edge_find(fld, b, ix, iy, iz)
        if e >= 0:
            return wp.vec2(edge_value(fld, e, q - wp.vec3(float(ix) + 0.5, float(iy) + 0.5, float(iz) + 0.5))[0], 1.0)
    return wp.vec2(sample_brick(fld.apron, b, p), 0.0)


@wp.func
def sample_brick_e(fld: FieldTree, b: int, p: wp.vec3) -> float:
    """``sample_brick`` with the brick's sharp-edge cells read from their planes (the U1 store's distance)."""
    return sample_brick_ef(fld, b, p)[0]


@wp.struct
class _BrickHit:
    disp: int  # FR6: 1 = the hit is on the relief-displaced surface
    t: float
    p: wp.vec3  # brick-cell coords of the hit
    cell: wp.vec3  # the hit cell (as floats)
    e: int  # FR3: the sharp-edge record of the hit cell (-1: a trilinear cell) ...
    k: int  # ... and the plane active at the hit


@wp.func(inline=False)
def walk_brick(fld: FieldTree, inst: int, b: int, o: wp.vec3, d: wp.vec3, tn: float, tf: float, fps: float,
               t0: float) -> _BrickHit:
    """3D DDA over brick ``b``'s cells for the ray o + t d (brick-cell coords) between tn and tf: the first
    crossing (t = -1 if none). Sharp-edge cells (FR3) are solved against their planes, whatever their corners.
    FR6: in a brick with relief (``b_dh``) the surface is d - h = 0 (h <= 0 down to -H): cells within H inside the
    surface are marched too (steps |g| / (1 + L) along the ray, at least RECIPE_MIN_STEP cells, bisection at the
    first sign change)."""
    a = fld.apron
    has_e = fld.b_edge[b][1] > 0
    dh = fld.b_dh[b]
    r = _BrickHit()
    r.disp = 0
    r.t = -1.0
    r.e = -1
    r.k = 0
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
        e = int(-1)
        if has_e:
            e = edge_find(fld, b, cx, cy, cz)
        if e >= 0:
            if t_exit > t:
                ctr = wp.vec3(float(cx) + 0.5, float(cy) + 0.5, float(cz) + 0.5)
                er = edge_root(fld, e, o + d * t - ctr, o + d * t_exit - ctr)
                if er[0] >= 0.0:
                    cf = wp.vec3(float(cx), float(cy), float(cz))
                    r.t = t + er[0] * (t_exit - t)
                    w = o + d * r.t - cf
                    r.p = cf + wp.vec3(wp.clamp(w[0], 0.0, 1.0), wp.clamp(w[1], 0.0, 1.0), wp.clamp(w[2], 0.0, 1.0))
                    r.cell = cf
                    r.e = e
                    r.k = int(er[1])
                    return r
        elif dh[0] > 0.0 and mn < 0.0 and mx >= -dh[0] and t_exit > t:
            cf = wp.vec3(float(cx), float(cy), float(cz))
            gc = cell_gradient(a, b, cx, cy, cz, wp.vec3(0.5, 0.5, 0.5))
            if wp.length(gc) > 0.0:
                ra = recipe_at(fld, inst, b, cf + wp.vec3(0.5, 0.5, 0.5), wp.normalize(gc))
                cc = fld.inst_cell[inst]
                kh = fld.mm_unit / cc  # mm -> cells
                # footprint (mm) per unit of t: fade by the ray's own distance (FR9: in rest units on a shell)
                fpk = fld.px_angle / fld.mm_unit * fps
                dl = wp.length(d)
                # the minimum step also covers the whole chord in RECIPE_STEPS (a grazing ray never stops short)
                mstep = wp.max(RECIPE_MIN_STEP, (t_exit - t) * dl / float(RECIPE_STEPS - 1))
                s0 = t
                p0 = o + d * s0
                g0 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, p0 - cf) - recipe_h_at(fld, inst, b, ra, p0, (s0 + t0) * fpk) * kh
                found = int(0)
                for _it in range(RECIPE_STEPS):
                    if found == 0 and s0 < t_exit:
                        s1 = wp.min(s0 + wp.max(wp.abs(g0) / (1.0 + dh[1]), mstep) / dl, t_exit)
                        p1 = o + d * s1
                        g1 = _tri(c000, c100, c010, c110, c001, c101, c011, c111, p1 - cf) - recipe_h_at(
                            fld, inst, b, ra, p1, (s1 + t0) * fpk) * kh
                        if (g0 < 0.0) != (g1 < 0.0):
                            lo = s0
                            hi = s1
                            glo = g0
                            for _k in range(16):
                                mid = 0.5 * (lo + hi)
                                pm = o + d * mid
                                gm = _tri(c000, c100, c010, c110, c001, c101, c011, c111, pm - cf) - recipe_h_at(
                                    fld, inst, b, ra, pm, (mid + t0) * fpk) * kh
                                if (gm < 0.0) == (glo < 0.0):
                                    lo = mid
                                    glo = gm
                                else:
                                    hi = mid
                            r.t = 0.5 * (lo + hi)
                            w = o + d * r.t - cf
                            r.p = cf + wp.vec3(wp.clamp(w[0], 0.0, 1.0), wp.clamp(w[1], 0.0, 1.0),
                                               wp.clamp(w[2], 0.0, 1.0))
                            r.cell = cf
                            r.disp = 1
                            found = 1
                        s0 = s1
                        g0 = g1
                if found == 1:
                    return r
        elif mn < 0.0 and mx >= 0.0 and t_exit > t:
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
def lod_level(fld: FieldTree, i: int, ol: wp.vec3, dl: wp.vec3, d: wp.vec3, tmin: float, lod: wp.vec4) -> int:
    """FR5: the level instance ``i`` is traced at for a ray with footprint ``lod`` (see :func:`field_trace_lod`):
    the ray's own instance and level for a ray leaving a coarse hit (so it never meets a finer copy of the surface
    it left), else the level whose cell matches the footprint where the ray enters the store's box, dithered
    between the two nearest levels by ``lod[2]``."""
    nlv = fld.inst_nlv[i]
    if fld.lod == 0 or nlv <= 1:
        return 0
    if lod[3] >= 0.0:
        own = int(lod[3])
        if own // 64 == i:
            return wp.min(own % 64, nlv - 1)
    if lod[0] <= 0.0 and lod[1] <= 0.0:
        return 0
    tn = tmin
    lo = fld.inst_lo[i]
    hi = fld.inst_hi[i]
    for k in range(3):
        if dl[k] != 0.0:
            t0 = (lo[k] - ol[k]) / dl[k]
            t1 = (hi[k] - ol[k]) / dl[k]
            tn = wp.max(tn, wp.min(t0, t1))
    w = lod[0] + lod[1] * wp.max(tn, 0.0) * wp.length(d)  # the footprint (world) where the ray reaches the store
    wc = fld.inst_cell[i] * fld.inst_scale[i] * fld.lod_px
    if w <= wc:
        return 0
    lvl = int(wp.floor(wp.log2(w / wc) + lod[2]))
    return wp.clamp(lvl, 0, nlv - 1)


@wp.func(inline=False)
def level0_row(fld: FieldTree, i: int, pl: wp.vec3) -> int:
    """FR5: the level-0 brick row holding local point ``pl``, else the nearest of its 26 neighbours (by the gap from
    the point to the brick's box), -1 if none is there."""
    c0 = fld.inst_cell[i]
    g = (pl - fld.inst_org[i]) / (8.0 * c0)
    cx = int(wp.floor(g[0]))
    cy = int(wp.floor(g[1]))
    cz = int(wp.floor(g[2]))
    ky = wp.int64(KEY_Y)
    off = wp.int64(KEY_OFF)
    key = ((wp.int64(cx) + off) * ky + (wp.int64(cy) + off)) * ky + (wp.int64(cz) + off)
    j = find_brick(fld, i, key)
    if j >= 0:
        return j
    f = g - wp.vec3(float(cx), float(cy), float(cz))
    best = float(1.0e30)
    n27 = 27 + 0 * fld.n  # a run-time bound: Warp unrolls constant ranges, and this sits in every field trace
    for m in range(n27):
        ox = m % 3 - 1
        oy = (m // 3) % 3 - 1
        oz = m // 9 - 1
        if ox != 0 or oy != 0 or oz != 0:
            o = wp.vec3(float(ox), float(oy), float(oz))
            gap = float(0.0)
            for k in range(3):
                if o[k] > 0.0:
                    gap += (1.0 - f[k]) * (1.0 - f[k])
                elif o[k] < 0.0:
                    gap += f[k] * f[k]
            if gap < best:
                jn = find_brick(fld, i, key + (wp.int64(ox) * ky + wp.int64(oy)) * ky + wp.int64(oz))
                if jn >= 0:
                    best = gap
                    j = jn
    return j


@wp.func(inline=False)
def _instance(fh: FieldHit, fld: FieldTree, i: int, o: wp.vec3, d: wp.vec3, tmin: float, lod: wp.vec4) -> FieldHit:
    m = fld.inst_inv[i]
    ol = wp.transform_point(m, o)
    dl = wp.transform_vector(m, d)
    lvl = lod_level(fld, i, ol, dl, d, tmin, lod)
    cl = fld.inst_cell[i] * float(1 << lvl)
    base = fld.lv_base[i * MAX_LEVELS + lvl]
    inv_c = 1.0 / cl
    dc = dl * inv_c
    q = wp.bvh_query_ray(fld.lv_bvh[i * MAX_LEVELS + lvl], ol, dl)
    li = int(0)
    best_b = int(-1)
    best_p = wp.vec3(0.0)
    best_cell = wp.vec3(0.0)
    best_e = int(-1)
    best_k = int(0)
    best_d = int(0)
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
            bh = walk_brick(fld, i, b, oc, dc, tn, tf, fh.fps, fh.t0)
            if bh.t >= 0.0 and bh.t < fh.t:
                fh.t = bh.t
                fh.inst = i
                best_b = b
                best_p = bh.p
                best_cell = bh.cell
                best_e = bh.e
                best_k = bh.k
                best_d = bh.disp
    if best_b >= 0 and fh.inst == i:
        geo = wp.vec3(0.0)
        g = wp.vec3(0.0)
        if best_e >= 0:  # a sharp-edge cell: its active plane is the surface, exactly (shading and geometry)
            pl = fld.e_pl[3 * best_e + best_k]
            geo = wp.vec3(pl[0], pl[1], pl[2])
            g = geo
        else:
            geo = cell_gradient(fld.apron, best_b, int(best_cell[0]), int(best_cell[1]), int(best_cell[2]),
                                best_p - best_cell)
            g = geo
            if fld.smooth == 1:
                gs = smooth_gradient(fld, i, best_b, best_p)
                # where the smooth normal leaves the hit cell's own normal by more than a facet's worth, the
                # stencil straddles a sharp edge: keep the cell's normal there (blended, so no seam shows)
                lc = wp.length(g)
                ls = wp.length(gs)
                if lc > 0.0 and ls > 0.0:
                    c = wp.dot(g, gs) / (lc * ls)
                    w = wp.clamp((c - EDGE_COS_HI) / (EDGE_COS_LO - EDGE_COS_HI), 0.0, 1.0)
                    w = w * w * (3.0 - 2.0 * w)
                    g = g / lc * (1.0 - w) + gs / ls * w
            if best_d == 1 and wp.length(g) > 0.0:  # FR6: the relief-displaced surface (shading = geometry)
                g = recipe_normal(fld, i, best_b, best_p, wp.normalize(g), (fh.t + fh.t0) * fld.px_angle / fld.mm_unit * fh.fps)
                geo = g
        fh.normal = _to_world(m, g, d)
        fh.ng = _to_world(m, geo, d)
        fh.nm = _normal_matrix(m)
        fh.b = best_b
        fh.p = best_p
        fh.lvl = lvl
        if lvl > 0:  # FR5: shading, tiles and the light cache read level 0 where it is
            ploc = fld.b_lo[best_b] + best_p * cl
            b0 = level0_row(fld, i, ploc)
            if b0 >= 0:
                c0 = fld.inst_cell[i]
                q0 = (ploc - fld.b_lo[b0]) / c0
                fh.b = b0
                fh.p = wp.vec3(wp.clamp(q0[0], 0.0, 8.0), wp.clamp(q0[1], 0.0, 8.0), wp.clamp(q0[2], 0.0, 8.0))
        lg = wp.length(g)
        if lg > 0.0:
            fh.nl = g / lg
        else:
            fh.nl = wp.vec3(0.0, 0.0, 1.0)
    return fh


@wp.func
def _normal_matrix(m: wp.mat44) -> wp.mat33:
    """Local normals -> world for an instance with world -> local ``m``: the transpose of its linear part."""
    return wp.mat33(m[0, 0], m[1, 0], m[2, 0], m[0, 1], m[1, 1], m[2, 1], m[0, 2], m[1, 2], m[2, 2])


@wp.func
def _to_world(m: wp.mat44, g: wp.vec3, d: wp.vec3) -> wp.vec3:
    """A local normal to world: the inverse transpose of local-to-world = the transpose of world-to-local."""
    gw = wp.vec3(m[0, 0] * g[0] + m[1, 0] * g[1] + m[2, 0] * g[2],
                 m[0, 1] * g[0] + m[1, 1] * g[1] + m[2, 1] * g[2],
                 m[0, 2] * g[0] + m[1, 2] * g[1] + m[2, 2] * g[2])
    ln = wp.length(gw)
    if ln > 0.0:
        return gw / ln
    return -wp.normalize(d)


# -- FR6: hero instances (bricks version 2) -----------------------------------------------------------------------
# A hero (priority > 0) replaces what lies below it (the union of the plain instances) inside its cover box, blended
# over the box's inner band: f = lerp(below, hero, w), w = smoothstep(inside / band) (field_store.Store.distance is
# the reference). On a ray: plain instances skip the cover boxes; a hero's core (w = 1) is its own walk; the band
# is marched on the blended distance with point reads. Heroes must not overlap each other (FieldUpload refuses).
HERO_FAR = 4.0  # cells: a point with no level-0 brick reads as outside, at the band's edge
HERO_STEPS = 1024
MAX_HEROES = 8


@wp.func
def point_dist(fld: FieldTree, i: int, x: wp.vec3) -> wp.vec2:
    """World distance of instance ``i`` at world ``x`` from its level-0 bricks; second slot 1 if a brick holds x."""
    pl = wp.transform_point(fld.inst_inv[i], x)
    c = fld.inst_cell[i]
    g = (pl - fld.inst_org[i]) / (8.0 * c)
    bx = wp.int64(int(wp.floor(g[0])) + KEY_OFF)
    by = wp.int64(int(wp.floor(g[1])) + KEY_OFF)
    bz = wp.int64(int(wp.floor(g[2])) + KEY_OFF)
    ky = wp.int64(KEY_Y)
    b = find_brick(fld, i, (bx * ky + by) * ky + bz)
    if b < 0:
        return wp.vec2(coarse_dist(fld, i, pl) * fld.inst_smin[i], 1.0)
    v = sample_brick_e(fld, b, (pl - fld.b_lo[b]) / c)
    return wp.vec2(v * c * fld.inst_smin[i], 1.0)


@wp.func
def coarse_dist(fld: FieldTree, i: int, pl: wp.vec3) -> float:
    """Local distance from instance ``i``'s coarser levels at local ``pl`` (BrickSet.sample past level 0): the first
    level with a brick there; a dense top answers everywhere (clamped into its box); else the top's band edge."""
    cl = fld.inst_cl[i]
    org = fld.inst_org[i]
    ky = wp.int64(KEY_Y)
    far = float(HERO_FAR * fld.inst_cell[i])
    for k in range(cl[1]):
        e = cl[0] + k
        c = fld.lv_cell[e][0]
        far = fld.lv_cell[e][1]
        u = (pl - org) / c
        t0 = fld.lv_t0[e]
        t1 = fld.lv_t1[e]
        if t0[0] <= t1[0] and k == cl[1] - 1:  # the dense top: clamp into its box
            u = wp.vec3(wp.clamp(u[0], float(t0[0]), float(t1[0])), wp.clamp(u[1], float(t0[1]), float(t1[1])),
                        wp.clamp(u[2], float(t0[2]), float(t1[2])))
        gx = int(wp.floor(u[0] / 8.0))
        gy = int(wp.floor(u[1] / 8.0))
        gz = int(wp.floor(u[2] / 8.0))
        key = (wp.int64(gx + KEY_OFF) * ky + wp.int64(gy + KEY_OFF)) * ky + wp.int64(gz + KEY_OFF)
        lo = fld.lv_kb[e][0]
        hi = lo + fld.lv_kb[e][1] - 1
        row = int(-1)
        while lo <= hi:
            mid = (lo + hi) // 2
            kk = fld.cl_key[mid]
            if kk == key:
                row = fld.cl_row[mid]
                lo = hi + 1
            elif kk < key:
                lo = mid + 1
            else:
                hi = mid - 1
        if row >= 0:
            f = u - wp.vec3(float(gx * 8), float(gy * 8), float(gz * 8))
            return sample_brick(fld.cl_apr, row, f) * c
    return far


@wp.func
def below_dist(fld: FieldTree, x: wp.vec3, sg: int) -> wp.vec3:
    """The plain instances' union at world ``x``: (distance, valid, which instance or -1). Only instances in shell
    group ``sg`` (-1: the world) count: a shell's rest world and the posed world are different spaces (FR9)."""
    best = wp.vec3(1.0e30, 0.0, -1.0)
    q = wp.bvh_query_aabb(fld.tlas, x, x)
    i = int(0)
    while wp.bvh_query_next(q, i):
        if fld.inst_hero[i] == 0 and fld.inst_shell[i] == sg:
            pd = point_dist(fld, i, x)
            if pd[0] < best[0]:
                best = wp.vec3(pd[0], pd[1], float(i))
    if best[2] < 0.0:  # outside every plain box: the CPU still reads each store (clamped into its dense top)
        for j in range(fld.n):
            if fld.inst_hero[j] == 0 and fld.inst_shell[j] == sg:
                pd = point_dist(fld, j, x)
                if pd[0] < best[0]:
                    best = wp.vec3(pd[0], pd[1], float(j))
    return best


@wp.func
def hero_w(fld: FieldTree, h: int, x: wp.vec3) -> float:
    pl = wp.transform_point(fld.inst_inv[h], x)
    lo = fld.inst_clo[h]
    hi = fld.inst_chi[h]
    inside = wp.min(wp.min(wp.min(pl[0] - lo[0], pl[1] - lo[1]), wp.min(pl[2] - lo[2], hi[0] - pl[0])),
                    wp.min(hi[1] - pl[1], hi[2] - pl[2]))
    a = wp.clamp(inside / wp.max(fld.inst_band[h], 1.0e-30), 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


@wp.func
def blended(fld: FieldTree, h: int, x: wp.vec3) -> wp.vec4:
    """(f, valid, w, below instance) of hero ``h`` over the plain union at world ``x``."""
    w = hero_w(fld, h, x)
    bd = below_dist(fld, x, fld.inst_shell[h])
    hd = point_dist(fld, h, x)
    f = bd[0] + w * (hd[0] - bd[0])
    # where the plain union has no level-0 brick it reads "far" (outside), as a hero standing out of the body needs;
    # only the hero's side must hold a brick for a crossing to count (CPU: that store's coarser level)
    ok = float(1.0)
    if w > 0.0 and hd[1] == 0.0:
        ok = 0.0
    if w == 0.0 and bd[1] == 0.0:
        ok = 0.0
    if bd[2] < 0.0:  # no plain instance here at all
        f = (1.0 - w) * HERO_FAR * fld.inst_cell[h] * fld.inst_smin[h] + w * hd[0]
    if w == 0.0:
        f = bd[0]
    return wp.vec4(f, ok, w, bd[2])


@wp.func
def _box_span(m: wp.mat44, lo: wp.vec3, hi: wp.vec3, o: wp.vec3, d: wp.vec3) -> wp.vec2:
    """Ray parameter range inside a local box (empty: x > y)."""
    ol = wp.transform_point(m, o)
    dl = wp.transform_vector(m, d)
    ta = float(-1.0e30)
    tb = float(1.0e30)
    for k in range(3):
        if dl[k] != 0.0:
            t0 = (lo[k] - ol[k]) / dl[k]
            t1 = (hi[k] - ol[k]) / dl[k]
            ta = wp.max(ta, wp.min(t0, t1))
            tb = wp.min(tb, wp.max(t0, t1))
        elif ol[k] < lo[k] or ol[k] > hi[k]:
            tb = -1.0e30
    return wp.vec2(ta, tb)


@wp.func
def _segment(fh: FieldHit, fld: FieldTree, i: int, o: wp.vec3, d: wp.vec3, a: float, b: float) -> FieldHit:
    """Instance ``i``'s own walk over (a, b) only."""
    if b <= a or a >= fh.t:
        return fh
    tmp = fh
    tmp.t = wp.min(fh.t, b)
    tmp.inst = -1
    r = _instance(tmp, fld, i, o, d, a, NO_LOD)  # heroes and the parts around them: level 0
    if r.inst == i and r.t < fh.t:
        return r
    return fh


@wp.func
def _plain_cut(fh: FieldHit, fld: FieldTree, i: int, o: wp.vec3, d: wp.vec3, tmin: float) -> FieldHit:
    """A plain instance's walk on the parts of the ray outside every hero's cover box."""
    sa = vec8f(1.0e30)
    sb = vec8f(1.0e30)
    n = int(0)
    for k in range(fld.n_hero):
        if k < MAX_HEROES:
            h = fld.heroes[k]
            sp = _box_span(fld.inst_inv[h], fld.inst_clo[h], fld.inst_chi[h], o, d)
            if fld.inst_shell[h] != fld.inst_shell[i]:  # FR9: a hero blends over its own space's plain instances
                sp = wp.vec2(1.0, 0.0)
            if sp[0] < sp[1] and sp[1] > tmin and sp[0] < fh.t:
                j = n  # insertion by entry
                for _s in range(MAX_HEROES):
                    if j > 0:
                        if sa[j - 1] > sp[0]:
                            sa[j] = sa[j - 1]
                            sb[j] = sb[j - 1]
                            j -= 1
                sa[j] = sp[0]
                sb[j] = sp[1]
                n += 1
    s0 = tmin
    for k in range(n):
        fh = _segment(fh, fld, i, o, d, s0, sa[k])
        s0 = wp.max(s0, sb[k])
    return _segment(fh, fld, i, o, d, s0, fh.t)


@wp.func
def _l0_brick(fld: FieldTree, i: int, x: wp.vec3) -> int:
    """Instance ``i``'s level-0 brick holding world ``x`` (-1 if none)."""
    pl = wp.transform_point(fld.inst_inv[i], x)
    gg = (pl - fld.inst_org[i]) / (8.0 * fld.inst_cell[i])
    ky = wp.int64(KEY_Y)
    return find_brick(fld, i, (wp.int64(int(wp.floor(gg[0])) + KEY_OFF) * ky + wp.int64(int(wp.floor(gg[1])) + KEY_OFF))
                      * ky + wp.int64(int(wp.floor(gg[2])) + KEY_OFF))


@wp.func
def _blend_hit(fh: FieldHit, fld: FieldTree, h: int, x: wp.vec3, t: float, d: wp.vec3) -> FieldHit:
    """Fill a hit on a hero's band: normal from the blended distance; tiles from the hero where w >= 0.5, else
    from the plain surface below (C1: single-surface picks switch at 0.5)."""
    e = 0.5 * fld.inst_cell[h] * fld.inst_smin[h]
    g = wp.vec3(0.0)
    for k in range(3):
        dk = wp.vec3(0.0)
        dk[k] = e
        g[k] = blended(fld, h, x + dk)[0] - blended(fld, h, x - dk)[0]
    bl = blended(fld, h, x)
    s = h
    if bl[2] < 0.5 and bl[3] >= 0.0:
        s = int(bl[3])
    b = _l0_brick(fld, s, x)
    if b < 0:  # no level-0 brick of that surface here (its coarser levels gave the distance): the other one's
        if s == h and bl[3] >= 0.0:
            s = int(bl[3])
        else:
            s = h
        b = _l0_brick(fld, s, x)
    if b < 0:
        return fh
    m = fld.inst_inv[s]
    pl = wp.transform_point(m, x)
    c = fld.inst_cell[s]
    n = wp.normalize(g)
    if wp.length(g) == 0.0:
        n = -wp.normalize(d)
    fh.t = t
    fh.inst = s
    fh.normal = n
    fh.ng = n
    fh.b = b
    pc = (pl - fld.b_lo[b]) / c
    fh.p = wp.vec3(wp.clamp(pc[0], 0.0, 8.0), wp.clamp(pc[1], 0.0, 8.0), wp.clamp(pc[2], 0.0, 8.0))
    # local normal: world normals map to local by the transpose of local-to-world's linear part
    a = wp.inverse(wp.mat33(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2]))
    nl = wp.transpose(a) * n
    fh.nl = wp.normalize(nl)
    fh.nm = _normal_matrix(m)
    return fh


@wp.func
def _band_march(fh: FieldHit, fld: FieldTree, h: int, o: wp.vec3, d: wp.vec3, a: float, b: float) -> FieldHit:
    """First sign change of the blended distance over (a, b): bounded steps, then bisection."""
    b = wp.min(b, fh.t)
    if b <= a:
        return fh
    mn = 0.25 * fld.inst_cell[h] * fld.inst_smin[h]
    mx = HERO_FAR * fld.inst_cell[h] * fld.inst_smin[h]  # past the band's edge the reads say only "far"
    t0 = a
    f0 = blended(fld, h, o + d * t0)
    for _it in range(HERO_STEPS):
        if t0 < b:
            t1 = wp.min(t0 + wp.clamp(0.9 * wp.abs(f0[0]), mn, mx), b)
            f1 = blended(fld, h, o + d * t1)
            if f0[1] > 0.0 and f1[1] > 0.0 and (f0[0] < 0.0) != (f1[0] < 0.0):
                lo = t0
                hi = t1
                flo = f0[0]
                for _k in range(24):
                    mid = 0.5 * (lo + hi)
                    fm = blended(fld, h, o + d * mid)[0]
                    if (fm < 0.0) == (flo < 0.0):
                        lo = mid
                        flo = fm
                    else:
                        hi = mid
                tt = 0.5 * (lo + hi)
                return _blend_hit(fh, fld, h, o + d * tt, tt, d)
            t0 = t1
            f0 = f1
    return fh


@wp.func
def _hero(fh: FieldHit, fld: FieldTree, h: int, o: wp.vec3, d: wp.vec3, tmin: float) -> FieldHit:
    m = fld.inst_inv[h]
    lo = fld.inst_clo[h]
    hi = fld.inst_chi[h]
    sp = _box_span(m, lo, hi, o, d)
    ta = wp.max(sp[0], tmin)
    tb = wp.min(sp[1], fh.t)
    if ta >= tb:
        return fh
    bd = wp.vec3(fld.inst_band[h])
    cs = _box_span(m, lo + bd, hi - bd, o, d)
    ca = wp.max(cs[0], ta)
    cb = wp.min(cs[1], tb)
    if ca >= cb:  # the ray stays in the band
        return _band_march(fh, fld, h, o, d, ta, tb)
    fh = _band_march(fh, fld, h, o, d, ta, ca)
    if fh.t <= ca:
        return fh
    fh = _segment(fh, fld, h, o, d, ca, cb)
    if fh.t <= cb:
        return fh
    return _band_march(fh, fld, h, o, d, cb, tb)


@wp.func  # a thin wrapper: inlined, so the struct isn't copied twice
def field_trace(fld: FieldTree, o: wp.vec3, d: wp.vec3, tmin: float, tmax: float) -> FieldHit:
    """Nearest field crossing in (tmin, tmax) along o + t d (``inst`` = -1 if none), level 0 everywhere."""
    return field_trace_lod(fld, o, d, tmin, tmax, NO_LOD)


@wp.func(inline=False)  # noinline: keeps the CUDA compile small (it is called from every trace)
def field_trace_lod(fld: FieldTree, o: wp.vec3, d: wp.vec3, tmin: float, tmax: float, lod: wp.vec4) -> FieldHit:
    """:func:`field_trace` with FR5 levels of detail (only where ``fld.lod`` is 1). ``lod``: the ray's footprint
    width at its origin (world), its growth per unit of distance (a camera ray's: the pixel's angle), a dither number
    in [0, 1) and, for a ray leaving a field hit traced at a coarse level, instance * 64 + level (else -1): that
    instance is traced at that level again. :data:`NO_LOD` = level 0."""
    fh = FieldHit()
    fh.t = tmax
    fh.inst = -1
    fh.b = -1
    fh.lvl = 0
    fh.tet = -1
    fh.fps = 1.0
    fh.t0 = 0.0
    if fld.n == 0:
        return fh
    done = int(-1)
    more = int(1)
    while more == 1:
        cb = boxes_after(fld.tlas, o, d, fh.t * TIE_SLACK, done)
        for k in range(cb.n):  # dynamic loop, as in trace
            if k < 8:
                i = cb.c[k]
                if fld.inst_shell[i] < 0:  # FR9: shell-carried instances are walked through their shells below
                    if fld.n_hero == 0:
                        fh = _instance(fh, fld, i, o, d, tmin, lod)
                    elif fld.inst_hero[i] > 0:
                        fh = _hero(fh, fld, i, o, d, tmin)
                    else:
                        fh = _plain_cut(fh, fld, i, o, d, tmin)
        more = 0
        if cb.n == 8:
            more = 1
            done = cb.c[7]
    for s in range(fld.n_shell):
        fh = _shell(fh, fld, s, o, d, tmin)
    return fh


# -- FR9: posed bodies through shell maps (orrunrender.shell is the CPU reference) ---------------------------------
# A posed tet maps to its rest shape affinely, so the ray's piece inside it is a straight ray in rest world with the
# same t: the shell's instances (plain and hero alike) are walked on it, clipped to the tet's span. Normals map by
# the transpose of the posed -> rest map: the tet's own for ``ng`` (the surface hit), the blend of its vertices'
# maps for the shading normal (continuous across tets, so no tet facet shows).
SHELL_PIX = -2  # G-buffer instance of a shell-carried point: its previous position is per pixel (GBuf.prv)
TET_EPS = 1.0e-5  # each tet's span is widened by this share of the ray's length in it (no gaps on shared faces)


@wp.func
def tet_span(fld: FieldTree, tet: int, o: wp.vec3, d: wp.vec3) -> wp.vec2:
    """The ray parameter range of o + t d inside a posed shell tet (empty: x >= y)."""
    tv = fld.tet_v[tet]
    ta = float(-1.0e30)
    tb = float(1.0e30)
    c = (fld.sv_x[tv[0]] + fld.sv_x[tv[1]] + fld.sv_x[tv[2]] + fld.sv_x[tv[3]]) * 0.25
    for k in range(4):
        a = fld.sv_x[tv[(k + 1) % 4]]
        b = fld.sv_x[tv[(k + 2) % 4]]
        e = fld.sv_x[tv[(k + 3) % 4]]
        n = wp.cross(b - a, e - a)
        if wp.dot(n, c - a) > 0.0:
            n = -n
        den = wp.dot(n, d)
        num = wp.dot(n, a - o)
        if den == 0.0:
            if num < 0.0:
                tb = -1.0e30
        elif den < 0.0:
            ta = wp.max(ta, num / den)
        else:
            tb = wp.min(tb, num / den)
    w = TET_EPS * wp.max(tb - ta, 0.0) + 1.0e-7 * wp.max(wp.abs(ta), wp.abs(tb))
    return wp.vec2(ta - w, tb + w)


@wp.func
def shell_bary(fld: FieldTree, tet: int, x: wp.vec3) -> wp.vec4:
    """Barycentrics of world ``x`` in posed shell tet ``tet``."""
    tv = fld.tet_v[tet]
    a = fld.sv_x[tv[0]]
    m = wp.mat33(fld.sv_x[tv[1]][0] - a[0], fld.sv_x[tv[2]][0] - a[0], fld.sv_x[tv[3]][0] - a[0],
                 fld.sv_x[tv[1]][1] - a[1], fld.sv_x[tv[2]][1] - a[1], fld.sv_x[tv[3]][1] - a[1],
                 fld.sv_x[tv[1]][2] - a[2], fld.sv_x[tv[2]][2] - a[2], fld.sv_x[tv[3]][2] - a[2])
    if wp.determinant(m) == 0.0:
        return wp.vec4(0.25)
    w = wp.inverse(m) * (x - a)
    return wp.vec4(1.0 - w[0] - w[1] - w[2], w[0], w[1], w[2])


@wp.func
def shell_blend(fld: FieldTree, tet: int, x: wp.vec3) -> wp.mat33:
    """The blended posed -> rest linear map at world ``x`` in tet ``tet`` (vertex maps by barycentrics)."""
    tv = fld.tet_v[tet]
    w = shell_bary(fld, tet, x)
    return fld.sv_a[tv[0]] * w[0] + fld.sv_a[tv[1]] * w[1] + fld.sv_a[tv[2]] * w[2] + fld.sv_a[tv[3]] * w[3]


@wp.func
def shell_moved(fld: FieldTree, tet: int, x: wp.vec3, prev: int) -> wp.vec3:
    """Where world ``x`` (in tet ``tet`` now) was at the previous frame (prev = 1) or will be at the next (0)."""
    tv = fld.tet_v[tet]
    w = shell_bary(fld, tet, x)
    if prev == 1:
        return fld.sv_prev[tv[0]] * w[0] + fld.sv_prev[tv[1]] * w[1] + fld.sv_prev[tv[2]] * w[2] + fld.sv_prev[tv[3]] * w[3]
    return fld.sv_next[tv[0]] * w[0] + fld.sv_next[tv[1]] * w[1] + fld.sv_next[tv[2]] * w[2] + fld.sv_next[tv[3]] * w[3]


@wp.struct
class ShellPoint:
    x: wp.vec3  # posed world point
    tet: int  # its tet (-1: the rest shell doesn't hold the rest point)
    a: wp.mat33  # the blended posed -> rest map there


@wp.func
def shell_point(fld: FieldTree, s: int, xr: wp.vec3) -> ShellPoint:
    """A rest-world point of shell ``s``'s instances, posed: its rest tet (BVH point query; the most inside
    holder) and the same barycentrics on the posed corners."""
    r = ShellPoint()
    r.x = xr
    r.tet = -1
    q = wp.bvh_query_aabb(fld.sh_rbvh[s], xr, xr)
    k = int(0)
    best = float(-1.0e30)
    bw = wp.vec4(0.0)
    while wp.bvh_query_next(q, k):
        tet = fld.sh_tet0[s] + k
        tv = fld.tet_v[tet]
        a = fld.rv_x[tv[0]]
        m = wp.mat33(fld.rv_x[tv[1]][0] - a[0], fld.rv_x[tv[2]][0] - a[0], fld.rv_x[tv[3]][0] - a[0],
                     fld.rv_x[tv[1]][1] - a[1], fld.rv_x[tv[2]][1] - a[1], fld.rv_x[tv[3]][1] - a[1],
                     fld.rv_x[tv[1]][2] - a[2], fld.rv_x[tv[2]][2] - a[2], fld.rv_x[tv[3]][2] - a[2])
        if wp.determinant(m) != 0.0:
            w3 = wp.inverse(m) * (xr - a)
            w = wp.vec4(1.0 - w3[0] - w3[1] - w3[2], w3[0], w3[1], w3[2])
            mn = wp.min(wp.min(w[0], w[1]), wp.min(w[2], w[3]))
            if mn > best:
                best = mn
                bw = w
                r.tet = tet
    if r.tet >= 0:
        if best < 0.0:  # just outside every rest tet (the upload's coverage check samples the surface): the nearest
            bw = wp.vec4(wp.max(bw[0], 0.0), wp.max(bw[1], 0.0), wp.max(bw[2], 0.0), wp.max(bw[3], 0.0))
            bw = bw / (bw[0] + bw[1] + bw[2] + bw[3])  # tet's closest point, so the site still moves with the body
        tv = fld.tet_v[r.tet]
        r.x = fld.sv_x[tv[0]] * bw[0] + fld.sv_x[tv[1]] * bw[1] + fld.sv_x[tv[2]] * bw[2] + fld.sv_x[tv[3]] * bw[3]
        r.a = fld.sv_a[tv[0]] * bw[0] + fld.sv_a[tv[1]] * bw[1] + fld.sv_a[tv[2]] * bw[2] + fld.sv_a[tv[3]] * bw[3]
    return r


@wp.func
def _unit_or(v: wp.vec3, d: wp.vec3) -> wp.vec3:
    if wp.length(v) > 0.0:
        return wp.normalize(v)
    return -wp.normalize(d)


@wp.func
def _clip_inst(fh: FieldHit, fld: FieldTree, i: int, o: wp.vec3, d: wp.vec3, a: float, b: float) -> FieldHit:
    """Instance ``i`` (plain or hero) on (a, b) only."""
    if b <= a or a >= fh.t:
        return fh
    tmp = fh
    tmp.t = wp.min(fh.t, b)
    tmp.inst = -1
    r = tmp
    if fld.n_hero == 0:
        r = _instance(tmp, fld, i, o, d, a, NO_LOD)  # shells: level 0
    elif fld.inst_hero[i] > 0:
        r = _hero(tmp, fld, i, o, d, a)
    else:
        r = _plain_cut(tmp, fld, i, o, d, a)
    if r.inst >= 0 and r.t < fh.t:
        return r
    return fh


@wp.struct
class _TetBatch:
    ta: vec8f  # the (up to) 8 nearest tet spans the ray enters after the last batch, by entry
    tb: vec8f
    k: vec8i
    n: int


@wp.func
def tets_after(fld: FieldTree, s: int, o: wp.vec3, d: wp.vec3, lim: float, t_done: float, k_done: int,
               tmin: float) -> _TetBatch:
    """Shell ``s``'s tets the ray enters after (t_done, k_done) and before ``lim``, nearest first: one BVH pass
    keeps the 8 smallest (entry, id). The shell walk takes them in order and stops at the first hit."""
    r = _TetBatch()
    r.ta = vec8f(1.0e30)
    r.tb = vec8f(1.0e30)
    r.k = vec8i(2147483647)
    r.n = 0
    q = wp.bvh_query_ray(fld.sh_bvh[s], o, d)
    k = int(0)
    t0 = fld.sh_tet0[s]
    while wp.bvh_query_next(q, k, lim):
        sp = tet_span(fld, t0 + k, o, d)
        ta = wp.max(sp[0], tmin)
        if ta < sp[1] and ta < lim and (ta > t_done or (ta == t_done and k > k_done)):
            if ta < r.ta[7] or (ta == r.ta[7] and k < r.k[7]):
                j = int(7)
                for _s in range(7):
                    if j > 0:
                        if r.ta[j - 1] > ta or (r.ta[j - 1] == ta and r.k[j - 1] > k):
                            r.ta[j] = r.ta[j - 1]
                            r.tb[j] = r.tb[j - 1]
                            r.k[j] = r.k[j - 1]
                            j -= 1
                r.ta[j] = ta
                r.tb[j] = sp[1]
                r.k[j] = k
                if r.n < 8:
                    r.n += 1
    return r


@wp.func
def _shell(fh: FieldHit, fld: FieldTree, s: int, o: wp.vec3, d: wp.vec3, tmin: float) -> FieldHit:
    ib = fld.sh_ib[s]
    t_done = float(-1.0e30)
    k_done = int(-1)
    more = int(1)
    while more == 1:  # nearest tets first, 8 a BVH pass (no BVH query nested in another, see boxes_after)
        cb = tets_after(fld, s, o, d, fh.t * TIE_SLACK, t_done, k_done, tmin)
        more = 0
        for kk in range(cb.n):
            if kk < 8:
                if cb.ta[kk] < fh.t:
                    fh = _shell_tet(fh, fld, ib, fld.sh_tet0[s] + cb.k[kk], o, d, cb.ta[kk], wp.min(cb.tb[kk], fh.t))
        if cb.n == 8 and cb.ta[7] < fh.t:
            more = 1
            t_done = cb.ta[7]
            k_done = cb.k[7]
    return fh


@wp.func
def _shell_tet(fh: FieldHit, fld: FieldTree, ib: wp.vec2i, tet: int, o: wp.vec3, d: wp.vec3, ta: float,
               tb: float) -> FieldHit:
    """One posed tet over (ta, tb): its instances walked on the rest-world ray, which starts at the tet's entry
    (t measured from there, so the brick BVH sees only this piece of the ray)."""
    if ta >= tb:
        return fh
    a = fld.tet_a[tet]
    rd = a * d
    ro = a * (o + d * ta) + fld.tet_b[tet]
    sub = fh
    sub.inst = -1
    sub.t = fh.t - ta
    sub.t0 = ta
    sub.fps = fld.tet_s[tet]
    for j in range(ib[1]):
        sub = _clip_inst(sub, fld, fld.sh_inst[ib[0] + j], ro, rd, 0.0, tb - ta)
    if sub.inst >= 0 and sub.t + ta < fh.t:
        sub.t = sub.t + ta
        x = o + d * sub.t
        ab = wp.transpose(shell_blend(fld, tet, x))
        at = wp.transpose(a)
        sub.normal = _unit_or(ab * sub.normal, d)
        sub.ng = _unit_or(at * sub.ng, d)
        sub.nm = ab * sub.nm
        sub.tet = tet
        sub.fps = 1.0
        sub.t0 = 0.0
        return sub
    return fh


# -- FR2: surface tiles on a field hit ----------------------------------------------------------------------------
KEY_OFF = 1 << 20  # brick coords are offset by this and packed 21 bits an axis into b_key
KEY_Y = 1 << 21


@wp.struct
class FieldShade:
    """Where a field hit reads its tiles: up to two facings (main, and the second near 45 degrees) with their tile
    (store-local, -1 = none) and in-tile coords, and the shading normal (normal tiles applied)."""

    ok: int  # 1 = the instance has tiles and one was found near
    inst: int
    fa: int  # main facing
    ta: int
    ba: int  # FR3: the brick row whose tile ``ta`` is (the hit's own, or the neighbour it fell back to)
    ua: wp.vec2
    fb: int  # second facing
    tb: int
    bb: int
    ub: wp.vec2
    wb: float  # weight of the second facing (0 = hard pick)
    n: wp.vec3  # world shading normal (unit, outward)


@wp.func
def tile_of(fld: FieldTree, b: int, f: int) -> int:
    """Tile number (in its store) of facing ``f`` in brick row ``b``; -1 if it has none."""
    m = fld.b_mask[b]
    if ((m >> f) & 1) == 0:
        return -1
    below = int(0)
    for k in range(6):
        if k < f:
            below += (m >> k) & 1
    return fld.b_tfirst[b] + below


@wp.func
def find_brick(fld: FieldTree, inst: int, key: wp.int64) -> int:
    """Row of the brick with packed coords ``key`` in instance ``inst``'s store (binary search), -1 if absent."""
    lo = fld.inst_base[inst]
    hi = lo + fld.inst_nb[inst] - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        k = fld.lk_key[mid]
        if k == key:
            return fld.lk_row[mid]
        if k < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@wp.func
def find_brick_lv(fld: FieldTree, inst: int, lvl: int, key: wp.int64) -> int:
    """FR5: :func:`find_brick` in level ``lvl`` of the instance's store (level 0 = find_brick)."""
    if lvl == 0:
        return find_brick(fld, inst, key)
    lo = fld.lv_base[inst * MAX_LEVELS + lvl]
    hi = lo + fld.lv_nb[inst * MAX_LEVELS + lvl] - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        k = fld.lk_key[mid]
        if k == key:
            return fld.lk_row[mid]
        if k < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@wp.func
def _uv(f: int, local: wp.vec3) -> wp.vec2:
    a = f // 2
    if a == 0:
        return wp.vec2(local[1], local[2])
    if a == 1:
        return wp.vec2(local[0], local[2])
    return wp.vec2(local[0], local[1])


@wp.struct
class _TileAt:
    t: int
    b: int  # the brick row of tile t
    uv: wp.vec2


@wp.func(inline=False)
def tile_at(fld: FieldTree, inst: int, b: int, local: wp.vec3, f: int) -> _TileAt:
    """The tile for facing ``f`` at in-brick coords ``local`` ([0, 1]^3) of brick ``b``: its own, else the nearest
    of the 26 neighbours' (by the gap from the point to the neighbour's box), read at the shifted position."""
    r = _TileAt()
    r.t = tile_of(fld, b, f)
    r.b = b
    r.uv = _uv(f, local)
    if r.t >= 0 or fld.b_lvl[b] != 0:  # FR5: a coarse row (no level-0 brick near its hit) has no tiles
        return r
    best = float(1.0e30)
    key = fld.b_key[b]
    for ox in range(-1, 2):
        for oy in range(-1, 2):
            for oz in range(-1, 2):
                if ox != 0 or oy != 0 or oz != 0:
                    o = wp.vec3(float(ox), float(oy), float(oz))
                    gap = float(0.0)
                    for k in range(3):
                        if o[k] > 0.0:
                            gap += (1.0 - local[k]) * (1.0 - local[k])
                        elif o[k] < 0.0:
                            gap += local[k] * local[k]
                    if gap < best:
                        ky = wp.int64(KEY_Y)  # 2^21: 2^42 does not fit the int32 a literal compiles to
                        j = find_brick(fld, inst, key + (wp.int64(ox) * ky + wp.int64(oy)) * ky + wp.int64(oz))
                        if j >= 0:
                            t = tile_of(fld, j, f)
                            if t >= 0:
                                best = gap
                                r.t = t
                                r.b = j
                                r.uv = _uv(f, local - o)
    return r


@wp.struct
class Bilin:
    i: wp.vec4i  # texel indices within the tile (row-major, v then u)
    w: wp.vec4


@wp.func
def bilin(r: int, uv: wp.vec2) -> Bilin:
    """A bilinear read of an r x r tile at in-tile coords ``uv`` ([0, 1]), clamped to [0.5, r - 0.5] texels."""
    rf = float(r)
    x = wp.clamp(uv[0] * rf - 0.5, 0.0, rf - 1.0)
    y = wp.clamp(uv[1] * rf - 0.5, 0.0, rf - 1.0)
    x0 = wp.min(int(wp.floor(x)), r - 1)
    y0 = wp.min(int(wp.floor(y)), r - 1)
    x1 = wp.min(x0 + 1, r - 1)
    y1 = wp.min(y0 + 1, r - 1)
    fx = x - float(x0)
    fy = y - float(y0)
    out = Bilin()
    out.i = wp.vec4i(y0 * r + x0, y0 * r + x1, y1 * r + x0, y1 * r + x1)
    out.w = wp.vec4((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy)
    return out


@wp.func
def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return wp.pow((c + 0.055) / 1.055, 2.4)


@wp.func
def _axis_key(ax: int) -> wp.int64:
    ky = wp.int64(KEY_Y)
    if ax == 0:
        return ky * ky
    if ax == 1:
        return ky
    return wp.int64(1)


@wp.func
def nb_tile(fld: FieldTree, inst: int, b: int, f: int, du: int, dv: int) -> int:
    """The tile of facing ``f`` in the brick ``du``, ``dv`` bricks along the facing's in-tile axes from row ``b``
    (or one brick in front of or behind it, where the surface steps), -1 if none."""
    a = f // 2
    ua = int(1)
    va = int(2)
    if a == 1:
        ua = 0
    elif a == 2:
        ua = 0
        va = 1
    key = fld.b_key[b] + wp.int64(du) * _axis_key(ua) + wp.int64(dv) * _axis_key(va)
    for s in range(3):
        dw = int(0)
        if s == 1:
            dw = -1
        elif s == 2:
            dw = 1
        j = find_brick(fld, inst, key + wp.int64(dw) * _axis_key(a))
        if j >= 0:
            t = tile_of(fld, j, f)
            if t >= 0:
                return t
    return -1


@wp.func
def cubic_w(t: float, kind: int) -> wp.vec4:
    """Weights of the 4 taps around t in [0, 1): B-spline (kind 2) or Catmull-Rom (3)."""
    t2 = t * t
    t3 = t2 * t
    if kind == 2:
        return wp.vec4((1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                       (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0)
    return wp.vec4(0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t),
                   0.5 * (t3 - t2))


@wp.func
def ch_r(fld: FieldTree, inst: int, ch: int) -> int:
    """Tile size r of channel ``ch`` of an instance's store (0 = it has none)."""
    if ch >= 4:
        return fld.f_r[NF * inst + ch - 4]
    return fld.inst_r[inst][ch]


@wp.func
def texel(fld: FieldTree, inst: int, ch: int, t: int, i: int) -> wp.vec3:
    """Texel ``i`` of tile ``t`` of channel ``ch`` (0 colour sRGB 0..255, 1 roughmetal, 2 occlusion, 3 normal
    as a facing-frame vector with z rebuilt; 4 + k: float channel k of FCHANNELS, physical values)."""
    r = ch_r(fld, inst, ch)
    if ch >= 4:
        tf = fld.f_t0[NF * inst + ch - 4] + t * r * r + i
        if ch == 6:  # ridge_phase
            return wp.vec3(fld.tex_ph[tf], 0.0, 0.0)
        return wp.vec3(float(fld.tex_f3[3 * tf]), float(fld.tex_f3[3 * tf + 1]), float(fld.tex_f3[3 * tf + 2]))
    ti = fld.inst_t0[inst][ch] + t * r * r + i
    if ch == 0:
        return wp.vec3(float(fld.tex_col[4 * ti]), float(fld.tex_col[4 * ti + 1]), float(fld.tex_col[4 * ti + 2]))
    if ch == 1:
        return wp.vec3(float(fld.tex_rm[2 * ti]), float(fld.tex_rm[2 * ti + 1]), 0.0)
    if ch == 2:
        return wp.vec3(float(fld.tex_ao[ti]), 0.0, 0.0)
    x = float(fld.tex_nrm[2 * ti])
    y = float(fld.tex_nrm[2 * ti + 1])
    return wp.vec3(x, y, wp.sqrt(wp.max(1.0 - x * x - y * y, 0.0)))


@wp.func(inline=False)
def tile_read(fld: FieldTree, inst: int, ch: int, b: int, t: int, f: int, uv: wp.vec2) -> wp.vec3:
    """Channel ``ch`` of tile ``t`` (of brick row ``b``, facing ``f``) at in-tile coords ``uv`` by the tree's
    filter (``FieldTree.filt``). Past the tile's border the taps read the neighbour brick's tile of the same
    facing (the texel grids continue from brick to brick); with none there, the tile's own edge texel."""
    r = ch_r(fld, inst, ch)
    rf = float(r)
    if fld.filt == 0:
        bl = bilin(r, uv)
        v = wp.vec3(0.0)
        for k in range(4):
            v += texel(fld, inst, ch, t, bl.i[k]) * bl.w[k]
        return v
    x = uv[0] * rf - 0.5
    y = uv[1] * rf - 0.5
    fx = wp.floor(x)
    fy = wp.floor(y)
    tx = x - fx
    ty = y - fy
    n = int(4)
    lo = int(-1)
    wx = wp.vec4(0.0)
    wy = wp.vec4(0.0)
    if fld.filt == 1:
        n = 2
        lo = 0
        wx = wp.vec4(1.0 - tx, tx, 0.0, 0.0)
        wy = wp.vec4(1.0 - ty, ty, 0.0, 0.0)
    else:
        wx = cubic_w(tx, fld.filt)
        wy = cubic_w(ty, fld.filt)
    ix0 = int(fx) + lo
    iy0 = int(fy) + lo
    # the taps span at most two bricks per axis: the tiles of those (du, dv) pairs, looked up once
    du0 = int(wp.floor(float(ix0) / rf))
    dv0 = int(wp.floor(float(iy0) / rf))
    t00 = t
    if du0 != 0 or dv0 != 0:
        t00 = nb_tile(fld, inst, b, f, du0, dv0)
    t10 = int(-2)
    t01 = int(-2)
    t11 = int(-2)
    v = wp.vec3(0.0)
    for j in range(4):
        if j < n:
            iy = iy0 + j
            dv = int(wp.floor(float(iy) / rf))
            for k in range(4):
                if k < n:
                    ix = ix0 + k
                    du = int(wp.floor(float(ix) / rf))
                    tt = t00
                    if du != du0 and dv != dv0:
                        if t11 == -2:
                            t11 = nb_tile(fld, inst, b, f, du, dv)
                            if du == 0 and dv == 0:
                                t11 = t
                        tt = t11
                    elif du != du0:
                        if t10 == -2:
                            t10 = nb_tile(fld, inst, b, f, du, dv)
                            if du == 0 and dv == 0:
                                t10 = t
                        tt = t10
                    elif dv != dv0:
                        if t01 == -2:
                            t01 = nb_tile(fld, inst, b, f, du, dv)
                            if du == 0 and dv == 0:
                                t01 = t
                        tt = t01
                    lx = ix - du * r
                    ly = iy - dv * r
                    if tt < 0:  # no neighbour tile there: the own tile's edge texel
                        tt = t
                        lx = wp.clamp(ix, 0, r - 1)
                        ly = wp.clamp(iy, 0, r - 1)
                    v += texel(fld, inst, ch, tt, ly * r + lx) * (wx[k] * wy[j])
    return v


# -- FR6: relief from the detail recipe (orrunrender.recipe is the reference) --------------------------------------
@wp.func
def fmix32(h: wp.uint32) -> wp.uint32:
    h = h ^ (h >> wp.uint32(16))
    h = h * wp.uint32(0x85EBCA6B)
    h = h ^ (h >> wp.uint32(13))
    h = h * wp.uint32(0xC2B2AE35)
    return h ^ (h >> wp.uint32(16))


@wp.func
def hash3(cx: int, cy: int, cz: int, seed: wp.uint32) -> wp.vec3:
    """Three floats in [0, 1) from an integer cell (recipe.hash3)."""
    h = fmix32(wp.uint32(cx) * wp.uint32(73856093) ^ wp.uint32(cy) * wp.uint32(19349663)
               ^ wp.uint32(cz) * wp.uint32(83492791) ^ seed)
    out = wp.vec3(0.0)
    for k in range(3):
        h = fmix32(h + wp.uint32(0x68E31DA4) + wp.uint32(k))
        out[k] = float(h >> wp.uint32(8)) / 16777216.0
    return out


@wp.func
def tangent_t(n: wp.vec3) -> wp.vec3:
    """recipe.tangent_frame's t: the axis least along n, made normal to it."""
    a = wp.vec3(wp.abs(n[0]), wp.abs(n[1]), wp.abs(n[2]))
    e = wp.vec3(1.0, 0.0, 0.0)
    if a[1] < a[0] and a[1] <= a[2]:
        e = wp.vec3(0.0, 1.0, 0.0)
    elif a[2] < a[0] and a[2] < a[1]:
        e = wp.vec3(0.0, 0.0, 1.0)
    return wp.normalize(e - n * wp.dot(n, e))


@wp.func
def _smoothstep(a: float, b: float, x: float) -> float:
    t = wp.clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def _slot(fld: FieldTree, inst: int, k: int, tb: int, t: int, f: int, uv: wp.vec2) -> wp.vec3:
    if t < 0 or fld.f_r[NF * inst + k] == 0:
        return wp.vec3(0.0)
    return tile_read(fld, inst, 4 + k, tb, t, f, uv)


@wp.func
def recipe_fade(s: float, fp: float) -> float:
    """Amplitude kept of relief of feature size ``s`` (mm) under a footprint ``fp`` (mm): 1 up to s / 2, 0 from 2 s
    (recipe.fade)."""
    return 1.0 - _smoothstep(0.5 * s, 2.0 * s, fp)


@wp.func
def recipe_h(fld: FieldTree, inst: int, tb: int, t: int, f: int, uv: wp.vec2, pl: wp.vec3, n: wp.vec3,
             fp: float) -> float:
    """Relief height h (mm, <= 0) at store-local point ``pl`` with unit local normal ``n``, the recipe tiles read
    from tile ``t`` (brick row ``tb``, facing ``f``) at in-tile ``uv``, faded under footprint ``fp`` mm (recipe.height)."""
    ph = _slot(fld, inst, 2, tb, t, f, uv)[0]
    rd = _slot(fld, inst, 3, tb, t, f, uv)[0]
    po = _slot(fld, inst, 4, tb, t, f, uv)
    td = _slot(fld, inst, 5, tb, t, f, uv)
    rl = _slot(fld, inst, 6, tb, t, f, uv)
    pm = pl / fld.mm_unit
    phi = 2.0 * wp.pi * ph
    sg = fld.inst_sg[inst]
    for k in range(sg[1]):
        j = sg[0] + k
        nk = fld.sg_n[j]
        tk = tangent_t(nk)
        bk = wp.cross(nk, tk)
        v = pl - fld.sg_p[j]
        phi += fld.sg_s[j] * wp.atan2(wp.dot(v, bk), wp.dot(v, tk))
    h = float(0.0)
    cphi = wp.cos(phi)
    if rd > 0.0:
        h -= rd * wp.pow(wp.max((1.0 - cphi) * 0.5, 0.0), 1.5) * recipe_fade(RIDGE_MM, fp)
    crest = float(1.0)
    if rd > 0.005:
        crest = _smoothstep(0.55, 0.85, 0.5 * (1.0 + cphi))
    sp = float(1.0)
    fpo = float(0.0)
    if po[0] > 0.5:
        sp = 10.0 / wp.sqrt(po[0])
        fpo = recipe_fade(sp, fp)
    if po[0] > 0.5 and crest > 0.0 and fpo > 0.0:  # pores
        rho = 0.5 * po[1]
        q = pm / sp
        c0 = wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2]))
        best = float(0.0)
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                for oz in range(-1, 2):
                    cx = int(c0[0]) + ox
                    cy = int(c0[1]) + oy
                    cz = int(c0[2]) + oz
                    pt = (wp.vec3(float(cx), float(cy), float(cz)) + hash3(cx, cy, cz, wp.uint32(0x9E3779B9))) * sp
                    v = pt - pm
                    dn = wp.dot(v, n)
                    r = wp.length(v - n * dn)
                    if wp.abs(dn) < 0.5 * sp and r < rho:
                        x = r / rho
                        best = wp.min(best, -rho * (1.0 - x * x) * (1.0 - x * x))
        h += best * crest * fpo
    frl = recipe_fade(wp.max(rl[1], 1.0e-3), fp)
    if rl[0] > 1.0e-5 and frl > 0.0:  # microrelief: Worley edges, the metric stretched along Langer's lines
        a = wp.min(wp.sqrt(td[0] * td[0] + td[1] * td[1]), 1.0)
        ang = 0.5 * wp.atan2(td[1], td[0])
        ax = f // 2
        tv = wp.vec3(0.0)
        if ax == 0:
            tv = wp.vec3(0.0, wp.cos(ang), wp.sin(ang))
        elif ax == 1:
            tv = wp.vec3(wp.cos(ang), 0.0, wp.sin(ang))
        else:
            tv = wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
        cs = wp.max(rl[1], 1.0e-3)
        kk = 1.0 - 1.0 / ((1.0 + a) * (1.0 + a))  # the metric |v|^2 - kk (v.t)^2: cells stretch along t
        q = pm / cs
        c0 = wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2]))
        f1 = float(1.0e30)
        f2 = float(1.0e30)
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                for oz in range(-1, 2):
                    cx = int(c0[0]) + ox
                    cy = int(c0[1]) + oy
                    cz = int(c0[2]) + oz
                    v = wp.vec3(float(cx), float(cy), float(cz)) + hash3(cx, cy, cz, wp.uint32(0x85EBCA6B)) - q
                    vt = wp.dot(v, tv)
                    dd = wp.sqrt(wp.max(wp.dot(v, v) - kk * vt * vt, 0.0))
                    if dd < f1:
                        f2 = f1
                        f1 = dd
                    elif dd < f2:
                        f2 = dd
        e = 0.5 * (f2 - f1) * cs
        w = wp.max(0.06 * cs, rl[0])
        h -= rl[0] * wp.exp(-(e / w) * (e / w)) * frl
    return h


@wp.struct
class RecipeAt:
    """Where a cell of a displaced brick reads its recipe: facing, tile (-1 none), its brick and the uv shift."""

    f: int
    t: int
    tb: int
    shift: wp.vec2
    n: wp.vec3  # the local unit normal the relief is laid on


@wp.func
def recipe_at(fld: FieldTree, inst: int, b: int, pc: wp.vec3, n: wp.vec3) -> RecipeAt:
    """The recipe tile for in-brick cell coords ``pc`` with local normal ``n`` (its main facing)."""
    ra = RecipeAt()
    ax = wp.vec3(wp.abs(n[0]), wp.abs(n[1]), wp.abs(n[2]))
    a0 = int(0)
    if ax[1] > ax[a0]:
        a0 = 1
    if ax[2] > ax[a0]:
        a0 = 2
    ra.f = 2 * a0
    if n[a0] < 0.0:
        ra.f += 1
    local = pc * (1.0 / 8.0)
    ta = tile_at(fld, inst, b, local, ra.f)
    ra.t = ta.t
    ra.tb = ta.b
    ra.shift = ta.uv - _uv(ra.f, local)
    ra.n = n
    return ra


@wp.func
def recipe_h_at(fld: FieldTree, inst: int, b: int, ra: RecipeAt, pc: wp.vec3, fp: float) -> float:
    """h (mm) at in-brick cell coords ``pc`` of brick ``b`` with the cell's recipe context."""
    c = fld.inst_cell[inst]
    pl = fld.b_lo[b] + pc * c
    return recipe_h(fld, inst, ra.tb, ra.t, ra.f, _uv(ra.f, pc * (1.0 / 8.0)) + ra.shift, pl, ra.n, fp)


@wp.func
def recipe_normal(fld: FieldTree, inst: int, b: int, pc: wp.vec3, n: wp.vec3, fp: float) -> wp.vec3:
    """Unit local normal of the displaced surface d - h = 0 at a hit: n minus the tangential gradient of h (central
    differences, RECIPE_FD_MM)."""
    ra = recipe_at(fld, inst, b, pc, n)
    if ra.t < 0:
        return n
    c = fld.inst_cell[inst]
    e = RECIPE_FD_MM * fld.mm_unit / c  # in cells
    g = wp.vec3(0.0)
    for k in range(3):
        dk = wp.vec3(0.0)
        dk[k] = e
        g[k] = (recipe_h_at(fld, inst, b, ra, pc + dk, fp) - recipe_h_at(fld, inst, b, ra, pc - dk, fp)) / (2.0 * RECIPE_FD_MM)
    gt = g - n * wp.dot(g, n)
    return wp.normalize(n - gt)


@wp.func
def facing_frame_t(nl: wp.vec3, f: int) -> wp.vec3:
    """Tangent of the facing frame (see field_tiles): the facing's first in-tile axis made normal to ``nl``."""
    e = wp.vec3(1.0, 0.0, 0.0)
    if f // 2 == 0:
        e = wp.vec3(0.0, 1.0, 0.0)
    t = e - nl * wp.dot(nl, e)
    return wp.normalize(t)


@wp.func
def _tile_normal(fld: FieldTree, inst: int, f: int, b: int, t: int, uv: wp.vec2, nl: wp.vec3) -> wp.vec3:
    v = tile_read(fld, inst, 3, b, t, f, uv)
    if fld.inst_nax[inst] == 1:  # the facing's own axes: no surface normal in the read
        a = f // 2
        s = 1.0 - 2.0 * float(f % 2)
        if a == 0:
            return wp.vec3(s * v[2], v[0], v[1])
        if a == 1:
            return wp.vec3(v[0], s * v[2], v[1])
        return wp.vec3(v[0], v[1], s * v[2])
    tt = facing_frame_t(nl, f)
    bb = wp.cross(nl, tt)
    return tt * v[0] + bb * v[1] + nl * v[2]


@wp.func(inline=False)
def field_shade(fld: FieldTree, inst: int, b: int, p: wp.vec3, nl: wp.vec3, n_world: wp.vec3, nm: wp.mat33) -> FieldShade:
    """Tiles and shading normal of a field hit (instance, brick row, in-brick cells, local unit normal, world
    shading normal, and ``FieldHit.nm``: local normals -> world, which carries a shell's map, FR9)."""
    fs = FieldShade()
    fs.ok = 0
    fs.inst = inst
    fs.n = n_world
    fs.ta = -1
    fs.tb = -1
    fs.wb = 0.0
    if inst < 0 or b < 0:
        return fs
    rr = fld.inst_r[inst]
    nr = rr[0] + rr[1] + rr[2] + rr[3]
    for k in range(NF):
        nr += fld.f_r[NF * inst + k]
    if nr == 0:
        return fs
    ax = wp.vec3(wp.abs(nl[0]), wp.abs(nl[1]), wp.abs(nl[2]))
    a0 = int(0)
    if ax[1] > ax[a0]:
        a0 = 1
    if ax[2] > ax[a0]:
        a0 = 2
    a1 = (a0 + 1) % 3
    a2 = (a0 + 2) % 3
    if ax[a2] > ax[a1] or (ax[a2] == ax[a1] and a2 < a1):
        a1 = a2
    fs.fa = 2 * a0
    if nl[a0] < 0.0:
        fs.fa += 1
    fs.fb = 2 * a1
    if nl[a1] < 0.0:
        fs.fb += 1
    local = p * (1.0 / 8.0)
    ra = tile_at(fld, inst, b, local, fs.fa)
    fs.ta = ra.t
    fs.ba = ra.b
    fs.ua = ra.uv
    if fld.seam < 1.0:
        q = ax[a1] / wp.max(ax[a0], 1.0e-30)
        x = wp.clamp((q - fld.seam) / (1.0 - fld.seam), 0.0, 1.0)
        w = 0.5 * x * x * (3.0 - 2.0 * x)
        if w > 0.0:
            rb = tile_at(fld, inst, b, local, fs.fb)
            if rb.t >= 0:
                fs.tb = rb.t
                fs.bb = rb.b
                fs.ub = rb.uv
                fs.wb = w
    if fs.ta < 0:  # no tile of the main facing near: the second facing's (the bake picked it there)
        if fs.tb < 0:
            rb = tile_at(fld, inst, b, local, fs.fb)
            fs.tb = rb.t
            fs.bb = rb.b
            fs.ub = rb.uv
        if fs.tb < 0:
            return fs
        fs.wb = 1.0
    fs.ok = 1
    if rr[3] > 0:
        v = wp.vec3(0.0)
        if fs.wb < 1.0:
            v += _tile_normal(fld, inst, fs.fa, fs.ba, fs.ta, fs.ua, nl) * (1.0 - fs.wb)
        if fs.wb > 0.0:
            v += _tile_normal(fld, inst, fs.fb, fs.bb, fs.tb, fs.ub, nl) * fs.wb
        # local -> world like the shading normal (the transpose of world-to-local; through a shell, its map too)
        gw = nm * v
        if wp.length(gw) > 0.0:
            fs.n = wp.normalize(gw)
    return fs


@wp.func
def _rgb_at(fld: FieldTree, inst: int, f: int, b: int, t: int, uv: wp.vec2) -> wp.vec3:
    c = tile_read(fld, inst, 0, b, t, f, uv) * (1.0 / 255.0)
    c = wp.vec3(wp.clamp(c[0], 0.0, 1.0), wp.clamp(c[1], 0.0, 1.0), wp.clamp(c[2], 0.0, 1.0))  # Catmull-Rom overshoots
    return wp.vec3(srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]))


@wp.func
def texel_linear(fld: FieldTree, ti: int) -> wp.vec3:
    """One colour texel (atlas index) in linear light."""
    return wp.vec3(srgb_to_linear(float(fld.tex_col[4 * ti]) / 255.0), srgb_to_linear(float(fld.tex_col[4 * ti + 1]) / 255.0),
                   srgb_to_linear(float(fld.tex_col[4 * ti + 2]) / 255.0))


@wp.func
def shade_colour(fld: FieldTree, fs: FieldShade, fallback: wp.vec3) -> wp.vec3:
    """Linear RGB base colour of a field hit (``fallback``: the material's, where the store has no colour tiles)."""
    if fs.ok == 0 or fld.inst_r[fs.inst][0] == 0:
        return fallback
    c = wp.vec3(0.0)
    if fs.wb < 1.0:
        c += _rgb_at(fld, fs.inst, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb)
    if fs.wb > 0.0:
        c += _rgb_at(fld, fs.inst, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb
    return c


@wp.struct
class ShadeTexels:
    """The (up to 8) colour texels a field hit blends, for per-texel spectra: atlas index and weight."""

    i0: wp.vec4i
    w0: wp.vec4
    i1: wp.vec4i
    w1: wp.vec4


@wp.func
def colour_texels(fld: FieldTree, fs: FieldShade) -> ShadeTexels:
    out = ShadeTexels()
    r = fld.inst_r[fs.inst][0]
    t0 = fld.inst_t0[fs.inst][0]
    out.w0 = wp.vec4(0.0)
    out.w1 = wp.vec4(0.0)
    out.i0 = wp.vec4i(0)
    out.i1 = wp.vec4i(0)
    if fs.wb < 1.0:
        bl = bilin(r, fs.ua)
        base = t0 + fs.ta * r * r
        out.i0 = wp.vec4i(base + bl.i[0], base + bl.i[1], base + bl.i[2], base + bl.i[3])
        out.w0 = bl.w * (1.0 - fs.wb)
    if fs.wb > 0.0:
        bl = bilin(r, fs.ub)
        base = t0 + fs.tb * r * r
        out.i1 = wp.vec4i(base + bl.i[0], base + bl.i[1], base + bl.i[2], base + bl.i[3])
        out.w1 = bl.w * fs.wb
    return out


@wp.func
def _lin_at(fld: FieldTree, inst: int, ch: int, f: int, b: int, t: int, uv: wp.vec2) -> wp.vec2:
    v = tile_read(fld, inst, ch, b, t, f, uv)
    return wp.vec2(wp.clamp(v[0], 0.0, 1.0), wp.clamp(v[1], 0.0, 1.0))


@wp.func
def shade_roughmetal(fld: FieldTree, fs: FieldShade, rough: float, metal: float) -> wp.vec2:
    """(roughness, metallic) of a field hit; the material's own where the store has no roughmetal tiles."""
    if fs.ok == 0 or fld.inst_r[fs.inst][1] == 0:
        return wp.vec2(rough, metal)
    v = wp.vec2(0.0)
    if fs.wb < 1.0:
        v += _lin_at(fld, fs.inst, 1, fs.fa, fs.ba, fs.ta, fs.ua) * (1.0 - fs.wb)
    if fs.wb > 0.0:
        v += _lin_at(fld, fs.inst, 1, fs.fb, fs.bb, fs.tb, fs.ub) * fs.wb
    return v


@wp.func
def _skin_at(fld: FieldTree, fs: FieldShade, k: int, fallback: wp.vec3) -> wp.vec3:
    """Float channel k (FCHANNELS) of a field hit, facings blended like the other channels; ``fallback`` where the
    store has none (or no tile is near)."""
    if fs.ok == 0 or fld.f_r[NF * fs.inst + k] == 0:
        return fallback
    v = wp.vec3(0.0)
    if fs.wb < 1.0:
        v += tile_read(fld, fs.inst, 4 + k, fs.ba, fs.ta, fs.fa, fs.ua) * (1.0 - fs.wb)
    if fs.wb > 0.0:
        v += tile_read(fld, fs.inst, 4 + k, fs.bb, fs.tb, fs.fb, fs.ub) * fs.wb
    return wp.vec3(wp.max(v[0], 0.0), wp.max(v[1], 0.0), wp.max(v[2], 0.0))  # cubic filters overshoot


@wp.func
def shade_skin_a(fld: FieldTree, fs: FieldShade, ska: wp.vec4) -> wp.vec4:
    """FR6: the kernels' skin vector a = (melanin, eumelanin share, blood, oxygenation) of a field hit, from the
    skin tiles (skin_epi, skin_derm); the material's own values where the store has none."""
    e = _skin_at(fld, fs, 0, wp.vec3(ska[0], ska[1], 0.0))
    dm = _skin_at(fld, fs, 1, wp.vec3(ska[2], ska[3], 0.0))
    return wp.vec4(wp.min(e[0], 1.0), wp.min(e[1], 1.0), wp.min(dm[0], 1.0), wp.min(dm[1], 1.0))


@wp.func
def shade_skin_b(fld: FieldTree, fs: FieldShade, skb: wp.vec3) -> wp.vec3:
    """FR6: skin vector b = (epidermis thickness in scene units, scatter multiplier, on) from the tiles."""
    e = _skin_at(fld, fs, 0, wp.vec3(0.0, 0.0, skb[0] / fld.mm_unit))
    dm = _skin_at(fld, fs, 1, wp.vec3(0.0, 0.0, skb[1]))
    return wp.vec3(e[2] * fld.mm_unit, dm[2], skb[2])


@wp.func
def shade_occlusion(fld: FieldTree, fs: FieldShade) -> float:
    """Occlusion (1 = open) of a field hit; 1 where the store has none."""
    if fs.ok == 0 or fld.inst_r[fs.inst][2] == 0:
        return 1.0
    v = float(0.0)
    if fs.wb < 1.0:
        v += _lin_at(fld, fs.inst, 2, fs.fa, fs.ba, fs.ta, fs.ua)[0] * (1.0 - fs.wb)
    if fs.wb > 0.0:
        v += _lin_at(fld, fs.inst, 2, fs.fb, fs.bb, fs.tb, fs.ub)[0] * fs.wb
    return v


@wp.func
def valid_shading_normal(ng: wp.vec3, wo: wp.vec3, n: wp.vec3) -> wp.vec3:
    """A shading normal whose mirror reflection of ``wo`` stays above the geometric surface ``ng`` (both facing
    ``wo``): bent toward ``ng`` just enough, the job of Cycles' ensure_valid_specular_reflection. Normal tiles
    otherwise send glossy rays into the surface at grazing views, which shows as black rims."""
    thr = wp.min(0.9 * wp.dot(wo, ng), 0.01)
    r = n * (2.0 * wp.dot(n, wo)) - wo
    if wp.dot(r, ng) >= thr:
        return n
    lo = float(0.0)
    hi = float(1.0)
    for _i in range(12):
        mid = 0.5 * (lo + hi)
        m = wp.normalize(n * (1.0 - mid) + ng * mid)
        rm = m * (2.0 * wp.dot(m, wo)) - wo
        if wp.dot(rm, ng) >= thr:
            hi = mid
        else:
            lo = mid
    return wp.normalize(n * (1.0 - hi) + ng * hi)


@wp.struct
class FieldNormals:
    ng: wp.vec3
    n: wp.vec3


@wp.func
def field_normals(fg: wp.vec3, fn: wp.vec3, fs: FieldShade, d: wp.vec3) -> FieldNormals:
    """FR3: the normals a field hit is lit with, both toward the ray ``d``. ``ng`` is the surface actually hit
    (``FieldHit.ng``): new rays leave on its side, so a smooth normal that leans past the real surface near a
    rounded edge can't send them back into it (the dark specks). ``n`` shades: the smooth normal (or the
    normal tiles' ``fs.n``), kept valid against ``ng``."""
    out = FieldNormals()
    flip = wp.dot(fg, d) > 0.0
    ng = fg
    ns = fn
    if fs.ok == 1:
        ns = fs.n
    if flip:
        ng = -ng
        ns = -ns
    out.ng = ng
    out.n = valid_shading_normal(ng, -d, ns)
    return out


# -- upload --------------------------------------------------------------------------------------------------
class FieldUpload:
    """The scene's field instances on one device (keeps the BVHs and arrays alive)."""

    def __init__(self, instances, device, smooth: bool = True, seam: float = SEAM, ao: bool = False,
                 spectral: bool = False, filt: str = FILTER, unit_scale: float = 1.0, lod: bool = False,
                 lod_px: float = LOD_PX):
        """``lod`` (FR5): also upload each store's coarser levels (up to MAX_LEVELS in all) so the viewport's camera
        rays can trace the level whose cell matches their footprint; level 0 stays where it was (rows, tiles, edges,
        cache layout), the coarse rows come after every store's level 0."""
        dev = device
        if lod_px <= 0.0:
            raise ValueError("lod_px must be positive")
        if filt not in FILTERS:
            raise ValueError(f"tile filter {filt!r}: one of {', '.join(FILTERS)}")
        self.tree = FieldTree()
        self.tree.filt = FILTERS[filt]
        self.tree.smooth = 1 if smooth else 0
        self.tree.seam = float(seam)
        self.tree.ao = 1 if ao else 0
        self.tree.lod = 1 if lod else 0
        self.tree.lod_px = float(lod_px)
        self.tree.mm_unit = 1.0e-3 / float(unit_scale)
        self.tree.px_angle = 0.0  # set by the renderer from its camera (relief footprint fade)
        self._keep = []
        levels: dict[int, list] = {}  # id(BrickSet) -> per level (first row, BVH, bricks)
        stores: dict[int, tuple[int, object, int]] = {}  # id(BrickSet) -> (first row, bvh, store index)
        lo_all, apr_all, nb_all = [], [], []
        mask_all, tfirst_all, key_all, lk_all, lkr_all = [], [], [], [], []
        be_all, ec_all, eh_all, ep_all = [], [], [], []
        n_edges = 0
        tex = {name: [] for name in CHANNELS + ("f3", "ph")}
        tex_n = dict.fromkeys(CHANNELS + ("f3", "ph"), 0)
        dh_all, sg_all, store_sg = [], [], {}
        store_r: dict[int, tuple] = {}
        store_t0: dict[int, tuple] = {}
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
            levels[id(bs)] = [(rows, bvh, len(lv))]
            lo_all.append(lo32)
            nbr = np.full((len(lv), 6), -1, np.int64)
            for k in range(3):
                e = np.zeros(3, np.int64)
                e[k] = 1
                nbr[:, 2 * k] = lv.find(lv.coord + e)
                nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
            nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
            apr_all.append(flat.astype(np.float16))
            key = pack_keys(lv.coord)
            order = np.argsort(key, kind="stable")
            key_all.append(key)
            lk_all.append(key[order])
            lkr_all.append((order + rows).astype(np.int32))
            be, ec, eh, ep = edge_arrays(lv)
            be[:, 0] += n_edges
            n_edges += len(ec)
            be_all.append(be)
            ec_all.append(ec)
            eh_all.append(eh)
            ep_all.append(ep)
            has_tiles = lv.facing is not None and lv.ntiles > 0
            mask_all.append(lv.facing.astype(np.int32) if has_tiles else np.zeros(len(lv), np.int32))
            tfirst_all.append(lv.tile_first.astype(np.int32) if has_tiles else np.zeros(len(lv), np.int32))
            rs, t0s = [], []
            for name in CHANNELS:
                ch = bs.channels.get(name)
                if not has_tiles or ch is None or name not in lv.tiles:
                    rs.append(0)
                    t0s.append(0)
                    continue
                if FT.SHADED[name] != ch.encoding and not (name == "normal" and ch.encoding in FT.NORMALS):
                    raise ValueError(f"tile channel {name} must be {FT.SHADED[name]}, not {ch.encoding}")
                rs.append(ch.r)
                t0s.append(tex_n[name])
                tex[name].append(FT.texels(bs, name, 0))
                tex_n[name] += lv.ntiles * ch.r * ch.r
            for name in FCHANNELS:
                ch = bs.channels.get(name)
                if not has_tiles or ch is None or name not in lv.tiles:
                    rs.append(0)
                    t0s.append(0)
                    continue
                if ch.encoding != FT.SHADED[name]:
                    raise ValueError(f"tile channel {name} must be {FT.SHADED[name]}, not {ch.encoding}")
                vals = FT.texels(bs, name, 0).astype(np.float64)
                if ch.encoding == "recipe":
                    k = len(ch.scale)
                    vals = vals[..., :k] * np.asarray(ch.scale) + np.asarray(ch.offset)
                atlas = "ph" if name == "ridge_phase" else "f3"
                rs.append(ch.r)
                t0s.append(tex_n[atlas])
                pad = np.zeros(vals.shape[:-1] + (1 if atlas == "ph" else 3,))
                pad[..., :min(vals.shape[-1], pad.shape[-1])] = vals[..., :pad.shape[-1]]
                tex[atlas].append(pad)
                tex_n[atlas] += lv.ntiles * ch.r * ch.r
            rs += [0] * (4 + NF - len(rs))
            t0s += [0] * (4 + NF - len(t0s))
            hb, lb = recipe_mod.bounds(bs)
            dh_all.append(np.stack([hb * self.tree.mm_unit / c, lb], 1).astype(np.float32))
            sing = getattr(bs, "recipe_singular", None)
            sing = np.zeros((0, 7)) if sing is None else np.asarray(sing, np.float64).reshape(-1, 7)
            store_sg[id(bs)] = (len(sg_all), len(sing))
            sg_all.extend(sing.tolist())
            store_r[id(bs)] = tuple(rs)
            store_t0[id(bs)] = tuple(t0s)
            rows += len(lv)
        self.n_bricks = rows  # level-0 rows (the cache, tiles and edges index these)
        lvl_all = [np.zeros(rows, np.int32)]
        if lod:  # FR5: the coarser levels' rows, after every level 0
            done: set[int] = set()
            for inst in instances:
                bs = inst.bricks
                if id(bs) in done:
                    continue
                done.add(id(bs))
                for lvl in range(1, min(len(bs.levels), MAX_LEVELS)):
                    lv = bs.levels[lvl]
                    if not len(lv):
                        break
                    c = bs.cell_at(lvl)
                    blo = bs.origin + lv.coord * (F.BRICK * c)
                    a = bs.apron(lvl)
                    flat = np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(len(lv), -1) / c
                    lo32 = blo.astype(np.float32)
                    blo_w = wp.array(lo32, dtype=wp.vec3, device=dev)
                    bhi_w = wp.array((blo + F.BRICK * c).astype(np.float32), dtype=wp.vec3, device=dev)
                    bvh = wp.Bvh(blo_w, bhi_w)
                    self._keep += [blo_w, bhi_w, bvh]
                    levels[id(bs)].append((rows, bvh, len(lv)))
                    lo_all.append(lo32)
                    nbr = np.full((len(lv), 6), -1, np.int64)
                    for k in range(3):
                        e = np.zeros(3, np.int64)
                        e[k] = 1
                        nbr[:, 2 * k] = lv.find(lv.coord + e)
                        nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
                    nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
                    apr_all.append(flat.astype(np.float16))
                    key = pack_keys(lv.coord)
                    order = np.argsort(key, kind="stable")
                    key_all.append(key)
                    lk_all.append(key[order])
                    lkr_all.append((order + rows).astype(np.int32))
                    be_all.append(np.zeros((len(lv), 2), np.int32))  # no edge records: shading is level 0's
                    mask_all.append(np.zeros(len(lv), np.int32))  # no tiles either
                    tfirst_all.append(np.zeros(len(lv), np.int32))
                    lvl_all.append(np.full(len(lv), lvl, np.int32))
                    rows += len(lv)
        self.n_rows = rows  # every row, coarse levels included
        n = len(instances)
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
            self._heroes(dev, [], [], [], [], [], [])
            self._coarse(dev, [])
            self._shells(dev, [])
            self.edge_bytes = self._edges(dev, [np.zeros((1, 2), np.int32)], [], [], [])
            self._empty_tiles(dev, 1)
            self._lod_arrays(dev, [], [], np.zeros(1, np.int32))
            self.nbytes = 0
            self.tile_bytes = 0
            return
        inv, wlo, whi, bvh_ids, base, mat, cell, nbr_, ir, it0 = [], [], [], [], [], [], [], [], [], []
        hp, hlo, hhi, hband, hsmin, horg = [], [], [], [], [], []
        self._boxes = []  # per instance: its store's local box (FR4 set_matrix moves it)
        for inst in instances:
            row, bvh, c, slo, shi = stores[id(inst.bricks)]
            nbr_.append(len(inst.bricks.levels[0]))
            ir.append(store_r[id(inst.bricks)])
            it0.append(store_t0[id(inst.bricks)])
            m = np.eye(4)
            m[:3, :] = inst.matrix
            inv.append(np.linalg.inv(m))
            pri = int(getattr(inst, "priority", 0))
            cov = np.asarray(getattr(inst, "cover", None) if pri > 0 else np.zeros(6), np.float64).reshape(6)
            hp.append(pri)
            hlo.append(cov[:3])
            hhi.append(cov[3:])
            hband.append(float(getattr(inst, "band", 0.0)) if pri > 0 else 0.0)
            sv = np.linalg.svd(m[:3, :3], compute_uv=False)
            hsmin.append(float(sv[-1]))
            if (inst.bricks.channels.keys() & set(RECIPE_CH)) and np.abs(sv - 1.0).max() > 1e-6:
                raise ValueError(f"field {inst.name}: a store with detail-recipe tiles (millimetre relief) must be "
                                 "placed unscaled")
            horg.append(inst.bricks.origin)
            if pri > 0:  # a hero's box takes in its cover box: its band is marched wherever the ray meets the cover
                slo, shi = np.minimum(slo, cov[:3]), np.maximum(shi, cov[3:])
            self._boxes.append((slo, shi))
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
        self._heroes(dev, hp, hlo, hhi, hband, hsmin, horg, inv)
        self._coarse(dev, instances if t.n_hero else [])
        self._shells(dev, instances)
        t.b_lo = wp.array(np.concatenate(lo_all), dtype=wp.vec3, device=dev)
        apr = np.concatenate(apr_all).ravel()
        t.apron = wp.array(apr, dtype=wp.float16, device=dev)
        t.b_nb = wp.array(np.concatenate(nb_all).ravel(), dtype=int, device=dev)
        t.inst_nb = wp.array(np.array(nbr_, np.int32), dtype=int, device=dev)
        ir, it0 = np.array(ir, np.int32), np.array(it0, np.int32)
        t.inst_r = wp.array(ir[:, :4], dtype=wp.vec4i, device=dev)
        t.inst_t0 = wp.array(it0[:, :4], dtype=wp.vec4i, device=dev)
        t.f_r = wp.array(ir[:, 4:].ravel(), dtype=int, device=dev)
        t.f_t0 = wp.array(it0[:, 4:].ravel(), dtype=int, device=dev)
        t.b_dh = wp.array(np.concatenate(dh_all), dtype=wp.vec2, device=dev)
        self.displaced = bool(np.concatenate(dh_all)[:, 0].max() > 0)
        sg = np.array(sg_all, np.float64).reshape(-1, 7)
        t.inst_sg = wp.array(np.array([store_sg[id(i.bricks)] for i in instances], np.int32), dtype=wp.vec2i,
                             device=dev)
        self._singular(dev, sg)
        nax = [int(getattr(inst.bricks.channels.get("normal"), "encoding", "") == "normal-axis") for inst in instances]
        t.inst_nax = wp.array(np.array(nax, np.int32), dtype=int, device=dev)
        t.b_mask = wp.array(np.concatenate(mask_all), dtype=int, device=dev)
        t.b_tfirst = wp.array(np.concatenate(tfirst_all), dtype=int, device=dev)
        t.b_key = wp.array(np.concatenate(key_all), dtype=wp.int64, device=dev)
        t.lk_key = wp.array(np.concatenate(lk_all), dtype=wp.int64, device=dev)
        t.lk_row = wp.array(np.concatenate(lkr_all), dtype=int, device=dev)
        self.tile_bytes = self._upload_texels(dev, tex, spectral)
        self.edge_bytes = self._edges(dev, be_all, ec_all, eh_all, ep_all)
        self._lod_arrays(dev, instances, [levels[id(inst.bricks)] for inst in instances], np.concatenate(lvl_all))
        self.nbytes = int(apr.nbytes + rows * (12 + 24 + 16) + self.tile_bytes + self.edge_bytes)

    def _lod_arrays(self, dev, instances, per_inst: list, lvl: np.ndarray) -> None:
        """FR5: per-row levels and per-instance level tables (BVH, first row, count), scale, origin and box."""
        t = self.tree
        n = max(len(instances), 1)
        bvh = np.zeros((n, MAX_LEVELS), np.uint64)
        base = np.zeros((n, MAX_LEVELS), np.int32)
        cnt = np.zeros((n, MAX_LEVELS), np.int32)
        nlv = np.ones(n, np.int32)
        scale = np.ones(n, np.float32)
        org = np.zeros((n, 3), np.float32)
        lo = np.zeros((n, 3), np.float32)
        hi = np.zeros((n, 3), np.float32)
        for i, (inst, lvls) in enumerate(zip(instances, per_inst)):
            for k, (r0, b, m) in enumerate(lvls):
                bvh[i, k], base[i, k], cnt[i, k] = b.id, r0, m
            nlv[i] = len(lvls)
            scale[i] = abs(np.linalg.det(np.asarray(inst.matrix, np.float64)[:3, :3])) ** (1.0 / 3.0)
            org[i] = inst.bricks.origin
            lo[i], hi[i] = self._boxes[i]
        if not instances:
            bvh[0, 0] = t.inst_bvh.numpy()[0]
        t.b_lvl = wp.array(lvl.astype(np.int32), dtype=int, device=dev)
        t.inst_nlv = wp.array(nlv, dtype=int, device=dev)
        t.inst_scale = wp.array(scale, dtype=float, device=dev)
        t.inst_lo = wp.array(lo, dtype=wp.vec3, device=dev)
        t.inst_hi = wp.array(hi, dtype=wp.vec3, device=dev)
        t.lv_bvh = wp.array(bvh.ravel(), dtype=wp.uint64, device=dev)
        t.lv_base = wp.array(base.ravel(), dtype=int, device=dev)
        t.lv_nb = wp.array(cnt.ravel(), dtype=int, device=dev)
        self.n_levels = [int(v) for v in nlv[:len(instances)]]

    def _heroes(self, dev, pri, lo, hi, band, smin, org, inv=None) -> None:
        """FR6 hero instances (bricks version 2): per-instance arrays and the hero list. Heroes whose cover boxes
        overlap are refused (the GPU blends each hero over the plain union only; field_store blends in order)."""
        t = self.tree
        n = max(len(pri), 1)
        pad = (lambda a, shape: np.asarray(a, np.float32).reshape(shape) if len(a) else np.zeros(shape, np.float32))
        t.inst_hero = wp.array(np.asarray(pri if pri else [0], np.int32), dtype=int, device=dev)
        t.inst_clo = wp.array(pad(lo, (n, 3)), dtype=wp.vec3, device=dev)
        t.inst_chi = wp.array(pad(hi, (n, 3)), dtype=wp.vec3, device=dev)
        t.inst_band = wp.array(pad(band, (n,)), dtype=float, device=dev)
        t.inst_smin = wp.array(pad(smin, (n,)) if smin else np.ones(1, np.float32), dtype=float, device=dev)
        t.inst_org = wp.array(pad(org, (n, 3)), dtype=wp.vec3, device=dev)
        heroes = [i for i, p in enumerate(pri) if p > 0]
        if len(heroes) > MAX_HEROES:
            raise ValueError(f"{len(heroes)} hero instances; the renderer blends at most {MAX_HEROES}")
        for a in range(len(heroes)):
            for b in range(a + 1, len(heroes)):
                if _covers_overlap(inv, lo, hi, heroes[a], heroes[b]):
                    raise ValueError("hero instances' cover boxes overlap; the renderer blends one hero at a point")
        t.heroes = wp.array(np.asarray(heroes or [0], np.int32), dtype=int, device=dev)
        t.n_hero = len(heroes)

    def _coarse(self, dev, instances) -> None:
        """Coarser levels (1 .. top) of every store, for the hero band's point reads (only with heroes)."""
        t = self.tree
        keys, rows, aprs, kb, cells, t0s, t1s, inst_cl = [], [], [], [], [], [], [], []
        store_cl: dict[int, tuple[int, int]] = {}
        nk = nr = 0
        for inst in instances:
            bs = inst.bricks
            if id(bs) not in store_cl:
                first = len(kb)
                for lvn in range(1, len(bs.levels)):
                    lv = bs.levels[lvn]
                    c = bs.cell_at(lvn)
                    a = bs.apron(lvn)
                    flat = np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(len(lv), -1) / c
                    k = pack_keys(lv.coord)
                    order = np.argsort(k, kind="stable")
                    keys.append(k[order])
                    rows.append((order + nr).astype(np.int32))
                    aprs.append(flat.astype(np.float16))
                    kb.append((nk, len(lv)))
                    cells.append((c, bs.band * c))
                    if lvn == bs.top and bs.top_box is not None:
                        lo = np.asarray(bs.top_box[0], np.int64) * F.BRICK
                        t0s.append(lo)
                        t1s.append(lo + np.asarray(bs.top_box[1], np.int64) * F.BRICK - 1)
                    else:
                        t0s.append((1, 1, 1))
                        t1s.append((0, 0, 0))
                    nk += len(lv)
                    nr += len(lv)
                store_cl[id(bs)] = (first, len(kb) - first)
            inst_cl.append(store_cl[id(bs)])
        arr = (lambda parts, dt, shape: np.concatenate(parts).astype(dt) if parts else np.zeros(shape, dt))
        t.inst_cl = wp.array(np.asarray(inst_cl or [(0, 0)], np.int32), dtype=wp.vec2i, device=dev)
        t.lv_kb = wp.array(np.asarray(kb or [(0, 0)], np.int32), dtype=wp.vec2i, device=dev)
        t.lv_cell = wp.array(np.asarray(cells or [(1.0, 1.0)], np.float32), dtype=wp.vec2, device=dev)
        t.lv_t0 = wp.array(np.asarray(t0s or [(1, 1, 1)], np.int32), dtype=wp.vec3i, device=dev)
        t.lv_t1 = wp.array(np.asarray(t1s or [(0, 0, 0)], np.int32), dtype=wp.vec3i, device=dev)
        t.cl_key = wp.array(arr(keys, np.int64, (1,)), dtype=wp.int64, device=dev)
        t.cl_row = wp.array(arr(rows, np.int32, (1,)), dtype=int, device=dev)
        t.cl_apr = wp.array(arr(aprs, np.float16, (APRON3,)).ravel(), dtype=wp.float16, device=dev)
        self.coarse_bytes = int(t.cl_apr.shape[0] * 2 + t.cl_key.shape[0] * 12)
    def _shells(self, dev, instances) -> None:
        """FR9: the shells carrying instances (``FieldInstance.shell``, a ``shell.ShellMap``; instances sharing one
        ShellMap object form its group, placed in its rest world by their matrices)."""
        t = self.tree
        self.shells: list = []
        groups: dict[int, list[int]] = {}
        for i, inst in enumerate(instances):
            sh = getattr(inst, "shell", None)
            if sh is None:
                continue
            if id(sh) not in groups:
                groups[id(sh)] = []
                self.shells.append(sh)
            groups[id(sh)].append(i)
        for sh in self.shells:  # the rest shell must hold every carried surface, with room for its relief
            for i in groups[id(sh)]:
                inst = instances[i]
                hb, _lb = recipe_mod.bounds(inst.bricks)
                relief = float(np.max(hb, initial=0.0)) * self.tree.mm_unit
                cov = sh.coverage(inst.bricks, inst.matrix, relief=relief, margin=0.05 * inst.bricks.cell_at(0),
                                  samples=200000)
                if not cov["ok"]:
                    raise ValueError(
                        f"shell {sh.name} doesn't hold field {inst.name}: of {cov['samples']} surface samples "
                        f"{cov['outside']} lie outside it, {cov['overlap']} where it overlaps itself; clearance "
                        f"{cov['min_inner']:.3g} under / {cov['min_outer']:.3g} over the surface, relief {relief:.3g}")
        ish = np.full(max(len(instances), 1), -1, np.int32)
        ib, members, tv, t0 = [], [], [], []
        nv = nt = 0
        for k, sh in enumerate(self.shells):
            g = groups[id(sh)]
            ish[g] = k
            ib.append((len(members), len(g)))
            members += g
            tv.append(sh.tets + nv)
            t0.append(nt)
            nv += 2 * len(sh.rest)
            nt += len(sh.tets)
        self._sh_nv = nv
        t.inst_shell = wp.array(ish, dtype=int, device=dev)
        t.n_shell = len(self.shells)
        t.sh_tet0 = wp.array(np.asarray(t0 or [0], np.int32), dtype=int, device=dev)
        t.sh_ib = wp.array(np.asarray(ib or [(0, 0)], np.int32), dtype=wp.vec2i, device=dev)
        t.sh_inst = wp.array(np.asarray(members or [0], np.int32), dtype=int, device=dev)
        t.tet_v = wp.array(np.concatenate(tv).astype(np.int32) if tv else np.zeros((1, 4), np.int32),
                           dtype=wp.vec4i, device=dev)
        ntt, nvv = max(nt, 1), max(nv, 1)
        t.tet_a = wp.zeros(ntt, dtype=wp.mat33, device=dev)
        t.tet_b = wp.zeros(ntt, dtype=wp.vec3, device=dev)
        t.tet_s = wp.ones(ntt, dtype=float, device=dev)
        t.sv_x = wp.zeros(nvv, dtype=wp.vec3, device=dev)
        t.sv_a = wp.zeros(nvv, dtype=wp.mat33, device=dev)
        t.sv_prev = wp.zeros(nvv, dtype=wp.vec3, device=dev)
        t.sv_next = wp.zeros(nvv, dtype=wp.vec3, device=dev)
        rv = np.concatenate([sh.rest_shell for sh in self.shells]) if self.shells else np.zeros((1, 3))
        t.rv_x = wp.array(rv.astype(np.float32), dtype=wp.vec3, device=dev)
        self._sh_rest = []
        for sh in self.shells:
            X = sh.rest_shell[sh.tets]
            pad = 1e-6 * float(np.ptp(sh.rest_shell, axis=0).max() or 1.0)
            rlo = wp.array((X.min(1) - pad).astype(np.float32), dtype=wp.vec3, device=dev)
            rhi = wp.array((X.max(1) + pad).astype(np.float32), dtype=wp.vec3, device=dev)
            self._sh_rest.append((rlo, rhi, wp.Bvh(rlo, rhi)))
        if not self.shells:
            far = wp.array(np.full((1, 3), 1e30, np.float32), dtype=wp.vec3, device=dev)
            self._sh_rest.append((far, far, wp.Bvh(far, far)))
        t.sh_rbvh = wp.array(np.array([b[2].id for b in self._sh_rest], np.uint64), dtype=wp.uint64, device=dev)
        self._sh_lo, self._sh_hi, self._sh_bvh = [], [], []
        for k, sh in enumerate(self.shells):
            n = len(sh.tets)
            lo = wp.zeros(n, dtype=wp.vec3, device=dev)
            hi = wp.zeros(n, dtype=wp.vec3, device=dev)
            self._sh_lo.append(lo)
            self._sh_hi.append(hi)
            self._sh_bvh.append(None)
            self.set_shell(k)
        if not self.shells:
            far = wp.array(np.full((1, 3), 1e30, np.float32), dtype=wp.vec3, device=dev)
            self._sh_empty = (far, wp.Bvh(far, far))
            t.sh_bvh = wp.array(np.array([self._sh_empty[1].id], np.uint64), dtype=wp.uint64, device=dev)
        self.shell_bytes = int(nt * (16 + 36 + 12 + 4 + 24) + nv * (12 * 3 + 36))

    def set_shell(self, k: int, posed_shell=None, prev=None, next=None) -> None:
        """FR9: shell ``k`` now (its ShellMap's posed sheet, or ``posed_shell`` (2 v, 3) shell vertices) and, for
        motion vectors, its shell vertices at the previous / next frame (default: as now). Recomputes the tet and
        vertex maps and refits the shell's BVH; the bricks stay as they are."""
        t = self.tree
        sh = self.shells[k]
        ps = sh.posed_shell if posed_shell is None else np.asarray(posed_shell, np.float64).reshape(-1, 3)
        if prev is None and getattr(sh, "prev", None) is not None:
            prev = sh.shell_at(sh.prev)
        if next is None and getattr(sh, "next", None) is not None:
            next = sh.shell_at(sh.next)
        A, b, det = sh.maps(ps)
        if (det <= 0).any():
            raise ValueError(f"shell {sh.name}: {int((det <= 0).sum())} posed tets are folded or flat; a thinner "
                             "shell (ShellMap.build inner/outer) or a smoother pose")
        VA = sh.vertex_maps(ps)
        v0 = int(sum(2 * len(s.rest) for s in self.shells[:k]))
        t0 = int(t.sh_tet0.numpy()[k])
        nv = len(ps)

        def put(arr, rows, val):
            a = arr.numpy()
            a[rows:rows + len(val)] = val
            arr.assign(a)

        put(t.tet_a, t0, A.astype(np.float32))
        put(t.tet_b, t0, b.astype(np.float32))
        put(t.tet_s, t0, np.cbrt(np.abs(det)).astype(np.float32))
        put(t.sv_x, v0, ps.astype(np.float32))
        put(t.sv_a, v0, VA.astype(np.float32))
        put(t.sv_prev, v0, (ps if prev is None else np.asarray(prev, np.float64).reshape(nv, 3)).astype(np.float32))
        put(t.sv_next, v0, (ps if next is None else np.asarray(next, np.float64).reshape(nv, 3)).astype(np.float32))
        Y = ps[sh.tets]
        pad = 1e-6 * float(np.ptp(ps, axis=0).max() or 1.0)
        self._sh_lo[k].assign((Y.min(1) - pad).astype(np.float32))
        self._sh_hi[k].assign((Y.max(1) + pad).astype(np.float32))
        if self._sh_bvh[k] is None:
            self._sh_bvh[k] = wp.Bvh(self._sh_lo[k], self._sh_hi[k])
            t.sh_bvh = wp.array(np.array([bv.id for bv in self._sh_bvh if bv is not None], np.uint64),
                                dtype=wp.uint64, device=self._sh_lo[k].device)
        else:
            self._sh_bvh[k].refit()

    def set_shell_prev(self, k: int, prev) -> None:
        """FR9: shell ``k``'s shell vertices (2 v, 3) at the previous frame only (the denoiser's motion)."""
        v0 = int(sum(2 * len(s.rest) for s in self.shells[:k]))
        a = self.tree.sv_prev.numpy()
        p = np.asarray(prev, np.float32).reshape(-1, 3)
        a[v0:v0 + len(p)] = p
        self.tree.sv_prev.assign(a)

    def set_matrix(self, i: int, matrix) -> None:
        """FR4: move instance ``i`` to a new 3x4 (or 4x4) local-to-world ``matrix``: its world-to-local transform and
        its box in the instance BVH (refitted). The bricks, their BVH and everything glued to them stay as they are."""
        m = np.eye(4)
        m[:3, :] = np.asarray(matrix, dtype=np.float64)[:3]
        if not 0 <= int(i) < self.tree.n:
            raise IndexError(f"field instance {i}: there are {self.tree.n}")
        if self.tree.inst_shell.numpy()[int(i)] >= 0:
            raise ValueError(f"field instance {i} is carried by a shell (FR9): pose the shell (set_shell) instead")
        if abs(np.linalg.det(m[:3, :3])) < 1e-12:  # as Scene.add_field
            raise ValueError(f"field instance {i}: the matrix is singular")
        t = self.tree
        inv = t.inst_inv.numpy().copy()
        inv[i] = np.linalg.inv(m)
        t.inst_inv.assign(inv.astype(np.float32))
        sm = t.inst_smin.numpy().copy()  # FR6: hero band steps scale by the instance's smallest stretch
        if i < len(sm):
            sm[i] = np.linalg.svd(m[:3, :3], compute_uv=False)[-1]
            t.inst_smin.assign(sm.astype(np.float32))
        slo, shi = self._boxes[i]
        corners = np.array([[x, y, z] for x in (slo[0], shi[0]) for y in (slo[1], shi[1]) for z in (slo[2], shi[2])])
        cw = corners @ m[:3, :3].T + m[:3, 3]
        lo, hi = self._tlo.numpy().copy(), self._thi.numpy().copy()
        lo[i], hi[i] = cw.min(0), cw.max(0)
        self._tlo.assign(lo.astype(np.float32))
        self._thi.assign(hi.astype(np.float32))
        self._tlas.refit()
        sc = t.inst_scale.numpy().copy()
        sc[i] = abs(np.linalg.det(m[:3, :3])) ** (1.0 / 3.0)
        t.inst_scale.assign(sc)

    def _edges(self, dev, be, ec, eh, ep) -> int:
        """FR3 sharp-edge records on the device; returns their bytes (8 a brick + 56 a record)."""
        t = self.tree
        cat = (lambda parts, shape, dt: np.concatenate(parts).astype(dt) if parts and sum(len(x) for x in parts)
               else np.zeros(shape, dt))
        t.b_edge = wp.array(np.concatenate(be).astype(np.int32), dtype=wp.vec2i, device=dev)
        cells = cat(ec, (1,), np.int32)
        t.e_cell = wp.array(cells, dtype=int, device=dev)
        t.e_head = wp.array(cat(eh, (1,), np.int32), dtype=int, device=dev)
        t.e_pl = wp.array(cat(ep, (3, 4), np.float32).reshape(-1, 4), dtype=wp.vec4, device=dev)
        self._keep += [t.b_edge, t.e_cell, t.e_head, t.e_pl]
        n = sum(len(x) for x in ec)
        self.n_edges = n
        return int(t.b_edge.shape[0] * 8 + n * (4 + 4 + 48))

    def _empty_tiles(self, dev, n: int) -> None:
        t = self.tree
        t.inst_nb = wp.zeros(n, dtype=int, device=dev)
        t.inst_r = wp.zeros(n, dtype=wp.vec4i, device=dev)
        t.inst_t0 = wp.zeros(n, dtype=wp.vec4i, device=dev)
        t.f_r = wp.zeros(NF * n, dtype=int, device=dev)
        t.f_t0 = wp.zeros(NF * n, dtype=int, device=dev)
        t.b_dh = wp.zeros(1, dtype=wp.vec2, device=dev)
        t.inst_sg = wp.zeros(n, dtype=wp.vec2i, device=dev)
        self.displaced = False
        self._singular(dev, np.zeros((0, 7)))
        t.inst_nax = wp.zeros(n, dtype=int, device=dev)
        t.b_mask = wp.zeros(1, dtype=int, device=dev)
        t.b_tfirst = wp.zeros(1, dtype=int, device=dev)
        t.b_key = wp.zeros(1, dtype=wp.int64, device=dev)
        t.lk_key = wp.zeros(1, dtype=wp.int64, device=dev)
        t.lk_row = wp.zeros(1, dtype=int, device=dev)
        self._upload_texels(dev, {k: [] for k in CHANNELS + ("f3", "ph")}, False)

    def _singular(self, dev, sg: np.ndarray) -> None:
        t = self.tree
        sg = np.concatenate([sg, np.zeros((1, 7))]) if not len(sg) else sg
        nrm = sg[:, 3:6] / np.maximum(np.linalg.norm(sg[:, 3:6], axis=1, keepdims=True), 1e-30)
        t.sg_p = wp.array(sg[:, :3].astype(np.float32), dtype=wp.vec3, device=dev)
        t.sg_n = wp.array(nrm.astype(np.float32), dtype=wp.vec3, device=dev)
        t.sg_s = wp.array(sg[:, 6].astype(np.float32), dtype=float, device=dev)
        self._keep += [t.sg_p, t.sg_n, t.sg_s]

    def _upload_texels(self, dev, tex: dict, spectral: bool) -> int:
        """The decoded tiles as atlases: colour RGBA8 (+ per-texel spectra), the rest float16 0..1 (normals -1..1)."""
        t = self.tree

        def cat(name, width):
            parts = [a.reshape(-1, a.shape[-1])[:, :width] for a in tex[name]]
            return np.concatenate(parts) if parts else np.zeros((0, width), np.float32)

        col = cat("colour", 3)
        rgba = np.full((max(len(col), 1), 4), 255, np.uint8)
        rgba[:len(col), :3] = np.clip(np.rint(col), 0, 255)
        t.tex_col = wp.array(rgba.ravel(), dtype=wp.uint8, device=dev)
        coef = np.zeros((max(len(col), 1), 3), np.float32)
        if spectral and len(col):
            coef[:len(col)] = uplift_texels(rgba[:len(col), :3])
        t.tex_coef = wp.array(coef, dtype=wp.vec3, device=dev)
        basis = np.zeros((3, 3))
        minv = np.eye(3)
        if spectral:
            from . import spectral as sp

            basis = sp.uplift(np.eye(3))
            lam = sp.tables()[0]
            minv = np.linalg.inv(sp.reflectance_to_srgb(sp.sigmoid_poly(basis, lam)).T)
        t.sp_basis = wp.array(basis.astype(np.float32), dtype=wp.vec3, device=dev)
        t.sp_minv = wp.mat33(*minv.astype(np.float32).ravel())
        self._keep.append(t.sp_basis)
        rm = cat("roughmetal", 2) / 255.0
        t.tex_rm = wp.array(np.concatenate([rm.ravel(), [0.0]]).astype(np.float16), dtype=wp.float16, device=dev)
        ao = cat("occlusion", 1) / 255.0
        t.tex_ao = wp.array(np.concatenate([ao.ravel(), [1.0]]).astype(np.float16), dtype=wp.float16, device=dev)
        nrm = cat("normal", 2) / 127.5 - 1.0
        t.tex_nrm = wp.array(np.concatenate([nrm.ravel(), [0.0]]).astype(np.float16), dtype=wp.float16, device=dev)
        f3 = cat("f3", 3)  # FR6: the float channels' texels (physical values)
        t.tex_f3 = wp.array(np.concatenate([f3.ravel(), [0.0]]).astype(np.float16), dtype=wp.float16, device=dev)
        ph = cat("ph", 1)
        t.tex_ph = wp.array(np.concatenate([ph.ravel(), [0.0]]).astype(np.float32), dtype=float, device=dev)
        self._keep += [t.tex_col, t.tex_coef, t.tex_rm, t.tex_ao, t.tex_nrm, t.tex_f3, t.tex_ph]
        return int(len(col) * 4 + (len(col) * 12 if spectral else 0) + rm.size * 2 + ao.size * 2 + nrm.size * 2
                   + f3.size * 2 + ph.size * 4)


def edge_arrays(lv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A level's sharp-edge records as the device reads them: per brick (first, count), per record its in-brick
    cell, header and 3 planes (unit normal, offset in cells)."""
    n = len(lv)
    ec = np.asarray(getattr(lv, "edge_cell", np.zeros(0)), np.int64)
    be = np.zeros((n, 2), np.int32)
    if not len(ec):
        return be, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3, 4), np.float32)
    rows = ec // F.BRICK**3
    be[:, 0] = np.searchsorted(rows, np.arange(n))
    be[:, 1] = np.bincount(rows, minlength=n)
    rec = np.asarray(lv.edge_planes)
    cnt, concave, nrm, off = F.edge_planes(rec, 1.0)
    head = (cnt | (concave.astype(np.int64) << 2)).astype(np.int32)
    pl = np.concatenate([nrm, off[..., None]], -1).astype(np.float32)
    return be, (ec % F.BRICK**3).astype(np.int32), head, pl


def _covers_overlap(inv, lo, hi, a: int, b: int) -> bool:
    """Do two heroes' cover boxes (local boxes placed by the inverses of ``inv``) overlap? Separating axis test."""
    def box(i):
        m = np.linalg.inv(np.asarray(inv[i], np.float64))
        A = m[:3, :3]
        c = A @ ((np.asarray(lo[i]) + np.asarray(hi[i])) / 2) + m[:3, 3]
        return c, A, (np.asarray(hi[i]) - np.asarray(lo[i])) / 2
    ca, Aa, ea = box(a)
    cb, Ab, eb = box(b)
    axes = [Aa[:, k] for k in range(3)] + [Ab[:, k] for k in range(3)]
    axes += [np.cross(Aa[:, i], Ab[:, j]) for i in range(3) for j in range(3)]
    for ax in axes:
        nrm = np.linalg.norm(ax)
        if nrm < 1e-12:
            continue
        ax = ax / nrm
        ra = np.abs(Aa.T @ ax) @ ea
        rb = np.abs(Ab.T @ ax) @ eb
        if abs((cb - ca) @ ax) > ra + rb:
            return False
    return True


def pack_keys(coord: np.ndarray) -> np.ndarray:
    """Brick coords (n, 3) packed into int64 keys: 21 bits an axis, x highest, each offset by 2^20."""
    c = np.asarray(coord, np.int64) + KEY_OFF
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def uplift_texels(rgb8: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Spectral coefficients (n, 3) of sRGB-encoded 8-bit texels, each distinct colour uplifted once."""
    from . import spectral as sp

    key = (rgb8[:, 0].astype(np.int64) << 16) | (rgb8[:, 1].astype(np.int64) << 8) | rgb8[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1) / 255.0
    lin = FT.srgb_to_linear(rgb)
    coef = np.concatenate([sp.uplift(lin[i:i + chunk]) for i in range(0, len(lin), chunk)])
    return coef[inv].astype(np.float32)


# -- a kernel to test the primitive on its own -------------------------------------------------------------
@wp.kernel
def _field_rays_kernel(fld: FieldTree, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), tmin: float,
                       tmax: float, lod: wp.vec4, t_out: wp.array(dtype=float), inst_out: wp.array(dtype=int),
                       n_out: wp.array(dtype=wp.vec3), lvl_out: wp.array(dtype=int)):
    i = wp.tid()
    lo = lod
    if lod[2] < 0.0:  # a dither number per ray (a hash of its index)
        lo = wp.vec4(lod[0], lod[1], wp.randf(wp.rand_init(17, i)), lod[3])
    fh = field_trace_lod(fld, o[i], d[i], tmin, tmax, lo)
    t_out[i] = fh.t
    inst_out[i] = fh.inst
    n_out[i] = fh.normal
    lvl_out[i] = fh.lvl


def _lod4(lod) -> wp.vec4:
    """``lod``: None (level 0), (footprint at the origin, growth per unit distance) with a dither number per ray, or
    all four of :func:`field_trace_lod`'s numbers (a dither below 0 = one per ray)."""
    if lod is None:
        return wp.vec4(0.0, 0.0, 0.0, -1.0)
    v = [float(x) for x in lod]
    if len(v) == 2:
        v += [-1.0, -1.0]
    if len(v) != 4:
        raise ValueError("lod: (width, spread) or (width, spread, dither, self)")
    return wp.vec4(*v)


def trace_rays(up: FieldUpload, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30, device=None, lod=None,
               levels: bool = False):
    """Field hits of a batch of rays on the device (for tests and benches): ``(t (inf = miss), instance, normal)``,
    plus the level each ray traced with ``levels`` (FR5; ``lod`` as :func:`_lod4`, used where the upload has levels)."""
    dev = wp.get_device(device)
    o = wp.array(np.asarray(origins, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    d = wp.array(np.asarray(dirs, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    n = o.shape[0]
    t = wp.zeros(n, dtype=float, device=dev)
    k = wp.zeros(n, dtype=int, device=dev)
    nn = wp.zeros(n, dtype=wp.vec3, device=dev)
    lv = wp.zeros(n, dtype=int, device=dev)
    wp.launch(_field_rays_kernel, dim=n, inputs=[up.tree, o, d, float(tmin), float(tmax), _lod4(lod), t, k, nn, lv],
              device=dev)
    tt = t.numpy().astype(np.float64)
    kk = k.numpy()
    tt[kk < 0] = np.inf
    if levels:
        return tt, kk, nn.numpy().astype(np.float64), lv.numpy()
    return tt, kk, nn.numpy().astype(np.float64)


@wp.kernel
def _field_rays_full_kernel(fld: FieldTree, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), tmin: float,
                            tmax: float, t_out: wp.array(dtype=float), inst_out: wp.array(dtype=int),
                            n_out: wp.array(dtype=wp.vec3), ng_out: wp.array(dtype=wp.vec3),
                            tet_out: wp.array(dtype=int)):
    i = wp.tid()
    fh = field_trace(fld, o[i], d[i], tmin, tmax)
    t_out[i] = fh.t
    inst_out[i] = fh.inst
    n_out[i] = fh.normal
    ng_out[i] = fh.ng
    tet_out[i] = fh.tet


def trace_full(up: FieldUpload, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30, device=None) -> dict:
    """``trace_rays`` plus each hit's geometric normal and its shell tet (FR9; -1 off shells)."""
    dev = wp.get_device(device)
    o = wp.array(np.asarray(origins, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    d = wp.array(np.asarray(dirs, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    n = o.shape[0]
    out = [wp.zeros(n, dtype=float, device=dev), wp.zeros(n, dtype=int, device=dev),
           wp.zeros(n, dtype=wp.vec3, device=dev), wp.zeros(n, dtype=wp.vec3, device=dev),
           wp.zeros(n, dtype=int, device=dev)]
    wp.launch(_field_rays_full_kernel, dim=n, inputs=[up.tree, o, d, float(tmin), float(tmax), *out], device=dev)
    t, k, nn, ng, tet = (a.numpy() for a in out)
    t = t.astype(np.float64)
    t[k < 0] = np.inf
    return {"t": t, "inst": k, "n": nn.astype(np.float64), "ng": ng.astype(np.float64), "tet": tet}


@wp.kernel
def _field_shade_kernel(fld: FieldTree, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), tmax: float,
                        lod: wp.vec4, t_out: wp.array(dtype=float), col_out: wp.array(dtype=wp.vec3),
                        rm_out: wp.array(dtype=wp.vec3), n_out: wp.array(dtype=wp.vec3),
                        ok_out: wp.array(dtype=int)):
    i = wp.tid()
    lo = lod
    if lod[2] < 0.0:
        lo = wp.vec4(lod[0], lod[1], wp.randf(wp.rand_init(17, i)), lod[3])
    fh = field_trace_lod(fld, o[i], d[i], 0.0, tmax, lo)
    t_out[i] = fh.t
    ok_out[i] = -1
    if fh.inst >= 0:
        fs = field_shade(fld, fh.inst, fh.b, fh.p, fh.nl, fh.normal, fh.nm)
        ok_out[i] = fs.ok
        col_out[i] = shade_colour(fld, fs, wp.vec3(-1.0))
        rm = shade_roughmetal(fld, fs, -1.0, -1.0)
        rm_out[i] = wp.vec3(rm[0], rm[1], shade_occlusion(fld, fs))
        n_out[i] = fs.n


def shade_rays(up: FieldUpload, origins, dirs, tmax: float = 1.0e30, device=None, lod=None) -> dict:
    """Field hits of a batch of rays with their tile reads (for tests and benches): t (inf = miss), linear colour
    (-1 where the material's would be used), (roughness, metallic, occlusion), shading normal, ok."""
    dev = wp.get_device(device)
    o = wp.array(np.asarray(origins, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    d = wp.array(np.asarray(dirs, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
    n = o.shape[0]
    out = [wp.zeros(n, dtype=float, device=dev)] + [wp.zeros(n, dtype=wp.vec3, device=dev) for _ in range(3)] + \
        [wp.zeros(n, dtype=int, device=dev)]
    wp.launch(_field_shade_kernel, dim=n, inputs=[up.tree, o, d, float(tmax), _lod4(lod)] + out, device=dev)
    t, col, rm, nn, ok = (a.numpy() for a in out)
    t = t.astype(np.float64)
    t[ok < 0] = np.inf
    return {"t": t, "colour": col.astype(np.float64), "roughmetal": rm.astype(np.float64),
            "normal": nn.astype(np.float64), "ok": ok}
