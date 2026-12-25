"""FR6 / C2: fine skin relief made at render time from detail-recipe channels (the CPU reference).

Skin detail finer than a brick cell (friction ridges ~0.45 mm apart and 0.05-0.12 mm deep, sweat pores 0.05-0.25 mm,
microrelief furrows 0.02-0.1 mm deep around 0.2-1 mm cells) is not stored as shape. A store holds low-rate *recipe*
tile channels (``field_tiles.RECIPE``) and the renderer displaces the surface where a ray meets it: the displaced
surface is ``d(p) - h(p) = 0`` with ``d`` the field's distance and ``h <= 0`` the relief height below. Everything is a
function of the rest position, so the detail never swims when the body is posed (FR9 maps posed rays to rest space).
The GPU (``slang/field.slang``) computes the same ``h``; this module is the reference it is tested against and
the one C2 (the character recipe generator) imports.

Height, in millimetres, at a surface point p with unit normal n (all terms <= 0, added):

- **Ridges.** phi = 2 pi ridge_phase(p) + sum_k s_k theta_k(p), the Larkin-Fletcher split: a continuous phase tile
  (cycles, no wrap; its gradient sets the 0.3-0.6 mm pitch) plus spiral terms for the store's singular points (cores,
  deltas, minutiae; ``BrickSet.recipe_singular`` rows (x, y, z, nx, ny, nz, s), s = +-1), theta_k = the angle of p
  around point k in its tangent plane. h_ridge = -ridge_depth * ((1 - cos phi) / 2) ** 1.5: rounded crests, narrower
  furrows.
- **Pores.** A jittered grid of spacing S = 10 / sqrt(density) mm (density per cm^2); each grid cell holds one point
  (position from an integer hash of the cell); a point within S/2 of the surface along n opens a pit of radius
  rho = size / 2 where its tangent-plane distance r < rho: -rho (1 - (r/rho)^2)^2. One point per S^3 in a slab S thick
  gives 1/S^2 pores per area. Where ridges exist, pores sit on the crests (weight smoothstep(0.55, 0.85, (1+cos phi)/2)).
- **Microrelief.** Furrows on the edges of a 3D Worley (Voronoi) pattern of cell size C whose distance shrinks along
  the Langer's-line direction t by 1 / (1 + a): |v|^2 - (1 - 1/(1+a)^2) (v.t)^2 for v from p to a feature point
  (``tension_dir`` = (cos 2A, sin 2A) a in the facing's in-tile axes, A the angle, a the anisotropy; t is that
  direction in the facing's axes), so cells stretch along the lines. A local metric, not a squeezed space: t may
  vary over the skin without shearing the pattern. e = (F2 - F1) / 2, h = -depth exp(-(e / w)^2),
  w = max(0.06 C, depth) (keeps furrow walls below a 1:1 slope).

- **Creases** (C2; store meta ``recipe.creases``, ``BrickSet.recipe_creases``): flexion creases, knuckle wrinkles and
  the nail fold as rest-space polylines, each point with a depth D and half width W (mm). At distance r (mm) from a
  segment, with D and W interpolated along it, h = -D (1 - (r/W)^2)^2 for r < W; where creases meet, the deepest
  wins. Each level-0 brick lists the segments within its box plus their half width (:func:`crease_lists`), so the
  sum runs over a handful of segments.

- **Dynamic wrinkles** (C3; posed bodies through a shell, FR9): skin that a pose compresses folds into its creases
  and furrows, and skin it stretches smooths them out. Per shell vertex, the sheet's principal stretches
  lmin <= lmax (posed against rest, :meth:`shell.ShellMap.stretch`) give two gains (:func:`wrinkle_gain`):
  g = clip(1 + k_c max(1 - lmin, 0) - k_s max(lmax - 1, 0), G_MIN, G_MAX), k = ``WRINKLE_COMPRESS`` /
  ``WRINKLE_STRETCH``, one pair for creases and one for microrelief. h_creases is multiplied by the first, h_relief
  by the second (ridges and pores keep their depth: friction skin is anchored to the dermis and doesn't fold). The
  gains live at the corners of each level-0 brick (projected to the rest sheet, interpolated from its vertices) and
  are read trilinearly, so they are continuous across bricks and tets and a function of the rest point and the pose
  only: the pattern never slides, only its depth changes.

Bounds the renderer marches with (per brick, :func:`bounds`): H = max ridge depth + max pore radius + max relief
depth + its creases' deepest (mm), and a slope bound L = pi * 1.5 * ridge_depth / 0.3 mm + 1.6 (pores) + 0.9
(relief) + 1.54 D / W (the crease profile's steepest).

Hashes are 32-bit integer (murmur3's finaliser), identical in numpy and Slang.
"""

from __future__ import annotations

import numpy as np

from . import field_tiles as FT

CHANNELS = tuple(FT.RECIPE)
PITCH_MIN_MM = 0.3
CORE_MM = 0.1  # ridges blend to their mean depth this close to a singular point (its phase has no gradient bound)
RIDGE_MEAN = 4.0 / (3.0 * np.pi)  # mean of ((1 - cos phi) / 2) ** 1.5 over a cycle
PORE_CUT = (0.3, 0.5)  # pits fade out as their centre's distance off the tangent plane goes from 0.3 to 0.5 spacings
PORE_SLOPE = 1.54  # max |d/dr| of -rho (1 - (r/rho)^2)^2
CREST = (0.55, 0.85)
RIDGE_MM = 0.45  # nominal friction-ridge period, for the footprint fade
SEED_PORE = 0x9E3779B9
SEED_PORE_KEEP = 0x5BD1E995
PORE_DENSITY_MAX = 600.0  # per cm^2: the pores tile's top value
PORE_LATTICE_MM = 10.0 / np.sqrt(PORE_DENSITY_MAX)  # one fixed jittered lattice; density picks which points are pits
# Pits up to this radius (mm) are as deep as they are wide and all alike. Wider ones, a face's visible pores, are shallow dips: the
# more they pass it, the nearer to PORE_FLAT_MM deep, each its own width from here up to the full radius, up to PORE_SHALLOW of
# their depth less, and stretched along the skin's tension by up to PORE_STRETCH. Deep round ones looked like pin pricks (Arc).
PORE_DEEP_MM = 0.125
PORE_FLAT_MM = 0.06
PORE_SHALLOW = 0.8
PORE_STRETCH = 0.4  # the lattice's neighbours reach no further
PORE_KEEP_SOFT = 0.05  # a pit grows in over this much of the occupancy as density rises past its own threshold
SEED_CELL = 0x85EBCA6B
# C3 dynamic wrinkles: gain per unit of compression strain (1 - lmin) and of stretch (lmax - 1), (creases, relief),
# and the gains' range. Art-directed (judged at C6): a joint flexed until its skin is 30 % short there about doubles
# its creases' depth; skin stretched 30 % keeps about a third of them (stretched knuckle skin goes smooth).
WRINKLE_COMPRESS = (3.5, 2.0)
WRINKLE_STRETCH = (2.2, 1.2)
WRINKLE_MIN = 0.15
WRINKLE_MAX = 3.0
_M32 = np.uint64(0xFFFFFFFF)


def fmix32(h: np.ndarray) -> np.ndarray:
    """murmur3's 32-bit finaliser on uint64 holding 32-bit values."""
    h = h & _M32
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & _M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & _M32
    h ^= h >> np.uint64(16)
    return h


def hash3(c: np.ndarray, seed: int) -> np.ndarray:
    """(m, 3) integer cells -> (m, 3) floats in [0, 1): three hashes of the cell."""
    c = np.asarray(c, np.int64).astype(np.uint64) & _M32
    h = fmix32(c[:, 0] * np.uint64(73856093) ^ c[:, 1] * np.uint64(19349663) ^ c[:, 2] * np.uint64(83492791)
               ^ np.uint64(seed))
    out = []
    for k in range(3):
        h = fmix32(h + np.uint64(0x68E31DA4 + k))
        out.append((h >> np.uint64(8)).astype(np.float64) / 16777216.0)
    return np.stack(out, 1)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tangent_frame(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A deterministic tangent frame (t, b) for unit normals n (m, 3): t from the axis least along n."""
    n = np.asarray(n, np.float64).reshape(-1, 3)
    ax = np.argmin(np.abs(n), axis=1)
    e = np.zeros_like(n)
    e[np.arange(len(n)), ax] = 1.0
    t = e - (n * e).sum(1, keepdims=True) * n
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return t, np.cross(n, t)


def ridge_phase(phase_cycles: np.ndarray, p: np.ndarray, singular: np.ndarray | None) -> np.ndarray:
    """phi (radians) from the phase tile and the spiral terms of the singular points (store-local positions)."""
    phi = 2 * np.pi * np.asarray(phase_cycles, np.float64)
    if singular is not None and len(singular):
        for row in np.asarray(singular, np.float64):
            q, nk, s = row[:3], row[3:6] / np.linalg.norm(row[3:6]), row[6]
            t, b = tangent_frame(nk[None])
            v = p - q
            phi = phi + s * np.arctan2(v @ b[0], v @ t[0])
    return phi


def h_ridge(depth: np.ndarray, phi: np.ndarray, core=None) -> np.ndarray:
    """Ridge height; ``core`` (0..1, ``core_weight``) blends it to the mean depth at singular points."""
    h = ((1.0 - np.cos(phi)) * 0.5) ** 1.5
    if core is not None:
        h = core * h + (1.0 - core) * RIDGE_MEAN
    return -np.asarray(depth) * h


def core_weight(p: np.ndarray, singular: np.ndarray | None, mm_unit: float) -> np.ndarray:
    """1 away from the singular points, falling to 0 at each (smoothstep over CORE_MM): a spiral term's phase
    gradient grows as 1 / distance, so without it a minutia's centre would have no slope bound."""
    w = np.ones(len(p))
    if singular is not None and len(singular):
        for row in np.asarray(singular, np.float64):
            w = np.minimum(w, smoothstep(0.0, CORE_MM, np.linalg.norm(p - row[:3], axis=1) / mm_unit))
    return w


def h_pores(p_mm: np.ndarray, n: np.ndarray, density: np.ndarray, size: np.ndarray, t: np.ndarray | None = None,
            a: np.ndarray | None = None) -> np.ndarray:
    """Pits (mm, <= 0) of ``density`` a cm^2 and ``size`` mm across. ``t``, ``a``: the tension (:func:`tension_axis`)."""
    out = np.zeros(len(p_mm))
    on = density > 0.5
    if not on.any():
        return out
    pm, nn = p_mm[on], n[on]
    # a fixed lattice: scaling the lattice with density would slide every pit as density changes across the skin
    S = np.full(len(pm), PORE_LATTICE_MM)
    occ = density[on] / PORE_DENSITY_MAX
    rho = 0.5 * size[on]
    wide = np.maximum(rho - PORE_DEEP_MM, 0.0)
    flat = np.minimum(wide / PORE_DEEP_MM, 1.0)
    pull = np.zeros(len(pm)) if a is None else flat * (1.0 - 1.0 / (1.0 + np.minimum(a[on], PORE_STRETCH)) ** 2)
    along = np.zeros_like(pm) if t is None else t[on]
    q = pm / S[:, None]
    c = np.floor(q).astype(np.int64)
    best = np.zeros(len(pm))
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                cc = c + np.array([ox, oy, oz])
                pt = (cc + hash3(cc, SEED_PORE)) * S[:, None]
                v = pt - pm
                dn = (v * nn).sum(1)
                r = np.linalg.norm(v - dn[:, None] * nn, axis=1)
                r = np.sqrt(np.maximum(r * r - pull * (v * along).sum(1) ** 2, 0.0))
                keep = 1.0 - smoothstep(PORE_CUT[0] * S, PORE_CUT[1] * S, np.abs(dn))  # no pit pops in or out
                own = hash3(cc, SEED_PORE_KEEP)
                u = own[:, 0]
                ri = np.where(wide > 0, PORE_DEEP_MM + wide * own[:, 1], rho)
                deep = np.minimum(rho, PORE_DEEP_MM) + (PORE_FLAT_MM - PORE_DEEP_MM) * flat
                deep = deep * (1.0 - PORE_SHALLOW * own[:, 2] * flat)
                x = np.clip(r / ri, 0.0, 1.0)
                keep = keep * smoothstep(u - PORE_KEEP_SOFT, u + PORE_KEEP_SOFT, occ)
                pit = np.where(r < ri, -deep * (1 - x * x) ** 2 * keep, 0.0)
                best = np.minimum(best, pit)
    out[on] = best
    return out


def tension_axis(tdir: np.ndarray, f: np.ndarray, n: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Unit direction of Langer's lines and the anisotropy a, from the doubled-angle tile values (m, 2) read for
    facings ``f`` (in the facing's in-tile axes). With unit normals ``n`` the direction is lifted along the facing
    axis into the tangent plane (undoing the writer's drop of that axis), so neighbouring facings agree."""
    a = np.minimum(np.linalg.norm(tdir, axis=1), 1.0)
    ang = 0.5 * np.arctan2(tdir[:, 1], tdir[:, 0])
    f = np.asarray(f)
    ax = np.array(FT.AXES)[f // 2]
    v = np.zeros((len(a), 3))
    rr = np.arange(len(a))
    v[rr, ax[:, 0]] = np.cos(ang)
    v[rr, ax[:, 1]] = np.sin(ang)
    if n is not None:
        n = np.asarray(n, np.float64).reshape(-1, 3)
        na = n[rr, f // 2]
        v[rr, f // 2] = -(v * n).sum(1) / np.where(np.abs(na) < 1e-6, 1e-6, na)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return v, a


RELIEF_BASE_MM = 0.2  # relief cells come in octaves 0.2 x 2^k mm; a size between two blends their patterns


def _relief_octave(pm, C, tt, k, dep):
    q = pm / C
    c = np.floor(q).astype(np.int64)
    f1 = np.full(len(pm), np.inf)
    f2 = np.full(len(pm), np.inf)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                cc = c + np.array([ox, oy, oz])
                v = cc + hash3(cc, SEED_CELL) - q
                dd = np.sqrt(np.maximum((v * v).sum(1) - k * (v * tt).sum(1) ** 2, 0.0))
                f2 = np.where(dd < f1, f1, np.minimum(f2, dd))
                f1 = np.minimum(f1, dd)
    e = 0.5 * (f2 - f1) * C[:, 0]
    w = np.maximum(0.06 * C[:, 0], dep)
    return -dep * np.exp(-(e / w) ** 2)


def h_relief(p_mm: np.ndarray, depth: np.ndarray, cell: np.ndarray, t: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Worley-edge furrows of the tile's depth and cell size, stretched along Langer's lines. Cells sit on fixed
    octave lattices (``RELIEF_BASE_MM`` x 2^k): a lattice scaled by the tile's own size would slide every furrow as
    the size changes across the skin."""
    out = np.zeros(len(p_mm))
    on = depth > 1e-5
    if not on.any():
        return out
    pm, C, tt, aa, dep = p_mm[on], np.maximum(cell[on], 1e-3), t[on], a[on], depth[on]
    k = 1.0 - 1.0 / (1.0 + aa) ** 2  # the metric: |v|^2 - k (v.t)^2
    lv = np.log2(np.maximum(C / RELIEF_BASE_MM, 1.0))
    o = np.floor(lv)
    beta = lv - o
    c0 = (RELIEF_BASE_MM * 2.0 ** o)[:, None]
    out[on] = (1.0 - beta) * _relief_octave(pm, c0, tt, k, dep) + beta * _relief_octave(pm, 2.0 * c0, tt, k, dep)
    return out


# C2: fine colour follows the relief. Furrows, creases and pore pits hold more pigment and a thicker horny layer over
# less visible blood; crests are pinker (the judges' "crests and pores shift blood and melanin"). With s = clamp(-h /
# COUPLE_MM, 0, 1): melanin x (1 + COUPLE_MELANIN s), blood x (1 - COUPLE_BLOOD s). Art-directed, to be judged at C6
# against the reference photos.
COUPLE_MM = 0.1
COUPLE_MELANIN = 0.35
COUPLE_BLOOD = 0.25


def colour_coupling(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Melanin and blood multipliers at relief height ``h`` (mm, <= 0), the shading's read of the skin tiles."""
    s = np.clip(-np.asarray(h, np.float64) / COUPLE_MM, 0.0, 1.0)
    return 1.0 + COUPLE_MELANIN * s, 1.0 - COUPLE_BLOOD * s


CREASE_SLOPE = 1.5396  # max |d/dx (1 - x^2)^2| (at x = 1 / sqrt 3)


def crease_segments(bs):
    """The store's crease curves as segments: (a (s, 3), b (s, 3) local units, depth at a and b, half width at a and
    b (mm)); empty arrays when it has none."""
    c = getattr(bs, "recipe_creases", None)
    if not c or not len(c["points"]):
        z = np.zeros((0, 3))
        return z, z, np.zeros((0, 2)), np.zeros((0, 2))
    pts = np.asarray(c["points"], np.float64)
    dep = np.asarray(c["depth_mm"], np.float64)
    wid = np.asarray(c["width_mm"], np.float64)
    start = np.asarray(c["start"], np.int64)
    end = np.append(start[1:], len(pts))
    ia = np.concatenate([np.arange(s, e - 1) for s, e in zip(start, end, strict=True)]) if len(start) else \
        np.zeros(0, np.int64)
    ib = ia + 1
    return pts[ia], pts[ib], np.stack([dep[ia], dep[ib]], 1), np.stack([wid[ia], wid[ib]], 1)


def crease_lists(bs, mm_unit: float = 1e-3):
    """Per level-0 brick, the crease segments that can reach it: (first (n,), count (n,), segment indices) and the
    segments themselves (:func:`crease_segments`). A segment reaches every brick its box, grown by its half width,
    touches. Cached on the brick set (per ``mm_unit`` and the creases' contents)."""
    cache = bs.__dict__.setdefault("_crease_cache", {})
    cr = getattr(bs, "recipe_creases", None)  # keyed on the contents: a dict edited in place must not read stale
    digest = None if not cr else hash(b"".join(np.ascontiguousarray(cr[k]).tobytes() for k in sorted(cr)))
    key = (float(mm_unit), digest)
    if key not in cache:
        cache.clear()
        cache[key] = _crease_lists(bs, mm_unit)
    return cache[key]


def _crease_lists(bs, mm_unit: float):
    a, b, dep, wid = crease_segments(bs)
    lv = bs.levels[0]
    n = len(lv)
    first = np.zeros(n, np.int64)
    count = np.zeros(n, np.int64)
    if not len(a) or not n:
        return first, count, np.zeros(0, np.int64), (a, b, dep, wid)
    side = 8 * bs.cell_at(0)
    grow = wid.max(1) * mm_unit
    lo = np.floor((np.minimum(a, b) - grow[:, None] - bs.origin) / side).astype(np.int64)
    hi = np.floor((np.maximum(a, b) + grow[:, None] - bs.origin) / side).astype(np.int64)
    rows, segs = [], []
    for s in range(len(a)):
        g = np.stack(np.meshgrid(*[np.arange(lo[s, k], hi[s, k] + 1) for k in range(3)], indexing="ij"), -1)
        j = lv.find(g.reshape(-1, 3))
        j = j[j >= 0]
        rows.append(j)
        segs.append(np.full(len(j), s))
    rows = np.concatenate(rows)
    segs = np.concatenate(segs)
    o = np.lexsort((segs, rows))
    rows, segs = rows[o], segs[o]
    count = np.bincount(rows, minlength=n).astype(np.int64)
    first = (np.cumsum(count) - count).astype(np.int64)
    return first, count, segs.astype(np.int64), (a, b, dep, wid)


def h_creases(bs, p: np.ndarray, mm_unit: float = 1e-3, lists=None, fp_mm=0.0) -> np.ndarray:
    """Crease relief h (mm, <= 0) at store-local points: the deepest crease reaching each point's level-0 brick,
    each faded under the footprint ``fp_mm`` as a feature twice its half width."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    out = np.zeros(len(p))
    first, count, idx, (a, b, dep, wid) = lists if lists is not None else crease_lists(bs, mm_unit)
    if not len(idx):
        return out
    lv = bs.levels[0]
    row = lv.find(np.floor((p - bs.origin) / (8 * bs.cell_at(0))).astype(np.int64))
    ok = row >= 0
    pi = np.nonzero(ok)[0]
    k = count[row[ok]]
    if not k.sum():
        return out
    pp = np.repeat(pi, k)
    start = np.repeat(first[row[ok]], k)
    off = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    s = idx[start + off]
    ab = b[s] - a[s]
    t = np.clip(((p[pp] - a[s]) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0.0, 1.0)
    r = np.linalg.norm(p[pp] - a[s] - t[:, None] * ab, axis=1) / mm_unit
    D = dep[s, 0] + t * (dep[s, 1] - dep[s, 0])
    W = np.maximum(wid[s, 0] + t * (wid[s, 1] - wid[s, 0]), 1e-6)
    x = np.clip(r / W, 0.0, 1.0)
    h = -D * (1 - x * x) ** 2
    fp = np.broadcast_to(np.asarray(fp_mm, np.float64), (len(p),))[pp]
    if fp.max() > 0:
        h = h * fade(2.0 * W, fp)
    np.minimum.at(out, pp, h)
    return out


def read_recipe(bs, p: np.ndarray, n: np.ndarray) -> dict:
    """Physical recipe values at store-local points (the renderer's tile read; absent channels are 0)."""
    out = {}
    for name in CHANNELS:
        k = len(FT.RECIPE[name][1])
        if name in bs.channels and name in bs.levels[0].tiles:
            v = FT.read(bs, name, p, n)[:, :k]
            out[name] = np.nan_to_num(v)
        else:
            out[name] = np.zeros((len(p), k))
    return out


def fade(s, fp):
    """Amplitude kept of relief of feature size ``s`` (mm) under a pixel footprint ``fp`` (mm): all of it up to s / 2,
    none from 2 s (finer relief than the pixel would only alias; the renderer fades it, field.slang recipe_fade)."""
    return 1.0 - smoothstep(0.5 * np.asarray(s, np.float64), 2.0 * np.asarray(s, np.float64), fp)


def wrinkle_gain(lmin, lmax) -> np.ndarray:
    """(n, 2) dynamic wrinkle gains (creases, relief) for principal stretches ``lmin`` <= ``lmax`` of the skin."""
    c = np.maximum(1.0 - np.asarray(lmin, np.float64), 0.0)
    e = np.maximum(np.asarray(lmax, np.float64) - 1.0, 0.0)
    g = 1.0 + c[:, None] * np.asarray(WRINKLE_COMPRESS) - e[:, None] * np.asarray(WRINKLE_STRETCH)
    return np.clip(g, WRINKLE_MIN, WRINKLE_MAX)


def brick_corners(bs) -> np.ndarray:
    """(n, 8, 3) store-local corners of the level-0 bricks, x fastest (the order of the gains' trilinear read)."""
    lv = bs.levels[0]
    side = FT.BRICK * bs.cell_at(0)
    lo = bs.origin + lv.coord.astype(np.float64) * side
    k = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], np.float64)
    return lo[:, None, :] + k[None] * side


def gain_at(bs, corner_gain: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(n, 2) wrinkle gains at store-local points: trilinear in their level-0 brick's corner gains (rows, 8, 2);
    1 outside the level-0 bricks."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    lv = bs.levels[0]
    side = FT.BRICK * bs.cell_at(0)
    c = np.floor((p - bs.origin) / side).astype(np.int64)
    row = lv.find(c)
    out = np.ones((len(p), 2))
    ok = row >= 0
    if not ok.any():
        return out
    f = (p[ok] - bs.origin) / side - c[ok]
    g = np.asarray(corner_gain, np.float64)[row[ok]]  # (m, 8, 2)
    acc = np.zeros((ok.sum(), 2))
    for i in range(8):
        w = np.where(i & 1, f[:, 0], 1 - f[:, 0]) * np.where(i & 2, f[:, 1], 1 - f[:, 1]) * \
            np.where(i & 4, f[:, 2], 1 - f[:, 2])
        acc += w[:, None] * g[:, i]
    out[ok] = acc
    return out


def gained_bounds(bs, H: np.ndarray, L: np.ndarray, corner_gain: np.ndarray, mm_unit: float = 1e-3, parts=None):
    """Per-brick bounds (H mm, L) of the relief under C3 wrinkle gains (rows, 8, 2): the crease and microrelief
    terms' own bounds (``bounds(..., parts=True)``; default computed here) grow by the brick's (and its face
    neighbours') largest gain past 1, and each gain's change across the brick tilts its term by up to its depth x
    |grad g| more. Gains below 1 keep the rest bounds (still bounds)."""
    if parts is None:
        _H, _L, parts = bounds(bs, mm_unit, parts=True)
    g = np.asarray(corner_gain, np.float64)
    gmax = np.maximum(g.max(1), 1.0)  # (rows, 2)
    side_mm = FT.BRICK * bs.cell_at(0) / mm_unit
    grad = (g.max(1) - g.min(1)) * np.sqrt(3.0) / side_mm  # a trilinear gain's slope is at most this
    lv = bs.levels[0]
    gm, gr = gmax.copy(), grad.copy()
    for k in range(3):
        for s in (1, -1):
            e = np.zeros(3, np.int64)
            e[k] = s
            j = lv.find(lv.coord + e)
            ok = j >= 0
            gm[ok] = np.maximum(gm[ok], gmax[j[ok]])
            gr[ok] = np.maximum(gr[ok], grad[j[ok]])
    (crh, crl), (rlh, rll) = parts["creases"], parts["relief"]
    H2 = H + (gm[:, 0] - 1) * crh + (gm[:, 1] - 1) * rlh
    L2 = L + (gm[:, 0] - 1) * crl + (gm[:, 1] - 1) * rll + gr[:, 0] * crh + gr[:, 1] * rlh
    return H2, L2


def gain_cap(bs, room_mm: np.ndarray, mm_unit: float = 1e-3) -> np.ndarray:
    """(rows, 8) largest wrinkle gain at each level-0 brick corner that keeps the deepened relief inside the room
    under the surface (``room_mm`` per brick, mm; inf where unknown): 1 + (room - rest depth) / (crease + relief
    depth), in [1, WRINKLE_MAX]; a corner takes the smallest cap of the bricks that share it, so capped gains
    stay continuous across bricks. Both gains (creases, relief) are clipped to it, so the relief is at most the
    room deep wherever the rest relief fits."""
    H, _L, parts = bounds(bs, mm_unit, parts=True)
    part = parts["creases"][0] + parts["relief"][0]
    room = np.asarray(room_mm, np.float64)
    cap = np.where(part > 0, 1.0 + (room - H) / np.maximum(part, 1e-30), WRINKLE_MAX)
    cap = np.clip(np.nan_to_num(cap, nan=WRINKLE_MAX, posinf=WRINKLE_MAX), 1.0, WRINKLE_MAX)
    c = brick_corners(bs)
    if not len(c):
        return np.ones((0, 8))
    _u, inv = np.unique(np.round((c.reshape(-1, 3) - bs.origin) / (FT.BRICK * bs.cell_at(0))).astype(np.int64), axis=0,
                        return_inverse=True)
    inv = np.asarray(inv).ravel()
    lo = np.full(inv.max() + 1, WRINKLE_MAX)
    np.minimum.at(lo, inv, np.repeat(cap, 8))
    return lo[inv].reshape(len(c), 8)


def height(bs, p: np.ndarray, n: np.ndarray, mm_unit: float = 1e-3, parts: bool = False, fp_mm=0.0, gain=None):
    """h (mm, <= 0) at store-local points ``p`` (local units = scene units; ``mm_unit`` scene units per mm) with
    unit local normals ``n``, faded under a pixel footprint ``fp_mm``; with ``parts``, also each term. ``gain``
    (n, 2): C3 dynamic wrinkle gains (creases, relief) at the points (:func:`gain_at`); default 1."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    n = np.asarray(n, np.float64).reshape(-1, 3)
    v = read_recipe(bs, p, n)
    p_mm = p / mm_unit
    sing = getattr(bs, "recipe_singular", None)
    phi = ridge_phase(v["ridge_phase"][:, 0], p, sing)
    core = core_weight(p, sing, mm_unit)
    hr = h_ridge(v["ridge_depth"][:, 0], phi, core)
    crest = core * smoothstep(*CREST, 0.5 * (1 + np.cos(phi))) + (1.0 - core) * 0.5
    crest = np.where(v["ridge_depth"][:, 0] > 0.005, crest, 1.0)
    t, a = tension_axis(v["tension_dir"], FT.facing_of(n), n)
    hp = h_pores(p_mm, n, v["pores"][:, 0], v["pores"][:, 1], t, a) * crest
    hl = h_relief(p_mm, v["relief"][:, 0], v["relief"][:, 1], t, a)
    fp = np.broadcast_to(np.asarray(fp_mm, np.float64), (len(p),))
    if fp.max() > 0:
        hr = hr * fade(RIDGE_MM, fp)
        dens = v["pores"][:, 0]
        hp = hp * np.where(dens > 0.5, fade(10.0 / np.sqrt(np.maximum(dens, 1e-9)), fp), 1.0)
        hl = hl * fade(np.maximum(v["relief"][:, 1], 1e-3), fp)
    hc = h_creases(bs, p, mm_unit, fp_mm=fp)
    if gain is not None:
        g = np.asarray(gain, np.float64).reshape(-1, 2)
        hc = hc * g[:, 0]
        hl = hl * g[:, 1]
    h = hr + hp + hl + hc
    return (h, {"ridge": hr, "pores": hp, "relief": hl, "creases": hc}) if parts else h


def bounds(bs, mm_unit: float = 1e-3, parts: bool = False):
    """Per level-0 brick: depth bound H (mm) and slope bound L of the relief, from the brick's own tiles and its
    six face neighbours' (a filtered read reaches one texel into them), and the creases reaching it. With
    ``parts``, also {"relief": (H, L), "creases": (H, L)}: those two terms' own bounds (neighbours included), the
    ones C3's wrinkle gains scale (:func:`gained_bounds`)."""
    lv = bs.levels[0]
    n = len(lv)
    H = np.zeros(n)
    L = np.zeros(n)
    tiles = lv.facing is not None and any(c in lv.tiles for c in CHANNELS)
    if not tiles and not getattr(bs, "recipe_creases", None):
        z = (np.zeros(n), np.zeros(n))
        return (H, L, {"relief": z, "creases": z}) if parts else (H, L)
    brick_of_tile = np.repeat(np.arange(n), FT._POP[lv.facing.astype(np.int64)]) if tiles else None

    def tile_max(name, comp, fn=None):
        if not tiles or name not in lv.tiles or name not in bs.channels:
            return np.zeros(n)
        ch = bs.channels[name]
        tex = FT.texels(bs, name)[..., comp] * ch.scale[comp] + ch.offset[comp]
        vals = tex.max(1) if fn is None else fn(tex)
        out = np.zeros(n)
        np.maximum.at(out, brick_of_tile, vals)
        return out

    rd = tile_max("ridge_depth", 0)
    dens = tile_max("pores", 0)
    pr = np.where(dens > 0.5, 0.5 * tile_max("pores", 1), 0.0)
    rl = tile_max("relief", 0)
    own_h = rd + pr + rl
    # pits: their own profile, plus the crest weight they ride on (smoothstep slope 2.5 a radian of phase)
    crest_l = np.where(rd > 0.005, 2.5 * 2 * np.pi / PITCH_MIN_MM, 0.0)
    # furrows: their own profile, plus the blend between two octaves as the cell size changes across the tile
    rch = bs.channels.get("relief")
    r_rel = rch.r if rch is not None else 1
    texel_mm = FT.BRICK * bs.cell_at(0) / r_rel / mm_unit

    def octave_slope(tex):  # max |d log2(cell)| a mm between neighbouring texels (and to the next brick: x2)
        lg = np.log2(np.maximum(tex, RELIEF_BASE_MM) / RELIEF_BASE_MM).reshape(len(tex), r_rel, r_rel)
        d = np.zeros(len(tex))
        if r_rel > 1:
            d = np.maximum(np.abs(np.diff(lg, axis=1)).max((1, 2)), np.abs(np.diff(lg, axis=2)).max((1, 2)))
        return 2.0 * d / texel_mm

    rl_oct = tile_max("relief", 1, octave_slope)
    own_l = np.pi * 1.5 * rd / PITCH_MIN_MM + np.where(pr > 0, PORE_SLOPE + 0.2 + pr * crest_l, 0.0) + \
        np.where(rl > 0, 0.9 + rl * rl_oct, 0.0)
    sing = getattr(bs, "recipe_singular", None)
    if sing is not None and len(sing) and rd.any():  # minutia cores: the blend's slope on top of the ridge's
        side = FT.BRICK * bs.cell_at(0)
        lo = bs.origin + lv.coord.astype(np.float64) * side
        near = np.zeros(n, bool)
        for q in np.asarray(sing, np.float64)[:, :3]:
            gap = np.maximum(np.maximum(lo - q, q - (lo + side)), 0.0)
            near |= np.linalg.norm(gap, axis=1) < CORE_MM * mm_unit
        own_l = own_l + np.where(near, 1.6 * rd / CORE_MM, 0.0)
    rel_h, rel_l = rl.copy(), np.where(rl > 0, 0.9 + rl * rl_oct, 0.0)
    cr_h, cr_l = np.zeros(n), np.zeros(n)
    first, count, idx, (_a, _b, dep, wid) = crease_lists(bs, mm_unit)
    if len(idx):
        seg_h = dep.max(1)
        seg_l = CREASE_SLOPE * (dep / np.maximum(wid, 1e-6)).max(1)
        rows = np.repeat(np.arange(n), count)
        ch = np.zeros(n)
        cl = np.zeros(n)
        np.maximum.at(ch, rows, seg_h[idx])
        np.maximum.at(cl, rows, seg_l[idx])
        own_h = own_h + ch
        own_l = own_l + cl
        cr_h, cr_l = ch, cl
    H[:], L[:] = own_h, own_l
    terms = [H, L] + ([rel_h.copy(), rel_l.copy(), cr_h.copy(), cr_l.copy()] if parts else [])
    owns = [own_h, own_l] + ([rel_h, rel_l, cr_h, cr_l] if parts else [])
    for k in range(3):
        for s in (1, -1):
            e = np.zeros(3, np.int64)
            e[k] = s
            j = lv.find(lv.coord + e)
            ok = j >= 0
            for out, own in zip(terms, owns):
                out[ok] = np.maximum(out[ok], own[j[ok]])
    if parts:
        return H, L, {"relief": (terms[2], terms[3]), "creases": (terms[4], terms[5])}
    return H, L
