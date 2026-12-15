"""FR6 / C2: fine skin relief made at render time from detail-recipe channels (the CPU reference).

Skin detail finer than a brick cell (friction ridges ~0.45 mm apart and 0.05-0.12 mm deep, sweat pores 0.05-0.25 mm,
microrelief furrows 0.02-0.1 mm deep around 0.2-1 mm cells) is not stored as shape. A store holds low-rate *recipe*
tile channels (``field_tiles.RECIPE``) and the renderer displaces the surface where a ray meets it: the displaced
surface is ``d(p) - h(p) = 0`` with ``d`` the field's distance and ``h <= 0`` the relief height below. Everything is a
function of the rest position, so the detail never swims when the body is posed (FR9 maps posed rays to rest space).
The GPU (:mod:`orrunrender.field_gpu`) computes the same ``h``; this module is the reference it is tested against and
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

Bounds the renderer marches with (per brick, :func:`bounds`): H = max ridge depth + max pore radius + max relief
depth (mm), and a slope bound L = pi * 1.5 * ridge_depth / 0.3 mm + 1.6 (pores) + 0.9 (relief).

Hashes are 32-bit integer (murmur3's finaliser), identical in numpy and Warp.
"""

from __future__ import annotations

import numpy as np

from . import field_tiles as FT

CHANNELS = tuple(FT.RECIPE)
PITCH_MIN_MM = 0.3
CREST = (0.55, 0.85)
RIDGE_MM = 0.45  # nominal friction-ridge period, for the footprint fade
SEED_PORE = 0x9E3779B9
SEED_CELL = 0x85EBCA6B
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


def h_ridge(depth: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return -np.asarray(depth) * ((1.0 - np.cos(phi)) * 0.5) ** 1.5


def h_pores(p_mm: np.ndarray, n: np.ndarray, density: np.ndarray, size: np.ndarray) -> np.ndarray:
    out = np.zeros(len(p_mm))
    on = density > 0.5
    if not on.any():
        return out
    pm, nn = p_mm[on], n[on]
    S = 10.0 / np.sqrt(density[on])
    rho = 0.5 * size[on]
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
                x = np.clip(r / rho, 0.0, 1.0)
                pit = np.where((np.abs(dn) < 0.5 * S) & (r < rho), -rho * (1 - x * x) ** 2, 0.0)
                best = np.minimum(best, pit)
    out[on] = best
    return out


def tension_axis(tdir: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit direction of Langer's lines (in the facing's in-tile axes) and the anisotropy a, from the doubled-angle
    tile values (m, 2) read for facings ``f``."""
    a = np.minimum(np.linalg.norm(tdir, axis=1), 1.0)
    ang = 0.5 * np.arctan2(tdir[:, 1], tdir[:, 0])
    ax = np.array(FT.AXES)[np.asarray(f) // 2]
    v = np.zeros((len(a), 3))
    rr = np.arange(len(a))
    v[rr, ax[:, 0]] = np.cos(ang)
    v[rr, ax[:, 1]] = np.sin(ang)
    return v, a


def h_relief(p_mm: np.ndarray, depth: np.ndarray, cell: np.ndarray, t: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = np.zeros(len(p_mm))
    on = depth > 1e-5
    if not on.any():
        return out
    pm, C, tt, aa, dep = p_mm[on], np.maximum(cell[on], 1e-3), t[on], a[on], depth[on]
    k = 1.0 - 1.0 / (1.0 + aa) ** 2  # the metric: |v|^2 - k (v.t)^2
    q = pm / C[:, None]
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
    e = 0.5 * (f2 - f1) * C
    w = np.maximum(0.06 * C, dep)
    out[on] = -dep * np.exp(-(e / w) ** 2)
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
    none from 2 s (finer relief than the pixel would only alias; the renderer fades it, field_gpu.recipe_fade)."""
    return 1.0 - smoothstep(0.5 * np.asarray(s, np.float64), 2.0 * np.asarray(s, np.float64), fp)


def height(bs, p: np.ndarray, n: np.ndarray, mm_unit: float = 1e-3, parts: bool = False, fp_mm=0.0):
    """h (mm, <= 0) at store-local points ``p`` (local units = scene units; ``mm_unit`` scene units per mm) with
    unit local normals ``n``, faded under a pixel footprint ``fp_mm``; with ``parts``, also each term."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    n = np.asarray(n, np.float64).reshape(-1, 3)
    v = read_recipe(bs, p, n)
    p_mm = p / mm_unit
    phi = ridge_phase(v["ridge_phase"][:, 0], p, getattr(bs, "recipe_singular", None))
    hr = h_ridge(v["ridge_depth"][:, 0], phi)
    crest = np.where(v["ridge_depth"][:, 0] > 0.005, smoothstep(*CREST, 0.5 * (1 + np.cos(phi))), 1.0)
    hp = h_pores(p_mm, n, v["pores"][:, 0], v["pores"][:, 1]) * crest
    t, a = tension_axis(v["tension_dir"], FT.facing_of(n))
    hl = h_relief(p_mm, v["relief"][:, 0], v["relief"][:, 1], t, a)
    fp = np.broadcast_to(np.asarray(fp_mm, np.float64), (len(p),))
    if fp.max() > 0:
        hr = hr * fade(RIDGE_MM, fp)
        dens = v["pores"][:, 0]
        hp = hp * np.where(dens > 0.5, fade(10.0 / np.sqrt(np.maximum(dens, 1e-9)), fp), 1.0)
        hl = hl * fade(np.maximum(v["relief"][:, 1], 1e-3), fp)
    h = hr + hp + hl
    return (h, {"ridge": hr, "pores": hp, "relief": hl}) if parts else h


def bounds(bs) -> tuple[np.ndarray, np.ndarray]:
    """Per level-0 brick: depth bound H (mm) and slope bound L of the relief, from the brick's own tiles and its
    six face neighbours' (a filtered read reaches one texel into them)."""
    lv = bs.levels[0]
    n = len(lv)
    H = np.zeros(n)
    L = np.zeros(n)
    if lv.facing is None or not any(c in lv.tiles for c in CHANNELS):
        return H, L
    pop = FT._POP[lv.facing.astype(np.int64)]
    brick_of_tile = np.repeat(np.arange(n), pop)

    def tile_max(name, comp, fn=None):
        if name not in lv.tiles or name not in bs.channels:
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
    own_l = np.pi * 1.5 * rd / PITCH_MIN_MM + np.where(pr > 0, 1.6, 0.0) + np.where(rl > 0, 0.9, 0.0)
    H[:], L[:] = own_h, own_l
    for k in range(3):
        for s in (1, -1):
            e = np.zeros(3, np.int64)
            e[k] = s
            j = lv.find(lv.coord + e)
            ok = j >= 0
            H[ok] = np.maximum(H[ok], own_h[j[ok]])
            L[ok] = np.maximum(L[ok], own_l[j[ok]])
    return H, L
