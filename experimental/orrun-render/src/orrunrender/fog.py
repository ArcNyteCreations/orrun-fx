"""Fog for the lighting system (Orrastra docs/plans/lighting.md, "Atmosphere"): even fog, height fog and patchy
fog in a box, as an FR6 volume (``volume.Volume``), so it goes through the same delta tracking and ratio-tracked
shadows as smoke. Light shafts ("god rays") and spot beams are what a lamp does in it: nothing is faked.

- Extinction sigma_t = 3.912 / visibility (Koschmieder: the distance where a black object's contrast falls to 2%).
- Single-scatter albedo = ``color`` (a Principled Volume with absorption colour black: sigma_s = color sigma_t,
  sigma_a = (1 - color) sigma_t), Henyey-Greenstein phase with ``anisotropy`` (fog droplets: about 0.7-0.85; a
  lower value keeps shafts visible from more angles).
- Height fog: sigma(z) = sigma_t * min(1, 2^(-(z - base) / height)), so it halves every ``height`` metres above
  ``base`` and stays even below it.
- Patchy fog: times a smooth 3D value-noise fBm (three octaves, mean about 1), mixed in by ``noise`` (0..1).

The grid is a voxel lattice over the box (trilinear between voxel centres), 64 voxels along the longest edge, or
128 with noise. ``meta["fog"]`` keeps the settings so the Cycles reference can rebuild the same fog from nodes.
"""

from __future__ import annotations

import math

import numpy as np

from .volume import Grid, Volume

KOSCHMIEDER = 3.912  # -ln(0.02)


def sigma_of_visibility(visibility: float) -> float:
    return KOSCHMIEDER / max(float(visibility), 1.0e-6)


def _hash3(i, j, k, seed: int) -> np.ndarray:
    h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def value_noise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth 3D value noise in [0, 1] at points ``p`` (..., 3) (unit lattice, quintic fade)."""
    f = np.floor(p)
    i = f.astype(np.int64)
    t = p - f
    t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    out = np.zeros(p.shape[:-1])
    for dx in (0, 1):
        wx = t[..., 0] if dx else 1.0 - t[..., 0]
        for dy in (0, 1):
            wy = t[..., 1] if dy else 1.0 - t[..., 1]
            for dz in (0, 1):
                wz = t[..., 2] if dz else 1.0 - t[..., 2]
                out += wx * wy * wz * _hash3(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def fbm(p: np.ndarray, seed: int = 0, octaves: int = 3) -> np.ndarray:
    """Fractal value noise with mean about 1 (each octave half the size and half the weight)."""
    out, amp, tot = np.zeros(p.shape[:-1]), 1.0, 0.0
    for o in range(octaves):
        out += amp * value_noise(p * (2.0**o), seed + 101 * o)
        tot += amp
        amp *= 0.5
    return out / tot * 2.0


def fog_density(points: np.ndarray, sigma: float, height: float = 0.0, base: float = 0.0, noise: float = 0.0,
                noise_scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Extinction (1/m) at world ``points`` (..., 3)."""
    d = np.full(points.shape[:-1], float(sigma))
    if height > 0.0:
        d *= np.minimum(1.0, np.exp2(-(points[..., 2] - base) / height))
    if noise > 0.0:
        n = fbm(points / max(noise_scale, 1.0e-6), seed)
        d *= (1.0 - noise) + noise * np.clip(n, 0.0, None) ** 2  # squared: clear gaps between the patches
    return d


def fog_volume(lo, hi, visibility: float, color=(0.9, 0.9, 0.9), anisotropy: float = 0.5, height: float = 0.0,
               base: float = 0.0, noise: float = 0.0, noise_scale: float = 1.0, seed: int = 0,
               emission=(0.0, 0.0, 0.0), voxels: int | None = None) -> Volume:
    """The fog in the box ``lo``..``hi`` (metres) as a Volume (see the module notes)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if not (hi > lo).all():
        raise ValueError("fog box: hi must be above lo on every axis")
    sigma = sigma_of_visibility(visibility)
    n_long = int(voxels or (128 if noise > 0.0 else 64))
    vs = float((hi - lo).max()) / n_long
    n = np.maximum(np.ceil((hi - lo) / vs).astype(int), 1)
    tiles_n = (n + 7) // 8
    origin = lo + 0.5 * vs  # voxel (0, 0, 0)'s centre
    ii = [np.arange(tn * 8) for tn in tiles_n]
    X, Y, Z = np.meshgrid(*[origin[a] + ii[a] * vs for a in range(3)], indexing="ij")
    dens = fog_density(np.stack([X, Y, Z], -1), sigma, height, base, noise, noise_scale, seed)
    inside = np.ones_like(dens, bool)
    for a, idx in enumerate(np.meshgrid(*ii, indexing="ij")):
        inside &= idx < n[a]
    dens = np.where(inside, dens, 0.0).astype(np.float32)
    tiles, blocks = [], []
    for tx in range(tiles_n[0]):
        for ty in range(tiles_n[1]):
            for tz in range(tiles_n[2]):
                b = dens[tx * 8:(tx + 1) * 8, ty * 8:(ty + 1) * 8, tz * 8:(tz + 1) * 8]
                if b.max() > 0.0:
                    tiles.append((tx, ty, tz))
                    blocks.append(b)
    grid = Grid(np.asarray(tiles, np.int64).reshape(-1, 3), np.asarray(blocks, np.float32).reshape(-1, 8, 8, 8), vs,
                tuple(float(x) for x in origin))
    g = float(np.clip(anisotropy, -0.95, 0.95))
    meta = {"fog": {"lo": lo.tolist(), "hi": hi.tolist(), "sigma": sigma, "color": [float(c) for c in color],
                    "anisotropy": g, "height": float(height), "base": float(base), "noise": float(noise),
                    "noise_scale": float(noise_scale), "seed": int(seed)}}
    if any(float(c) > 0 for c in emission):
        meta["fog"]["emission"] = [float(c) for c in emission]  # noted, not drawn: FR6 emits blackbody only
    return Volume(grid, density_scale=1.0, color=tuple(float(c) for c in color), absorption_color=(0.0, 0.0, 0.0),
                  anisotropy=g, name="fog", meta=meta)


def transmittance(lo, hi, visibility: float, a, b, height: float = 0.0, base: float = 0.0, steps: int = 512) -> float:
    """exp(-integral of sigma_t) along the segment a..b, clipped to the box (tests and the Cycles check)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (np.arange(steps) + 0.5) / steps
    p = a[None] + (b - a)[None] * t[:, None]
    inside = ((p >= np.asarray(lo)) & (p <= np.asarray(hi))).all(1)
    s = fog_density(p, sigma_of_visibility(visibility), height, base)
    return math.exp(-float((s * inside).sum()) * float(np.linalg.norm(b - a)) / steps)


__all__ = ["KOSCHMIEDER", "fbm", "fog_density", "fog_volume", "sigma_of_visibility", "transmittance", "value_noise"]
