# SPDX-License-Identifier: GPL-3.0-or-later
"""Seeded 2D noise for terrain: gradient noise, fBm, ridged fBm and domain warp.

Our own implementation (the octave, ridge and warp ideas are the usual ones FastNoiseLite also uses; no code
is copied). Every function is a pure function of (x, y, seed) built from IEEE-exact operations (``fmath``), so a
point gets the same bits in any tile. Coordinates are in metres; ``scale`` is the feature size in metres.
"""

from __future__ import annotations

import numpy as np

from .fmath import hash2, quintic

# 16 unit gradients (angles k * 22.5 deg); constants, so the same on every machine
_GX = np.array([np.cos(k * np.pi / 8.0) for k in range(16)], np.float64)
_GY = np.array([np.sin(k * np.pi / 8.0) for k in range(16)], np.float64)


def gradient(x, y, seed: int, salt: int = 0) -> np.ndarray:
    """Perlin-style gradient noise at lattice spacing 1, about in [-1, 1]."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    fx, fy = np.floor(x), np.floor(y)
    ix, iy = fx.astype(np.int64), fy.astype(np.int64)
    tx, ty = x - fx, y - fy

    def corner(dx, dy):
        g = (hash2(ix + dx, iy + dy, seed, salt) & np.uint64(15)).astype(np.int64)
        return _GX[g] * (tx - dx) + _GY[g] * (ty - dy)

    u, v = quintic(tx), quintic(ty)
    a = corner(0, 0)
    b = corner(1, 0)
    c = corner(0, 1)
    d = corner(1, 1)
    ab = a + (b - a) * u
    cd = c + (d - c) * u
    return (ab + (cd - ab) * v) * 1.4142135623730951


def fbm(x, y, seed: int, scale: float, octaves: int = 6, lacunarity: float = 2.0, gain: float = 0.5,
        salt: int = 0) -> np.ndarray:
    """Fractal sum of gradient noise, normalised to about [-1, 1]."""
    x = np.asarray(x, np.float64) / scale
    y = np.asarray(y, np.float64) / scale
    total = np.zeros(np.broadcast(x, y).shape)
    amp, norm, f = 1.0, 0.0, 1.0
    for o in range(int(octaves)):
        total = total + amp * gradient(x * f + o * 17.31, y * f - o * 9.73, seed, salt + o)
        norm += amp
        amp *= gain
        f *= lacunarity
    return total / norm


def ridged(x, y, seed: int, scale: float, octaves: int = 6, lacunarity: float = 2.0, gain: float = 0.5,
           salt: int = 0) -> np.ndarray:
    """Ridged multifractal in [0, 1]: sharp crests where the noise crosses zero, each octave weighted by the
    one before so ridges carry the detail."""
    x = np.asarray(x, np.float64) / scale
    y = np.asarray(y, np.float64) / scale
    total = np.zeros(np.broadcast(x, y).shape)
    weight = np.ones_like(total)
    amp, norm, f = 1.0, 0.0, 1.0
    for o in range(int(octaves)):
        n = 1.0 - np.abs(gradient(x * f + o * 17.31, y * f - o * 9.73, seed, salt + 101 + o))
        n = n * n * weight
        weight = np.clip(n * 2.0, 0.0, 1.0)
        total = total + amp * n
        norm += amp
        amp *= gain
        f *= lacunarity
    return total / norm


def warp(x, y, seed: int, scale: float, amount: float, salt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Domain warp: (x, y) moved by up to ``amount`` metres along two fBm fields of feature size ``scale``."""
    if amount == 0.0:
        return np.asarray(x, np.float64), np.asarray(y, np.float64)
    dx = fbm(x, y, seed, scale, 4, salt=salt + 501)
    dy = fbm(x + 5.2 * scale, y + 1.3 * scale, seed, scale, 4, salt=salt + 601)
    return np.asarray(x, np.float64) + amount * dx, np.asarray(y, np.float64) + amount * dy
