# SPDX-License-Identifier: GPL-3.0-or-later
"""Seeded 2D noise for terrain: gradient noise, fBm, ridged fBm and domain warp.

Our own implementation (the octave, ridge and warp ideas are the usual ones FastNoiseLite also uses; no code
is copied). Every function is a pure function of (x, y, seed) built from IEEE-exact operations (``fmath``), so a
point gets the same bits in any tile. Coordinates are in metres; ``scale`` is the feature size in metres.
"""

from __future__ import annotations

import numpy as np

from ..core import native


def _octaves(x, y, seed: int, scale: float, octaves: int, lacunarity: float, gain: float, salt: int, ridged: bool) -> np.ndarray:
    x, y = np.broadcast_arrays(np.asarray(x, np.float64) / scale, np.asarray(y, np.float64) / scale)
    out = native.core("land_noise").land_noise(np.ascontiguousarray(x).ravel(), np.ascontiguousarray(y).ravel(), int(seed), int(octaves),
                                               float(lacunarity), float(gain), int(salt), ridged)
    return out.reshape(x.shape)


def gradient(x, y, seed: int, salt: int = 0) -> np.ndarray:
    """Gradient noise with features about 1 apart, a spread of 0.3 about 0."""
    return _octaves(x, y, seed, 1.0, 1, 2.0, 0.5, salt, False)


def fbm(x, y, seed: int, scale: float, octaves: int = 6, lacunarity: float = 2.0, gain: float = 0.5,
        salt: int = 0) -> np.ndarray:
    """Fractal sum of gradient noise, normalised to about [-1, 1]."""
    return _octaves(x, y, seed, scale, octaves, lacunarity, gain, salt, False)


def ridged(x, y, seed: int, scale: float, octaves: int = 6, lacunarity: float = 2.0, gain: float = 0.5,
           salt: int = 0) -> np.ndarray:
    """Ridged multifractal in [0, 1]: sharp crests where the noise crosses zero, each octave weighted by the
    one before so ridges carry the detail."""
    return _octaves(x, y, seed, scale, octaves, lacunarity, gain, salt, True)


def warp(x, y, seed: int, scale: float, amount: float, salt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Domain warp: (x, y) moved by up to ``amount`` metres along two fBm fields of feature size ``scale``."""
    if amount == 0.0:
        return np.asarray(x, np.float64), np.asarray(y, np.float64)
    dx = fbm(x, y, seed, scale, 4, salt=salt + 501)
    dy = fbm(x + 5.2 * scale, y + 1.3 * scale, seed, scale, 4, salt=salt + 601)
    return np.asarray(x, np.float64) + amount * dx, np.asarray(y, np.float64) + amount * dy
