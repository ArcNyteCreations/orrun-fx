# SPDX-License-Identifier: GPL-3.0-or-later
"""3D noise for rock: on the tetrahedra of a skewed cube lattice (4 corners a point), either flat between the corners
(``facets``: broken faces) or smooth (``smooth``: worn faces), and sums of either whose size falls with the wavelength
as measured rock surfaces do (a self-affine surface, ``rough``)."""

from __future__ import annotations

import numpy as np

from ..core import native

_G = np.array([(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
               (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1), (1, 1, 0), (-1, 1, 0), (0, -1, 1), (0, -1, -1)], np.float32)


def salt(seed: int) -> int:
    """What a seed adds to :func:`hash3`."""
    return int(seed) * 0x27D4EB2F & 0xFFFFFFFF


def hash3(i, j, k, seed: int) -> np.ndarray:
    """A 32-bit hash of integer lattice points."""
    with np.errstate(over="ignore"):
        h = (np.asarray(i, np.int32).astype(np.uint32) * np.uint32(0x9E3779B1)
             ^ np.asarray(j, np.int32).astype(np.uint32) * np.uint32(0x85EBCA77)
             ^ np.asarray(k, np.int32).astype(np.uint32) * np.uint32(0xC2B2AE3D))
        h = h + np.uint32(salt(seed))
        h ^= h >> np.uint32(15)  # in place: no copies
        h *= np.uint32(0x2C1B3C6D)
        h ^= h >> np.uint32(12)
        h *= np.uint32(0x297A2D39)
        h ^= h >> np.uint32(15)
    return h


def unit3(i, j, k, seed: int) -> np.ndarray:
    return hash3(i, j, k, seed).astype(np.float32) * np.float32(1 / 4294967296)


def _waves(p, waves: list) -> np.ndarray:
    """The sum of ``waves`` [(1 / wavelength, shift, size of its flat-faced part, seed, size of its smooth part, seed)]."""
    p = np.asarray(p, np.float32)
    w = np.array([(v[0], v[1], v[2], v[4]) for v in waves], np.float32).reshape(-1, 4)
    add = np.array([(salt(v[3]), salt(v[5])) for v in waves], np.uint32).reshape(-1, 2)
    return native.core("rock_waves").rock_waves(p, *(np.ascontiguousarray(w[:, k]) for k in range(4)), add)


def facets(p, seed: int) -> np.ndarray:
    """Values in [-1, 1] at the lattice corners, flat between them: planes that meet at edges."""
    return _waves(p, [(1.0, 0.0, 1.0, int(seed), 0.0, 0)])


def smooth(p, seed: int) -> np.ndarray:
    """Simplex gradient noise, about in [-1, 1]."""
    return _waves(p, [(1.0, 0.0, 0.0, 0, 1.0, int(seed))])


def octaves(seed: int, top: float, bottom: float, hurst: float, facet: float) -> list:
    """:func:`rough`'s waves, for :func:`_waves`."""
    waves, lam, o = [], float(top), 0
    while lam > bottom:
        a = (lam / top) ** hurst * min(lam / bottom - 1, 1.0)
        waves.append((1 / lam, 17.17 * o, a * facet, int(seed) + 31 * o, a * (1 - facet) * 0.8, int(seed) + 31 * o + 7))
        lam *= 0.5
        o += 1
    return waves


def rough(p, seed: int, top: float, bottom: float, hurst: float, facet: float) -> np.ndarray:
    """A self-affine sum over wavelengths ``top`` down to ``bottom`` (metres): the wave of length l has size
    (l / top)^hurst. ``facet`` 0..1 mixes flat-faced and smooth waves. The two shortest octaves fade in."""
    return _waves(p, octaves(seed, top, bottom, hurst, facet))
