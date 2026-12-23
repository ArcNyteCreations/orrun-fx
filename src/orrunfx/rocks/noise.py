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


def _corners(p):
    """The point's tetrahedron: per corner its lattice offset (i, j, k) and the vector to the point."""
    s = (p[:, 0] + p[:, 1] + p[:, 2]) * np.float32(1 / 3)
    q = np.floor(p + s[:, None])
    b = q.astype(np.int32)
    x0 = p - q + ((q[:, 0] + q[:, 1] + q[:, 2]) * np.float32(1 / 6))[:, None]
    xy, xz, yz = x0[:, 0] >= x0[:, 1], x0[:, 0] >= x0[:, 2], x0[:, 1] >= x0[:, 2]
    rx, ry, rz = xy.astype(np.int32) + xz, (~xy).astype(np.int32) + yz, (~xz).astype(np.int32) + (~yz)
    rank = np.stack([rx, ry, rz], 1)
    for n in range(4):
        o = (rank >= 3 - n).astype(np.int32) if n else np.zeros_like(rank)
        yield b + o, x0 - o.astype(np.float32) + np.float32(n / 6)


def _facets(p, seed: int) -> np.ndarray:
    s = (p[:, 0] + p[:, 1] + p[:, 2]) * np.float32(1 / 3)
    f = p + s[:, None]
    q = np.floor(f)
    f -= q
    b = q.astype(np.int32)
    order = np.argsort(-f, 1, kind="stable")
    fs = np.take_along_axis(f, order, 1)
    w = [1 - fs[:, 0], fs[:, 0] - fs[:, 1], fs[:, 1] - fs[:, 2], fs[:, 2]]
    out = np.zeros(len(p), np.float32)
    r = np.arange(len(p))
    for n in range(4):
        if n:
            b[r, order[:, n - 1]] += 1
        out += w[n] * unit3(b[:, 0], b[:, 1], b[:, 2], seed)
    return out * 2 - 1


def _smooth(p, seed: int) -> np.ndarray:
    out = np.zeros(len(p), np.float32)
    for c, x in _corners(p):
        a, b, d = x[:, 0], x[:, 1], x[:, 2]
        t = np.maximum(np.float32(0.5) - a * a - b * b - d * d, 0)
        t *= t
        g = _G[hash3(c[:, 0], c[:, 1], c[:, 2], seed) & np.uint32(15)]
        out += t * t * (g[:, 0] * a + g[:, 1] * b + g[:, 2] * d)
    return out * np.float32(76.0)


def _waves(p, waves: list, use_native: bool | None = None) -> np.ndarray:
    """The sum of ``waves`` [(1 / wavelength, shift, size of its flat-faced part, seed, size of its smooth part, seed)]."""
    p = np.asarray(p, np.float32)
    if native.wants("rock_waves", use_native):
        w = np.array([(v[0], v[1], v[2], v[4]) for v in waves], np.float32).reshape(-1, 4)
        add = np.array([(salt(v[3]), salt(v[5])) for v in waves], np.uint32).reshape(-1, 2)
        core = native._core
        assert core is not None
        return core.rock_waves(p, *(np.ascontiguousarray(w[:, k]) for k in range(4)), add)
    out = np.zeros(len(p), np.float32)
    for inv, shift, facet, s0, soft, s1 in waves:
        q = p * np.float32(inv) + np.float32(shift)
        if np.float32(facet) != 0:
            out += np.float32(facet) * _facets(q, s0)
        if np.float32(soft) != 0:
            out += np.float32(soft) * _smooth(q, s1)
    return out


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
