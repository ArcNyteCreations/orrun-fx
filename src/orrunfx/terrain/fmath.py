# SPDX-License-Identifier: GPL-3.0-or-later
"""Bit-stable maths for terrain: hashes, sin/cos/exp/log/atan2 and interpolation from + - * / floor sqrt only.

Every terrain layer finer than the macro grid is a pure function of world position. numpy's own transcendental
functions may take a SIMD path for some elements and a scalar path for others, so the same point could get a
different last bit in two tiles. These polynomials use only IEEE-exact operations (each result is correctly
rounded), so a point gets the same bits whatever array it is evaluated in, and a Slang port can match them.
Accuracy is about 1e-9 relative, far below anything a terrain shows.
"""

from __future__ import annotations

import numpy as np

TAU = 6.283185307179586
PI = 3.141592653589793
HALF_PI = 1.5707963267948966
_TAU_HI = 6.28318530717958623  # Cody-Waite split of 2 pi
_TAU_LO = 2.4492935982947064e-16
LN2 = 0.6931471805599453

_M32 = np.uint64(0xFFFFFFFF)


# -- hashing -------------------------------------------------------------------------------------
def hash2(ix, iy, seed: int, salt: int = 0) -> np.ndarray:
    """A 32-bit hash of integer lattice points (int arrays), as uint64 holding 32 bits."""
    with np.errstate(over="ignore"):
        x = np.asarray(ix, np.int64).astype(np.uint64) & _M32
        y = np.asarray(iy, np.int64).astype(np.uint64) & _M32
        h = (x * np.uint64(0x9E3779B1) + y * np.uint64(0x85EBCA77)
             + np.uint64((seed * 0xC2B2AE3D + salt * 0x27D4EB2F) & 0xFFFFFFFF)) & _M32
        h ^= h >> np.uint64(15)
        h = (h * np.uint64(0x2C1B3C6D)) & _M32
        h ^= h >> np.uint64(12)
        h = (h * np.uint64(0x297A2D39)) & _M32
        h ^= h >> np.uint64(15)
    return h


def unit(h: np.ndarray) -> np.ndarray:
    """Hash bits as a float in [0, 1)."""
    return h.astype(np.float64) * (1.0 / 4294967296.0)


def rehash(h: np.ndarray, salt: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = (h ^ np.uint64(salt * 0x9E3779B1 & 0xFFFFFFFF)) & _M32
        h = (h * np.uint64(0x85EBCA6B)) & _M32
        h ^= h >> np.uint64(13)
        h = (h * np.uint64(0xC2B2AE35)) & _M32
        h ^= h >> np.uint64(16)
    return h


# -- transcendental functions ---------------------------------------------------------------------
def fsin(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    k = np.floor(x * (1.0 / TAU) + 0.5)
    r = (x - k * _TAU_HI) - k * _TAU_LO  # in [-pi, pi]
    r = np.where(r > HALF_PI, PI - r, r)
    r = np.where(r < -HALF_PI, -PI - r, r)  # in [-pi/2, pi/2]
    r2 = r * r
    # Taylor to r^15: error < 1e-12 at pi/2
    p = -7.647163731819816e-13
    p = p * r2 + 1.6059043836821613e-10
    p = p * r2 - 2.505210838544172e-08
    p = p * r2 + 2.7557319223985893e-06
    p = p * r2 - 0.0001984126984126984
    p = p * r2 + 0.008333333333333333
    p = p * r2 - 0.16666666666666666
    return r + r * r2 * p


def fcos(x) -> np.ndarray:
    return fsin(np.asarray(x, np.float64) + HALF_PI)


def fexp(x) -> np.ndarray:
    """e**x for x in [-700, 700] (clamped)."""
    x = np.clip(np.asarray(x, np.float64), -700.0, 700.0)
    k = np.floor(x * (1.0 / LN2) + 0.5)
    r = x - k * 0.6931471803691238 - k * 1.9082149292705877e-10  # |r| <= ln2/2
    p = 1.0 / 479001600.0
    for c in (1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0,
              1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        p = p * r + c
    return np.ldexp(p, k.astype(np.int32))  # int32: numpy 1.x on Windows refuses int64 here


def flog(x) -> np.ndarray:
    """Natural log of positive x (0 or less gives -inf-like -745)."""
    x = np.asarray(x, np.float64)
    pos = x > 0
    m, e = np.frexp(np.where(pos, x, 1.0))  # x = m 2^e, m in [0.5, 1)
    small = m < 0.7071067811865476
    m = np.where(small, m * 2.0, m)
    e = np.where(small, e - 1, e).astype(np.float64)
    s = (m - 1.0) / (m + 1.0)  # |s| < 0.172
    s2 = s * s
    p = 1.0 / 21.0
    for c in (1.0 / 19.0, 1.0 / 17.0, 1.0 / 15.0, 1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0,
              1.0 / 3.0, 1.0):
        p = p * s2 + c
    out = 2.0 * s * p + e * LN2
    return np.where(pos, out, -745.0)


def fatan2(y, x) -> np.ndarray:
    """atan2 in (-pi, pi]."""
    y = np.asarray(y, np.float64)
    x = np.asarray(x, np.float64)
    ax, ay = np.abs(x), np.abs(y)
    hi = np.maximum(ax, ay)
    lo = np.minimum(ax, ay)
    z = np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 0.0)  # in [0, 1]
    big = z > 0.41421356237309503  # tan(pi/8)
    t = np.where(big, (z - 1.0) / (z + 1.0), z)  # |t| <= tan(pi/8)
    t2 = t * t
    p = 1.0 / 25.0  # atan t = t - t^3/3 + t^5/5 - ...
    for n in (23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        p = p * t2 + (1.0 / n if (n // 2) % 2 == 0 else -1.0 / n)
    a = t * p
    a = np.where(big, a + 0.7853981633974483, a)
    a = np.where(ay > ax, HALF_PI - a, a)
    a = np.where(x < 0, PI - a, a)
    return np.where(y < 0, -a, a)


# -- interpolation --------------------------------------------------------------------------------
def smoothstep(e0, e1, x) -> np.ndarray:
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quintic(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _cr(p0, p1, p2, p3, t):
    """Catmull-Rom between p1 and p2."""
    return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))


def bicubic(grid: np.ndarray, gx, gy) -> np.ndarray:
    """Catmull-Rom sample of ``grid[iy, ix]`` at fractional grid coordinates (clamped at the borders)."""
    n_y, n_x = grid.shape
    gx = np.clip(np.asarray(gx, np.float64), 0.0, n_x - 1.0)
    gy = np.clip(np.asarray(gy, np.float64), 0.0, n_y - 1.0)
    x0 = np.minimum(np.floor(gx), n_x - 2).astype(np.int64)
    y0 = np.minimum(np.floor(gy), n_y - 2).astype(np.int64)
    tx = gx - x0
    ty = gy - y0
    xs = [np.clip(x0 + d, 0, n_x - 1) for d in (-1, 0, 1, 2)]
    rows = []
    for d in (-1, 0, 1, 2):
        yy = np.clip(y0 + d, 0, n_y - 1)
        rows.append(_cr(grid[yy, xs[0]], grid[yy, xs[1]], grid[yy, xs[2]], grid[yy, xs[3]], tx))
    return _cr(rows[0], rows[1], rows[2], rows[3], ty)


def bilinear(grid: np.ndarray, gx, gy) -> np.ndarray:
    n_y, n_x = grid.shape
    gx = np.clip(np.asarray(gx, np.float64), 0.0, n_x - 1.0)
    gy = np.clip(np.asarray(gy, np.float64), 0.0, n_y - 1.0)
    x0 = np.minimum(np.floor(gx), n_x - 2).astype(np.int64)
    y0 = np.minimum(np.floor(gy), n_y - 2).astype(np.int64)
    tx = gx - x0
    ty = gy - y0
    a = grid[y0, x0] + (grid[y0, x0 + 1] - grid[y0, x0]) * tx
    b = grid[y0 + 1, x0] + (grid[y0 + 1, x0 + 1] - grid[y0 + 1, x0]) * tx
    return a + (b - a) * ty
