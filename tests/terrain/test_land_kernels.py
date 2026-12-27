# SPDX-License-Identifier: GPL-3.0-or-later
"""The terrain's compiled noise, grid reading and unpacking against plain Python written from their definitions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orrunfx.core import native
from orrunfx.terrain import fmath, noise

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))


def _simplex(x: float, y: float, seed: int, salt: int) -> float:
    """Gradient noise on triangles (Perlin 2001, Gustavson 2005), with 16 directions."""
    m = 0xFFFFFFFF
    add = ((seed & m) * 0xC2B2AE3D + (salt & m) * 0x27D4EB2F) & m
    F, G = (np.sqrt(3) - 1) / 2, (3 - np.sqrt(3)) / 6
    i, j = int(np.floor(x + (x + y) * F)), int(np.floor(y + (x + y) * F))
    a, b = x - (i - (i + j) * G), y - (j - (i + j) * G)
    total = 0.0
    for di, dj in ((0, 0), (1, 0) if a > b else (0, 1), (1, 1)):
        px, py = a - di + (di + dj) * G, b - dj + (di + dj) * G
        h = (((i + di) & m) * 0x9E3779B1 + ((j + dj) & m) * 0x85EBCA77 + add) & m
        for shift, times in ((15, 0x2C1B3C6D), (12, 0x297A2D39)):
            h = ((h ^ (h >> shift)) * times) & m
        way = ((h ^ (h >> 15)) & 15) * np.pi / 8
        total += max(0.5 - px * px - py * py, 0.0) ** 4 * (np.cos(way) * px + np.sin(way) * py)
    return 56.0 * total


def test_noise_is_the_sum_of_its_turned_octaves():
    x, y = np.random.default_rng(1).uniform(-3000, 3000, (2, 200))
    want = []
    for a, b in zip(x / 240.0 * 0.85, y / 240.0 * 0.85, strict=True):
        v = w = 0.0
        for o in range(4):
            v += 0.55**o * _simplex(a + 17.31 * o, b - 9.73 * o, 5, 7 + o)
            w += 0.55**o
            a, b = 2.1 * (0.8 * a - 0.6 * b), 2.1 * (0.6 * a + 0.8 * b)
        want.append(v / w)
    np.testing.assert_allclose(noise.fbm(x, y, 5, 240.0, 4, 2.1, 0.55, 7), want, atol=1e-9)


def test_noise_favours_no_direction():
    x, y = np.meshgrid(np.arange(600) * 5.0, np.arange(600) * 5.0)
    gy, gx = np.gradient(noise.fbm(x, y, 3, 300.0, 5))
    t = np.arctan2(gy, gx)
    assert max(abs(np.exp(1j * k * t).mean()) for k in (4, 6, 8)) < 0.03


def test_grids_are_read_as_catmull_rom_and_straight_lines():
    g = np.random.default_rng(2).random((9, 12))
    x, y = np.random.default_rng(3).uniform(-1, 12, (2, 300))
    M = 0.5 * np.array([[0, 2, 0, 0], [-1, 0, 1, 0], [2, -5, 4, -1], [-1, 3, -3, 1]])
    smooth, straight = fmath.layers([g, g], [True, False], x, y)
    for a, b, s, l in zip(np.clip(x, 0, 11), np.clip(y, 0, 8), smooth, straight, strict=True):
        i, j = min(int(a), 10), min(int(b), 7)
        u, v = a - i, b - j
        near = g[np.ix_(np.clip(np.arange(j - 1, j + 3), 0, 8), np.clip(np.arange(i - 1, i + 3), 0, 11))]
        assert abs((v ** np.arange(4) @ M) @ near @ (u ** np.arange(4) @ M) - s) < 1e-12
        assert abs(np.array([1 - v, v]) @ near[1:3, 1:3] @ np.array([1 - u, u]) - l) < 1e-12


def test_a_packed_block_unpacks_to_what_it_was():
    from native_cases import lzw, packed

    raw = packed()
    assert native.core("tiff_lzw").tiff_lzw(lzw(raw), len(raw)).tobytes() == raw
    broken = native.core("tiff_lzw").tiff_lzw(lzw(raw)[:5000][::-1], len(raw))  # a damaged file ends early, no crash
    assert len(broken) <= len(raw)
