# SPDX-License-Identifier: GPL-3.0-or-later
"""Spores, pollen, seeds and lights that drift off plants (docs/PLANTS.md "Drifting spores").

Nothing is simulated: where a mote is follows from its number and the time alone, so any frame can be made by itself, in any
order and on any machine. Each lives for a while, leaves from a new place every time, rises (or falls), goes with the wind and
wanders in slow eddies that are the same for motes side by side."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import instances as I
from ..core.geometry import Geometry
from ..terrain.fmath import hash2, unit


@dataclass(frozen=True)
class Drift:
    life: float = 8.0  # s
    rise: float = 0.15  # m/s up; below 0 it falls
    wander: float = 0.5  # m it strays from its way
    eddy: float = 1.5  # m, size of the eddies
    wind: float = 0.3  # m/s
    way: float = 0.0  # degrees from +x the wind blows to
    size: float = 0.006  # m across
    vary: float = 0.5  # how much sizes differ


def _r(i: np.ndarray, k: np.ndarray, seed: int, what: int) -> np.ndarray:
    return unit(hash2(i, k, seed, what))


def _starts(g: Geometry, i, k, seed: int, high: float) -> np.ndarray:
    """A place on what is wired in, for each mote and each of its lives. Copies: somewhere in the box round one of them."""
    m = np.asarray(I.is_copy(g), bool)
    a, b, c = _r(i, k, seed, 11), _r(i, k, seed, 12), _r(i, k, seed, 13)
    if m.any():
        lo, hi = I.bounds(g)
        size = np.maximum(hi - lo, 0.0)
        big = np.cumsum(np.maximum(size[:, 0] * size[:, 1], 1e-9))  # wide plants let go of more
        j = np.minimum(np.searchsorted(big, _r(i, k, seed, 14) * big[-1]), len(big) - 1)
        turn, out = 2 * np.pi * a, 0.5 * np.sqrt(b)  # round, as crowns are
        q = np.stack([0.5 + out * np.cos(turn), 0.5 + out * np.sin(turn), high + (1.0 - high) * c], 1)
        return lo[j] + size[j] * q
    P = np.asarray(g.P, float)
    P = P[P[:, 2] >= P[:, 2].min() + high * np.ptp(P[:, 2]) - 1e-9]
    return P[np.minimum((a * len(P)).astype(int), len(P) - 1)]


def _eddies(P: np.ndarray, t: np.ndarray, size: float, seed: int) -> np.ndarray:
    """A slow flow without sources or sinks (each part turns round an axis of its own), each axis within -1..1."""
    out = np.zeros_like(P)
    for n in range(4):
        h = 2 * np.pi * unit(hash2(np.arange(4), n, seed, 77))
        w = (0.6 + 0.45 * n) * 2 * np.pi / max(size, 1e-6)
        q = P * w / 2.0
        s = t * (0.35 + 0.15 * n)
        out += np.stack([np.sin(q[:, 1] + s + h[0]) + np.cos(q[:, 2] - s + h[1]), np.sin(q[:, 2] + s + h[1]) + np.cos(q[:, 0] - s + h[2]),
                         np.sin(q[:, 0] + s + h[2]) + np.cos(q[:, 1] - s + h[0])], 1) / (1.0 + n)  # fmt: skip
    return out / (2.0 * (1 + 1 / 2 + 1 / 3 + 1 / 4))


def drift(g: Geometry, n: int, d: Drift, t: float, seed: int = 1, high: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(places, sizes, fade 0..1) of ``n`` motes at a time in seconds."""
    if n <= 0 or not g.count("point"):
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    i = np.arange(n)
    life = max(d.life, 1e-3) * (0.6 + 0.8 * _r(i, 0 * i, seed, 1))
    turns = t / life + _r(i, 0 * i, seed, 2)
    k = np.floor(turns).astype(np.int64)
    share = turns - k
    old = share * life
    P0 = _starts(g, i, k, seed, high)
    a = np.radians(d.way)
    go = np.array([d.wind * np.cos(a), d.wind * np.sin(a), d.rise])
    each = 0.6 + 0.8 * _r(i, k, seed, 3)
    way = P0 + old[:, None] * go * each[:, None]
    away = d.wander * np.minimum(old / (0.35 * life), 1.0)[:, None]  # it starts on the plant and strays as it goes
    P = way + away * _eddies(way, np.full(n, t), d.eddy, seed)
    fade = np.clip(share / 0.15, 0, 1) * np.clip((1.0 - share) / 0.3, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    size = d.size * np.exp(d.vary * (2.0 * _r(i, k, seed, 4) - 1.0))
    return P, size, fade


def speck() -> Geometry:
    """A ball 1 m across, coarse because motes are millimetres wide."""
    from .bloom import _ball

    q = _ball(0.5)
    return Geometry.from_polys(q.P, np.asarray(q.T, np.int64))


def _tumble(n: int, t: float, seed: int, turns: float) -> np.ndarray:
    """(n, 3, 3) turns, each about an axis of its own, ``turns`` a second."""
    i = np.arange(n)
    z, a = 2 * _r(i, 0 * i, seed, 21) - 1, 2 * np.pi * _r(i, 0 * i, seed, 22)
    r = np.sqrt(np.maximum(1 - z * z, 0))
    x, y = r * np.cos(a), r * np.sin(a)
    w = 2 * np.pi * (_r(i, 0 * i, seed, 23) + turns * t * (0.5 + _r(i, 0 * i, seed, 24)))
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -z, y, z, -x, -y, x
    return np.eye(3) + np.sin(w)[:, None, None] * K + (1 - np.cos(w))[:, None, None] * (K @ K)


def motes(g: Geometry, thing: Geometry, n: int, d: Drift, t: float, seed: int = 1, high: float = 0.3, tumble: float = 0.0) -> Geometry:
    """The motes as copies of ``thing``, each ``d.size`` across at its widest and carrying its own ``fade``."""
    P, size, fade = drift(g, n, d, t, seed, high)
    out = Geometry.from_points(P)
    out.set_attrib("point", "fade", fade, type="float")
    if not len(P):
        return out
    lo, hi = I.bounds(thing)
    wide = max(float((hi.max(0) - lo.min(0)).max()), 1e-9)
    grown = size / wide * (0.25 + 0.75 * fade)
    return I.make(out, (thing,), np.zeros(len(P), int), _tumble(len(P), t, seed, tumble) * grown[:, None, None])
