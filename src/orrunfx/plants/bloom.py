# SPDX-License-Identifier: GPL-3.0-or-later
"""Flowers and fruit as small sheets, along +x from where they hang. ``part``: 0 petal, 1 stalk, 2 the middle, 3 fruit."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .leaf import Sheet, blade, joined, placed, stalk
from .species import Flower

GOLD = math.radians(137.507764)


def _ball(r: float, long_: float = 1.0, detail: int = 1, part: float = 3.0) -> Sheet:
    n, m = {0: (4, 2), 1: (6, 4), 2: (14, 9)}[detail]
    a, b = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.linspace(0, np.pi, m + 1))
    P = np.stack([(1 - np.cos(b)) * r * long_, np.sin(b) * np.cos(a) * r, np.sin(b) * np.sin(a) * r], -1).reshape(-1, 3)
    i = (np.arange(m)[:, None] * n + np.arange(n)[None]).ravel()
    j = (np.arange(m)[:, None] * n + (np.arange(n)[None] + 1) % n).ravel()
    T = np.concatenate([np.column_stack([i, i + n, j + n]), np.column_stack([i, j + n, j])])
    x, y, z = (P[T[:, k]] for k in range(3))
    T = T[np.linalg.norm(np.cross(y - x, z - x), axis=1) > 1e-16]
    at = np.column_stack([np.repeat(np.linspace(0, 1, m + 1), n), np.zeros(len(P)), np.ones(len(P))])
    return Sheet(P, T, at, np.full(len(P), part))


def _ring(one: Sheet, n: int, cup: float, r: float, x: float = 0.0, scale: float = 1.0, turn: float = 0.0) -> list[Sheet]:
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n + turn
        e = np.array([0.0, math.cos(a), math.sin(a)])
        c = math.radians(cup)
        d = e * math.cos(c) + np.array([math.sin(c), 0, 0])
        up = np.array([math.cos(c), 0, 0]) - e * math.sin(c)
        out.append(placed(one, e * r + [x, 0, 0], d, up, scale))
    return out


@lru_cache(maxsize=64)
def flower_sheet(F: Flower, detail: int) -> Sheet:
    r, n = F.size * 0.5, max(1, int(F.petals))
    parts = [stalk(F.size * 0.8, F.size * 0.02, min(detail, 1))]
    parts[0].P[:, 0] += 0.0
    kind = F.kind
    if kind in ("open", "star", "daisy"):
        out = {"open": "drop", "star": "spear", "daisy": "strap"}[kind]
        p = blade(out, F.wide, 0, 0.0, 0.0, 8.0, -12.0, 0.02, min(detail, 1 if kind == "daisy" else 2))
        for k in range(max(1, F.rows)):
            parts += _ring(p, n, F.cup + 14.0 * k, r * 0.08, 0.0, r * (1.0 - 0.14 * k), turn=k * np.pi / n)
        if kind == "daisy":  # florets of the disc, by Vogel's spiral
            m = {0: 1, 1: 18, 2: 120}[detail]
            i = np.arange(m)
            q = r * 0.30 * np.sqrt((i + 0.5) / m)
            b = _ball(r * (0.30 if m == 1 else 0.36 / math.sqrt(m)), 1.0 if m > 1 else 0.4, 0, 2.0)
            parts += [Sheet(b.P + [r * 0.06 * (1 - (q[k] / (r * 0.3)) ** 2), q[k] * math.cos(k * GOLD), q[k] * math.sin(k * GOLD)], b.T, b.at, b.part) for k in range(m)]
        else:
            parts.append(_ball(r * 0.13, 0.8, min(detail, 1), 2.0))
            if detail == 2:
                a = np.arange(10) * GOLD
                for t in a:
                    st = stalk(r * 0.42, r * 0.012, 1)
                    s2 = placed(Sheet(st.P + [r * 0.42, 0, 0], st.T, st.at, np.full(len(st.P), 2.0)), [0, 0, 0], [1, 0.55 * math.cos(t), 0.55 * math.sin(t)], [0, 0, 1], 1.0)
                    parts.append(s2)
    elif kind in ("bell", "lantern"):
        p = blade("ellipse" if kind == "lantern" else "drop", F.wide * 1.1, 0, 0.0, 0.0, 22.0, 95.0 if kind == "lantern" else -35.0, 0.0, min(detail, 2))
        parts += _ring(p, n, 80.0 if kind == "bell" else 25.0, r * 0.12, 0.0, F.size)
        if kind == "lantern":
            parts.append(_ball(r * 0.35, 1.3, min(detail, 1), 2.0))
    elif kind == "catkin":
        m = {0: 4, 1: 14, 2: 60}[detail]
        p = blade("scale", 0.9, 0, 0.0, 0.0, 10.0, 20.0, 0.0, min(detail, 1))
        for k in range(m):
            a, x = k * GOLD, F.size * (k + 0.5) / m
            w = F.size * 0.10 * math.sin(np.pi * (0.12 + 0.83 * (k + 0.5) / m)) ** 0.6
            e = np.array([0.4, math.cos(a), math.sin(a)])
            parts.append(placed(p, [x, 0, 0], e, [1, 0, 0], w * (2.4 if detail else 5.0)))
    elif kind == "plume":
        m = {0: 5, 1: 18, 2: 70}[detail]
        p = blade("spear", 0.16, 0, 0.0, 0.0, 0.0, 30.0, 0.0, 0)
        for k in range(m):
            a, x = k * GOLD, F.size * (k + 0.5) / m
            w = F.size * 0.42 * (1 - 0.75 * (k + 0.5) / m)
            parts.append(placed(p, [x, 0, 0], [0.8, 0.7 * math.cos(a), 0.7 * math.sin(a)], [1, 0, 0], w))
    s = joined(parts)
    s.part[: len(parts[0].P)] = 1.0
    return Sheet(s.P + [F.size * 0.8, 0, 0] if kind not in ("catkin", "plume") else s.P, s.T, s.at, s.part)


@lru_cache(maxsize=64)
def fruit_sheet(F: Flower, detail: int) -> Sheet:
    r, kind = F.fruit_size * 0.5, F.fruit
    st = stalk(r * 1.6, r * 0.09, min(detail, 1))
    if kind == "nut":  # an acorn: the nut in its cup
        cup = _ball(r * 0.62, 0.55, detail, 1.0)
        nut = _ball(r * 0.55, 1.7, detail)
        parts = [cup, Sheet(nut.P + [r * 0.18, 0, 0], nut.T, nut.at, nut.part)]
    elif kind == "cone":
        m = {0: 8, 1: 30, 2: 90}[detail]
        p = blade("scale", 1.0, 0, 0.0, 0.0, 12.0, 25.0, 0.0, min(detail, 1))
        parts = [_ball(r * 0.33, 2.9, min(detail, 1), 1.0)]
        for k in range(m):
            f = (k + 0.5) / m
            w = r * 0.75 * math.sin(np.pi * (0.16 + 0.80 * f)) ** 0.7
            a = k * GOLD
            parts.append(placed(p, [F.fruit_size * f * 0.95, 0, 0], [0.75, math.cos(a), math.sin(a)], [-1, 0.6 * math.cos(a), 0.6 * math.sin(a)], w * (1.0 if detail else 1.8)))
        for q in parts[1:]:
            q.part[:] = 3.0
    elif kind == "winged":
        p = blade("wedge", 0.32, 0, 0.0, 0.0, 0.0, 10.0, 0.0, min(detail, 1))
        parts = [placed(p, [0, 0, 0], [0.7, s, 0], [0, 0, 1], F.fruit_size) for s in (-0.8, 0.8)] + [_ball(r * 0.3, 1.0, min(detail, 1))]
        for q in parts:
            q.part[:] = 3.0
    elif kind == "pod":
        p = blade("strap", 0.16, 0, 0.0, 0.0, 28.0, 55.0, 0.0, min(detail, 2))
        parts = [Sheet(p.P * F.fruit_size, p.T, p.at, np.full(len(p.P), 3.0))]
    else:
        parts = [_ball(r, 1.35 if kind == "drop" else 0.95, detail)]
    out = joined([Sheet(st.P + [r * 1.6, 0, 0], st.T, st.at, st.part)] + [Sheet(q.P + [r * 1.6, 0, 0], q.T, q.at, q.part) for q in parts])
    return out
