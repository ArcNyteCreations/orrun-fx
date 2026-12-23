# SPDX-License-Identifier: GPL-3.0-or-later
"""Icons for windows in the scene (docs/WINDOWS.md), drawn here as areas in a unit square: (0, 0) bottom left, y up."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

K = 1000.0  # (areas are cleaned up in thousandths, as letters are)


def _M():
    import manifold3d as M

    return M


def poly(*pts):
    P = np.asarray(pts, float) * K
    x, y = P.T
    if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0:
        P = P[::-1]
    return _M().CrossSection([P])


def disc(x, y, r, n=48):
    a = 2 * np.pi * np.arange(n) / n
    return poly(*np.c_[x + r * np.cos(a), y + r * np.sin(a)])


def box(x0, y0, x1, y1):
    return poly((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def bar(a, b, w):
    """A straight stroke from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a) * 0.5 * w
    n = np.array([-t[1], t[0]])
    return poly(a + n, b + n, b - n, a - n)


def bez(*c, n=14):
    """Points of one cubic bend, without the last."""
    t = np.arange(n)[:, None] / n
    p = np.asarray(c, float)
    return (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t**2 * (1 - t) * p[2] + t**3 * p[3]


def _both(half):
    """A shape from its right half, listed from the top middle to the bottom middle."""
    h = np.asarray(half, float)
    left = h[::-1].copy()
    left[:, 0] = 1.0 - left[:, 0]
    return poly(*h, *left[1:-1])


def _round(c, r):
    J = _M().JoinType.Round
    return c.offset(-r * K, J, quality=32).offset(r * K, J, quality=32)


def _heart():
    return _both([*bez((0.5, 0.74), (0.58, 0.95), (0.95, 0.95), (0.95, 0.62)), *bez((0.95, 0.62), (0.95, 0.4), (0.7, 0.24), (0.5, 0.06)), (0.5, 0.06)])


def _drop():
    return _both([*bez((0.5, 0.97), (0.55, 0.78), (0.82, 0.6), (0.82, 0.35)), *bez((0.82, 0.35), (0.82, 0.15), (0.67, 0.04), (0.5, 0.04)), (0.5, 0.04)])


def _star(n=5, r=0.5, q=0.4, c=(0.5, 0.48)):
    a = 0.5 * np.pi + np.pi * np.arange(2 * n) / n
    s = np.where(np.arange(2 * n) % 2 == 0, r, r * q)
    return poly(*np.c_[c[0] + s * np.cos(a), c[1] + s * np.sin(a)])


def _turned(c, deg, x=0.5, y=0.5):
    return c.translate((-x * K, -y * K)).rotate(deg).translate((x * K, y * K))


def _sword():
    blade = poly((0.44, 0.3), (0.56, 0.3), (0.56, 0.93), (0.5, 1.04), (0.44, 0.93)) - box(0.492, 0.34, 0.508, 0.88)
    return _turned(blade + box(0.3, 0.22, 0.7, 0.285) + box(0.465, 0.02, 0.535, 0.22) + disc(0.5, 0.0, 0.055), -45)


def _shield():
    out = _both([(0.5, 0.97), *bez((0.5, 0.97), (0.62, 0.88), (0.78, 0.84), (0.9, 0.84)), *bez((0.9, 0.84), (0.92, 0.5), (0.82, 0.18), (0.5, 0.03)), (0.5, 0.03)])
    inner = out.offset(-0.1 * K, _M().JoinType.Miter)
    return (out - inner) + (inner.offset(-0.05 * K, _M().JoinType.Miter) ^ box(0.5, 0, 1, 1))


def _skull():
    top = disc(0.5, 0.6, 0.38) + _round(box(0.28, 0.1, 0.72, 0.45), 0.05)
    eyes = disc(0.355, 0.52, 0.105) + disc(0.645, 0.52, 0.105)
    teeth = box(0.41, 0.08, 0.435, 0.24) + box(0.565, 0.08, 0.59, 0.24) + box(0.487, 0.08, 0.513, 0.24)
    return top - eyes - poly((0.5, 0.42), (0.455, 0.32), (0.545, 0.32)) - teeth


def _gem():
    out = poly((0.27, 0.86), (0.73, 0.86), (0.97, 0.6), (0.5, 0.06), (0.03, 0.6))
    lines = bar((0.03, 0.6), (0.97, 0.6), 0.035) + bar((0.33, 0.6), (0.5, 0.06), 0.03) + bar((0.67, 0.6), (0.5, 0.06), 0.03)
    return out - lines - bar((0.33, 0.6), (0.42, 0.88), 0.03) - bar((0.67, 0.6), (0.58, 0.88), 0.03)


def _coin():
    return (disc(0.5, 0.5, 0.46) - disc(0.5, 0.5, 0.39)) + disc(0.5, 0.5, 0.33) - _star(4, 0.22, 0.35, (0.5, 0.5))


def _key():
    head = disc(0.27, 0.5, 0.23) - disc(0.27, 0.5, 0.12)
    return _turned(head + box(0.48, 0.455, 0.98, 0.545) + box(0.75, 0.3, 0.82, 0.46) + box(0.88, 0.33, 0.95, 0.46), 45)


def _lock():
    bow = (disc(0.5, 0.6, 0.27) - disc(0.5, 0.6, 0.17)) ^ box(0, 0.6, 1, 1)
    legs = box(0.23, 0.45, 0.33, 0.6) + box(0.67, 0.45, 0.77, 0.6)
    return bow + legs + _round(box(0.13, 0.06, 0.87, 0.52), 0.05) - disc(0.5, 0.32, 0.07) - box(0.47, 0.16, 0.53, 0.32)


def _tick():
    return poly((0.03, 0.5), (0.13, 0.6), (0.38, 0.34), (0.87, 0.86), (0.97, 0.76), (0.38, 0.13))


def _cross():
    return bar((0.14, 0.14), (0.86, 0.86), 0.14) + bar((0.14, 0.86), (0.86, 0.14), 0.14)


def _mark(down=False):
    s = poly((0.435, 0.66), (0.565, 0.66), (0.54, 0.36), (0.46, 0.36)) + disc(0.5, 0.25, 0.065)
    return _turned(s, 180, 0.5, 0.42) if down else s


def _warning():
    out = _round(poly((0.5, 1.0), (1.02, 0.07), (-0.02, 0.07)), 0.05)
    return out - _mark()


def _info():
    return disc(0.5, 0.5, 0.46) - (box(0.44, 0.22, 0.56, 0.58) + disc(0.5, 0.72, 0.07))


def _question():
    a = np.linspace(np.deg2rad(170), np.deg2rad(-65), 24)
    o = np.c_[0.5 + 0.2 * np.cos(a), 0.62 + 0.2 * np.sin(a)]
    i = np.c_[0.5 + 0.1 * np.cos(a), 0.62 + 0.1 * np.sin(a)]
    return disc(0.5, 0.5, 0.46) - (poly(*o, *i[::-1]) + box(0.45, 0.33, 0.55, 0.5) + disc(0.5, 0.22, 0.062))


def _up():
    return poly((0.5, 0.95), (0.92, 0.5), (0.66, 0.5), (0.66, 0.06), (0.34, 0.06), (0.34, 0.5), (0.08, 0.5))


def _arrow():
    return box(0.06, 0.45, 0.7, 0.55) + poly((0.95, 0.5), (0.62, 0.74), (0.62, 0.26))


def _plus():
    return box(0.43, 0.12, 0.57, 0.88) + box(0.12, 0.43, 0.88, 0.57)


def _book():
    page = poly((0.53, 0.8), *bez((0.53, 0.8), (0.65, 0.9), (0.82, 0.9), (0.97, 0.84)), (0.97, 0.84), (0.97, 0.2), *bez((0.97, 0.2), (0.82, 0.26), (0.65, 0.25), (0.53, 0.14)), (0.53, 0.14))
    lines = bar((0.61, 0.7), (0.89, 0.73), 0.035) + bar((0.61, 0.56), (0.89, 0.59), 0.035) + bar((0.61, 0.42), (0.89, 0.45), 0.035)
    page = page - lines
    return page + page.mirror((1.0, 0.0)).translate((K, 0.0))


def _eye():
    lid = poly(*bez((0.02, 0.5), (0.25, 0.86), (0.75, 0.86), (0.98, 0.5)), *bez((0.98, 0.5), (0.75, 0.14), (0.25, 0.14), (0.02, 0.5)))
    return lid - disc(0.5, 0.5, 0.215) + (disc(0.5, 0.5, 0.15) - disc(0.56, 0.56, 0.05))


def _hourglass():
    glass = poly((0.2, 0.88), (0.8, 0.88), (0.55, 0.5), (0.8, 0.12), (0.2, 0.12), (0.45, 0.5))
    hole = glass.offset(-0.055 * K, _M().JoinType.Miter)
    sand = hole ^ (box(0, 0.12, 1, 0.3) + box(0, 0.5, 1, 0.72))
    return glass - hole + sand.offset(-0.012 * K) + box(0.12, 0.88, 0.88, 0.97) + box(0.12, 0.03, 0.88, 0.12)


def _crown():
    c = poly((0.12, 0.26), (0.05, 0.75), (0.3, 0.5), (0.5, 0.88), (0.7, 0.5), (0.95, 0.75), (0.88, 0.26))
    return c + box(0.12, 0.1, 0.88, 0.2) + disc(0.05, 0.78, 0.05) + disc(0.5, 0.91, 0.055) + disc(0.95, 0.78, 0.05)


def _potion():
    glass = disc(0.5, 0.36, 0.33) + box(0.4, 0.6, 0.6, 0.86) + box(0.33, 0.84, 0.67, 0.93)
    room = (disc(0.5, 0.36, 0.265) + box(0.455, 0.6, 0.545, 0.8)) - (disc(0.5, 0.36, 0.225) ^ box(0, 0, 1, 0.42))
    return glass - room + disc(0.58, 0.52, 0.035)


def _flame():
    out = poly(*bez((0.55, 1.0), (0.6, 0.78), (0.88, 0.62), (0.85, 0.33)), *bez((0.85, 0.33), (0.83, 0.12), (0.66, 0.02), (0.5, 0.02)),
               *bez((0.5, 0.02), (0.3, 0.02), (0.15, 0.15), (0.15, 0.36)), *bez((0.15, 0.36), (0.15, 0.52), (0.25, 0.6), (0.29, 0.72)),
               *bez((0.29, 0.72), (0.36, 0.66), (0.39, 0.6), (0.4, 0.54)), *bez((0.4, 0.54), (0.5, 0.65), (0.57, 0.8), (0.55, 1.0)))
    core = poly(*bez((0.52, 0.44), (0.56, 0.36), (0.66, 0.3), (0.65, 0.2)), *bez((0.65, 0.2), (0.64, 0.12), (0.57, 0.08), (0.5, 0.08)),
                *bez((0.5, 0.08), (0.42, 0.08), (0.35, 0.13), (0.35, 0.22)), *bez((0.35, 0.22), (0.35, 0.32), (0.48, 0.34), (0.52, 0.44)))
    return out - core


DRAWN = {
    "heart": _heart, "drop": _drop, "bolt": lambda: poly((0.6, 1.0), (0.16, 0.46), (0.46, 0.46), (0.36, 0.0), (0.84, 0.58), (0.52, 0.58)),
    "flame": _flame, "star": _star, "sword": _sword, "shield": _shield, "skull": _skull, "gem": _gem, "coin": _coin, "potion": _potion,
    "book": _book, "eye": _eye, "crown": _crown, "key": _key, "lock": _lock, "hourglass": _hourglass, "check": _tick, "cross": _cross,
    "plus": _plus, "warning": _warning, "info": _info, "question": _question, "up": _up, "arrow": _arrow,
    "dot": lambda: disc(0.5, 0.5, 0.2), "diamond": lambda: poly((0.5, 0.92), (0.82, 0.5), (0.5, 0.08), (0.18, 0.5)),
}  # fmt: skip
ICONS = tuple(DRAWN)


@lru_cache(maxsize=None)
def area(name: str):
    """An icon as a clean area in thousandths."""
    return DRAWN[name]().simplify(0.01)
