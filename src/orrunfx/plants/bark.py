# SPDX-License-Identifier: GPL-3.0-or-later
"""Bark as one set of values: read by the look on thin wood, and baked into shape and colour on thick wood (wood.py), so the
two meet without a seam. All of it follows ``wood``: (metres along the branch, turns round it, its radius)."""

from __future__ import annotations

from ..core import values as V
from ..core.values import attr, f, vec
from .species import Species

_smooth = lambda a, b, x: f("smoothstep", a, b, x)  # noqa: E731


def _noise(p, detail: float = 2.0, rough: float = 0.5):
    return V.noise(vec(p.x, p.y, p.z, 0.0), 3, detail=detail, rough=rough)


def _place(W, w, long_: float, scale: float = 1.0, shift: float = 0.0):
    """Where on the pattern: round the branch and along it, one ridge wide. No seam, as it goes round a circle."""
    a = w.y * 6.2831853
    size = f("clamp", w.z * 0.9, 0.002, float(max(W.bark_size, 1e-3))) * scale
    # (each plant starts elsewhere along the pattern)
    return vec(f("cos", a) * w.z / size, f("sin", a) * w.z / size, w.x / (size * max(long_, 0.02)) + attr("obj_random", 1) * 977.0 + shift)


def height(s: Species) -> V.Value:
    """0 at the bottom of the cracks, 1 on the ridges."""
    W, w = s.wood, attr("wood", 3)
    long_ = float(W.bark_long)
    p = _place(W, w, long_)
    warp = _noise(p * 0.7, 1.0) - 0.5
    q = p + vec(warp, -warp, warp * 0.8) * 1.1
    if W.bark in ("furrowed", "fibrous"):
        n = _noise(q, 2.0 if W.bark == "furrowed" else 5.0, rough=0.5)
        ridge = 1.0 - f("abs", n * 2.0 - 1.0) * 3.2  # cracks run where the noise crosses its middle
        h = 1.0 - _smooth(0.45, 1.0, ridge)
        return f("clamp", h * 0.85 + 0.15 * _noise(p * 4.0, 2.0), 0.0, 1.0)
    if W.bark in ("plates", "scaly", "crystal"):
        edge = V.native("voedge", 1, (3, 0), vec(q.x, q.y, q.z, 0.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.9))
        cell = V.native("voronoi", 4, (3, 0, 0, 0, 1), vec(q.x, q.y, q.z, 0.0), V.const(1.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.0), V.const(0.5), V.const(0.9))
        lift = 0.55 + 0.45 * cell.x
        plate = _smooth(0.01, 0.16 if W.bark != "crystal" else 0.45, edge) * lift
        return f("clamp", plate + 0.18 * (_noise(p * 3.0, 3.0) - 0.5), 0.0, 1.0)
    if W.bark == "rings":
        r = f("fract", w.x / float(max(W.bark_size, 1e-3)) + 0.25 * _noise(p * 0.5))
        return f("clamp", _smooth(0.0, 0.22, r) * (1.0 - 0.25 * r) + 0.12 * (_noise(p * 3.0) - 0.5), 0.0, 1.0)
    if W.bark == "peeling":  # thin bark that tears in bands round the stem, with short dark lines
        n = _noise(q, 4.0)
        line = _noise(_place(W, w, 0.10, 0.55, 9.0), 2.0)
        return f("clamp", _smooth(0.36, 0.44, n) * _smooth(0.34, 0.40, line), 0.0, 1.0)
    return f("clamp", 0.35 + 0.65 * _noise(q, 4.0, rough=0.6) + 0.1, 0.0, 1.0)  # smooth


def depth(s: Species) -> V.Value:
    """How deep the cracks are here, metres: thin wood has hardly any."""
    W, r = s.wood, attr("wood", 3).z
    return f("min", float(W.bark_depth) * _smooth(0.004, 0.16, r), r * 0.25)


def colour(s: Species, h: V.Value | None = None) -> V.Value:
    W, w = s.wood, attr("wood", 3)
    h = height(s) if h is None else h
    old = _smooth(0.006, 0.08, w.z)
    p = _place(W, w, float(W.bark_long))
    base = V.mix(V.const(tuple(map(float, W.young))), V.const(tuple(map(float, W.old))), old)
    low = V.mix(base * 0.8, V.const(tuple(map(float, W.crack))), old)
    c = V.mix(low, base, _smooth(0.10, 0.72, h))
    c = c * (0.72 + 0.56 * _noise(p * 0.23, 3.0))
    if W.moss > 0:  # on the side the sun doesn't reach, and near the ground
        grown = _noise(p * 0.35, 4.0) + 0.35 * f("cos", w.y * 6.2831853) + 0.35 * f("exp", w.x * -0.8) - 1.0 + float(W.moss)
        green = V.const((0.052, 0.072, 0.02)) * (0.5 + 1.0 * _noise(p * 2.5, 3.0))
        c = V.mix(c, green, _smooth(0.0, 0.22, grown))
    return V.to(c, 3)
