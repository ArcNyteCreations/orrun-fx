# SPDX-License-Identifier: GPL-3.0-or-later
"""Landscape patterns for Terrain Noise: fractal sums of a choice of base noises, dunes and bands (docs/TERRAIN.md).

The fractals follow Musgrave's published definitions (Texturing and Modeling, 1998): ``dimension`` is how fast smaller waves
fade (H), ``offset`` lifts valleys into plains, ``gain`` is how much ridges feed the detail on them. Pure functions of world
position, like every fine layer.
"""

from __future__ import annotations

import functools

from typing import Any

import numpy as np

from .fmath import fcos, fsin, hash2, rehash, smoothstep, unit
from .noise import gradient

TYPES = ("fbm", "ridged", "turbulence", "multifractal", "hetero", "hybrid", "ridged_multi", "billow", "terraced", "dunes",
         "marble", "ripples", "waves", "rings", "spiral", "craters", "cracks", "blocks", "grid", "dots", "slickrock")
BASES = ("gradient", "value", "voronoi_f1", "voronoi_f2", "voronoi_f3", "voronoi_f4", "voronoi_edges", "crackle", "cells")
MIXES = ("add", "subtract", "multiply", "max", "min", "difference", "replace", "absolute", "screen", "modulo")
FALLOFFS = ("none", "x", "y", "both", "round")

DEFAULTS: dict[str, Any] = {"type": "fbm", "basis": "gradient", "amplitude": 1.0, "scale": 30.0, "octaves": 4, "dimension": 1.0,
            "lacunarity": 2.0, "offset": 1.0, "gain": 2.0, "distortion": 0.0, "hard": False, "bias": "sine", "sharp": 1.0,
            "seed": 0, "move": (0.0, 0.0), "stretch": (1.0, 1.0), "angle": 0.0, "invert": False, "lift": 0.0,
            "lowest": -1e5, "highest": 1e5, "mix": "add", "amount": 1.0, "falloff": "none", "falloff_width": 0.25, "level": 0.0}


def _lattice(x, y):
    fx, fy = np.floor(x), np.floor(y)
    return fx.astype(np.int64), fy.astype(np.int64), x - fx, y - fy


def _value(x, y, seed, salt):
    i, j, u, v = _lattice(x, y)
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a, b, c, d = (unit(hash2(i + p, j + q, seed, salt)) for p, q in ((0, 0), (1, 0), (0, 1), (1, 1)))
    return (a + (b - a) * u + (c + (d - c) * u - a - (b - a) * u) * v) * 2 - 1


def _voronoi(x, y, seed, salt):
    """Distances to the nearest and second nearest scattered points."""
    i, j, u, v = _lattice(x, y)
    f1 = np.full(np.shape(u), 9.0)
    f2 = f1.copy()
    for q in (-1, 0, 1):
        for p in (-1, 0, 1):
            h = hash2(i + p, j + q, seed, salt)
            dx, dy = p + unit(h) - u, q + unit(rehash(h, 1)) - v
            d = np.sqrt(dx * dx + dy * dy)
            f2 = np.where(d < f1, f1, np.minimum(f2, d))
            f1 = np.minimum(f1, d)
    return f1, f2


def _voronoi_n(x, y, seed, salt, n: int):
    """Distance to the ``n``-th nearest scattered point."""
    i, j, u, v = _lattice(x, y)
    d = []
    for q in (-2, -1, 0, 1, 2):
        for p in (-2, -1, 0, 1, 2):
            h = hash2(i + p, j + q, seed, salt)
            d.append((p + unit(h) - u) ** 2 + (q + unit(rehash(h, 1)) - v) ** 2)
    return np.sqrt(np.partition(np.stack(d), n - 1, axis=0)[n - 1])


def base(name: str, x, y, seed: int, salt: int) -> np.ndarray:
    """One octave of a base noise, about in [-1, 1]."""
    if name == "gradient":
        return gradient(x, y, seed, salt)
    if name == "value":
        return _value(x, y, seed, salt)
    if name == "cells":
        i, j, _u, _v = _lattice(x, y)
        return unit(hash2(i, j, seed, salt)) * 2 - 1
    if name in ("voronoi_f3", "voronoi_f4"):
        k = int(name[-1])
        return np.clip(_voronoi_n(x, y, seed, salt, k) * (1.15 if k == 3 else 1.0) - 1, -1, 1)
    f1, f2 = _voronoi(x, y, seed, salt)
    if name == "voronoi_f1":
        return np.clip(f1 * 2 - 1, -1, 1)
    if name == "voronoi_f2":
        return np.clip(f2 * 1.4 - 1, -1, 1)
    if name == "voronoi_edges":
        return np.clip((f2 - f1) * 2 - 1, -1, 1)
    if name == "crackle":
        return np.minimum((f2 - f1) * 10, 1.0) * 2 - 1
    raise ValueError(f"no base noise {name!r} (one of {', '.join(BASES)})")


def _shaped(kind: str, v, hard: bool, off: float) -> np.ndarray:
    """One octave as its kind of sum uses it."""
    if hard and kind not in ("turbulence", "billow", "ridged", "ridged_multi"):
        v = np.abs(v) * 2 - 1
    if kind == "turbulence":
        return np.abs(v) * 2 - 1
    if kind == "billow":
        return np.sqrt(np.abs(v)) * 2 - 1
    if kind == "ridged":
        return (1 - np.abs(v)) ** 2 * 2 - 1
    if kind == "ridged_multi":
        return np.clip(off - np.abs(v), 0, None) ** 2
    return v


@functools.lru_cache(maxsize=256)
def _mean(kind: str, basis: str, hard: bool, off: float) -> float:
    """What an octave comes to on average, over 128 x 128 places of one fixed noise."""
    t = np.arange(128) * 0.37 + 0.11
    X, Y = np.meshgrid(t, t)
    return float(np.sum(_shaped(kind, base(basis, X, Y, 1, 1), hard, off))) / X.size


def _fractal(kind: str, x, y, s: dict, seed: int, step: float) -> np.ndarray:
    """About in [-1, 1]."""
    n = max(1, int(s["octaves"]))
    lac, H = max(float(s["lacunarity"]), 1.01), float(s["dimension"])
    off, gain, hard = float(s["offset"]), float(s["gain"]), bool(s["hard"])
    total = np.zeros(np.broadcast(x, y).shape)
    if kind == "multifractal":
        total += 1.0
    weight, norm = np.ones_like(total), 0.0
    f = 1.0
    for o in range(n):
        a = f ** -H
        if o and step > 0 and float(s["scale"]) / f < 2 * step:
            v = _mean(kind, s["basis"], hard, off)  # a wave these samples can't hold: what it comes to on average
        else:
            v = _shaped(kind, base(s["basis"], x * f + o * 17.31, y * f - o * 9.73, seed, 1301 + o), hard, off)
        if kind == "multifractal":
            total = total * (1 + a * 0.7 * v)
        elif kind == "hetero":  # rough where high, smooth in the valleys
            total = (off + v) if o == 0 else total + (v + off) * a * np.clip(total, 0, 2) * 0.5
        elif kind == "hybrid":
            w = (v + off) * a
            total = total + weight * w
            weight = np.clip(weight * w * gain * 0.5, 0, 1)
        elif kind == "ridged_multi":
            w = v * weight
            weight = np.clip(w * gain, 0, 1)
            total, norm = total + a * w, norm + a
        else:
            total, norm = total + a * v, norm + a
        f *= lac
    total = np.asarray(total)
    if kind in ("multifractal",):
        return np.clip(total - 1.0, -1, 2)
    if kind in ("hetero", "hybrid"):
        return total * 0.5 - 0.5 * off
    if kind == "ridged_multi":
        return np.asarray(total / max(norm * max(off, 0.1) ** 2, 1e-9) * 2 - 1)
    return np.asarray(total / norm)


def _wave(t, kind: str):
    """A wave over t (turns), -1..1: sine, saw or triangle."""
    u = t - np.floor(t)
    if kind == "saw":
        return u * 2 - 1
    if kind == "triangle":
        return 1 - 4 * np.abs(u - 0.5)
    return fsin(2 * np.pi * u)


def pattern(x, y, s: dict, seed: int, step: float = 0.0) -> np.ndarray:
    """The pattern at world points, in metres."""
    s = {**DEFAULTS, **s}
    kind = s["type"]
    if kind not in TYPES:
        raise ValueError(f"no landscape pattern {kind!r} (one of {', '.join(TYPES)})")
    seed = int(seed) + 7919 * int(s["seed"])
    a = np.radians(float(s["angle"]))
    ca, sa = float(fcos(np.array(a))), float(fsin(np.array(a)))
    X, Y = np.asarray(x, np.float64) - s["move"][0], np.asarray(y, np.float64) - s["move"][1]
    L = float(s["scale"])
    u = (X * ca + Y * sa) / (L * max(float(s["stretch"][0]), 1e-3))
    v = (Y * ca - X * sa) / (L * max(float(s["stretch"][1]), 1e-3))
    if s["distortion"]:
        k = float(s["distortion"])
        u, v = u + k * gradient(u * 0.9 + 3.1, v * 0.9, seed, 1201), v + k * gradient(u * 0.9, v * 0.9 + 7.7, seed, 1202)
    if kind in ("craters", "cracks", "blocks", "grid", "dots"):
        n = _cells(kind, u, v, s, seed, step)
    elif kind == "dunes":
        n = _dunes(u, v, seed, float(s["sharp"]))
    elif kind in ("marble", "ripples", "waves", "rings", "spiral"):
        w = _fractal("fbm", u, v, s, seed, step) * {"marble": 1.0, "ripples": 0.25}.get(kind, 0.0)
        t = u
        if kind in ("rings", "spiral"):
            t = np.sqrt(u * u + v * v)
            if kind == "spiral":
                t = t + np.arctan2(v, u) / (2 * np.pi)
        n = _wave(t + w, s["bias"])
        for _ in range(int(round(float(s["sharp"]))) - 1):  # sharper crests
            n = np.sqrt((n + 1) / 2) * 2 - 1
        n = n if kind != "ripples" else n * (0.6 + 0.4 * gradient(u * 0.13, v * 0.13, seed, 1203))
    elif kind == "terraced":
        q = (_fractal("fbm", u, v, s, seed, step) + 1) * 3
        f = np.floor(q)
        n = (f + smoothstep(0.0, 1.0, np.clip((q - f - 0.5) * (1 + 3 * float(s["sharp"])) + 0.5, 0, 1))) / 3 - 1
    elif kind == "slickrock":  # smooth domes parted by narrow drains
        n = 1 - np.minimum(np.abs(_fractal("fbm", u, v, s, seed, step)) * 2, 1) ** (1.0 / max(float(s["sharp"]), 0.2)) * 2
    else:
        n = _fractal(kind, u, v, s, seed, step)
    if s["invert"]:
        n = -n
    return np.clip(float(s["amplitude"]) * n + float(s["lift"]), float(s["lowest"]), float(s["highest"]))


def _cells(kind: str, u, v, s: dict, seed: int, step: float) -> np.ndarray:
    """Patterns built from scattered or regular cells, about in [-1, 1]."""
    sharp = max(float(s["sharp"]), 0.2)
    if kind == "craters":
        return _craters(u, v, s, seed, step)
    if kind == "cracks":  # flat ground split by a net of narrow cracks
        f1, f2 = _voronoi(u, v, seed, 1221)
        return smoothstep(0.0, 1.0, np.clip((f2 - f1) * 6 * sharp, 0, 1)) * 2 - 1
    i, j, a, b = _lattice(u, v)
    edge = np.minimum(np.minimum(a, 1 - a), np.minimum(b, 1 - b))
    if kind == "blocks":  # every square at its own height
        return (unit(hash2(i, j, seed, 1222)) * 2 - 1) * smoothstep(0.0, 1.0, np.clip(edge * 10 * sharp, 0, 1))
    if kind == "grid":
        return smoothstep(0.0, 1.0, np.clip(edge * 6 * sharp, 0, 1)) * 2 - 1
    r = np.sqrt((a - 0.5) ** 2 + (b - 0.5) ** 2)  # dots
    return smoothstep(0.0, 1.0, np.clip((0.35 - r) * 6 * sharp + 0.5, 0, 1)) * 2 - 1


def _craters(u, v, s: dict, seed: int, step: float) -> np.ndarray:
    """Impact craters: a bowl, a raised rim, and thrown-out ground thinning as the cube of the distance; each octave has
    craters ``lacunarity`` times smaller, one to a cell."""
    total = np.zeros(np.broadcast(u, v).shape)
    f = 1.0
    for o in range(max(1, int(s["octaves"]))):
        if o and step > 0 and float(s["scale"]) / f < 4 * step:
            break
        i, j, a, b = _lattice(u * f + o * 17.31, v * f - o * 9.73)
        for q in (-1, 0, 1):
            for p in (-1, 0, 1):
                h = hash2(i + p, j + q, seed, 1231 + o)
                R = 0.14 + 0.28 * unit(rehash(h, 2)) ** 2
                r = np.sqrt((p + 0.2 + 0.6 * unit(h) - a) ** 2 + (q + 0.2 + 0.6 * unit(rehash(h, 1)) - b) ** 2) / R
                bowl = np.where(r < 1, -1.0 + 1.35 * np.minimum(r, 1) ** (1.5 + float(s["sharp"])), 0.35 / np.maximum(r, 1) ** 3)
                # gone before the search window ends
                total = total + np.where(unit(rehash(h, 3)) < 0.7, bowl * R / 0.42 * np.clip((1.0 / R - r) * R * 2, 0, 1), 0) / f
        f *= max(float(s["lacunarity"]), 1.01)
    return total


def _dunes(u, v, seed: int, sharp: float) -> np.ndarray:
    """Crescent dunes marching along +u: a long windward slope, a slip face at the angle sand rests at, crests that bend,
    split and fade."""
    bend = 0.55 * gradient(u * 0.35, v * 0.45, seed, 1211) + 0.22 * gradient(u * 0.9, v * 1.1, seed, 1212)
    t = u + bend
    c = np.floor(t)
    f = t - c
    crest = 0.72
    up = np.clip(f / crest, 0, 1)
    up = up * up * (3 - 2 * up) * 0.5 + up * 0.5
    down = np.clip((1 - f) / (1 - crest), 0, 1)
    down = down ** (1.0 / max(0.5 + 0.5 * sharp, 0.2))
    # a dune's own height along its crest, so that neighbours fade in and out
    size = np.clip(0.55 + 0.75 * gradient(v * 0.45 + 7.1 * (c - 1009 * np.floor(c / 1009)), c * 0.37, seed, 1213), 0.08, 1.2)
    return np.where(f < crest, up, down) * size * 1.6 - 0.8


def falloff(x, y, s: dict, extent) -> np.ndarray:
    """1 inside, down to 0 at the world's edge."""
    kind = s.get("falloff", "none")
    if kind == "none":
        return np.ones(np.broadcast(x, y).shape)
    x0, y0, x1, y1 = extent
    w = max(float(s.get("falloff_width", 0.25)), 1e-3)
    ex = np.minimum(np.asarray(x) - x0, x1 - np.asarray(x)) / ((x1 - x0) * w)
    ey = np.minimum(np.asarray(y) - y0, y1 - np.asarray(y)) / ((y1 - y0) * w)
    if kind == "round":
        r = np.sqrt(((np.asarray(x) - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2 + ((np.asarray(y) - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2)
        return smoothstep(0.0, 1.0, np.clip((1 - r) / w, 0, 1))
    e = {"x": ex, "y": ey, "both": np.minimum(ex, ey)}[kind]
    return smoothstep(0.0, 1.0, np.clip(e, 0, 1))


def mix(h, n, how: str, size: float) -> np.ndarray:
    """The ground ``h`` and a pattern ``n`` of height ``size`` joined ``how``."""
    return {"add": lambda: h + n, "subtract": lambda: h - n, "max": lambda: np.maximum(h, n), "min": lambda: np.minimum(h, n),
            "multiply": lambda: h * (1 + n / max(abs(size), 1e-6)), "difference": lambda: np.abs(h - n), "replace": lambda: n, "absolute": lambda: np.abs(h) + n,
            "screen": lambda: h + n - h * n / max(abs(size), 1e-6),  # adds less where the ground is high already
            "modulo": lambda: h + n - abs(size) * np.floor((h + n) / max(abs(size), 1e-6)) if size else h + n}[how]()


def apply(h, x, y, s: dict, seed: int, strength, extent, step: float = 0.0) -> np.ndarray:
    """The ground ``h`` with the pattern mixed in."""
    n = pattern(x, y, s, seed, step)
    new = mix(h, n, s.get("mix", "add"), float(s.get("amplitude", 1.0)))
    out = h + (new - h) * strength * float(s.get("amount", 1.0))
    if s.get("falloff", "none") != "none":
        lv = float(s.get("level", 0.0))
        out = lv + (out - lv) * falloff(x, y, s, extent)
    return out
