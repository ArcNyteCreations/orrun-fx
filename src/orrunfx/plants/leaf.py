# SPDX-License-Identifier: GPL-3.0-or-later
"""Leaves, petals and needles as thin sheets: outlines, folds and how light goes through them.

A blade lies along +x from its stalk, its face up (+z), 1 long. ``at`` says where a point is on it: how far along (0..1), how
far across (-1..1, 0 the midrib), and how far from the edge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.np_compat import trapezoid
from .species import Leaf

FAN = ("heart", "round", "hand", "fan")  # drawn round the end of the stalk; the others along the midrib


@dataclass
class Sheet:
    P: np.ndarray  # (n, 3)
    T: np.ndarray  # (m, 3)
    at: np.ndarray  # (n, 3)
    part: np.ndarray  # (n,) 0 blade, 1 stalk

    def area(self) -> float:
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def joined(parts: list[Sheet]) -> Sheet:
    base = np.cumsum([0] + [len(p.P) for p in parts[:-1]])
    return Sheet(np.concatenate([p.P for p in parts]), np.concatenate([p.T + b for p, b in zip(parts, base, strict=True)]),
                 np.concatenate([p.at for p in parts]), np.concatenate([p.part for p in parts]))


def half_width(outline: str, t: np.ndarray, lobes: int = 0, depth: float = 0.0, teeth: float = 0.0, tooth_count: int = 0) -> np.ndarray:
    """Half the width along the midrib, 1 where widest."""
    t = np.clip(t, 0.0, 1.0)
    if outline == "egg":
        w = np.sin(np.pi * t**0.72)
    elif outline == "spear":
        w = np.sin(np.pi * t**0.62) ** 1.25
    elif outline == "wedge":
        w = np.sin(np.pi * t**1.9) ** 0.8
    elif outline == "lobed":
        w = np.sin(np.pi * t**1.35) ** 0.75
    elif outline == "strap":
        w = np.minimum(1.0, 6.0 * t) ** 0.5 * np.clip((1.0 - t) / 0.45, 0.0, 1.0) ** 0.7
    elif outline == "needle":
        w = np.minimum(1.0, 12.0 * t) * np.clip((1.0 - t) / 0.12, 0.0, 1.0) ** 0.5
    elif outline == "scale":
        w = np.minimum(1.0, 3.0 * t + 0.4) * np.clip((1.0 - t) / 0.7, 0.0, 1.0) ** 0.8
    elif outline == "drop":
        w = np.sin(np.pi * t**2.4) ** 0.7
    elif outline == "triangle":
        w = np.minimum(1.0, 9.0 * t) * (1.0 - t) ** 0.85
    else:
        w = np.sin(np.pi * t) ** 0.85
    w = np.maximum(w, 0.0)
    if lobes and depth > 0.0:
        w = w * (1.0 - depth * (0.5 + 0.5 * np.cos(2.0 * np.pi * (t * (lobes + 0.35) + 0.12))) ** 0.8 * np.clip(6.0 * t, 0.0, 1.0) * np.clip(7.0 * (1.0 - t), 0.0, 1.0))
    if teeth > 0.0 and tooth_count:
        w = w * (1.0 - teeth * np.mod(t * tooth_count, 1.0) * np.clip(8.0 * t, 0.0, 1.0))
    return w


def ray(outline: str, a: np.ndarray, lobes: int, depth: float, teeth: float) -> np.ndarray:
    """How far the edge is from the stalk's end in direction ``a`` (0: towards the tip), for blades drawn as a fan."""
    b = np.abs(a)
    if outline == "heart":
        r = 0.62 + 0.38 * np.cos(np.minimum(b, np.pi) * 0.5) ** 6 - 0.42 * np.clip((b - 2.55) / 0.6, 0.0, 1.0) ** 2
        r = r * (1.0 - 0.18 * np.sin(np.clip(b, 0.0, 1.3) / 1.3 * np.pi))
    elif outline == "fan":
        r = np.where(b < 1.05, 1.0 - 0.12 * np.exp(-((b / 0.10) ** 2)), 0.02)
    elif outline == "hand":
        n = max(lobes, 1) * 2 + 1
        gap = 2.35 / n
        k = np.clip(np.round(b / gap / 1.0), 0, (n - 1) // 2)
        long_ = 1.0 - 0.13 * k**1.45
        off = np.abs(b - k * gap) / (gap * 0.5)
        r = long_ * (1.0 - depth * np.clip(off, 0.0, 1.0) ** 1.7)
        r = r * (1.0 + 0.10 * np.cos(off * 9.0) * np.clip(1.4 - off, 0.0, 1.0) * (depth > 0.2) * 0.8)
        r = np.where(b > 2.75, r * np.clip((3.14159 - b) / 0.39, 0.12, 1.0), r)
    else:
        r = 0.55 + 0.05 * np.cos(b)
    if teeth > 0.0:
        r = r * (1.0 - teeth * 0.5 * np.mod(b * 9.0, 1.0))
    return r


@lru_cache(maxsize=256)
def blade(outline: str, wide: float, lobes: int, depth: float, teeth: float, fold: float, curl: float, wave: float, detail: int) -> Sheet:
    """One blade, 1 long. ``detail`` 0: a few triangles with the right area, 1: the outline, 2: teeth and waves too."""
    if outline in ("needle", "scale") and detail < 2:
        a = 0.5 * wide * (1.75 if outline == "needle" else 1.1)
        P = np.array([[0.0, -a, 0.0], [0.0, a, 0.0], [1.0, 0.0, 0.0]])
        return Sheet(_folded(P, 0.0, curl, 0.0, 0.0), np.array([[0, 2, 1]]), np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0]], float), np.zeros(3))
    if outline in FAN:
        n = {0: 6, 1: 26 if outline == "hand" else 14, 2: 90 if outline == "hand" else 48}[detail]
        rings = {0: 1, 1: 1, 2: 3}[detail]
        end = 1.06 if outline == "fan" else np.pi
        a = np.linspace(-end, end, n + 1)
        fine = np.linspace(-end, end, 720)
        rf = ray(outline, fine, lobes, depth, teeth if detail == 2 else 0.0)
        if outline == "hand" and detail:  # corners where the lobes' tips and gaps are
            m = max(lobes, 1) * 2 + 1
            gap = 2.35 / m
            a = np.unique(np.round(np.concatenate([a, np.arange(-(2 * m - 1), 2 * m) * gap * 0.5]), 6))
            a = a[np.abs(a) <= np.pi]
        r = np.interp(a, fine, rf)
        x, y = r * np.cos(a), r * np.sin(a)
        full = _shoelace(rf * np.cos(fine), rf * np.sin(fine))
        s = math.sqrt(full / max(_shoelace(x, y), 1e-9))
        reach = float((rf * np.abs(np.sin(fine))).max()) * 2.0
        x, y = x * s, y * s * wide / max(reach, 1e-9)
        top = float((rf * np.cos(fine)).max())
        x = x / top
        m = len(a)
        P, at = [np.zeros((1, 3))], [np.zeros((1, 3))]
        for k in range(1, rings + 1):
            f = k / rings
            P.append(np.column_stack([x * f, y * f, np.zeros(m)]))
            at.append(np.column_stack([np.full(m, f), a / np.pi, np.full(m, f)]))
        T = [np.column_stack([np.zeros(m - 1, int), 1 + np.arange(m - 1), 2 + np.arange(m - 1)])]
        for k in range(1, rings):
            i, j = 1 + (k - 1) * m + np.arange(m - 1), 1 + k * m + np.arange(m - 1)
            T += [np.column_stack([i, j, j + 1]), np.column_stack([i, j + 1, i + 1])]
        P, at, T = np.concatenate(P), np.concatenate(at), np.concatenate(T)
        at[:, 2] = 1.0 - at[:, 2]
        return Sheet(_folded(P, fold, curl, wave if detail == 2 else 0.0, wide), T, at, np.zeros(len(P)))
    n = {0: 2, 1: max(5, 4 * lobes if lobes else 5), 2: max(16, 10 * lobes)}[detail]
    if detail == 2 and teeth > 0:
        n = max(n, 28)
    fine = np.linspace(0, 1, 513)
    hw = half_width(outline, fine, lobes, depth, teeth if detail == 2 else 0.0, 14)
    if detail == 0:
        t = np.array([0.0, float(fine[np.argmax(hw)]), 1.0])
    else:
        t = np.linspace(0.0, 1.0, n + 1)
        if lobes and detail == 1:  # tips and gaps of the lobes
            turn = np.flatnonzero(np.diff(np.sign(np.diff(hw))) != 0) + 1
            t = np.unique(np.concatenate([[0.0], fine[turn], [1.0]]))
    w = np.interp(t, fine, hw)
    w = w * (hw.mean() / max(trapezoid(w, t), 1e-9)) * 0.5 * wide / max(float(hw.max()), 1e-9)
    across = 2 if detail < 2 else 6
    s = np.linspace(-1.0, 1.0, across + 1)
    P = np.stack([np.repeat(t[:, None], across + 1, 1), w[:, None] * s[None], np.zeros((len(t), across + 1))], -1).reshape(-1, 3)
    at = np.stack([np.repeat(t[:, None], across + 1, 1), np.repeat(s[None], len(t), 0), 1.0 - np.abs(np.repeat(s[None], len(t), 0))], -1).reshape(-1, 3)
    i = (np.arange(len(t) - 1)[:, None] * (across + 1) + np.arange(across)[None]).ravel()
    T = np.concatenate([np.column_stack([i, i + across + 1, i + across + 2]), np.column_stack([i, i + across + 2, i + 1])])
    a, b, c = (P[T[:, k]] for k in range(3))
    T = T[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]
    used, T = np.unique(T, return_inverse=True)
    T = T.reshape(-1, 3)
    return Sheet(_folded(P[used], fold, curl, wave if detail == 2 else 0.0, wide), T, at[used], np.zeros(len(used)))


def worn_blade(outline: str, wide: float, fold: float, curl: float, twist: float, snap: float, snapped: float, cut: float, detail: int) -> Sheet:
    """A blade that has had a life: it bends down over ``curl`` degrees and turns ``twist`` degrees about itself, folds over sharply by
    ``snapped`` degrees at ``snap`` of its length (0: nowhere), and ends torn at ``cut`` of its length (1: whole, with its point)."""
    fine = np.linspace(0.0, 1.0, 513)
    hw = half_width(outline, fine)
    t = np.linspace(0.0, cut, {0: 3, 1: 6, 2: 14}[detail] + 1)
    if snap:
        t = np.unique(np.concatenate([t[np.abs(t - snap) > 0.04], [snap - 0.02, snap + 0.02]]))
    w = np.interp(t, fine, hw) * 0.5 * wide / max(float(hw.max()), 1e-9)
    if cut >= 1.0:
        w[-1] = 0.0
    s = np.array([-1.0, 0.0, 1.0])
    # along the middle: which way it heads, and where that leads
    a = np.radians(curl) * t + (np.radians(snapped) * np.clip((t - snap) / 0.02 * 0.5 + 0.5, 0.0, 1.0) if snap else 0.0)
    mid, step = (a[1:] + a[:-1]) / 2, np.diff(t)
    x, z = (np.concatenate([[0.0], np.cumsum(step * f(mid))]) for f in (np.cos, np.sin))
    turn, up = np.radians(twist) * t, np.radians(fold)
    y0, n0 = w[:, None] * s * math.cos(up), w[:, None] * np.abs(s) * math.sin(up)
    y = y0 * np.cos(turn)[:, None] - n0 * np.sin(turn)[:, None]
    n = y0 * np.sin(turn)[:, None] + n0 * np.cos(turn)[:, None]
    P = np.stack([x[:, None] + n * np.sin(a)[:, None], y, -z[:, None] + n * np.cos(a)[:, None]], -1)
    if cut < 1.0:  # torn, so its end isn't square
        P[-1] += np.array([[0.035, 0, 0], [-0.03, 0, 0], [0.01, 0, 0]]) * min(1.0, wide * 20.0)
    m = len(t)
    at = np.stack([np.repeat(t[:, None], 3, 1), np.repeat(s[None], m, 0), 1.0 - np.abs(np.repeat(s[None], m, 0))], -1)
    i = (np.arange(m - 1)[:, None] * 3 + np.arange(2)[None]).ravel()
    T = np.concatenate([np.column_stack([i, i + 3, i + 4]), np.column_stack([i, i + 4, i + 1])])
    P = P.reshape(-1, 3)
    u, v, q = (P[T[:, k]] for k in range(3))
    T = T[np.linalg.norm(np.cross(v - u, q - u), axis=1) > 1e-12]
    used, T = np.unique(T, return_inverse=True)
    return Sheet(P[used], T.reshape(-1, 3), at.reshape(-1, 3)[used], np.zeros(len(used)))


def _shoelace(x, y) -> float:
    return abs(float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))))


def _folded(P: np.ndarray, fold: float, curl: float, wave: float, wide: float) -> np.ndarray:
    """The halves lifted by ``fold``, the length bent down over ``curl`` degrees, the edge waved."""
    P = np.array(P, float)
    if fold:
        a = math.radians(fold)
        P[:, 2] += np.abs(P[:, 1]) * math.sin(a)
        P[:, 1] *= math.cos(a)
    if wave:
        P[:, 2] += wave * np.sin(P[:, 0] * 17.0 + np.sign(P[:, 1]) * 1.3) * (np.abs(P[:, 1]) / max(wide * 0.5, 1e-6)) ** 2
    if curl:
        c = math.radians(curl)
        x, z = P[:, 0].copy(), P[:, 2].copy()
        a = c * np.clip(x, -0.3, 1.2)
        P[:, 0] = np.sin(a) / c - z * -np.sin(a)
        P[:, 2] = -(1.0 - np.cos(a)) / c + z * np.cos(a)
    return P


def stalk(length: float, r: float, detail: int) -> Sheet:
    """A thin strip (or a three sided tube close up) from -length to 0 along x."""
    if detail < 2:
        P = np.array([[-length, -r, 0], [-length, r, 0], [0, r * 0.7, 0], [0, -r * 0.7, 0]], float)
        T = np.array([[0, 2, 1], [0, 3, 2]])
    else:
        a = np.arange(3) * 2 * np.pi / 3
        ring = np.column_stack([np.zeros(3), np.cos(a), np.sin(a)]) * r
        P = np.concatenate([ring - [length, 0, 0], ring * 0.7])
        T = np.array([[i, (i + 1) % 3, 3 + (i + 1) % 3] for i in range(3)] + [[i, 3 + (i + 1) % 3, 3 + i] for i in range(3)])
    return Sheet(P, T, np.zeros((len(P), 3)), np.ones(len(P)))


def placed(s: Sheet, at, along, up, scale: float, width: float = 1.0) -> Sheet:
    x = np.asarray(along, float) / np.linalg.norm(along)
    y = np.cross(np.asarray(up, float), x)
    y = y / max(np.linalg.norm(y), 1e-9)
    z = np.cross(x, y)
    return Sheet(np.asarray(at, float) + (s.P * [1.0, width, 1.0] @ np.stack([x, y, z])) * scale, s.T, s.at, s.part)


@lru_cache(maxsize=128)
def leaf_sheet(L: Leaf, detail: int) -> Sheet:
    """A whole leaf with its stalk, in metres, held by the stalk's foot at the origin."""
    many = L.compound in ("feather", "twice feather") and L.leaflets > 3
    one = blade(L.outline, L.wide, L.lobes, L.lobe_depth, L.teeth, L.fold, L.curl, L.wave, max(0, detail - 1) if many else detail)
    n, size, thin = max(1, L.leaflets), L.length, max(0.0005, 0.012 * L.length)
    parts: list[Sheet] = []
    up = np.array([0.0, 0.0, 1.0])
    if L.compound == "single" or n <= 1:
        parts.append(placed(one, [L.stalk, 0, 0], [1, 0, 0], up, size))
        rachis = L.stalk
    elif L.compound == "hand":
        a = np.linspace(-1.75, 1.75, n)
        for x in a:
            parts.append(placed(one, [L.stalk, 0, 0], [math.cos(x), math.sin(x), 0.05], up, size * (1.0 - 0.13 * abs(x) ** 1.4)))
        rachis = L.stalk
    elif L.compound == "fascicle":
        for k in range(n):
            a = 2 * np.pi * k / n
            s = 0.16
            parts.append(placed(one, [0, 0, 0], [1, s * math.cos(a), s * math.sin(a)], [0, -math.sin(a), math.cos(a) + 1e-3], size))
        rachis = 0.0
    else:
        pairs = max(1, n // 2)
        blade_len = size * (L.leaflet or 2.6 / (pairs + 2.0))
        rachis = L.stalk + size
        for k in range(pairs):
            t = (k + 0.6) / (pairs + 0.4)
            x = L.stalk + size * t
            fall = math.sin(np.pi * (0.18 + 0.72 * t)) ** 0.6
            for sgn in (-1.0, 1.0):
                d = [0.42, sgn * 0.9, -0.08]
                if L.compound == "feather":
                    parts.append(placed(one, [x, 0, 0], d, up, blade_len * fall))
                else:  # each side arm is a feather itself
                    arm, m = blade_len * fall * 1.7, 9
                    if detail == 0 or detail == 1 and size < 0.15:  # an arm as one blade that covers as much
                        parts.append(placed(blade("ellipse", 0.34, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0), [x, 0, 0], d, up, arm))
                        continue
                    e = np.array(d) / np.linalg.norm(d)
                    q = np.cross(up, e)
                    for j in range(m):
                        u = (j + 0.7) / m
                        for sg in (-1.0, 1.0):
                            parts.append(placed(one, np.array([x, 0, 0]) + e * arm * u, 0.4 * e + sg * q, up, arm * 2.1 / m * (1 - 0.4 * u)))
        if n % 2:
            parts.append(placed(one, [L.stalk + size, 0, 0], [1, 0, -0.05], up, blade_len))
    if rachis > 0 and L.outline not in ("needle", "scale"):
        st = stalk(rachis, thin, detail)
        parts.append(Sheet(st.P + [rachis, 0, 0], st.T, st.at, st.part))
        if L.arch and detail < 2:  # a strip that can bend
            k = np.linspace(0.0, rachis, 7)
            P = np.stack([np.column_stack([k, s * thin * (1.0 - 0.7 * k / rachis), 0 * k]) for s in (-1.0, 1.0)], 1).reshape(-1, 3)
            i = np.arange(6) * 2
            parts[-1] = Sheet(P, np.concatenate([np.column_stack([i, i + 2, i + 3]), np.column_stack([i, i + 3, i + 1])]), np.zeros((14, 3)), np.ones(14))
    out = joined(parts)
    if L.arch:
        whole = max(float(out.P[:, 0].max()), 1e-6)
        out = Sheet(_folded(out.P / whole, 0.0, L.arch, 0.0, 1.0) * whole, out.T, out.at, out.part)
    return out


# -- colour ------------------------------------------------------------------------------------------------------------------
# How strongly each pigment takes red, green and blue light, a band's average of published leaf pigment spectra (a cm2 for each
# microgram; brown: for its 0..1 share). The plate model is PROSPECT's (Jacquemoud and Baret 1990), in three bands.
_TAKES = np.array([[0.021, 0.0105, 0.045],  # chlorophyll
                   [0.0003, 0.0125, 0.085],  # carotenoids
                   [0.010, 0.085, 0.035],  # anthocyanin
                   [0.45, 1.10, 2.30]])  # brown  # fmt: skip
_BASE = np.array([0.012, 0.016, 0.035])  # the dry matter itself


def _plate(k: np.ndarray, n: float = 1.42) -> tuple[np.ndarray, np.ndarray]:
    """What one plate reflects and lets through, light coming from all round."""
    tau = np.exp(-1.6 * k)  # slanted light goes a longer way
    t12 = 0.88 if n > 1.3 else 1.0
    r12 = 1.0 - t12
    t21 = t12 / n**2
    r21 = 1.0 - t21
    d = 1.0 - (r21 * tau) ** 2
    T = t12 * tau * t21 / d
    return r12 + r21 * tau * T, T


def leaf_colour(chlorophyll: float, carotenoid: float, anthocyanin: float, brown: float, thick: float = 1.5, tint=(1.0, 1.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """(what the leaf reflects, what it lets through) in linear RGB; amounts may be arrays, a leaf each."""
    amounts = np.stack(np.broadcast_arrays(*(np.asarray(x, float) for x in (chlorophyll, carotenoid, anthocyanin, brown))), -1)
    k = (amounts @ _TAKES + _BASE) / max(thick, 1.0)
    r, t = _plate(k)
    n = max(thick - 1.0, 1e-3)
    # Stokes: a pile of n plates on top of the first
    d = np.sqrt(np.maximum((1 + r + t) * (1 + r - t) * (1 - r + t) * (1 - r - t), 1e-12))
    a, b = (1 + r**2 - t**2 + d) / (2 * r), (1 - r**2 + t**2 + d) / (2 * t)
    bn = np.power(b, n)
    den = a**2 * bn**2 - 1
    Rn, Tn = a * (bn**2 - 1) / den, bn * (a**2 - 1) / den
    R, T = r + t**2 * Rn / (1 - r * Rn), t * Tn / (1 - r * Rn)
    f = np.asarray(tint, float)
    # the shine off the surface is the gloss lobe's part
    return np.clip(R - 0.088, 0.004, 1.0) * f, T * f
