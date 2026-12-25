# SPDX-License-Identifier: GPL-3.0-or-later
"""Roofs: slopes over the edges of a floor plan (gable, hip, pyramid, lean-to, cone, flat), each a closed slab with what lies on it: thatch,
slate, shingles, clay tiles, boards or metal. Where one roof runs into another building part, it is cut to it."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np

from . import parts as S
from .kit import OAK_IN, OAK_OUT, Kit, frame, plate, rot, unit

COAT = 0.32  # how thick thatch is
COVERS = {"thatch": 0.275, "slate": 0.045, "shingle": 0.045, "tile": 0.050, "stone": 0.055, "board": 0.045, "metal": 0.050, "turf": 0.20}
PITCH = {"thatch": 50.0, "slate": 42.0, "shingle": 45.0, "tile": 38.0, "stone": 45.0, "board": 35.0, "metal": 16.0, "turf": 35.0}
SLATES = np.array([[0.105, 0.110, 0.118], [0.125, 0.118, 0.105], [0.095, 0.105, 0.100]])
FIFTY = math.radians(50)


@dataclass
class Slope:
    """One slope over the edge of a plan from ``start`` along ``u``. ``d`` is measured up the slope from the wall's outside face, whose
    top the slab's underside meets at ``high``. ``pull``: how much each side draws in for each metre inwards (0 at a gable, 1 at a square hip)."""

    name: str
    start: np.ndarray
    u: np.ndarray
    length: float
    high: float
    pitch: float
    reach: float  # how far up it goes
    eave: float = 0.45  # how far down past the wall
    verge: tuple = (0.3, 0.3)  # how far past the ends, where they don't draw in
    pull: tuple = (0.0, 0.0)
    ridge: bool = True  # another slope meets it at the top
    thick: float = COAT

    def __post_init__(self):
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        inward = np.array([-self.u[1], self.u[0], 0.0])
        self.up = inward * c + np.array([0, 0, s])
        self.n = -inward * s + np.array([0, 0, c])
        self.c, self.s = c, s
        self.o = np.array([self.start[0], self.start[1], self.high])

    def sides(self, d, h=0.0):
        """From where to where it goes along its edge, at ``d`` up it and ``h`` out of it."""
        x = np.asarray(d, float) * self.c - np.asarray(h, float) * self.s
        a = x * self.pull[0] if self.pull[0] else np.full(np.shape(x), -self.verge[0])
        b = self.length - x * self.pull[1] if self.pull[1] else np.full(np.shape(x), self.length + self.verge[1])
        return a, b

    def at(self, a, d, h=0.0) -> np.ndarray:
        a, d, h = np.broadcast_arrays(np.asarray(a, float), np.asarray(d, float), np.asarray(h, float))
        return self.o + a[..., None] * self.u + d[..., None] * self.up + h[..., None] * self.n

    def end(self, h=0.0) -> float:
        """How far up its surface goes at ``h`` out of it: to the plane it shares with the other side."""
        return self.reach + (h * math.tan(self.pitch) if self.ridge else 0.0)


@dataclass
class Roof:
    """Everything over one part of a building."""

    kind: str  # gable, hip, pyramid, leanto, cone, flat
    cover: str
    slopes: list[Slope] = field(default_factory=list)
    top: float = 0.0  # how high its underside gets

    def under(self, x, y) -> np.ndarray:
        """How high its underside is over a place."""
        z = np.full(np.broadcast(x, y).shape, np.inf)
        for s in self.slopes:
            q = (np.asarray(x) - s.o[0]) * -s.u[1] + (np.asarray(y) - s.o[1]) * s.u[0]
            z = np.minimum(z, s.high + q * math.tan(s.pitch))
        return z


def over(corners, high, kind="gable", pitch=50.0, cover="thatch", eave=0.45, verge=0.30, along=0) -> Roof:
    """The roof over a plan whose ``corners`` run with the outside on the right. ``along``: the edge its ridge runs beside (gable, lean-to: its low edge)."""
    c = np.asarray(corners, float)
    n = len(c)
    th = math.radians(pitch)
    r = Roof(kind, cover)
    if kind == "flat":
        r.top = high
        return r
    edges = [(c[i], c[(i + 1) % n]) for i in range(n)]
    mid = c.mean(0)
    deep = lambda p, q: abs(float(np.cross(np.append(unit(np.append(q - p, 0))[:2], 0), np.append(mid - p, 0))[2]))  # noqa: E731
    thick = COAT if cover == "thatch" else COVERS[cover]
    for i, (p, q) in enumerate(edges):
        u = unit(np.append(q - p, 0.0))
        L = float(np.linalg.norm(q - p))
        half = deep(p, q)
        name = f"slope{i}"
        if kind == "gable" and i % 2 == along % 2:
            r.slopes.append(Slope(name, p, u, L, high, th, half / math.cos(th), eave, (verge, verge), thick=thick))
        elif kind == "leanto" and i == along:
            r.slopes.append(Slope(name, p, u, L, high, th, (2 * half + 0.02) / math.cos(th), eave, (verge, verge), ridge=False, thick=thick))
        elif kind in ("hip", "pyramid", "cone"):
            k = math.tan(math.pi / n)
            lim = min(half, min(deep(*edges[j]) for j in range(n)))
            r.slopes.append(Slope(name, p, u, L, high, th, lim / math.cos(th), eave, (0, 0), (k, k), thick=thick))
    r.top = max(s.high + s.reach * s.s for s in r.slopes)
    return r


# -- the slab --------------------------------------------------------------------------------------------------------------------
SAG = 0.05, -12.0, -3.0  # the size of its cells and where it starts


@lru_cache(1)
def _sagged() -> np.ndarray:
    c, x0, y0 = SAG
    x, y = np.meshgrid(x0 + c * np.arange(900), y0 + c * np.arange(520), indexing="ij")
    p = np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()])
    return (0.020 * S.noise(p, 0.8, 2, 4) + 0.006 * S.noise(p, 4.0, 2, 6)).reshape(x.shape)


def sag(x, d):
    """How an old roof rises and dips."""
    G, (c, x0, y0) = _sagged(), SAG
    x, d = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(d, float))
    u, v = np.clip((x.ravel() - x0) / c, 0, G.shape[0] - 1.001), np.clip((d.ravel() - y0) / c, 0, G.shape[1] - 1.001)
    i, j = u.astype(int), v.astype(int)
    f, g = u - i, v - j
    return (G[i, j] * (1 - f) + G[i + 1, j] * f) * (1 - g) + (G[i, j + 1] * (1 - f) + G[i + 1, j + 1] * f) * g


def slab(k: Kit, s: Slope, cover: str, there: Callable | None, tones, eps=0.012) -> None:
    """The closed body of a slope."""
    T = COVERS[cover]
    straw = cover == "thatch"
    e = k.cell * (1.0 if straw else 2.0)
    nu, nv = max(3, int(s.length / e)) + 1, max(3, int((s.reach + s.eave) / e)) + 1
    t, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    faces = []
    for h, back in ((T, 0.10 if straw else 0.0), (0.0, 0.03 if straw else 0.0)):
        lo, hi = -s.eave + back, s.end(h) + eps
        d = lo + (hi - lo) * v
        a0, a1 = s.sides(d, h)
        a0 = a0 + (back if not s.pull[0] else -eps)
        a1 = a1 - (back if not s.pull[1] else -eps)
        a1 = np.maximum(a1, a0)
        a = a0 + (a1 - a0) * t
        lift = sag(a.ravel() + s.o[0], d.ravel()).reshape(a.shape) if straw and h else np.zeros(a.shape)
        faces.append((a, d, s.at(a, d, h + lift)))
    keep = np.ones((nu - 1, nv - 1), bool)
    if there is not None:
        a, d, P = faces[1]
        ok = there(s, a.ravel(), d.ravel(), P.reshape(-1, 3)).reshape(nu, nv)
        keep = ok[:-1, :-1] | ok[1:, :-1] | ok[:-1, 1:] | ok[1:, 1:]
    got = plate(faces[0][2], faces[1][2], keep, 2)
    if got is None:
        return
    looks = {"thatch": ("bed", "bed"), "metal": ("paint", "paint"), "turf": ("ground", "board")}.get(cover, ("board", "board"))
    (P0, T0), (P1, T1), (P2, T2) = got
    k.sheet(looks[0], P0, T0, tones[0])
    k.sheet(looks[1], P1, T1, tones[1])
    k.sheet(looks[1], P2, T2, tones[1], weld=True)


# -- what lies on it -------------------------------------------------------------------------------------------------------------
def straw_tone(rng, tint):
    return np.array([0.185, 0.155, 0.118]) * tint * rng.uniform(0.78, 1.22) * rng.uniform(0.97, 1.03, 3)


def _turned(rng):
    a = rng.normal(0, 0.05)
    f = 1.0 if rng.random() < 0.5 else -1.0
    return np.array([[f, -a, 0], [a * f, 1, 0], [0, 0, 1.0]])


def thatch(k: Kit, s: Slope, ok, tint, moss) -> None:
    """Combed straw in courses, a trimmed eave and rolled gable edges; the corners between them are turned round, not left open."""
    rng = k.rng
    turn = np.column_stack([s.u, s.up, s.n])
    top = s.end(COAT)
    last = top - (0.46 if s.ridge else 0.10)  # a bundle reaches half a metre up from where it is laid, and must not stand over the ridge
    for i, d in enumerate(np.arange(-s.eave + 0.235, last, 0.115)):
        a, b = (float(x) for x in s.sides(d + 0.02, COAT))
        lo, hi = a + (0.10 if s.pull[0] else 0.22), b - (0.10 if s.pull[1] else 0.22)
        xs = np.arange(lo + 0.15 * (i % 2), hi + 0.12, 0.31)
        if not len(xs) and b > a:
            xs = np.array([0.5 * (a + b)])
        xs = np.clip(xs + rng.normal(0, 0.03, len(xs)), min(lo, 0.5 * (a + b)), max(hi, 0.5 * (a + b)))
        hs = COAT + sag(xs + s.o[0], np.full(len(xs), d)) - 0.028
        go = ok(s, xs, np.full(len(xs), d), s.at(xs, d, COAT * 0.6))
        for x, h, g in zip(xs, hs, go, strict=True):
            q = s.at(x, d + rng.normal(0, 0.02), h + rng.normal(0, 0.004))
            m = turn @ _turned(rng)
            size, tn, ms = (1.02, rng.uniform(0.9, 1.1), 1), straw_tone(rng, tint), rng.random() * 2 * moss
            j = rng.integers(6)
            if g:
                k.add(f"thatch{j}", q, m, size, tn, ms)
    r = 0.13  # how round a corner is
    a, b = (float(x) for x in s.sides(-s.eave, 0.5 * COAT))
    fa, fb = a + (0.0 if s.pull[0] else r), b - (0.0 if s.pull[1] else r)
    for x in np.arange(fa, fb + 0.02, 0.25):
        h = float(sag(x + s.o[0], -s.eave)[0])
        j, f, tn = rng.integers(3), rng.choice([-1, 1]), straw_tone(rng, tint)
        if ok(s, np.array([x]), np.array([-s.eave + 0.1]), s.at(np.array([x]), -s.eave + 0.1, COAT * 0.6))[0]:
            k.add(f"eave{j}", s.at(min(x, fb), -s.eave + rng.normal(0, 0.004)), turn * np.array([f, 1, 1]), (1.0, 1, (COAT + h - 0.018) / 0.30), tn)
    for side, out, pl in ((a, -1.0, s.pull[0]), (b, 1.0, s.pull[1])):
        if pl:
            continue
        for q in np.radians((22, 45, 68, 90)):  # the corner of eave and gable edge: the eave carried round it
            c, sn = math.cos(q), math.sin(q)
            y = s.up * c - s.u * out * sn  # into the straw
            x_ = np.cross(y, s.n)
            p = s.at(side - out * r, -s.eave + r) - y * r
            tn = straw_tone(rng, tint)
            if ok(s, np.array([side - out * r]), np.array([-s.eave + r]), p[None] + s.n * 0.2)[0]:
                k.add(f"eave{rng.integers(3)}", p, np.column_stack([x_, y, s.n]), (0.42, 0.9, (COAT - 0.018) / 0.30), tn)
        for d in np.arange(-s.eave + 0.15, last + 0.04, 0.12):
            go = ok(s, np.array([side - out * 0.1]), np.array([d]), s.at(np.array([side - out * 0.1]), d, COAT * 0.6))[0]
            for depth, roll in ((0.29, 0.45), (0.21, 1.2), (0.10, 1.57), (0.02, 1.75)):
                nn = math.cos(roll) * s.n + math.sin(roll) * s.u * out
                t = np.column_stack([np.cross(s.up, nn), s.up, nn])
                p = s.at(side - out * (0.10 if roll < 1 else 0.03), d + rng.normal(0, 0.03), depth - 0.012)
                j, z, tn = rng.integers(6), rng.normal(0, 0.06), straw_tone(rng, tint) * 0.95
                if go:
                    k.add(f"thatch{j}", p, t @ rot(2, z), (0.42, 1, 0.8), tn, 0.4 * moss)


def hips(k: Kit, roof: Roof, ok, tint, moss) -> None:
    """The edges where two slopes meet going down: a rib of straw, or of stones or tiles."""
    rng = k.rng
    n = len(roof.slopes)
    for i, s in enumerate(roof.slopes):
        if not s.pull[1]:
            continue
        t = roof.slopes[(i + 1) % n]
        nn = unit(s.n + t.n)
        hgt = {"thatch": COAT}.get(roof.cover, COVERS[roof.cover] + 0.03)
        d0, d1 = -s.eave, s.end(hgt)
        p, q = s.at(float(s.sides(d0, hgt)[1]), d0, hgt), s.at(float(s.sides(d1, hgt)[1]), d1, hgt)
        y = unit(q - p)
        x = np.cross(y, nn)
        L = float(np.linalg.norm(q - p))
        step = {"thatch": 0.13, "tile": 0.30}.get(roof.cover, 0.34)
        for a in np.arange(0.12, L, step):
            c = p + y * a
            if not ok(s, np.array([float(s.sides(d0 + (d1 - d0) * a / L)[1])]), np.array([d0 + (d1 - d0) * a / L]), c[None])[0]:
                continue
            if roof.cover == "thatch":
                k.add(f"thatch{rng.integers(6)}", c - nn * 0.06, np.column_stack([x, y, nn]) @ _turned(rng), (0.8, 1.0, 1.5), straw_tone(rng, tint), moss)
            elif roof.cover == "tile":
                k.add(f"tile{rng.integers(3)}", c - nn * 0.055, np.column_stack([x, y, nn]), (1.25, 1.0, 1.1), tile_tone(rng) * tint, moss)
            else:
                for sd in (-1, 1):
                    k.plank(c + x * sd * 0.06 - nn * 0.012, y, nn + x * sd * 0.7, (step + 0.04, 0.15, 0.018), OAK_OUT if roof.cover != "slate" else SLATES[0], 0.1)


def tile_tone(rng):
    return np.array([0.36, 0.150, 0.080]) * rng.uniform(0.70, 1.25) * rng.uniform(0.93, 1.07, 3)


def laid(k: Kit, s: Slope, cover: str, ok, tint, moss) -> None:
    """Slates, stone slates, shingles or tiles in lapped rows."""
    rng = k.rng
    T = COVERS[cover]
    show, long_, widths = {"slate": (0.165, 0.42, (0.17, 0.31)), "stone": (0.20, 0.46, (0.22, 0.42)), "shingle": (0.15, 0.42, (0.09, 0.19)), "tile": (0.30, 0.36, (0.205, 0.205))}[cover]
    top = s.end(T + 0.03)
    base = np.column_stack([s.u, s.up, s.n])
    rows = np.arange(-s.eave - 0.03, top - 0.05, show)
    for i, d in enumerate(rows):
        a, b = (float(x) for x in s.sides(d + 0.5 * show, T))
        x = a - 0.02 - (0.5 * widths[0] * (i % 2) if cover != "tile" else 0.0)
        L = min(long_, top - d + 0.04)
        items = []
        while x < b:
            w = rng.uniform(*widths)
            lo, hi = max(x, a - 0.02), min(x + w, b + 0.02)
            if hi - lo > 0.045:
                items.append((0.5 * (lo + hi), hi - lo))
            x += w
        if not items:
            continue
        xs = np.array([q[0] for q in items])
        go = ok(s, xs, np.full(len(xs), d + 0.1), s.at(xs, d + 0.1, T))
        for (m, w), g in zip(items, go, strict=True):
            j6, j3, r1, r2, r3, r4 = rng.integers(6), rng.integers(3), rng.normal(0, 0.006), rng.normal(0, 0.0015), rng.normal(0, 0.012), rng.random()
            tn = rng.uniform(0.75, 1.25)
            if not g:
                continue
            tilt = np.array([[1, -r3, 0], [r3, 1, 0.056], [0, -0.056, 1]])  # its tail lies on the row below
            c = s.at(m, d + 0.5 * L + r1, T + (0.016 if cover != "stone" else 0.024) + r2)
            f = np.array([1.0 if r4 < 0.5 else -1.0, 1, 1])
            if cover in ("slate", "stone"):
                tone = SLATES[j3] * tn if cover == "slate" else np.array([0.33, 0.29, 0.21]) * tn
                k.add(f"slate{j6}", c, (base @ tilt) * f, ((w - 0.004) / 0.26, L / 0.42, 1 if cover == "slate" else 1.9), tone * tint, r4**2 * 2 * moss, ((w - 0.004) / 0.26, 1, 1))
            elif cover == "shingle":
                k.add(f"shingle{j6}", c - s.n * 0.004, base @ tilt @ rot(2, np.pi / 2 if r4 < 0.5 else -np.pi / 2), (L / 0.42, (w - 0.005) / 0.14, 1.0), OAK_OUT * 1.15 * tint * tn, r4**2 * 1.5 * moss, (L, w / 0.2, 1))
            else:
                k.add(f"tile{j3}", s.at(m, d + 0.5 * L + r1, T - 0.012), base @ tilt, (w / 0.20, L / 0.36, 0.85), tile_tone(rng) * tint, r4**2 * 1.5 * moss, (w, L, 1))
                k.add(f"tile{(j3 + 1) % 3}", s.at(m + 0.5 * w, d + 0.5 * L + r1, T + 0.050), base @ tilt @ np.diag([1.0, -1.0, -1.0]), (w / 0.20, L / 0.36, 0.7), tile_tone(rng) * tint * 0.9, moss, (w, L, 1))


def boards(k: Kit, s: Slope, ok, tint, metal=False, paint=(0.45, 0.46, 0.46)) -> None:
    """Boards or folded metal running up the slope."""
    rng = k.rng
    T = COVERS["metal" if metal else "board"]
    x, i = -s.verge[0], 0
    while x < s.length + s.verge[1] - 0.02:
        w = 0.55 if metal else rng.uniform(0.19, 0.26)
        w = min(w, s.length + s.verge[1] - x)
        m = x + 0.5 * w
        # as far up as its sides allow
        d1 = s.end(T)
        if s.pull[0] and m < s.length / 2:
            d1 = min(d1, (m / s.pull[0] + T * s.s) / s.c)
        if s.pull[1] and m > s.length / 2:
            d1 = min(d1, ((s.length - m) / s.pull[1] + T * s.s) / s.c)
        d0 = -s.eave - 0.02
        if d1 - d0 > 0.1:
            n = max(1, math.ceil((d1 - d0) / 1.2))
            for j in range(n):
                p, q = d0 + (d1 - d0) * j / n, d0 + (d1 - d0) * (j + 1) / n
                if not ok(s, np.array([m]), np.array([0.5 * (p + q)]), s.at(np.array([m]), 0.5 * (p + q), T))[0]:
                    continue
                if metal:
                    k.block("panel", s.at(m, 0.5 * (p + q), T + 0.008), (w - 0.004, q - p, 0.02), np.column_stack([s.u, s.up, s.n]), np.asarray(paint) * tint * rng.uniform(0.93, 1.05))
                    k.block("panel", s.at(x, 0.5 * (p + q), T + 0.03), (0.035, q - p, 0.06), np.column_stack([s.u, s.up, s.n]), np.asarray(paint) * tint * 0.9)
                else:
                    k.plank(s.at(m, 0.5 * (p + q), T + 0.013 + 0.016 * (i % 2)), s.up, s.n, (q - p, w + 0.03 * (i % 2), 0.026), OAK_OUT * tint, 0.25)
        x += w
        i += 1


def ridge(k: Kit, roof: Roof, ok, tint, moss) -> None:
    """What covers the ridge: a folded coat of straw held by split hazel, or stones, tiles or boards."""
    rng = k.rng
    tops = [s for s in roof.slopes if s.ridge]
    if len(tops) < 2 or roof.kind in ("pyramid", "cone"):
        return
    s = max(tops, key=lambda q: float(q.sides(q.reach)[1] - q.sides(q.reach)[0]))
    straw = roof.cover == "thatch"
    T = COAT if straw else COVERS[roof.cover]
    a, b = (float(x) for x in s.sides(s.end(T), T))
    if b - a < 0.15:
        return
    peak = s.at(0.0, s.end(T), T)
    across = np.array([-s.u[1], s.u[0], 0.0])
    base = np.column_stack([s.u, across, [0, 0, 1.0]])
    good = lambda x: ok(s, np.array([x]), np.array([s.reach - 0.15]), (peak + s.u * x)[None])[0]  # noqa: E731
    if straw:
        ky, kz = s.c / math.cos(FIFTY), s.s / math.sin(FIFTY)
        for i, x in enumerate(np.arange(a + 0.18, b - 0.1, 0.28)):
            x_ = min(x, b - 0.19)
            m = base * np.array([1, rng.choice([-1, 1]), 1]) if rng.random() < 0.5 else base @ rot(2, np.pi)
            tn = straw_tone(rng, tint) * 1.12
            if good(x_):
                k.add(f"ridge{i % 3}", peak + s.u * x_ + np.array([0, 0, 0.055 - 0.085 + float(sag(x_ + s.o[0], s.reach)[0])]), m, (1, ky, kz), tn, 0.2 * moss)
        lift = 0.045
        for sd in (-1, 1):
            up = np.array([0, 0, s.s]) - across * sd * s.c
            n = np.array([0, 0, s.c]) + across * sd * s.s
            for d in (0.20, 0.50):
                for x in np.arange(a + 0.4, b, 0.74):
                    x_ = min(x, b - 0.38)
                    if good(x_):
                        k.add(f"rod{rng.integers(3)}", peak + s.u * x_ - up * d + n * lift, frame(s.u, up), (0.82, 1, 1), OAK_OUT * 1.5, 0.1)
            for x in np.arange(a + 0.12, b - 0.25, 0.25):
                p, q = peak + s.u * x - up * 0.20, peak + s.u * (x + 0.25) - up * 0.50
                if good(x):
                    for u0, u1 in ((p, q), (p + s.u * 0.25, q - s.u * 0.25)):
                        k.add(f"rod{rng.integers(3)}", 0.5 * (u0 + u1) + n * (lift + 0.006), frame(u1 - u0, n), (float(np.linalg.norm(u1 - u0)) * 1.03, 0.8, 0.8), OAK_OUT * 1.5, 0.1)
        return
    if roof.cover == "tile":
        for x in np.arange(a + 0.15, b - 0.05, 0.31):
            if good(x):
                k.add(f"tile{rng.integers(3)}", peak + s.u * x + np.array([0, 0, 0.005]), base @ rot(2, np.pi / 2), (1.45, 1.0, 1.25), tile_tone(rng) * tint, moss)
        return
    step = 0.45 if roof.cover in ("slate", "stone") else 1.4
    for x in np.arange(a, b - 0.02, step):
        w = min(step, b - x)
        if not good(x + 0.5 * w):
            continue
        for sd in (-1, 1):
            n = np.array([0, 0, s.c]) + across * sd * s.s
            up = np.array([0, 0, s.s]) - across * sd * s.c
            c = peak + s.u * (x + 0.5 * w) + np.array([0, 0, 0.030]) - up * 0.075 + n * 0.012
            if roof.cover == "metal":
                k.block("panel", c, (w, 0.2, 0.02), np.column_stack([s.u, up, n]), (0.4, 0.41, 0.41))
            else:
                k.plank(c, s.u, n, (w - 0.003, 0.18, 0.022), OAK_OUT if roof.cover in ("shingle", "board") else SLATES[1] * 1.2, 0.2)


def structure(k: Kit, roof: Roof, ok_rafter, oak=OAK_IN, every=0.56, battens=True) -> None:
    """Rafters under every slope and, where the room is open to the roof, battens on them."""
    rng = k.rng
    for s in roof.slopes:
        x, i = 0.25, 0
        while x < s.length - 0.1:
            lo, hi = -s.eave + 0.04, s.reach + 0.02
            if s.pull[0] and x < s.length / 2:
                hi = min(hi, x / s.pull[0] / s.c)
            if s.pull[1] and x > s.length / 2:
                hi = min(hi, (s.length - x) / s.pull[1] / s.c)
            if hi - lo > 0.3:
                got = ok_rafter(s, x, i, lo, hi)
                if got:
                    k.beam(s.at(x, got[0], -0.055), s.at(x, got[1], -0.055), 0.085, 0.10, up=s.n, tone=np.asarray(oak) * 0.8)
            x += every
            i += 1
        if battens and roof.cover == "thatch":
            for d in np.arange(0.3, s.reach, 0.27):
                a, b = (float(q) for q in s.sides(d))
                for x in np.arange(max(a, 0.0) + 0.6, min(b, s.length), 1.1):
                    if ok_rafter(s, x, -1, d, d):
                        k.add(f"rod{rng.integers(3)}", s.at(x, d, 0.004), frame(s.u, s.up), (1.2, 2.2, 2.2), oak)


def edge(k: Kit, roof: Roof, ok, oak=OAK_OUT, fascia=True, barge=True, gutter=False) -> None:
    """Boards along the eaves and up the gable edges, and a gutter."""
    for s in roof.slopes:
        T = COVERS[roof.cover]
        a, b = (float(x) for x in s.sides(-s.eave, 0))
        m = lambda x, d: ok(s, np.array([x]), np.array([d]), s.at(np.array([x]), d, 0))[0]  # noqa: E731
        if fascia:
            n = max(1, math.ceil((b - a) / 3.0))
            for i in range(n):
                p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                if m(0.5 * (p + q), -s.eave + 0.05):
                    k.plank(s.at(0.5 * (p + q), -s.eave - 0.012, T * 0.5 - 0.045), s.u, -s.up, (q - p - 0.003, 0.16, 0.024), oak, 0.1)
        if gutter:
            for x in np.arange(a + 0.5, b, 1.0):
                if m(min(x, b - 0.5), -s.eave + 0.05):
                    k.add("tile0", s.at(min(x, b - 0.5), -s.eave - 0.08, -0.03), np.column_stack([np.cross(s.u, [0, 0, -1.0]), s.u, [0, 0, -1.0]]), (0.7, 1.02 / 0.36, 0.8), (0.16, 0.12, 0.10))
        if barge:
            for x, pl, o in ((a, s.pull[0], -1), (b, s.pull[1], 1)):
                if not pl:
                    n = max(1, math.ceil((s.reach + s.eave) / 3.0))
                    for i in range(n):
                        p, q = -s.eave + (s.reach + s.eave) * i / n, -s.eave + (s.reach + s.eave) * (i + 1) / n
                        if m(x - o * 0.1, 0.5 * (p + q)):
                            k.plank(s.at(x + o * 0.012, 0.5 * (p + q), T * 0.5 - 0.055), s.up, s.u * o, (q - p, 0.19, 0.026), oak, 0.1)


def make(k: Kit, roof: Roof, there: Callable | None = None, ok_rafter: Callable | None = None, tint=(1.0, 1.0, 1.0), moss=0.5, skin=True, open_=True, paint=(0.45, 0.46, 0.46), gutter=False) -> None:
    """A whole roof. ``there(slope, a, d, P)``: which places on it are still there; ``skin`` False: the slabs alone."""
    yes = lambda s, a, d, P: np.ones(len(np.atleast_1d(a)), bool)  # noqa: E731
    ok = there or yes
    tint = np.asarray(tint, float)
    c = roof.cover
    under = {"thatch": (0.215, 0.165, 0.105), "metal": (0.5, 0.5, 0.5)}.get(c, tuple(OAK_IN * 1.2))
    far = {"thatch": np.array([0.15, 0.13, 0.095]), "slate": SLATES[0], "tile": np.array([0.34, 0.14, 0.075]), "stone": np.array([0.28, 0.25, 0.18]), "metal": np.asarray(paint), "turf": np.array([0.06, 0.07, 0.025])}.get(c, OAK_OUT)
    for s in roof.slopes:
        slab(k, s, c, there, ((*(far * tint if not skin or c == "turf" else np.asarray(under)), 0.0), (*under, 0.0)))
    if not skin:
        return
    structure(k, roof, ok_rafter or (lambda s, x, i, a, b: (a, b)), battens=open_ and k.rooms)
    for s in roof.slopes:
        if c == "thatch":
            thatch(k, s, ok, tint, moss)
        elif c in ("slate", "stone", "shingle", "tile"):
            laid(k, s, c, ok, tint, moss)
        elif c in ("board", "metal"):
            boards(k, s, ok, tint, c == "metal", paint)
    if c != "turf":
        hips(k, roof, ok, tint, moss)
        ridge(k, roof, ok, tint, moss)
    if c not in ("thatch",):
        edge(k, roof, ok, fascia=c != "metal", barge=c != "metal", gutter=gutter)
