# SPDX-License-Identifier: GPL-3.0-or-later
"""Shaping many thin curves at once: hair, grass, vines, twigs (docs/PLANTS.md). Every function takes :class:`Lines` and gives new
positions of the same points. A curve starts at its root, which stays where it is unless a function says otherwise."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-12
KINKS = ("wave", "curl", "zigzag", "braid", "spiral", "bend")


class Lines:
    """Curves one after another: ``P`` (n, 3) and ``at``, where each starts (one more entry than there are curves)."""

    def __init__(self, P: np.ndarray, at: np.ndarray):
        self.P, self.at = np.asarray(P, np.float64), np.asarray(at, np.int64)
        self.n = np.diff(self.at)
        self.count = len(self.n)
        self.curve = np.repeat(np.arange(self.count), self.n)
        self.first, self.last = self.at[:-1], self.at[1:] - 1
        self.s, self.length = self.along(self.P)
        L = self.length[self.curve]
        self.u = np.where(L > 0, self.s / np.where(L > 0, L, 1.0), 0.0)

    @property
    def root(self) -> np.ndarray:
        return self.P[self.first]

    @property
    def tip(self) -> np.ndarray:
        return self.P[self.last]

    def along(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.total(np.linalg.norm(self.steps(P), axis=1))
        return s, s[self.last]

    def steps(self, P: np.ndarray) -> np.ndarray:
        """From the point before to each point; 0 at a root."""
        d = np.zeros_like(P)
        d[1:] = P[1:] - P[:-1]
        d[self.first] = 0.0
        return d

    def total(self, a: np.ndarray) -> np.ndarray:
        """Running sums along each curve."""
        c = np.cumsum(a, axis=0)
        return c - (c[self.first] - a[self.first])[self.curve]

    def tangent(self, P: np.ndarray | None = None) -> np.ndarray:
        """Unit direction at each point: across its two neighbours."""
        P = self.P if P is None else P
        i = np.arange(len(P))
        return unit(P[np.minimum(i + 1, self.last[self.curve])] - P[np.maximum(i - 1, self.first[self.curve])])

    def frames(self, up: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(side, other side, direction) at each point, carried along the curve without twist."""
        T = self.tangent()
        t0 = T[self.first]
        if up is None:
            up = np.where(np.abs(t0[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        a = np.cross(up, t0)
        weak = np.linalg.norm(a, axis=1) < 1e-6
        a[weak] = np.cross([1.0, 0.0, 0.0], t0[weak]) + 1e-9
        A = np.zeros_like(self.P)
        A[self.first] = a = unit(a)
        for j in range(1, int(self.n.max(initial=1))):  # (double reflection: Wang and others 2008)
            c = np.flatnonzero(self.n > j)
            i = self.first[c] + j
            v = self.P[i] - self.P[i - 1]
            vv = np.maximum(np.einsum("ij,ij->i", v, v), EPS)[:, None]
            r = A[i - 1]
            r = r - 2 * np.einsum("ij,ij->i", v, r)[:, None] / vv * v
            t = T[i - 1] - 2 * np.einsum("ij,ij->i", v, T[i - 1])[:, None] / vv * v
            w = T[i] - t
            ww = np.maximum(np.einsum("ij,ij->i", w, w), EPS)[:, None]
            r = r - 2 * np.einsum("ij,ij->i", w, r)[:, None] / ww * w
            A[i] = unit(r - np.einsum("ij,ij->i", r, T[i])[:, None] * T[i])
        return A, np.cross(T, A), T

    def sample(self, a: np.ndarray, curve: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """``a`` (one row a point) ``dist`` metres along curve number ``curve``."""
        from .path_nodes import _between

        k, j, f = _between(self.s, self.length, self.at, curve, dist)
        if a.ndim > 1:
            f = f[:, None]
        return a[k] * (1 - f) + a[j] * f

    def keep(self, P: np.ndarray, on: bool = True, pin: float = 0.0) -> np.ndarray:
        """``P`` with every step as long as it was, held still at ``pin`` (0 the root, 1 the tip)."""
        if not on:
            return P
        old = np.linalg.norm(self.steps(self.P), axis=1)
        d = unit(self.steps(P), self.steps(self.P)) * old[:, None]
        out = P[self.first][self.curve] + self.total(d)
        if pin > 0:
            where, c = pin * self.length, np.arange(self.count)
            out += (self.sample(P, c, where) - self.sample(out, c, where))[self.curve]
        return out


def unit(v: np.ndarray, spare: np.ndarray | None = None) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    out = v / np.maximum(n, EPS)
    if spare is not None:
        bad = n[..., 0] < 1e-10
        out[bad] = unit(np.broadcast_to(spare, v.shape)[bad])
    return out


def ramp(u: np.ndarray, shape: float) -> np.ndarray:
    """0 at the root to 1 at the tip. ``shape`` 0 is even; towards 1 it acts from the root on, towards -1 only near the tip."""
    if shape >= 1:
        return np.ones_like(u)
    return np.clip(u, 0.0, 1.0) ** ((1.0 - shape) / max(1.0 + shape, 1e-3))


def turned(v: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """``v`` turned about unit axes by angles (radians)."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(axis, v) * s + axis * np.einsum("ij,ij->i", axis, v)[:, None] * (1 - c)


def _col(a) -> np.ndarray:
    a = np.asarray(a, float)
    return a[:, None] if a.ndim == 1 else a


# -- which curves belong together -----------------------------------------------------------------------------------
def guides(L: Lines, distance: float, seed: int = 0, may=None, group=None) -> np.ndarray:
    """The curve that leads each curve: leaders stand at least ``distance`` apart, the others follow the nearest.
    ``may``: which curves may lead. ``group``: a curve only follows one of its own group."""
    if not L.count:
        return np.zeros(0, np.int64)
    group = np.zeros(L.count, np.int64) if group is None else np.asarray(group)
    out = np.arange(L.count)
    order = np.random.default_rng(seed).permutation(L.count)
    may = np.ones(L.count, bool) if may is None else np.asarray(may, bool)
    for g in np.unique(group):
        mine = order[(group[order] == g)]
        lead = mine[may[mine]]
        if not len(lead):
            continue
        tree, free, chosen = cKDTree(L.root[lead]), np.ones(len(lead), bool), []
        if distance > 0:
            for i in range(len(lead)):
                if free[i]:
                    chosen.append(i)
                    free[tree.query_ball_point(L.root[lead[i]], distance)] = False
        else:
            chosen = list(range(len(lead)))
        lead = lead[chosen]
        out[mine] = lead[cKDTree(L.root[lead]).query(L.root[mine])[1]]
        out[lead] = lead
    return out


def _guide_at(L: Lines, guide: np.ndarray, a: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """``a`` on each point's leading curve, as far along."""
    g = guide[L.curve]
    return L.sample(a, g, np.minimum(L.s if dist is None else dist, L.length[g]))


# -- shaping --------------------------------------------------------------------------------------------------------
def blend(L, factor, radius: float, neighbours: int, keep=True):
    """Each curve takes the shape of those that grow near it."""
    k = min(int(neighbours) + 1, L.count)
    if k < 2 or radius <= 0:
        return L.P
    d, j = cKDTree(L.root).query(L.root, k=k, distance_upper_bound=radius)
    off = L.P - L.root[L.curve]
    total, weight = np.zeros_like(off), np.zeros(len(off))
    for c in range(k):
        ok = np.isfinite(d[:, c])
        w = np.where(ok, 1.0 - np.minimum(np.where(ok, d[:, c], 0.0) / radius, 1.0) * 0.999, 0.0)[L.curve]
        who = np.where(ok, np.minimum(j[:, c], L.count - 1), 0)[L.curve]
        total += w[:, None] * L.sample(off, who, L.u * L.length[who])
        weight += w
    return L.keep(L.root[L.curve] + off + _col(factor) * (total / np.maximum(weight, EPS)[:, None] - off), keep)


def clump(L, guide, factor, shape=0.0, tip_spread=0.0, offset=0.0, falloff=0.0, threshold=np.inf, keep=True, seed=0):
    """Curves gather to the one that leads them. ``falloff``: less for those that start further off."""
    apart = np.linalg.norm(L.root - L.root[guide], axis=1)
    f = np.asarray(factor, float) * ramp(L.u, shape)
    f = f * np.where(apart <= threshold, 1.0, 0.0)[L.curve]
    if falloff > 0:
        f = f * np.exp(-apart / falloff)[L.curve]
    to = _guide_at(L, guide, L.P)
    r = np.random.default_rng(seed).normal(size=(L.count, 3))
    r[guide == np.arange(L.count)] = 0.0
    to = to + r[L.curve] * (tip_spread * L.u + offset * np.minimum(L.u * 4, 1.0))[:, None]
    return L.keep(L.P + _col(f) * (to - L.P), keep)


def curl(L, guide, factor, start=0.0, radius=0.01, first=1.0, last=1.0, frequency=5.0, random=0.0, seed=0):
    """Curves wind round the one that leads them, together, like a ringlet."""
    A, B, _T = L.frames()
    A, B = unit(_guide_at(L, guide, A)), unit(_guide_at(L, guide, B))
    v = np.clip((L.u - start) / max(1.0 - start, EPS), 0.0, 1.0)
    turn = 2 * np.pi * (frequency * v + random * np.random.default_rng(seed).random(L.count)[guide][L.curve])
    r = radius * (first + (last - first) * v) * np.minimum(v * 6, 1.0) * np.asarray(factor, float)
    return L.P + (r * np.cos(turn))[:, None] * A + (r * np.sin(turn))[:, None] * B


def _wiggle(L, seed: int, scale: float, along: float, each: float, space_from: np.ndarray) -> np.ndarray:
    """Smooth random vectors (-1 to 1): alike for near curves unless ``each`` sets every curve apart."""
    r = np.random.default_rng(seed)
    q = space_from * scale + (r.random((L.count, 3)) * 1000.0 * each)[L.curve]
    q = np.column_stack([q, L.s * scale * along])
    out = np.zeros_like(L.P)
    for octave in range(2):
        w = r.normal(size=(12, 4)) * 2.0 * 2**octave
        phase = r.random((12, 3)) * 2 * np.pi
        out += np.sin((q @ w.T)[:, :, None] + phase).sum(1) / (12**0.5) * 0.5**octave
    return out / 1.2


def noise(L, factor, distance=0.01, shape=0.0, scale=10.0, along=1.0, each=0.0, cumulative=False, keep=True, seed=0):
    """A smooth random sway. ``cumulative``: each step adds to the one before, so curves wander off."""
    d = _wiggle(L, seed, scale, along, each, L.root[L.curve])
    d = d * _col(distance * np.asarray(factor, float) * ramp(L.u, shape))
    if cumulative:
        d[L.first] = 0.0
        d = L.total(d / np.maximum(L.n - 1, 1)[L.curve][:, None])
    else:
        d = d - (d[L.first])[L.curve] * (1 - L.u)[:, None]
    return L.keep(L.P + d, keep)


def frizz(L, factor, distance=0.002, shape=0.0, cumulative=False, keep=True, seed=0):
    """Every point nudged by itself."""
    d = np.random.default_rng(seed).normal(size=L.P.shape) * _col(distance * np.asarray(factor, float) * ramp(L.u, shape))
    d[L.first] = 0.0
    if cumulative:
        d = L.total(d) / np.sqrt(np.maximum(L.n, 1))[L.curve][:, None]
    return L.keep(L.P + d, keep)


def braid(L, guide, factor, start=0.1, radius=0.01, shape=0.0, frequency=5.0, low=1.0, high=1.0, thickness=0.5, thickness_shape=0.0,
          asymmetry=0.0, flare=0.1, opening=0.5, seed=0):
    """Three locks plaited over and under along the curve that leads each tuft. ``frequency``: crossings of one lock along it.
    ``flare``: the loose end past the tie, as a share of the length; ``opening``: how far it spreads."""
    A, B, _T = L.frames()
    A, B, C = unit(_guide_at(L, guide, A)), unit(_guide_at(L, guide, B)), _guide_at(L, guide, L.P)
    rng = np.random.default_rng(seed)
    size = np.bincount(guide, minlength=L.count)
    order = np.lexsort((rng.random(L.count), guide))  # deal the curves of a tuft over its three locks
    rank = np.empty(L.count, np.int64)
    rank[order] = np.arange(L.count) - np.repeat(np.concatenate([[0], np.cumsum(size)])[:-1], size)
    lock = rank % 3
    a, r = rng.random(L.count) * 2 * np.pi, np.sqrt(rng.random(L.count))
    end = 1.0 - flare
    v = np.clip((L.u - start) / max(end - start, EPS), 0.0, 1.0)
    t = 2 * np.pi * (frequency * v + (lock / 3.0)[L.curve])
    wide = radius * (low + (high - low) * v) * (1.0 - max(shape, 0.0) * v) * (1.0 + min(shape, 0.0) * (1 - v))
    fat = radius * thickness * (1.0 - max(thickness_shape, 0.0) * v) * (1.0 + min(thickness_shape, 0.0) * (1 - v))
    x = wide * (np.sin(t) + asymmetry * 0.3 * np.cos(2 * t))
    y = wide * 0.5 * np.sin(2 * t)
    out = np.clip((L.u - end) / max(flare, EPS), 0.0, 1.0) if flare > 0 else np.zeros(len(L.u))
    spread = 1.0 + (opening * radius / max(radius * thickness, EPS)) * out * 2
    x = x * (1 - out) + (fat * spread * r[L.curve] * np.cos(a)[L.curve])
    y = y * (1 - out) + (fat * spread * r[L.curve] * np.sin(a)[L.curve])
    into = np.asarray(factor, float) * smooth01(np.clip((L.u - start) / max(0.08, EPS) + 0.5, 0.0, 1.0)) * (L.u > 0)
    lone = (size[guide] < 3)[L.curve]  # (nothing to plait)
    into = np.where(lone, 0.0, into)
    return L.P + _col(into) * (C + x[:, None] * A + y[:, None] * B - L.P)


def smooth01(x: np.ndarray) -> np.ndarray:
    return x * x * (3 - 2 * x)


def displace(L, by: np.ndarray, factor, shape=0.0):
    """Moved by a vector, more towards the tip."""
    return L.P + by * _col(np.asarray(factor, float) * ramp(L.u, shape))


def roll(L, length=0.1, radius=0.02, depth=0.0, taper=0.0, variation=0.0, retain=False, direction=0.0, random=0.0, seed=0, up=None, factor=1.0):
    """The last ``length`` metres roll up round a circle. ``taper``: tighter towards the tip. ``depth``: metres sideways a turn.
    ``retain``: the curve keeps the bends it had."""
    rng = np.random.default_rng(seed)
    A, B, T = L.frames(up)
    a = np.radians(direction) + random * 2 * np.pi * rng.random(L.count)
    axis = unit(np.cos(a)[:, None] * A[L.first] + np.sin(a)[:, None] * B[L.first])
    long = np.minimum(length * (1.0 + variation * (2 * rng.random(L.count) - 1)), L.length)
    begin = (L.length - long)[L.curve]
    w = np.clip((L.s - begin) / np.maximum(long, EPS)[L.curve], 0.0, 1.0)
    d = L.steps(L.P)
    ds = np.linalg.norm(d, axis=1)
    inside = np.clip((L.s - begin) / np.maximum(ds, EPS), 0.0, 1.0)
    tight = ds * inside / np.maximum(radius * (1.0 - taper * w), 1e-5)
    factor = np.asarray(factor, float)
    bend = (L.total(tight) - 0.5 * tight) * factor  # (each step points along its middle)
    if not retain:  # the rolled part starts from the direction the curve has where it begins
        t0 = L.sample(T, np.arange(L.count), np.maximum(L.length - long, 0.0))
        flat = unit(t0 - np.einsum("ij,ij->i", t0, axis)[:, None] * axis, t0)
        full = d + _col(factor) * (flat[L.curve] * ds[:, None] - d)
        d = np.where((inside > 0)[:, None], unit(full, d) * ds[:, None], d)
    d = turned(d, axis[L.curve], np.where(inside > 0, bend, 0.0))
    if depth:
        d = d + axis[L.curve] * (depth * L.steps(bend[:, None])[:, 0] / (2 * np.pi))[:, None] * (inside > 0)[:, None]
    return L.root[L.curve] + L.total(d)


def rotate(L, axis: np.ndarray, angle, random=0.0, lock_ends=False, seed=0, factor=1.0):
    """Each curve turned about a line through its root; ``lock_ends``: about the line from root to tip."""
    if lock_ends:
        axis = L.tip - L.root
    a = np.asarray(angle, float) * np.ones(L.count) + random * (2 * np.random.default_rng(seed).random(L.count) - 1)
    return L.root[L.curve] + turned(L.P - L.root[L.curve], unit(axis, np.array([0.0, 0.0, 1.0]))[L.curve], a[L.curve] * factor)


def twist(L, guide, angle, shape=0.0, factor=1.0):
    """A tuft wrung like a rope: every curve goes round the one that leads it, further towards the tip."""
    A, B, T = L.frames()
    C, T = _guide_at(L, guide, L.P), unit(_guide_at(L, guide, T))
    return C + turned(L.P - C, T, np.asarray(factor, float) * angle * ramp(L.u, shape))


def kink(L, kind, amplitude=0.01, frequency=5.0, shape=0.0, flat=0.0, random=0.0, axis=0.0, axis_random=0.0, seed=0, factor=1.0):
    """A regular shape along each curve."""
    rng = np.random.default_rng(seed)
    A, B, _T = L.frames()
    a = np.radians(axis) + axis_random * 2 * np.pi * rng.random(L.count)
    c, s = np.cos(a)[L.curve][:, None], np.sin(a)[L.curve][:, None]
    A, B = A * c + B * s, B * c - A * s
    size = amplitude * (1.0 + random * (2 * rng.random(L.count) - 1))[L.curve] * np.asarray(factor, float) * ramp(L.u, shape)
    t = 2 * np.pi * frequency * L.u
    if kind == "wave":
        x, y = np.sin(t), np.zeros(len(t))
    elif kind == "zigzag":
        x, y = 2 / np.pi * np.arcsin(np.sin(t)), np.zeros(len(t))
    elif kind == "curl":
        x, y = np.cos(t), np.sin(t)
    elif kind == "braid":
        t = t + 2 * np.pi * (np.arange(L.count) % 3 / 3.0)[L.curve]
        x, y = np.sin(t), 0.5 * np.sin(2 * t)
    elif kind == "spiral":  # the tip winds in, like a fern
        w = np.clip((L.u - 0.5) * 2, 0.0, 1.0)
        return _wind_in(L, A, B, amplitude, frequency, w, np.asarray(factor, float))
    else:
        x, y = L.u**2, np.zeros(len(t))
    keep = 1.0 - flat
    size = size * np.minimum(L.u * 8, 1.0) if kind in ("curl", "braid") else size
    return L.P + (size * x)[:, None] * A + (size * y * keep)[:, None] * B


def _wind_in(L, A, B, radius, turns, w, factor):
    d = L.steps(L.P)
    ds = np.linalg.norm(d, axis=1)
    half = (L.length * 0.5)[L.curve]
    rate = np.where(w > 0, 2 * np.pi * turns * 2 * w / np.maximum(half, EPS), 0.0)
    d = turned(d, B, L.total(rate * ds) * factor)
    return L.root[L.curve] + L.total(d)


def smooth(L, amount, shape=1.0, iterations=5, weight=0.5, lock_tips=False, keep=False):
    """Bends evened out, a little every time round."""
    P = L.P.copy()
    i = np.arange(len(P))
    before, after = np.maximum(i - 1, L.first[L.curve]), np.minimum(i + 1, L.last[L.curve])
    f = np.asarray(amount, float) * ramp(L.u, shape) * weight
    f = np.broadcast_to(f, len(P)).copy()
    f[L.first] = 0.0
    tips = L.last
    for _ in range(int(iterations)):
        to = 0.5 * (P[before] + P[after])
        long = tips[L.n > 2]  # a tip goes on the way the two points before it do
        to[tips] = P[tips]
        if not lock_tips:
            to[long] = 2 * P[long - 1] - P[long - 2]
        P = P + f[:, None] * (to - P)
    return L.keep(P, keep)


def straighten(L, amount, shape=1.0, keep=True):
    """Pulled towards the straight line from root to tip."""
    line = L.root[L.curve] + (L.tip - L.root)[L.curve] * L.u[:, None]
    return L.keep(L.P + _col(np.asarray(amount, float) * ramp(L.u, shape)) * (line - L.P), keep)


def shrinkwrap(L, surface, factor, offset=0.0, above=False, smoothing=0, lock_roots=True):
    """Pulled onto a surface (``surface.query``), ``offset`` metres off it. ``above``: only what is under it comes up."""
    d, n, _p = surface.query(L.P)
    move = (offset - d)[:, None] * n
    if above:
        move[d >= offset] = 0.0
    move = move * _col(factor)
    if lock_roots:
        move[L.first] = 0.0
    if smoothing:
        M = Lines(L.P, L.at)
        M.P = move
        move = smooth(M, 1.0, 1.0, smoothing, 0.5, lock_tips=False)
        if above:  # still out of the surface afterwards
            P = L.P + move
            d, n, _p = surface.query(P)
            out = d < offset
            if lock_roots:
                out[L.first] = False
            move[out] += ((offset - d)[:, None] * n)[out]
    return L.P + move


def cut(L, length: np.ndarray, scale=False, pin=0.0) -> np.ndarray:
    """New positions of curves that are ``length`` metres long. ``scale``: the whole curve shrinks or grows and keeps its shape;
    else the end is cut (or goes on straight) and the points spread along what is left."""
    length = np.maximum(np.asarray(length, float), 0.0)
    share = length / np.maximum(L.length, EPS)
    if scale:
        at = L.sample(L.P, np.arange(L.count), pin * L.length)[L.curve]
        return at + (L.P - at) * share[L.curve][:, None]
    first = pin * np.maximum(L.length - length, 0.0)  # (pin 1: cut from the root's side)
    dist = first[L.curve] + L.u * length[L.curve]
    P = L.sample(L.P, L.curve, np.minimum(dist, L.length[L.curve]))
    more = np.maximum(dist - L.length[L.curve], 0.0)
    if more.any():
        P = P + unit(L.P[L.last] - L.P[np.maximum(L.last - 1, L.first)])[L.curve] * more[:, None]
    return P


def copies(L, amount: int, radius: float, shape=0.0, tip_round=0.0, even=True, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """(positions, which curve each new curve came from): ``amount`` curves round every curve, in a tuft ``radius`` thick.
    ``shape``: 0 even over the tuft, below towards its middle, above towards its rim. ``tip_round``: the tuft closes to a
    rounded end. ``even``: as thick at the tip as at the root; else it narrows to a point."""
    amount = max(int(amount), 1)
    A, B, _T = L.frames()
    rng = np.random.default_rng(seed)
    a = rng.random((amount, L.count)) * 2 * np.pi
    r = rng.random((amount, L.count)) ** (0.5 * 4.0**-shape) * radius
    r[0] = 0.0  # the curve itself stays
    thick = np.ones(len(L.u)) if even else 1.0 - L.u
    out = []
    for i in range(amount):
        ri = (r[i][L.curve]) * thick
        P = L.P + (ri * np.cos(a[i])[L.curve])[:, None] * A + (ri * np.sin(a[i])[L.curve])[:, None] * B
        if tip_round > 0:
            short = 1.0 - tip_round * (1.0 - np.sqrt(np.maximum(1.0 - (r[i] / max(radius, EPS)) ** 2, 0.0))) * np.minimum(radius / np.maximum(L.length, EPS) * 4, 0.5)
            P = cut(Lines(P, L.at), Lines(P, L.at).length * short)
        out.append(P)
    return np.concatenate(out), np.tile(np.arange(L.count), amount)


# -- brushes --------------------------------------------------------------------------------------------------------
BRUSHES = ("comb", "hook", "smooth", "straighten", "pinch", "puff", "grow", "shrink", "slide", "delete", "add", "density")
BRUSH_HELP = {"comb": "curves follow the stroke", "hook": "pulls the tips along and the rest follows", "smooth": "evens bends out",
              "straighten": "takes bends out", "pinch": "gathers curves to the brush; below 0 parts them", "puff": "stands curves up from the surface",
              "grow": "longer", "shrink": "shorter", "slide": "moves whole curves, roots too, over the surface", "delete": "takes curves away",
              "add": "new curves that take after those round them", "density": "thins out; below 0 fills in"}


def _reach(x, path, radius):
    """How strongly a stroke acts at points (1 on its line, 0 at its edge), and the way it goes there."""
    from ..hair.field import _closest_on_polylines

    path = np.asarray(path, float).reshape(-1, 3)
    if len(path) == 1:
        path = np.vstack([path, path])
    d, i, near = _closest_on_polylines(x, path[:-1], path[1:])
    w = smooth01(np.clip(1.0 - d / max(radius, EPS), 0.0, 1.0))
    return w, unit(path[1:] - path[:-1])[i], near


def brush(L: Lines, kind: str, path, radius: float, strength: float = 1.0, up=None, seed: int = 0, surface=None):
    """One stroke: (new positions, which curves stay, new curves' (source, root) or None)."""
    P, stay = L.P, np.ones(L.count, bool)
    path = np.asarray(path, float).reshape(-1, 3)
    move = path[-1] - path[0]
    w, way, near = _reach(L.P, path, radius)
    root_w = _reach(L.root, path, radius)[0] if L.count else np.zeros(0)
    f = w * strength
    if kind == "comb":
        ds = np.linalg.norm(L.steps(P), axis=1)
        d = L.steps(P)
        d = unit(d + way * (f * ds * 2)[:, None], d) * ds[:, None]
        return L.root[L.curve] + L.total(d), stay, None
    if kind == "hook":
        t = _reach(L.tip, path[:1], radius)[0]
        to = L.tip + move * (t * strength)[:, None]
        Q = P + ((to - L.tip)[L.curve]) * _col(L.u)
        return L.keep(Q), stay, None
    if kind == "smooth":
        return smooth(L, np.clip(f, 0, 1), 1.0, 6, 0.5, keep=True), stay, None
    if kind == "straighten":
        return straighten(L, np.clip(f, 0, 1)), stay, None
    if kind == "pinch":
        g = np.clip(f, -1, 1) * L.u
        return L.keep(P + (near - P) * g[:, None]), stay, None
    if kind == "puff":
        up = np.tile([0.0, 0.0, 1.0], (L.count, 1)) if up is None else up
        d, ds = L.steps(P), np.linalg.norm(L.steps(P), axis=1)
        d = unit(d + up[L.curve] * (root_w[L.curve] * strength * ds * 2)[:, None], d) * ds[:, None]
        return L.root[L.curve] + L.total(d), stay, None
    if kind in ("grow", "shrink"):
        by = 1.0 + root_w * strength if kind == "grow" else 1.0 / (1.0 + root_w * max(strength, 0.0))
        return cut(L, L.length * np.maximum(by, 0.0), scale=True), stay, None
    if kind == "slide":
        by = move * _col(_reach(L.root, path[:1], radius)[0] * strength)
        if surface is not None:
            d, n, _p = surface.query(L.root + by)
            by = by - d[:, None] * n + (surface.query(L.root)[0][:, None] * n)
        return P + by[L.curve], stay, None
    if kind == "delete":
        return P, ~(root_w > 0), None
    rng = np.random.default_rng(seed)
    if kind == "density" and strength > 0:
        return P, rng.random(L.count) >= root_w * strength, None
    if kind in ("add", "density"):  # new curves take after a curve near the stroke
        long = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() if len(path) > 1 else 0.0
        near_by = np.flatnonzero(_reach(L.root, path, radius * 3)[0] > 0)
        if not len(near_by):
            return P, stay, None
        if len(near_by) > 2:
            gap = float(np.median(cKDTree(L.root[near_by]).query(L.root[near_by], k=2)[0][:, 1]))
        else:
            gap = radius * 0.5
        want = int(np.clip(abs(strength) * (2 * radius * long + np.pi * radius**2) / max(gap, 1e-5) ** 2 * 0.25, 1, 20_000))
        src = near_by[rng.integers(0, len(near_by), want)]
        s = rng.random(want) * (len(path) - 1)
        k = np.minimum(s.astype(int), max(len(path) - 2, 0))
        mid = path[k] + (path[np.minimum(k + 1, len(path) - 1)] - path[k]) * (s - k)[:, None]
        n = unit(np.zeros((want, 3)) + (np.array([0.0, 0.0, 1.0]) if up is None else up[src]))
        side = unit(np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])))
        a, r = rng.random(want) * 2 * np.pi, np.sqrt(rng.random(want)) * radius
        at = mid + side * (r * np.cos(a))[:, None] + np.cross(n, side) * (r * np.sin(a))[:, None]
        if surface is not None:
            d, m, _p = surface.query(at)
            at = at - d[:, None] * m
        else:  # on the plane of the curve it takes after
            at = at - n * np.einsum("ij,ij->i", at - L.root[src], n)[:, None]
        return P, stay, (src, at)
    raise ValueError(f"no brush {kind!r}")
