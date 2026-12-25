# SPDX-License-Identifier: GPL-3.0-or-later
"""What other peoples and trades build that is no house with four walls: elven homes in great trees and halls of ribs and leaves, orc tents of
hide on poles and giant bones, trophy pikes, mine mouths, shafts, smelters, and dwarven gates in the rock (docs/VILLAGES.md "Peoples").

Every maker draws into a :class:`~orrunfx.village.kit.Kit`: x to the right, y towards the back, the front looks along -y, ground at 0."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from . import parts as S
from . import trees
from . import walls as W
from .kit import OAK_IN, OAK_OUT, Kit, frame, rot, unit

Z = np.array([0.0, 0.0, 1.0])
SILVER = np.array([0.44, 0.42, 0.37])  # the bark of the great trees
PALE = np.array([0.50, 0.465, 0.39])  # weathered wood of the same trees
LEAF = (np.array([0.115, 0.150, 0.030]), np.array([0.205, 0.180, 0.030]), np.array([0.300, 0.205, 0.035]))  # green to gold
HIDES = (np.array([0.235, 0.150, 0.085]), np.array([0.165, 0.105, 0.062]), np.array([0.300, 0.215, 0.135]))
BONE = np.array([0.56, 0.49, 0.36])
BLOOD = np.array([0.150, 0.022, 0.016])
ROCK = np.array([0.225, 0.205, 0.175])
DARK = (0.004, 0.004, 0.004, 0.0)


# -- surfaces --------------------------------------------------------------------------------------------------------------------
def curve(points, n: int) -> np.ndarray:
    """``n`` places along a smooth line through ``points``."""
    q = np.asarray(points, float)
    if len(q) == 2:
        return q[0] + (q[1] - q[0]) * np.linspace(0, 1, n)[:, None]
    from scipy.interpolate import CubicSpline

    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    return CubicSpline(s, q)(np.linspace(0, s[-1], n))


def lattice(k: Kit, look, P, tone, keep=None, wrap=False) -> None:
    """A sheet over a lattice of points (nu, nv, 3); ``keep``: which cells there are; ``wrap``: the last column meets the first."""
    nu, nv = P.shape[:2]
    T = S.grid_tris(nu, nv, wrap)
    if keep is not None:
        T = T[np.tile(np.asarray(keep, bool).ravel(), 2)]
    if len(T):
        k.sheet(look, P.reshape(-1, 3), T, (*tone, 0.0)[:4])


def tube(k: Kit, look, path, r, tone, around=10, lobes=None) -> None:
    """A round thing along ``path`` (n, 3), ``r`` thick at each place; ``lobes(angle, share along)`` makes it thicker here and there."""
    p = np.asarray(path, float)
    n = len(p)
    r = np.broadcast_to(np.asarray(r, float), (n,))
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    side = np.cross(d[0], Z if abs(d[0][2]) < 0.9 else (1.0, 0, 0))
    a = 2 * np.pi * np.arange(around) / around
    sides, f = np.zeros((n, 3)), np.empty((n, around))
    for i in range(n):  # carried along without twist
        x, y, z = d[i]
        c = side[0] * x + side[1] * y + side[2] * z
        side = np.array([side[0] - c * x, side[1] - c * y, side[2] - c * z])
        side /= max(math.sqrt(side[0] ** 2 + side[1] ** 2 + side[2] ** 2), 1e-12)
        sides[i] = side
        f[i] = r[i] * (1.0 if lobes is None else lobes(a, i / max(n - 1, 1)))
    out = p[:, None] + (np.cos(a) * f)[..., None] * sides[:, None] + (np.sin(a) * f)[..., None] * np.cross(d, sides)[:, None]
    lattice(k, look, out, tone, wrap=True)
    for e in (0, n - 1):
        if r[e] > 0.012:
            q = np.vstack([out[e], out[e].mean(0)])
            k.sheet(look, q, np.array([[j, (j + 1) % around, around] for j in range(around)]), (*tone, 0.0)[:4])


def ring(r, z, n=48, wide=1.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([wide * r * np.cos(a), r * np.sin(a), np.full(n, float(z))])


def moved(k: Kit, make: Callable, at, turn=0.0) -> None:
    """Whatever ``make(kit)`` draws, set down at ``at`` and turned."""
    q = Kit((k.seed, repr(tuple(np.round(at, 3)))), k.cell, k.rooms)
    make(q)
    R, at = rot(2, turn), np.asarray(at, float)
    k.names += q.names
    k.A += [R @ a for a in q.A]
    k.P += [R @ np.asarray(p, float) + at for p in q.P]
    k.tone += q.tone
    k.dims += q.dims
    k.member += [k.now] * len(q.names)
    for s in q.sheets:
        g = s.geo
        for name in ("P", "at"):
            g.attribs["point"][name] = (np.asarray(g.attribs["point"][name], float) @ R.T + (at if name == "P" else 0)).astype(np.float32)
        g.attribs["point"]["nr"] = (np.asarray(g.attribs["point"]["nr"], float) @ R.T).astype(np.float32)
        s.member = k.now
        k.sheets.append(s)


# -- elves -----------------------------------------------------------------------------------------------------------------------
def tree(k: Kit, m, t: trees.Tree, rng, leaves: int, ground: float) -> None:
    """Draws a great tree: its wood, thick and thin, its roots, no further than ``ground`` from the middle, and sprays of ``leaves``
    along the shoots."""
    sk, near = t.wood, m.skin
    fine = k.cell < 0.3
    bark = lambda much: (*(SILVER * np.asarray(t.bark) * much), trees.BARKED)  # noqa: E731
    foot = sk.P[sk.parent < 0][0]
    for run in trees.runs(sk):
        stem = sk.parent[run[0]] < 0
        r = sk.R[run].copy()
        if not stem:
            r[0] = min(r[0], 1.7 * r[1])  # a collar where it leaves the wood it grew from
        if r.max() < (0.018 if near else 0.05):
            continue
        p = sk.P[run]
        if stem:
            p = np.vstack([p[0] - Z * 0.4, p])
            r = np.concatenate([r[:1], r])
        if r.max() < 0.09:  # thin wood as it grew
            tube(k, "treebark", p, r, bark(rng.uniform(0.85, 1.05)), 5 if near else 4)
            continue
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        n = max(4, int(way[-1] / ((0.12 if stem else 0.2) if fine else 0.6)))
        u = np.linspace(0, way[-1], n)
        q = curve(p, n) if len(p) > 2 else curve(p[[0, -1]], n)
        big = r.max()
        for w in (0.35, 0.9, 2.3):  # it never grew straight
            q += (0.10 * big / w * np.sin(w * u / max(big, 0.12) + rng.uniform(0, 6.28, (3, 1)))).T * (1, 1, 0.3) * np.minimum(u, 1.0)[:, None]
        around = (84 if fine else 28) if stem else int(np.clip((44 if fine else 18) * big / 0.4, 7, 40))
        tube(k, "treebark", q, np.interp(u, way, r), bark(1.0 if stem else rng.uniform(0.9, 1.05)), around, trees.ribs(rng, 0.75 if stem else 0.0))
    a, g = rng.uniform(0, 6.28), t.girth
    while a < 12.56:  # roots, each its own way and some of them forked
        L = min(g * rng.uniform(1.3, 4.6), rng.uniform(0.75, 1.0) * (ground - 0.25 * g - float(np.hypot(*foot[:2]))))
        thick = g * rng.uniform(0.20, 0.46)
        _root(k, rng, foot, a, L, thick, g, bark(rng.uniform(0.85, 1.0)))
        a += rng.uniform(0.45, 1.35)
        if a - 6.28 > 6.0:
            break
    # leaves stand on the thin shoots
    thin = np.flatnonzero((sk.R < 0.045) & (sk.parent >= 0))
    if not len(thin):
        return
    k.part("leaves")
    n = max(60, int(leaves * (1.0 if near else 0.30)))
    grow = 1.0 if near else 1.75
    out = sk.dirs()
    middle = sk.P[thin].mean(0)
    tall = max(float(np.ptp(sk.P[thin, 2])), 1.0)
    for i in rng.choice(thin, n, replace=n > len(thin)):
        q = sk.P[i] + rng.normal(0, 0.22, 3)
        up = unit(0.8 * out[i] + 0.35 * unit(q - middle) + (0, 0, 0.7) + rng.normal(0, 0.35, 3))
        c = float(np.clip(2.2 * t.gold + 0.35 * (q[2] - middle[2]) / tall + rng.normal(-0.15, 0.22), 0, 1.99))
        j = int(c)
        tone = LEAF[j] * (1 - c + j) + LEAF[min(j + 1, 2)] * (c - j)
        k.add(f"leaves{rng.integers(3)}", q, frame(up, rng.normal(size=3) + (0, 0, 0.01)), grow * rng.uniform(0.6, 1.25), tone * rng.uniform(0.7, 1.25), 0.0, (1, 1, 1))


def _root(k: Kit, rng, foot, a, long_, thick, girth, tone, fork=True) -> None:
    n = 14
    s = np.linspace(0, 1, n)
    turn = a + np.cumsum(rng.normal(0, 0.11, n)) * 1.0
    step = long_ / (n - 1)
    way = np.cumsum(np.column_stack([np.cos(turn), np.sin(turn)]) * step, axis=0)
    high = 0.55 * girth * np.exp(-s * 5.5) + 0.05 * np.sin(9 * s + a) * (1 - s) - 0.30 * s**2 - 0.02
    p = np.column_stack([foot[0] + 0.25 * girth * math.cos(a) + way[:, 0], foot[1] + 0.25 * girth * math.sin(a) + way[:, 1], high])
    tube(k, "treebark", p, thick * (1 - 0.82 * s**0.8), tone, 10, trees.ribs(rng, 0.0))
    if fork and long_ > 2.2 * girth and rng.random() < 0.7:
        i = rng.integers(4, 8)
        side = rng.choice((-1, 1)) * rng.uniform(0.4, 0.9)
        u = np.array([math.cos(turn[i] + side), math.sin(turn[i] + side), 0.0])
        L = long_ * rng.uniform(0.3, 0.5)
        tube(k, "treebark", curve([p[i], p[i] + 0.5 * L * u + Z * 0.02, p[i] + L * u - Z * (p[i][2] + 0.18)], 8), 0.6 * thick * (1 - 0.82 * s[i] ** 0.8) * np.linspace(1, 0.25, 8), tone, 7)


def lantern(k: Kit, at, size=0.16, hang=0.35) -> None:
    at = np.asarray(at, float)
    if hang:
        tube(k, "iron", np.array([at + Z * (hang + size), at + Z * size]), 0.006, (0.1, 0.1, 0.1), 5)
    k.add("lamp", at, None, size, (1.0, 0.80, 0.46), 0.0, (1, 1, 1))


def rib_hall(k: Kit, m, at, r, high, n=8, wide=1.0, open_=0.5, floor=0.18, tall=1.65, solid=True, door=True, glow=True) -> None:
    """A round hall of slender arching ribs under a roof of leaf-shaped shingles like a bud that is about to open: it swells over the walls and
    runs up to a long point, and its edge rises to a pointed gable over every side. ``open_``: how many of its sides are open arches."""
    rng = k.rng
    c = np.asarray(at, float)
    fine = m.skin
    a = 2 * np.pi * (np.arange(n) + 0.5) / n - np.pi / 2
    U = np.column_stack([wide * np.cos(a), np.sin(a), 0 * a])
    wood = PALE * rng.uniform(0.92, 1.05)
    eave, top = high, high * tall + 1.15 * r
    gable = 0.20 * r
    P = curve([(1.0, 0.0), (1.03, 0.45), (0.97, 0.80), (0.72, 1.0)], 14)
    for u in U:  # ribs lean out a little, then bow in under the roof
        q = c + np.outer(P[:, 0] * r, u) + np.outer(P[:, 1] * eave * 1.12, Z)
        tube(k, "treebark", q, np.linspace(0.13, 0.055, 14) * (0.7 + 0.1 * r), wood, 9)
    # the floor and its rim
    f = np.linspace(0, 1, 7)
    t = np.linspace(0, 2 * np.pi, 49)
    disc = np.stack([wide * np.outer(f, np.cos(t)) * r * 1.06, np.outer(f, np.sin(t)) * r * 1.06, np.full((7, 49), floor)], -1) + c
    lattice(k, "crag" if c[2] < 0.5 else "treebark", disc, (*(PALE * 0.9), float(c[2] < 0.5)))
    rim = np.stack([disc[-1], disc[-1] * 1.0 - Z * (floor + 0.3 if c[2] < 0.5 else 0.22)])
    lattice(k, "crag" if c[2] < 0.5 else "treebark", rim, (*(PALE * 0.9), float(c[2] < 0.5)))
    # the walls: pale panels with a tall pointed arch in each side
    entry = int(np.argmin([U[j][1] + U[(j + 1) % n][1] for j in range(n)]))
    for j in range(n):
        A, B = U[j] * r, U[(j + 1) % n] * r
        L = float(np.linalg.norm(B - A))
        way = (B - A) / L
        nrm = unit(np.cross(way, Z))
        if j != entry and rng.random() < open_:  # a rail of bowed slats
            if fine:
                for x in np.linspace(0.12, L - 0.12, max(4, int(L / 0.19))):
                    q = c + A + way * x + Z * floor
                    tube(k, "treebark", curve([q, q + nrm * 0.10 + Z * 0.5, q + Z * 0.95], 6), 0.017, wood, 5)
            tube(k, "treebark", c + A + way * np.linspace(0, L, 5)[:, None] + Z * (floor + 0.95), 0.036, wood, 7)
            _arch(k, c + A + Z * floor, way, L, eave * 0.94 - floor, eave * 0.52, wood, 0.05)
            continue
        half = 0.36 * L if j == entry else 0.24 * L
        sill = 0.0 if j == entry else 0.62
        head = min(0.90 * eave - floor, 2.9 if j == entry else 2.6)
        nu, nv = (45, 33) if fine else (15, 11)
        X, Y = np.meshgrid(np.linspace(-0.5 * L, 0.5 * L, nu), np.linspace(0, eave * 1.02 - floor, nv), indexing="ij")
        spring = sill + 0.52 * (head - sill)
        reach = lambda y, half=half, spring=spring, head=head, sill=sill: np.where((y < sill) | (y > head), 0.0, half * np.where(y < spring, 1.0, np.sqrt(np.clip(1 - (np.clip(y - spring, 0, None) / (head - spring)) ** 1.6, 0, 1))))  # noqa: E731
        xc, yc = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[1:, 1:] + X[:-1, 1:]), 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[1:, 1:] + Y[:-1, 1:])
        keep = np.abs(xc) > reach(yc)
        for s in (0.045, -0.045):
            high_ = Y + gable * np.cos(np.pi * X / L) ** 2 * np.clip((Y - head) / max(eave * 1.02 - floor - head, 0.05), 0, 1)  # the wall fills the gable
            q = c + 0.5 * (A + B) + X[..., None] * way + (high_[..., None] + floor) * Z + nrm * (s + 0.05 * np.cos(np.pi * X / L))[..., None]
            lattice(k, "lime_out" if s > 0 else "lime_in", q, np.array([0.70, 0.68, 0.60]), keep)
        _arch(k, c + 0.5 * (A + B) + Z * (floor + sill) - way * half + nrm * 0.05, way, 2 * half, head - sill, spring - sill, wood, 0.045 if fine else 0.07)
        if fine and j != entry:  # leading in the window like the veins of a leaf
            q = c + 0.5 * (A + B) + Z * (floor + sill)
            tube(k, "treebark", np.array([q, q + Z * (head - sill)]), 0.016, wood, 5)
            for y in np.arange(0.25, head - sill - 0.35, 0.34):
                w = float(reach(np.array(y + 0.3 + sill)))
                for s in (-1, 1):
                    tube(k, "treebark", curve([q + Z * y, q + way * s * 0.5 * w + Z * (y + 0.13), q + way * s * w + Z * (y + 0.32)], 5), 0.010, wood, 4)
    # the roof
    nu, nv = (26, 97) if fine else (9, 33)
    s, t = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 2 * np.pi, nv), indexing="ij")
    lobes = np.cos(n * (t - a[0]))
    swell = lambda s: 1.13 * (0.80 * np.clip(1 - np.asarray(s, float) ** 1.45, 0, 1) ** 1.35 + 0.20 * (1 - np.asarray(s, float)))  # noqa: E731

    def roof(s, t, lobes, lift=0.0):
        rr = r * swell(s) * (1 + 0.035 * lobes * (1 - s)) + 0.03
        z = eave * 0.90 + (top - eave * 0.90) * s + 1.15 * gable * np.clip(0.5 - 0.5 * lobes, 0, 1) ** 1.5 * np.exp(-s * 9) + lift
        return np.stack([wide * rr * np.cos(t), rr * np.sin(t), z], -1)
    green = np.array([(0.115, 0.125, 0.098), (0.150, 0.150, 0.128), (0.175, 0.135, 0.070), (0.090, 0.112, 0.072)][rng.integers(4)]) * rng.uniform(0.85, 1.15)  # moss, silver, bronze, deep green
    lattice(k, "bed", roof(s, t, lobes) + c, green * 0.7)
    lattice(k, "treebark", roof(s, t, lobes, -0.05) + c, PALE * 0.6)
    if fine:
        d = 0.24
        rows = int(1.35 * math.hypot(r, top - eave) / d)
        for i in range(rows):
            u = (i + 0.2) / rows
            size = max(r * float(swell(u)) * 2 * np.pi * max(wide, 1.0), 0.3)
            for j in range(max(4, int(size / 0.21))):
                th = 2 * np.pi * (j + 0.5 * (i % 2)) / max(4, int(size / 0.21)) + rng.normal(0, 0.01)
                lo = np.cos(n * (th - a[0]))
                q0, q1 = roof(np.array(u), th, lo, 0.02), roof(np.array(min(u + 0.02, 1.0)), th, lo, 0.02)
                qt = roof(np.array(u), th + 0.02, np.cos(n * (th + 0.02 - a[0])), 0.02)
                up, along = q1 - q0, qt - q0
                if np.linalg.norm(up) < 1e-6 or np.linalg.norm(along) < 1e-6:
                    continue
                k.add(f"scale{rng.integers(3)}", c + q0, _tilt(unit(-up), along), (1.0, 1.0, 1.0), green * rng.uniform(0.72, 1.32) * rng.uniform(0.94, 1.06, 3), 0.25 * rng.random(), (1, 1, 1))
    for u, th in zip(U, a, strict=True):  # a rib runs up each fold of the roof, from the foot of the gables
        q = c + roof(np.linspace(0.0, 0.985, 16), np.full(16, th), np.ones(16), 0.05)
        tube(k, "treebark", np.vstack([q[0] + u * 0.02 * r - Z * 0.10 * r, q]), np.concatenate([[0.030], np.linspace(0.050, 0.026, 16)]), wood, 7)
    e = c + Z * (top - 0.05)
    tube(k, "treebark", curve([e - Z * 0.25, e + Z * 0.45, e + (0.04 * r, 0, 0.30 * r + 1.0)], 10), np.linspace(0.085, 0.010, 10), wood, 8)
    if glow:
        lantern(k, c + Z * (eave * 0.80), 0.20, 0.5)
        if fine:
            for u in (U[entry], U[(entry + 1) % n]):
                lantern(k, c + u * r * 1.16 + Z * (eave * 0.70), 0.11, 0.35)


def _tilt(x, y) -> np.ndarray:
    z = unit(np.cross(x, y))
    if z[2] < 0:
        z = -z
    return np.column_stack([np.asarray(x), np.cross(z, x), z])


def _arch(k: Kit, a, way, wide, high, spring, tone, r) -> None:
    """The moulding of a pointed arch from ``a``, its left foot."""
    t = np.linspace(0, 1, 9)
    y = spring + (high - spring) * t
    x = 0.5 * wide * (1 - np.sqrt(np.clip(1 - t**1.6, 0, 1)))
    left = np.vstack([[0, 0], np.column_stack([x, y])])
    for s in (0, 1):
        X = left[:, 0] if s == 0 else wide - left[:, 0]
        tube(k, "treebark", np.asarray(a) + np.outer(X, way) + np.outer(left[:, 1], Z), r, tone, 7)


def stair(k: Kit, m, r, z, rng, a1) -> None:
    """Steps that wind up a trunk to a gap in the platform at angle ``a1``."""
    n = max(6, int(z / 0.20))
    turn = n * 0.29 / (r + 0.55)
    a = a1 - turn + turn * np.arange(n) / (n - 1)
    wood = PALE * 0.82
    out = []
    for i, t in enumerate(a):
        u = np.array([math.cos(t), math.sin(t), 0])
        h = z * (i + 1) / n
        if m.skin:
            k.plank(u * (r + 0.40) + Z * (h - 0.03), u, Z, (1.15, 0.34, 0.055), wood, 0.1)
        out.append(u * (r + 0.98) + Z * h)
    out = np.array(out)
    tube(k, "treebark", out - Z * 0.06, 0.05, wood, 6)
    tube(k, "treebark", out + Z * 0.92, 0.032, wood, 6)
    for q in out[:: 2 if m.skin else 8]:
        tube(k, "treebark", np.array([q, q + Z * 0.92]), 0.018, wood, 5)


def tree_house(k: Kit, m, f, wealth) -> None:
    """A home where a great tree divides: a platform, a hall of ribs and leaves on it, and a stair that winds up the trunk."""
    rng = k.part("great tree")
    z, R = tree_level(m.d), platform(m.d)
    t = trees.great(m.d.seed, round(wealth, 2), tree_room(m.d, f))
    r = t.girth
    tree(k, m, t, rng, 1050, 6.0)
    rng = k.part("platform")
    wood = PALE * 0.78
    door = -0.5 * np.pi
    n = int(rng.integers(8, 12))
    low = t.wood.P[(t.wood.order == 0) & (t.wood.P[:, 2] > z - 4.5) & (t.wood.P[:, 2] < z + 0.5)]
    for a in 2 * np.pi * (np.arange(n) + rng.uniform(-0.3, 0.3, n)) / n + door + np.pi / n:  # boughs led out from the trunk to carry it
        u = np.array([math.cos(a), math.sin(a), 0])
        h = z - rng.uniform(1.7, 3.4)
        c = low[np.argmin(np.abs(low[:, 2] - h))] * (1, 1, 0) if len(low) else np.zeros(3)
        aside = np.cross(Z, u) * rng.normal(0, 0.35)
        tube(k, "treebark", curve([c + u * 0.6 * r + Z * h, u * 0.5 * R + aside + Z * (z - rng.uniform(0.8, 1.2)), u * 0.97 * R + Z * (z - 0.13)], 10), np.linspace(rng.uniform(0.13, 0.22), 0.06, 10), (*(SILVER * np.asarray(t.bark)), trees.BARKED), 8, trees.ribs(rng, 0.0))
    if m.skin:
        x = -R
        while x < R:
            g = rng.uniform(0.20, 0.27)
            L = math.sqrt(max(R * R - (x + g / 2) ** 2, 0.0))
            if L > 0.2:
                k.plank((x + g / 2, 0, z - 0.03), (0, 1, 0), Z, (2 * L, g - 0.006, 0.05), wood, 0.05)
            x += g
    else:
        P = np.stack([ring(0.0, z, 25), ring(R, z, 25)])
        lattice(k, "treebark", P, wood)
    tube(k, "treebark", ring(R, z - 0.08, 64), 0.085, SILVER, 8)
    t = np.linspace(door + 0.42 + 0.35, door + 2 * np.pi + 0.0, 60)  # the rail leaves the head of the stair open
    rail = np.column_stack([R * 0.98 * np.cos(t), R * 0.98 * np.sin(t), z + 0.98 + 0.05 * np.sin(7 * t)])
    free = np.ones(len(t), bool)
    for e in m.d.extras:  # and the ends of the bridges
        if e[0] == "bridge":
            free &= np.abs((t - e[1] + np.pi) % (2 * np.pi) - np.pi) > 0.62 / R
    for run in np.split(np.arange(len(t)), np.flatnonzero(np.diff(free.astype(int))) + 1):
        if not free[run[0]] or len(run) < 2:
            continue
        tube(k, "treebark", rail[run], 0.038, PALE, 7)
        for q in rail[run][:: 1 if m.skin else 6]:
            b = np.array([q[0], q[1], z])
            tube(k, "treebark", curve([b, 0.5 * (b + q) * (1.025, 1.025, 1), q], 5), 0.016, PALE, 4)
    stair(k, m, R - 0.75, z, rng, door + 0.36)
    k.part("hall in the tree")
    rib_hall(k, m, Z * z, R * 0.60, 2.9 * f, 7, open_=0.45, floor=0.10, tall=1.45)
    rng = k.part("lamps")
    for j in range(5 if m.skin else 0):
        t = rng.uniform(0, 6.28)
        lantern(k, (R * 0.98 * math.cos(t), R * 0.98 * math.sin(t), z - rng.uniform(0.7, 1.6)), 0.12, 0.6)


def bridge(k: Kit, a, b, fine=True) -> None:
    """A walk of boards hung between two trees, with rails of woven branches. ``a`` and ``b``: its ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    n = max(8, int(L / 0.27))
    t = np.linspace(0, 1, n)
    P = a + np.outer(t, b - a) - np.outer(4 * t * (1 - t) * 0.045 * L, Z)
    side = unit(np.cross(Z, b - a))
    along = np.gradient(P, axis=0)
    for q, d in zip(P, along, strict=True):
        k.plank(q, side, np.cross(d, side) * np.sign(np.cross(d, side)[2]), (1.12, 0.25, 0.045), PALE * 0.75, 0.15)
    for s in (-0.56, 0.56):
        tube(k, "treebark", P + side * s - Z * 0.05, 0.045, PALE * 0.9, 6)
        tube(k, "treebark", P + side * s * 1.12 + Z * (0.98 + 0.03 * np.sin(40 * t))[:, None], 0.030, PALE, 6)
        for i in range(0, n - 1, 2 if fine else 8):
            for j in (0, 1):  # crossed withies
                q0, q1 = P[i + j] + side * s, P[min(i + 1 - j, n - 1)] + side * s * 1.12 + Z * 0.98
                tube(k, "treebark", np.array([q0, q1]), 0.012, PALE, 4)
    lantern(k, P[n // 2] + side * 0.6 - Z * 0.55, 0.11, 0.35)


def spiked(k: Kit, wide, out, high=3.0) -> None:
    """A stretch of an orcs' wall along x: sharpened trunks that lean out (``out``: -1 or 1 along y), more of them slanting before it."""
    rng = k.rng
    for x in np.arange(0.12, wide, 0.27):
        stake(k, (x, 0, -0.6), (x + rng.normal(0, 0.07), out * rng.uniform(0.15, 0.45), high * rng.uniform(0.86, 1.22)), rng.uniform(0.21, 0.29))
    for z in (1.0, 2.1):
        k.beam((0, -out * 0.16, z), (wide, -out * 0.16, z + rng.normal(0, 0.05)), 0.13, tone=OAK_OUT * 0.75)
    for x in np.arange(0.4, wide, 0.85):
        stake(k, (x, out * 0.2, -0.2), (x + rng.normal(0, 0.12), out * rng.uniform(1.5, 1.9), rng.uniform(1.15, 1.5)), 0.13)
    if rng.random() < 0.75:
        skull(k, (rng.uniform(0.4, wide - 0.4), out * 0.45, high * 0.80), (rng.normal(0, 0.3), out, -0.1), 1.3)


def tree_level(d) -> float:
    """How high the platform of a tree house is."""
    return 6.6 + 3.8 * ((d.seed * 0.6180339887) % 1.0)


def tree_room(d, f: float) -> trees.Room:
    """What the tree has to grow round: the hall, the head of the stair, and the bridges."""
    R = platform(d)
    return trees.Room(tree_level(d), R, 0.60 * R, 2.9 * f * 1.75, (-0.5 * math.pi, -0.5 * math.pi + 0.36, *(float(e[1]) for e in d.extras if e[0] == "bridge")))


def platform(d) -> float:
    return 3.7 + 1.1 * d.wealth


def great_tree(k: Kit, m, f, wealth) -> None:
    """One of the old trees they build round: it stands alone, with a ring seat and lamps."""
    rng = k.part("great tree")
    tree(k, m, trees.great(m.d.seed, round(wealth, 2)), rng, 900, 3.0)


def bower(k: Kit, m, f, wealth) -> None:
    """A small round house of ribs and leaves on the ground."""
    k.part("bower")
    r = (2.5 + 0.7 * wealth) * (0.4 + 0.6 * f)
    rib_hall(k, m, (0, 0, 0), r * 0.92, 3.5 * f, 8, open_=0.2, floor=0.36, tall=1.55)
    _steps(k, r, 0.36)


def pavilion(k: Kit, m, f, wealth) -> None:
    """An open hall to work, meet and sing in."""
    k.part("pavilion")
    r = 3.6 + 0.8 * wealth
    rib_hall(k, m, (0, 0, 0), r * 0.92, 4.7 * f, 9, open_=1.0, floor=0.54, tall=1.5)
    _steps(k, r, 0.54)


def elven_hall(k: Kit, m, f, wealth) -> None:
    """The house of their elders: a tall hall with a lower one on each side."""
    k.part("elven hall")
    rib_hall(k, m, (0, 0, 0), 4.7, 7.0 * f, 12, open_=0.35, floor=0.72, tall=1.75)
    _steps(k, 5.0, 0.72)
    for s in (-1, 1):
        k.part("side hall", s)
        rib_hall(k, m, (s * 7.4, 1.4, 0), 2.9, 4.8 * f, 9, open_=0.5, floor=0.54, tall=1.6)
        k.part("gallery", s)  # and an arched way between them
        for x in np.linspace(4.6, 4.9, 2):
            for y in (-0.2, 1.8):
                tube(k, "treebark", curve([(s * x, y, 0), (s * x, y, 2.4), (s * (x + 0.5), 0.8, 3.6)], 8), 0.07, PALE, 7)


def _steps(k: Kit, r, high) -> None:
    n = max(1, round(high / 0.18))
    for j in range(n):
        h = high * (j + 1) / (n + 1) if n > 1 else 0.5 * high
        k.block("cut", (0, -(r * 1.06 + 0.32 * (n - j) - 0.18), 0.5 * h - 0.1), (1.9 + 0.3 * (n - j), 0.42, h + 0.2), None, PALE * 0.62, 0.2)


def spring(k: Kit, m, f, wealth) -> None:
    """The water of an elven place: a basin of pale stone under a ring of slender arches."""
    k.part("spring")
    r = 1.5
    P = np.stack([ring(q, z, 49) for q, z in ((r + 0.30, -0.1), (r + 0.22, 0.34), (r + 0.26, 0.46), (r, 0.48), (r - 0.06, 0.40), (r - 0.10, 0.05))])
    lattice(k, "crag", P, (*(PALE * 0.9), 1.0))
    lattice(k, "glass", np.stack([ring(0.0, 0.36, 49), ring(r, 0.36, 49)]), (0.1, 0.1, 0.1))
    lattice(k, "crag", np.stack([ring(0.0, 0.06, 49), ring(r, 0.06, 49)]), (0.09, 0.12, 0.12, 1.0))
    for j in range(5):
        a = 2 * np.pi * j / 5 + 0.3
        u = np.array([math.cos(a), math.sin(a), 0])
        tube(k, "treebark", curve([u * (r + 0.55) - Z * 0.1, u * (r + 0.65) + Z * 1.4, u * 0.75 * r + Z * 2.75, Z * 3.25], 14), np.linspace(0.085, 0.035, 14), PALE, 8)
    lantern(k, Z * 2.45, 0.19, 0.6)


# -- orcs ------------------------------------------------------------------------------------------------------------------------
def _hide(rng) -> np.ndarray:
    return HIDES[rng.integers(3)] * rng.uniform(0.8, 1.2) * rng.uniform(0.94, 1.06, 3)


def skull(k: Kit, at, look, size=1.0, tone=None, horns=0.0) -> None:
    """A skull that looks along ``look``; with ``horns`` it is a beast's."""
    t = frame(unit(look), (-unit(look)[1], unit(look)[0], 0.001))
    c = BONE * k.rng.uniform(0.75, 1.1) if tone is None else tone
    k.add("beastskull" if horns else "skull", at, t, size, c, 0.0, (1, 1, 1))
    for s in (-1, 1) if horns else ():
        a = np.asarray(at, float) + t @ np.array([-0.05, s * 0.11, 0.12]) * size
        w = t @ np.array([0.0, s, 0.15])
        tube(k, "bone", curve([a, a + w * 0.45 * horns + Z * 0.06 * horns, a + w * 0.62 * horns + Z * 0.42 * horns + t[:, 0] * 0.15 * horns], 12), np.linspace(0.062, 0.006, 12) * size, BONE * 0.55, 8)


def tusk(k: Kit, a, b, bow, r) -> None:
    """A tusk or a great rib from ``a`` to its tip ``b``, bowed by ``bow``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    tube(k, "bone", curve([a, 0.5 * (a + b) + np.asarray(bow, float), b], 18), r * np.linspace(1.0, 0.0, 18) ** 0.55 + 0.004, BONE * k.rng.uniform(0.8, 1.08), 10)


def stake(k: Kit, a, b, d=0.16) -> None:
    """A trunk sharpened at ``b``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = frame((b - a) / L, (0.31, 0.9, 0.2))
    k.add("stake", a, t, (L, d, d), OAK_OUT * k.rng.uniform(0.55, 1.0), 0.1, (L, d, d))


def banner(k: Kit, at, high, wide=0.7, long_=1.7, turn=0.0, tone=BLOOD) -> None:
    """A ragged cloth from a crossbar on a pole."""
    at = np.asarray(at, float)
    u = np.array([math.cos(turn), math.sin(turn), 0])
    stake(k, at - Z * 0.5, at + Z * high, 0.10)
    q = at + Z * (high - 0.55)
    k.beam(q - u * 0.62 * wide, q + u * 0.62 * wide, 0.05, tone=OAK_OUT * 0.7)
    n = np.cross(u, Z)
    X, Y = np.meshgrid(np.linspace(-0.5, 0.5, 13), np.linspace(0, 1, 19), indexing="ij")
    rag = 1 - 0.22 * np.abs(np.sin(X * 17 + high * 3)) * (Y > 0.6)
    P = q + (X * wide * (1 - 0.15 * Y))[..., None] * u - (Y * long_ * rag)[..., None] * Z + (0.09 * np.sin(5 * X + 4 * Y) * Y + 0.06)[..., None] * n
    lattice(k, "cloth", P, tone)


def hide_tent(k: Kit, m, f, wealth, r=None, high=None) -> None:
    """Hides laced over a ring of poles that cross at the top, tusks at the door and a skull over it."""
    rng = k.part("tent")
    r = r or (1.9 + 1.3 * wealth) * f
    high = high or r * rng.uniform(1.35, 1.65)
    n = 13
    lean = np.array([rng.normal(0, 0.10), rng.normal(0, 0.10), 0]) * r
    top = Z * high + lean
    a = -0.5 * np.pi + 2 * np.pi * (np.arange(n) + 0.5) / n
    for t in a:
        u = np.array([math.cos(t), math.sin(t), 0]) * r * rng.uniform(0.97, 1.05)
        d = top - u + rng.normal(0, 0.05, 3)
        k.beam(u - Z * 0.15, u + d * (1.16 + rng.uniform(0, 0.12)), rng.uniform(0.07, 0.10), tone=OAK_OUT * rng.uniform(0.6, 1.0))
    nu, nv = (30, 13 * 8 + 1) if m.skin else (8, 27)
    s, t = np.meshgrid(np.linspace(0, 0.90, nu), np.linspace(0, 1, nv), indexing="ij")
    gap = 0.42 / n * 2 * np.pi  # the door
    th = -0.5 * np.pi + gap + (2 * np.pi - 2 * gap) * t
    sag = 0.055 * np.abs(np.sin((th + 0.5 * np.pi) * n / 2 + 0.5 * np.pi * 0)) * (1 - 0.6 * s)
    rr = r * (1.03 - 1.0 * s) * (1 - sag) + 0.05
    q = np.stack([rr * np.cos(th), rr * np.sin(th), high * s], -1) + lean * s[..., None]
    q[..., 2] += 0.10 * (1 - s) ** 6 * np.abs(np.sin(9 * th + 2)) - 0.03 * (s == 0)
    q += (0.03 * S.noise(q.reshape(-1, 3), 1.7, 3, k.rng.integers(50)).reshape(s.shape))[..., None] * q * (1, 1, 0) / np.maximum(rr, 0.3)[..., None]
    keep = np.ones((nu - 1, nv - 1), bool)
    if m.wear.age > 0.5:  # rotted through
        c = q[:-1, :-1].reshape(-1, 3)
        keep = S.noise(c, 0.9, 3, 4).reshape(nu - 1, nv - 1) > 2.4 * (m.wear.age - 0.72)
    tone = _hide(rng)
    lattice(k, "hide", q, tone, keep)
    lattice(k, "hide", q * (0.985, 0.985, 0.99), tone * 0.55, keep)
    # patches laced on, and a flap folded back from the door
    for _ in range(5 if m.skin else 0):
        i, j = int(rng.integers(2, nu // 2)), int(rng.integers(2, nv - 16))
        h, w = int(rng.integers(4, 9)), int(rng.integers(7, 14))
        p = q[i : i + h, j : j + w]
        lattice(k, "hide", p + unit(p.mean((0, 1)) * (1, 1, 0) + 1e-6) * 0.022 + Z * 0.012, _hide(rng))
    x = math.sin(gap) * r
    F = np.stack([np.stack([q[i, 0], q[i, 0] + np.array([0.20 * r * (1 - s_), -0.42 * r * (1 - s_), 0])]) for i, s_ in enumerate(np.linspace(0, 1, nu)[: nu * 2 // 3])])
    lattice(k, "hide", F, tone * 0.9)
    for e in (-1, 1):
        tusk(k, (e * (x + 0.28), -r * 1.08, -0.2), (e * 0.10, -r * 1.02, high * 0.66), (e * 0.45 * r * 0.6, -0.35, 0.1), 0.10 * f)
    skull(k, (0, -r * 0.62 - 0.32, high * 0.60), (0, -1, -0.15), 1.25 * f, horns=0.9 * f)
    if m.skin:
        for _ in range(16):  # stones hold the hem down
            t = rng.uniform(-0.5 * np.pi + 0.5, 1.5 * np.pi - 0.5)
            g = rng.uniform(0.7, 1.5)
            k.add(f"stone_mid{rng.integers(4)}", (r * 1.08 * math.cos(t), r * 1.08 * math.sin(t), 0.05), rot(2, rng.uniform(0, 6)), (g, g, g), W.stone_tone(rng), 0.3)
        for e in (-1, 1):  # spears by the door
            if rng.random() < 0.6:
                b = np.array([e * (x + 0.7), -r * 1.15, 0])
                stake(k, b, b + (-e * 0.25, 0.35, 2.3 * f), 0.045)
        P = ring(0.75 * r, 0.02, 25)
        lattice(k, "hide", np.stack([P * (0, 0, 1), P + (0, 0, 0.02)]), _hide(rng) * 0.7)


def great_tent(k: Kit, m, f, wealth) -> None:
    """The chief's tent: hides over the ribs of something huge, its skull over the door, banners and pikes before it."""
    rng = k.part("great tent")
    L, w, h = 13.0 + 3 * wealth, 4.3, 5.8
    n = 7
    ys = np.linspace(0, L, n) - 0.5 * L
    big = lambda t: 0.72 + 0.34 * np.sin(np.pi * (0.16 + 0.70 * np.asarray(t, float)))  # noqa: E731
    X = lambda s, g: np.cos(0.5 * np.pi * s) ** 0.62 * w * g  # noqa: E731
    H = lambda s, g: np.sin(0.5 * np.pi * s) ** 0.80 * h * g  # noqa: E731
    for i, y in enumerate(ys):
        g = float(big(i / (n - 1)))
        s = np.linspace(0, 1, 20)
        for e in (-1, 1):
            p = np.column_stack([e * (X(s, g) - 0.10 * s), np.full(20, y) + 0.5 * s, H(s, g) - 0.25 * (s == 0)])
            tip = p[-1] + (-e * 0.55, 0.45, 0.95)
            tube(k, "bone", np.vstack([p, curve([p[-1], p[-1] + (-e * 0.18, 0.18, 0.5), tip], 7)[1:]]), np.concatenate([np.linspace(0.24, 0.14, 20), np.linspace(0.12, 0.01, 6)]), BONE * rng.uniform(0.75, 1.0), 10)
    k.beam((0, ys[0] - 0.3, h * 0.80), (0, ys[-1] + 0.5, h * 0.80), 0.2, tone=OAK_OUT * 0.8)
    nu, nv = (61, 73) if m.skin else (13, 19)
    s, t = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    g = big(t) * (1 - 0.05 * np.abs(np.sin(np.pi * t * (n - 1))))
    a = 1 - np.abs(s)
    q = np.stack([np.sign(s) * X(a, g) * 1.05, (t - 0.5) * L + 0.5 * a, H(a, g) * 1.03 + 0.12 * (a < 0.03) * np.abs(np.sin(31 * t))], -1)
    q += (0.05 * S.noise(q.reshape(-1, 3), 0.9, 3, 7).reshape(s.shape))[..., None] * (0, 0, 1)
    keep = None if m.wear.age < 0.5 else S.noise(q[:-1, :-1].reshape(-1, 3), 0.6, 3, 4).reshape(nu - 1, nv - 1) > 2.4 * (m.wear.age - 0.72)
    tone = _hide(rng)
    lattice(k, "hide", q, tone, keep)
    lattice(k, "hide", q * (0.985, 1, 0.985), tone * 0.5, keep)
    g = float(big(1.0))
    s1 = np.linspace(-1, 1, nu)
    a1 = 1 - np.abs(s1)
    back = np.stack([np.column_stack([np.sign(s1) * X(a1, g), 0.5 * L + 0.5 * a1, 0 * a1]), np.column_stack([np.sign(s1) * X(a1, g), 0.5 * L + 0.5 * a1, H(a1, g)])])
    lattice(k, "hide", back, tone * 0.8)
    y = ys[0]
    g = float(big(0.0))
    for e in (-1, 1):  # curtains at the mouth
        x0, x1 = e * 1.15, e * w * g * 0.97
        t = np.linspace(0, 1, 15)
        xs = x0 + (x1 - x0) * t
        top = h * g * np.sin(np.arccos(np.clip(np.abs(xs) / (w * g), 0, 1) ** (1 / 0.62))) ** 0.8
        wave = 0.09 * np.sin(17 * t)
        lattice(k, "hide", np.stack([np.column_stack([xs, y + wave, 0 * t]), np.column_stack([xs, y + 0.3 + 0 * t, top])]), _hide(rng))
    skull(k, (0, y - 0.55, h * g * 0.86), (0, -1, -0.25), 4.2, horns=4.0)
    for e in (-1, 1):
        banner(k, (e * (w * 0.80), y - 1.5, 0), 4.6, 0.95, 2.4, 0.0)
        for j in range(3):
            pike(k, rng, (e * (w * 0.55 + 1.0 * j), y - 2.6 - 0.35 * j, 0), 2.3 + 0.3 * rng.random(), "head")
        for j in range(5 if m.skin else 0):
            b = np.array([e * (w * 1.10), y + 1.3 + 2.3 * j, 0])
            stake(k, b - (e * 0.4, 0, 0.3), b + (e * 0.75, 0, 1.35), 0.15)


def pike(k: Kit, rng, at, high, what="head") -> None:
    """A stake with a skull on it, or with somebody."""
    at = np.asarray(at, float)
    tilt = rng.normal(0, 0.07, 3) * (1, 1, 0)
    top = at + (Z + tilt) * high
    stake(k, at - Z * 0.4, top, 0.09)
    a = rng.uniform(-0.6, 0.6) - 0.5 * np.pi
    way = np.array([math.cos(a), math.sin(a), -0.25])
    if what == "head":
        skull(k, top - Z * 0.20, way, 1.15)
        if rng.random() < 0.5:
            skull(k, top - Z * 0.55, way + rng.normal(0, 0.3, 3), 1.1)
        return
    # long dead: skin and rags on bones, folded over the stake
    skin, rag = np.array([0.085, 0.056, 0.038]) * rng.uniform(0.8, 1.2), np.array([0.10, 0.085, 0.07]) * rng.uniform(0.7, 1.3)
    f = unit(way * (1, 1, 0))
    side = np.cross(Z, f)
    hip = top - Z * 0.35
    back = curve([hip - f * 0.42 - Z * 0.34, hip - f * 0.10 + Z * 0.02, hip + f * 0.24 - Z * 0.14, hip + f * 0.44 - Z * 0.46], 14)
    tube(k, "hide", back, np.array([0.10, 0.125, 0.135, 0.125, 0.11, 0.10, 0.10, 0.115, 0.13, 0.14, 0.14, 0.125, 0.08, 0.05]), skin, 12, lambda q, s: 1 + 0.12 * np.sin(2 * q))
    neck = back[-1]
    skull(k, neck + f * 0.05 - Z * 0.17, f * 0.4 - Z, 1.0, BONE * 0.55)
    for e in (-1, 1):
        s = back[-3] + side * e * 0.17
        tube(k, "hide", curve([s, s + side * e * 0.05 - Z * 0.30, s + f * 0.06 - Z * 0.58], 9), np.linspace(0.042, 0.022, 9), skin, 7)
        g = back[0] + side * e * 0.09
        tube(k, "hide", curve([g, g - f * 0.10 - Z * 0.40, g - f * 0.02 - Z * 0.84], 9), np.linspace(0.066, 0.030, 9), skin, 7)
    X, Y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 10), indexing="ij")
    P = back[2] + (X * 0.17)[..., None] * side - (Y * (0.55 + 0.12 * np.sin(9 * X)))[..., None] * Z - f * (0.09 + 0.02 * np.cos(4 * X))[..., None]
    lattice(k, "cloth", P, rag)


def trophies(k: Kit, m, f, wealth) -> None:
    """Where they show whom they have beaten: a tall post hung with skulls among pikes with heads and bodies on them."""
    rng = k.part("trophies")
    stake(k, (0, 0, -0.6), (0, 0, 5.4), 0.34)
    for z, w in ((4.3, 1.5), (3.2, 1.1)):
        k.beam((-w, 0, z), (w, 0, z + 0.06), 0.14, tone=OAK_OUT * 0.7)
        for x in np.linspace(-w + 0.1, w - 0.1, 5 if z > 4 else 4):
            if abs(x) < 0.2:
                continue
            q = np.array([x, -0.06, z - rng.uniform(0.35, 0.75)])
            tube(k, "cloth", np.array([q + Z * 0.18, [x, 0, z]]), 0.010, (0.10, 0.075, 0.05), 5)
            skull(k, q, (rng.normal(0, 0.4), -1, 0), 1.2)
    skull(k, (0, -0.32, 4.55), (0, -1, -0.2), 2.4, horns=2.0)
    for j in range(9):
        t = -0.5 * np.pi + (j - 4) * 0.62 + rng.normal(0, 0.08)
        R = rng.uniform(1.9, 2.7)
        pike(k, rng, (R * math.cos(t), R * math.sin(t), 0), rng.uniform(1.9, 2.9) if j % 3 else 3.0, "body" if j % 3 == 1 else "head")
    for _ in range(26 if m.skin else 6):  # bones underfoot
        t, R = rng.uniform(0, 6.28), rng.uniform(0.3, 2.4)
        q = np.array([R * math.cos(t), R * math.sin(t), 0.03])
        if rng.random() < 0.25:
            skull(k, q + Z * 0.05, rng.normal(size=3) * (1, 1, 0.3), 1.05)
        else:
            k.add("bonebar", q, rot(2, rng.uniform(0, 6)), rng.uniform(0.7, 1.3), BONE * rng.uniform(0.6, 1.0), 0, (1, 1, 1))


def war_fire(k: Kit, m, f, wealth) -> None:
    """The fire everyone eats at: a pit ringed with stones, a beast on the spit, a cauldron, and logs to sit on."""
    rng = k.part("war fire")
    for j in range(20):
        a = 2 * np.pi * j / 20
        g = rng.uniform(1.6, 2.5)
        k.add(f"stone_mid{rng.integers(4)}", (1.15 * math.cos(a), 1.15 * math.sin(a), 0.10), rot(2, a + 1.57), (g, g, g), W.stone_tone(rng) * 0.6, 0.0)
    lattice(k, "embers", np.stack([ring(0, 0.10, 25), ring(1.0, 0.03, 25)]), (0.1, 0.1, 0.1))
    for j in range(9):
        a = rng.uniform(0, 6.28)
        u = np.array([math.cos(a), math.sin(a), 0])
        k.beam(u * 0.75 + Z * 0.06, -u * 0.12 + Z * 0.62, 0.11, tone=(0.02, 0.017, 0.015))
    for j in range(7 if m.wear.age < 0.3 else 0):
        a, h = rng.uniform(0, 6.28), rng.uniform(0.6, 1.25)
        c = np.array([0.35 * math.cos(a), 0.35 * math.sin(a), 0.2])
        t = np.linspace(0, 1, 10)
        tube(k, "flame", c + np.column_stack([0.08 * np.sin(5 * t + a), 0.08 * np.cos(4 * t + a), h * t]), 0.17 * np.sin(np.pi * (0.18 + 0.82 * t)) ** 1.2 + 0.004, (1, 0.5, 0.2), 8)
    for e in (-1, 1):
        for y in (-0.35, 0.35):
            k.beam((e * 1.65, y, -0.1), (e * 1.65, -0.25 * y, 1.95), 0.10, tone=OAK_OUT * 0.7)
    k.beam((-2.0, 0, 1.68), (2.0, 0, 1.68), 0.07, tone=(0.03, 0.025, 0.02))
    t = np.linspace(-0.85, 0.85, 20)
    tube(k, "hide", np.column_stack([t, 0 * t, 1.66 + 0.03 * np.sin(4 * t)]), 0.27 * np.sqrt(np.clip(1 - (t / 0.9) ** 4, 0, 1)) + 0.02, (0.115, 0.045, 0.020), 14)
    for e in (-1, 1):
        for y in (-1, 1):
            tube(k, "hide", curve([(e * 0.62, y * 0.14, 1.58), (e * 0.80, y * 0.22, 1.36), (e * 1.02, y * 0.10, 1.44)], 8), np.linspace(0.085, 0.03, 8), (0.115, 0.045, 0.020), 8)
    for j in range(5):
        a = 0.7 + 2 * np.pi * j / 5
        c, u = np.array([3.0 * math.cos(a), 3.0 * math.sin(a), 0.22]), np.array([-math.sin(a), math.cos(a), 0])
        k.add(f"log{(0, 3)[j % 2]}", c, frame(u, Z), (2.0 / 0.45, 3.2, 3.2), OAK_OUT, 0.3, (2.0, 0.45, 0.45))
    k.add("pot", (2.45, -1.2, 0.0), None, 2.6, (0.05, 0.05, 0.05), 0, (1, 1, 1))


def orc_forge(k: Kit, m, f, wealth) -> None:
    """An open forge under a roof of hides: blades and spears before anything else."""
    from . import furnish as F

    rng = k.part("orc forge")
    w, d = 3.1, 2.3
    for x in (-w, w):
        for y, h in ((-d, 3.5), (d, 2.4)):
            stake(k, (x, y, -0.4), (x * 1.03, y * 1.05, h + 0.6), 0.22)
    X, Y = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 25), indexing="ij")
    P = np.stack([X * w * 1.12, Y * d * 1.2, 2.95 - 0.55 * Y - 0.38 * (1 - X**2) * (1 - 0.5 * Y**2) + 0.35 * np.abs(X) ** 6], -1)
    lattice(k, "hide", P, _hide(rng))
    lattice(k, "hide", P - (0, 0, 0.03), _hide(rng) * 0.5)
    s = F.Spot(k, (0.9, -0.5, 0), 0.4, f)
    F.anvil(s)
    for i in range(3):
        for j in range(9):
            g = rng.uniform(1.7, 2.1)
            q = np.array([-1.5 + 0.38 * (j % 5) - (0 if j < 5 else 0.0), 0.7 + (0.75 if j >= 5 else 0), 0.14 + 0.26 * i])
            k.add(f"stone_wide{rng.integers(4)}", q, rot(2, rng.normal(0, 0.1)), (1.25, g, g), W.stone_tone(rng) * 0.5, 0)
    k.block("ironbox", (-0.75, 1.08, 0.80), (1.5, 0.75, 0.10), None, (0.03, 0.03, 0.03))
    lattice(k, "embers", np.stack([ring(0, 0.98, 17), ring(0.33, 0.86, 17)]) + (-0.75, 1.08, 0), (0.1, 0.1, 0.1))
    for x in np.linspace(1.3, 2.7, 5):
        stake(k, (x, 1.9, 0), (x + 0.08, 2.15, 2.5), 0.045)
    k.beam((1.1, 2.05, 1.5), (2.9, 2.05, 1.5), 0.08, tone=OAK_OUT * 0.7)
    skull(k, (0, -d * 1.12 - 0.05, 3.05), (0, -1, -0.1), 2.0, horns=1.8)


def lookout(k: Kit, m, f, wealth) -> None:
    """A tower of lashed trunks with a spiked platform."""
    rng = k.part("lookout")
    h, b, t = 6.6, 2.1, 1.25
    for x in (-1, 1):
        for y in (-1, 1):
            stake(k, (x * b, y * b, -0.5), (x * t * 0.86, y * t * 0.86, h + 2.3), 0.26)
    for z in (1.6, 3.6, 5.6):
        g = b + (t - b) * z / h
        for q, p in (((-g, -g), (g, -g)), ((g, -g), (g, g)), ((g, g), (-g, g)), ((-g, g), (-g, -g))):
            k.beam((*q, z), (*p, z + rng.normal(0, 0.1)), 0.13, tone=OAK_OUT * 0.75)
            g2 = b + (t - b) * (z + 1.8) / h
            if z < 5:
                k.beam((*q, z), (p[0] * g2 / g, p[1] * g2 / g, z + 1.85), 0.10, tone=OAK_OUT * 0.7)
    for x in np.arange(-1.75, 1.75, 0.25):
        k.plank((x + 0.12, 0, h), (0, 1, 0), Z, (3.6 + rng.uniform(-0.2, 0.3), 0.24, 0.06), OAK_OUT * 0.8)
    for e in (-1, 1):
        for x in np.linspace(-1.7, 1.7, 7):
            stake(k, (x, e * 1.6, h - 0.35), (x * 1.12, e * 2.55, h + 1.15), 0.11)
            stake(k, (e * 1.6, x, h - 0.35), (e * 2.55, x * 1.12, h + 1.15), 0.11)
    X, Y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21), indexing="ij")
    lattice(k, "hide", np.stack([X * 1.8, Y * 1.8, h + 3.0 - 1.0 * np.maximum(np.abs(X), np.abs(Y)) + 0.10 * np.abs(X * Y)], -1), _hide(rng))
    for x in (-0.22, 0.22):
        k.beam((x, -b - 0.35, -0.1), (x, -1.45, h + 0.3), 0.07, tone=OAK_OUT * 0.8)
    for z in np.arange(0.35, h, 0.36):
        y = -b - 0.35 + (b + 0.35 - 1.45) * z / h
        k.beam((-0.30, y, z), (0.30, y, z), 0.05, tone=OAK_OUT * 0.8)
    skull(k, (0, -2.0, h + 0.5), (0, -1, -0.2), 2.0, horns=1.8)
    banner(k, (1.35, 1.35, h), 4.2, 0.8, 1.9, 0.5)


def beast_pen(k: Kit, m, f, wealth) -> None:
    """A ring of sharpened trunks for the beasts they ride."""
    from . import furnish as F

    rng = k.part("pen")
    r = 5.0
    n = 58 if m.skin else 30
    for j in range(n):
        a = -0.5 * np.pi + 0.22 + (2 * np.pi - 0.44) * j / (n - 1)
        u = np.array([math.cos(a), math.sin(a), 0]) * r * rng.uniform(0.98, 1.03)
        stake(k, u - Z * 0.4, u * rng.uniform(1.0, 1.08) + Z * rng.uniform(1.7, 2.4), rng.uniform(0.15, 0.23))
    for z in (0.8, 1.5):
        a = np.linspace(-0.5 * np.pi + 0.22, 1.5 * np.pi - 0.22, 15)
        q = np.column_stack([1.03 * r * np.cos(a), 1.03 * r * np.sin(a), 0 * a + z])
        for p0, p1 in zip(q[:-1], q[1:], strict=True):
            k.beam(p0, p1, 0.10, tone=OAK_OUT * 0.7)
    F.hay(F.Spot(k, (1.8, 2.2, 0), 0.6, f))
    F.trough(F.Spot(k, (-2.0, 1.4, 0), 1.0, f))
    for _ in range(12 if m.skin else 0):
        t, q = rng.uniform(0, 6.28), rng.uniform(0.5, 3.8)
        k.add("bonebar", (q * math.cos(t), q * math.sin(t), 0.03), rot(2, rng.uniform(0, 6)), rng.uniform(0.9, 1.6), BONE * rng.uniform(0.6, 1.0), 0, (1, 1, 1))
    for e in (-1, 1):
        pike(k, rng, (e * 1.5, -r - 0.4, 0), 2.7, "head")


# -- mines and dwarves -----------------------------------------------------------------------------------------------------------
def crag(k: Kit, m, wide, deep, high, mouth, tone=ROCK, turf=False, seed=0) -> Callable:
    """A knoll of rock with a face at the front that a doorway of ``mouth`` (wide, high, deep) goes into. Gives its height over the ground."""
    cell = 0.22 if m.skin else 0.7
    face = -0.5 * deep + 1.2  # where the rock face stands
    ys = np.unique(np.concatenate([np.arange(-0.5 * deep, 0.5 * deep, cell), np.linspace(face - 0.3, face + 1.3, int(0.75 * high / cell) + 2)]))  # (rows close together where it is steep)
    X, Y = np.meshgrid(np.linspace(-0.5 * wide, 0.5 * wide, int(wide / cell) + 1), ys, indexing="ij")

    def up(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        q = np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()])
        bend = 0.9 * S.noise(q, 0.20, 2, seed + 1).reshape(x.shape)
        a = np.clip((0.5 * wide - np.abs(x) - 0.5 + bend) / (0.42 * wide), 0, 1)
        b = np.clip((0.5 * deep - y - 0.4 + bend) / (0.62 * deep), 0, 1)
        c = np.clip((y - face + 0.20 * turf + 0.25 * bend * (np.abs(x) > 0.5 * mouth[0] + 0.8)) / (0.8 if not turf else 0.3 + 0.7 * np.clip((np.abs(x) - 0.33 * wide) / 0.6, 0, 1)), 0, 1)  # (earth lies right against the front of a house)
        lean = 1.0 if turf else 0.80 + 0.32 * S.noise(q, 0.11, 2, seed + 7).reshape(x.shape)  # one shoulder higher than the other
        h = high * lean * (a * (2 - a)) ** (0.8 if turf else 0.6) * (b * (2 - b)) ** (0.8 if turf else 0.6) * (0.70 + 0.30 * np.clip((y - face) / (0.35 * deep), 0, 1)) * c
        if turf:
            return h + 0.10 * S.noise(q, 0.5, 3, seed).reshape(x.shape) * np.clip(h, 0, 1)
        r = 1 - np.abs(S.noise(q, 0.33, 4, seed)).reshape(x.shape)
        h = h * (0.80 + 0.30 * r)
        step = 0.62
        f = h / step + 0.35 * S.noise(q, 0.16, 2, seed + 3).reshape(x.shape)
        ledge = (np.floor(f) + np.clip((f - np.floor(f)) * 2.6, 0, 1)) * step
        return np.where(h > 0.25, 0.45 * h + 0.55 * ledge, h) + 0.13 * S.noise(q, 1.3, 3, seed + 5).reshape(x.shape) * np.clip(h, 0, 1)

    H = up(X, Y)
    gx, gy = np.gradient(H, X[:, 0], ys)
    out = np.clip(np.hypot(gx, gy), 0, 3) / 3
    N = S.noise(np.column_stack([X.ravel(), Y.ravel(), 1.7 * H.ravel()]), 0.9, 4, seed + 9).reshape(X.shape)
    s = np.maximum(np.hypot(gx, gy), 1e-6)
    push = (0.0 if turf else 0.55) * N * out
    P = np.stack([X - push * gx / s, Y - push * gy / s, H - 0.10], -1)
    w, h, d = mouth
    cx, cy, ch = (0.25 * (q[:-1, :-1] + q[1:, :-1] + q[1:, 1:] + q[:-1, 1:]) for q in (X, Y, H))
    hole = (np.abs(cx) < 0.5 * w + 0.1) & (cy < face + d) & (ch < h + 0.9)
    keep = (np.maximum.reduce([H[:-1, :-1], H[1:, :-1], H[1:, 1:], H[:-1, 1:]]) > 0.02) & ~hole
    lattice(k, "turf" if turf else "crag", P, tone, keep)
    return up


def _tunnel(k: Kit, w, h, y0, y1, look="crag", tone=ROCK * 0.7) -> None:
    """The first metres of a passage; behind them it is dark."""
    t = np.linspace(0, 1, 13)
    p = np.concatenate([[(-0.5 * w, -0.1)], np.column_stack([-0.5 * w * np.cos(np.pi * t), 0.72 * h + 0.28 * h * np.sin(np.pi * t)]), [(0.5 * w, -0.1)]])
    P = np.stack([np.column_stack([p[:, 0] * g, np.full(len(p), y), p[:, 1] * g]) for y, g in ((y0, 1.0), (0.5 * (y0 + y1), 1.04), (y1, 1.0))])
    lattice(k, look, P, tone)
    q = np.vstack([P[-1], [0, y1, 0.4 * h]])
    n = len(p)
    k.sheet("mortar", q, np.array([[i, (i + 1) % n, n] for i in range(n)]), DARK)


def cart(k: Kit, at, turn, load=True, tone=OAK_OUT) -> None:
    """An ore cart on four wheels."""
    from . import furnish as F

    s = F.Spot(k, at, turn, 1.0)
    for e in (-1, 1):
        for z in (0.36, 0.56, 0.76):
            s.plank((e * (0.40 + 0.10 * (z - 0.36)), 0, z), (0, 1, 0), (e, 0, 0.1), (1.2, 0.20, 0.035), tone)
            s.plank((0, e * 0.60, z), (1, 0, 0), (0, e, 0), (0.84, 0.20, 0.035), tone)
        for y in (-0.38, 0.38):
            s.add("wheel", (e * 0.33, y, 0.17), rot(1, 0.5 * np.pi), (0.17, 0.17, 0.8), (0.08, 0.06, 0.05))
            s.add("strap", (e * 0.47, y, 0.55), rot(1, 0.5 * np.pi), (1.0, 1.0, 1.0), (0.1, 0.1, 0.1))
    s.plank((0, 0, 0.27), (0, 1, 0), (0, 0, 1), (1.2, 0.78, 0.05), tone)
    for _ in range(34 if load else 0):
        g = k.rng.uniform(0.7, 1.4)
        q = s.at(k.rng.uniform(-0.30, 0.30), k.rng.uniform(-0.48, 0.48), 0.74 + 0.16 * k.rng.random())
        k.add(f"stone_mid{k.rng.integers(4)}", q, rot(2, k.rng.uniform(0, 6)) @ rot(0, k.rng.normal(0, 0.6)), (g, g, g), _ore(k.rng), 0)


def _ore(rng) -> np.ndarray:
    return np.array([[0.10, 0.085, 0.075], [0.19, 0.085, 0.045], [0.12, 0.17, 0.13]][rng.integers(3)]) * rng.uniform(0.7, 1.4)


def track(k: Kit, a, b, m) -> None:
    """Wooden rails on sleepers."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = unit(b - a)
    n = np.cross(Z, u)
    for e in (-1, 1):
        k.beam(a + n * e * 0.33 + Z * 0.09, b + n * e * 0.33 + Z * 0.09, 0.075, 0.09, tone=OAK_OUT * 0.9)
    for t in np.arange(0.2, float(np.linalg.norm(b - a)), 0.62 if m.skin else 1.5):
        k.beam(a + u * t - n * 0.58 + Z * 0.02, a + u * t + n * 0.58 + Z * 0.02, 0.13, 0.09, tone=OAK_OUT * k.rng.uniform(0.6, 0.9))


def heap(k: Kit, m, r, high, tone, at=(0, 0, 0), stones=60, long_=1.0) -> None:
    """A tip of broken rock."""
    rng = k.rng
    at = np.asarray(at, float)
    s, t = np.meshgrid(np.linspace(0, 1, 18 if m.skin else 7), np.linspace(0, 2 * np.pi, 49 if m.skin else 17), indexing="ij")
    wob = 1 + 0.14 * np.sin(2 * t + rng.uniform(0, 6)) + 0.08 * np.sin(5 * t + rng.uniform(0, 6))
    P = np.stack([long_ * r * s * wob * np.cos(t), r * s * wob * np.sin(t), high * (1 - s**1.15) - 0.05], -1)
    P[..., 2] += 0.09 * S.noise(P.reshape(-1, 3), 1.6, 4, 3).reshape(s.shape) * (1 - s**8)
    lattice(k, "mortar", P + at, tone * (0.50, 0.46, 0.40))  # (grit: nothing has grown on it yet)
    for _ in range(stones if m.skin else stones // 5):
        a, q = rng.uniform(0, 6.28), math.sqrt(rng.random()) * 1.08
        g = float(np.clip(rng.lognormal(0.5, 0.45), 0.7, 3.6)) * (0.8 + 0.5 * q)
        z = high * (1 - min(q, 1.0) ** 1.15)
        k.add(f"stone_{('wide', 'mid', 'small')[rng.integers(3)]}{rng.integers(3)}", at + (long_ * r * q * math.cos(a), r * q * math.sin(a), z), rot(2, rng.uniform(0, 6)) @ rot(0, rng.normal(0, 0.5)), (g, g, g), tone * rng.uniform(0.7, 1.4), 0.0)


def mine(k: Kit, m, f, wealth) -> None:
    """The way into the hill: a timbered mouth in a face of rock, rails that come out of it, carts, lamps and the tip beside them."""
    k.part("hill")
    w, h = 2.8 * (0.5 + 0.5 * f), 2.9 * (0.35 + 0.65 * f)
    W0, D0 = 24.0, 19.0
    crag(k, m, W0, D0, 11.5, (w, h, 3.2), seed=m.d.seed % 40)
    y0 = -0.5 * D0 + 0.1
    rng = k.part("timbers")
    _tunnel(k, w + 0.5, h + 0.35, y0 + 0.8, y0 + 5.4)
    for i, y in enumerate((y0 - 0.75, y0 + 0.25, y0 + 1.25, y0 + 2.6, y0 + 3.9)):
        d = 0.32 if i < 2 else 0.25
        for e in (-1, 1):
            k.beam((e * (0.5 * w + 0.22), y, -0.2), (e * (0.5 * w + 0.02), y, h), d, up=(0, 1, 0), tone=OAK_OUT * rng.uniform(0.8, 1.05))
        k.beam((-0.5 * w - 0.55, y, h + 0.14), (0.5 * w + 0.55, y, h + 0.14), d * 1.05, tone=OAK_OUT * rng.uniform(0.8, 1.05))
        if i == 0:
            for e in (-1, 1):
                k.beam((e * (0.5 * w + 0.10), y, h - 0.75), (e * (0.5 * w - 0.55), y, h), 0.16, tone=OAK_OUT)
    for x in np.arange(-0.5 * w - 0.4, 0.5 * w + 0.4, 0.26):  # boards over the timbers keep the stones off
        k.plank((x + 0.13, y0 + 0.65, h + 0.34), (0, 1, 0), Z, (3.3, 0.25, 0.06), OAK_OUT * rng.uniform(0.7, 1.0), 0.3)
    k.plank((0, y0 - 0.98, h + 0.62), (1, 0, 0), (0, -1, 0), (1.7, 0.42, 0.05), OAK_OUT * 1.3)
    for e in (-1, 1):
        lantern(k, (e * (0.5 * w + 0.12), y0 - 1.05, h - 0.55), 0.13, 0.35)
    track(k, (0, y0 + 4.6, 0), (0, y0 - 5.2, 0), m)
    cart(k, (0, y0 - 2.7, 0.10), 0.0)
    cart(k, (2.3, y0 - 1.6, 0.0), 0.9, load=False)
    k.part("tip")
    heap(k, m, 2.6, 1.55, ROCK * 1.05, (-5.0, y0 - 1.6, 0), 80, 1.25)
    for j in range(7):  # props waiting to go in
        k.add(f"log{(0, 3)[j % 2]}", (4.6 + 0.30 * (j % 4) + 0.15 * (j // 4), y0 - 2.4, 0.16 + 0.26 * (j // 4)), frame((0, 1, 0), Z), (2.6 / 0.45, 2.0, 2.0), OAK_OUT, 0, (2.6, 0.28, 0.28))


def shaft(k: Kit, m, f, wealth) -> None:
    """A shaft under a peaked shelter: a drum turned by two cranks winds the ore up."""
    from . import furnish as F

    rng = k.part("shaft")
    r = 1.05
    lattice(k, "mortar", np.stack([ring(0, 0.06, 5) * (0, 0, 1), ring(r * 1.38, 0.06, 5)]) @ rot(2, np.pi / 4).T, DARK[:3])
    for i in range(3):
        for e in (-1, 1):
            k.beam((-1.35, e * (r + 0.1), 0.12 + 0.22 * i), (1.35, e * (r + 0.1), 0.12 + 0.22 * i), 0.21, tone=OAK_OUT * rng.uniform(0.8, 1.0))
            k.beam((e * (r + 0.1), -1.35, 0.16 + 0.22 * i), (e * (r + 0.1), 1.35, 0.16 + 0.22 * i), 0.21, tone=OAK_OUT * rng.uniform(0.8, 1.0))
    for x in (-1.55, 1.55):  # two frames like an A
        for e in (-1, 1):
            k.beam((x, e * 1.75, -0.2), (x, e * 0.06, 4.7), 0.24, up=(1, 0, 0), tone=OAK_OUT)
        k.beam((x, -1.12, 1.62), (x, 1.12, 1.62), 0.17, tone=OAK_OUT)
    k.beam((-1.9, 0, 4.62), (1.9, 0, 4.62), 0.20, tone=OAK_OUT)
    k.add("log0", (0, 0, 1.80), None, (2.7 / 0.45, 2.6, 2.6), OAK_OUT, 0, (2.7, 0.36, 0.36))
    for e in (-1, 1):
        k.add("wheel", (e * 1.85, 0, 1.80), rot(1, 0.5 * np.pi), (0.62, 0.62, 1.2), OAK_OUT * 1.1)
        for a in range(3):
            c, s = math.cos(a * np.pi / 3), math.sin(a * np.pi / 3)
            k.beam((e * 1.85, -0.6 * c, 1.8 - 0.6 * s), (e * 1.85, 0.6 * c, 1.8 + 0.6 * s), 0.05, tone=OAK_OUT)
    for j in range(9):
        k.add("caskhoop", (-0.35 + 0.085 * j, 0, 1.80), rot(1, 0.5 * np.pi), (0.20, 0.20, 0.6), (0.2, 0.16, 0.1))
    tube(k, "cloth", np.array([(0.1, -0.2, 1.8), (0.1, -0.2, 0.95)]), 0.016, (0.24, 0.18, 0.10), 6)
    k.add("tub", (0.1, -0.2, 0.42), None, (0.85, 0.85, 0.62), OAK_IN, 0, (1, 1, 1))
    for e in (-1, 1):  # its roof of boards
        n = unit((0, e * 0.85, 0.52))
        for x in np.arange(-2.1, 2.1, 0.24):
            if rng.random() > 0.04:
                k.plank((x + 0.12, e * 0.78, 3.62), (0, e * 0.52, -0.85), n, (2.6 + rng.uniform(-0.1, 0.15), 0.235, 0.03), OAK_OUT * rng.uniform(0.7, 1.15), 0.4)
    cart(k, (3.2, -0.6, 0), 0.3)
    k.part("tip")
    heap(k, m, 2.3, 1.35, ROCK, (-4.4, 0.4, 0), 70)
    F.crate(F.Spot(k, (2.9, 1.7, 0), 0.4, f), 2)


def spoil(k: Kit, m, f, wealth) -> None:
    """What the mine throws away."""
    k.part("spoil")
    heap(k, m, 4.6, 2.9, ROCK * 1.1, (0, 0, 0), 170, 1.25)
    k.part("spoil 2")
    heap(k, m, 2.8, 1.7, ROCK * 0.85, (4.6, -1.2, 0), 70)
    k.beam((-4.8, -3.4, 0.10), (-0.6, -0.4, 2.85), 0.09, tone=OAK_OUT)
    k.plank((-2.7, -1.9, 1.52), (4.2, 3.0, 2.75), (-0.35, -0.3, 0.85), (5.9, 0.34, 0.05), OAK_OUT)


def ore_wash(k: Kit, m, f, wealth) -> None:
    """Where the ore is broken and washed: water runs down a flight of troughs, and the heavy ore stays behind."""
    from . import furnish as F

    rng = k.part("wash")
    n = 5
    for j in range(n):
        x0, z = -5.0 + 2.05 * j, 2.35 - 0.42 * j
        x1, z1 = x0 + 2.25, z - 0.16
        for y in (-0.42, 0.42):
            k.plank((0.5 * (x0 + x1), y, 0.5 * (z + z1) + 0.12), (x1 - x0, 0, z1 - z), (0, 1, 0), (2.3, 0.34, 0.045), OAK_OUT * rng.uniform(0.7, 1.0), 0.6)
        k.plank((0.5 * (x0 + x1), 0, 0.5 * (z + z1) - 0.03), (x1 - x0, 0, z1 - z), Z, (2.3, 0.86, 0.045), OAK_OUT * 0.7, 0.6)
        q = np.array([[[x0, -0.40, z + 0.10], [x0, 0.40, z + 0.10]], [[x1, -0.40, z1 + 0.10], [x1, 0.40, z1 + 0.10]]])
        lattice(k, "glass", q, (0.1, 0.1, 0.1))
        for x in (x0 + 0.15,):
            for y in (-0.55, 0.55):
                k.beam((x, y, -0.2), (x, y, z + 0.35), 0.12, up=(0, 1, 0), tone=OAK_OUT)
            k.beam((x, -0.7, z - 0.12), (x, 0.7, z - 0.12), 0.10, tone=OAK_OUT)
    for j in range(3):  # tubs, sieves and sorted ore
        k.add("tub", (-2.6 + 2.2 * j, -1.9, 0), None, (1.5, 1.5, 0.62), OAK_IN * 1.2, 0, (1, 1, 1))
        k.part("sorted", j)
        heap(k, m, 0.75, 0.55, (np.array([0.19, 0.085, 0.045]), np.array([0.12, 0.17, 0.13]), np.array([0.07, 0.065, 0.065]))[j], (-3.4 + 2.6 * j, 2.2, 0), 45)
    F.bench(F.Spot(k, (1.0, -3.0, 0), 0.0, f))
    lattice(k, "glass", np.stack([ring(0, 0.03, 33), ring(1.6, 0.03, 33)]) + (6.7, 0, 0), (0.1, 0.1, 0.1))


def smelter(k: Kit, m, f, wealth) -> None:
    """Furnaces in a row under one roof: charcoal on one side, slag on the other."""
    rng = k.part("smelter")
    for j, x in enumerate((-2.5, 0.0, 2.5)):
        for i in range(17 if m.skin else 9):
            step = 0.145 if m.skin else 0.27
            z = step * (i + 0.5)
            r = 0.95 - 0.21 * z
            c = max(8, int(2 * np.pi * r / 0.30))
            for q in range(c):
                a = 2 * np.pi * (q + 0.5 * (i % 2)) / c
                if z < 0.75 and abs((a + 0.5 * np.pi + np.pi) % (2 * np.pi) - np.pi) < 0.42:
                    continue
                k.add(f"stone_wide{rng.integers(4)}", (x + r * math.cos(a), r * math.sin(a), z), rot(2, a + 0.5 * np.pi), (0.97, 1.5, step / 0.125), W.stone_tone(rng) * (0.72 - 0.17 * z), 0)
        lattice(k, "mortar", np.stack([ring(0.84, -0.05, 33), ring(0.34, 2.45, 33)]) + (x, 0, 0), (0.05, 0.045, 0.04))
        lattice(k, "embers", np.stack([ring(0.0, 0.42, 21), ring(0.95, 0.03, 21)]) + (x, -0.12, 0), (0.1, 0.1, 0.1))
        lattice(k, "embers", np.stack([ring(0.0, 2.36, 17), ring(0.36, 2.34, 17)]) + (x, 0, 0), (0.1, 0.1, 0.1))
    for x in np.linspace(-4.1, 4.1, 4):
        k.beam((x, 2.3, -0.3), (x, 2.3, 3.4), 0.22, up=(0, 1, 0), tone=OAK_OUT)
        k.beam((x, -2.3, -0.3), (x, -2.3, 4.5), 0.22, up=(0, 1, 0), tone=OAK_OUT)
        k.beam((x, 2.8, 3.25), (x, -2.9, 4.65), 0.17, tone=OAK_OUT)
    n = unit((0, 1.4, 5.7))
    for x in np.arange(-4.6, 4.6, 0.27):
        k.plank((x + 0.13, -0.05, 4.07), (0, -5.7, 1.4), n, (5.7, 0.26, 0.035), OAK_OUT * rng.uniform(0.6, 1.0), 0.4)
    k.part("charcoal")
    heap(k, m, 1.6, 1.0, np.array([0.018, 0.017, 0.017]), (-6.0, -0.3, 0), 70)
    k.part("slag")
    heap(k, m, 1.9, 0.9, np.array([0.060, 0.050, 0.048]), (6.2, -0.6, 0), 60)
    k.part("bars")
    for j in range(14):
        k.block("ironbox", (4.9 + 0.17 * (j % 5), -3.0, 0.07 + 0.11 * (j // 5)), (0.14, 0.62, 0.10), None, (0.1, 0.1, 0.1))


def _portal(k: Kit, m, y, w, h, big, tone) -> None:
    """A dwarven front: a door in steps of square-cut stone, pillars with angled heads, and a band of diamonds over it."""
    rng = k.rng
    s = 0.36 * big
    for i in range(3):  # each frame stands behind the one before it
        a, z = 0.5 * w + s * (0.5 + i), h + s * (0.5 + 0.75 * i)
        yy = y - 0.16 * big * (2 - i) + 0.1
        g = tone * (1.12 - 0.12 * i)
        for e in (-1, 1):
            n = max(3, round(z / 0.55))
            for j in range(n):
                k.block("cut", (e * a, yy, (j + 0.5) * (z - 0.62 * s) / n), (s * 0.98, 0.7 * big, (z - 0.62 * s) / n - 0.008), None, g * rng.uniform(0.85, 1.12), 0.15)
            b = np.array([e * (a - 0.35 * s), yy, z - 0.45 * s])  # the corner is cut off at an angle
            k.block("cut", b, (s * 1.25, 0.7 * big, s * 0.9), rot(1, e * 0.25 * np.pi), g, 0.1)
        k.block("cut", (0, yy, z), (2 * a - 0.7 * s, 0.7 * big, s * 0.96), None, g, 0.1)
    for e in (-1, 1):
        x = e * (0.5 * w + 3.9 * s)
        hh = h + 2.6 * s
        for size, z0, z1 in ((1.9, 0.0, 0.10), (1.6, 0.10, 0.16), (1.2, 0.16, 0.80), (1.6, 0.80, 0.87), (2.0, 0.87, 0.95)):
            k.block("cut", (x, y - 0.15 * big, 0.5 * (z0 + z1) * hh), (size * s, size * s, (z1 - z0) * hh), None, tone * rng.uniform(0.9, 1.1), 0.15)
        k.block("ironbox", (x, y - 0.15 * big - 0.62 * s, 0.58 * hh), (0.5 * s, 0.05, 0.9 * s), None, (0.1, 0.1, 0.1))
        k.add("lamp", (x, y - 0.15 * big - 0.80 * s, 0.56 * hh), None, 0.34 * s + 0.03, (1.0, 0.50, 0.14), 0, (1, 1, 1))
    z = h + 3.05 * s
    k.block("cut", (0, y, z), (w + 10.2 * s, 0.9 * big, 0.9 * s), None, tone * 1.05, 0.2)
    for x in np.arange(-0.5 * w - 3.4 * s, 0.5 * w + 3.5 * s, 1.15 * s):
        k.block("cut", (x, y - 0.46 * big, z), (0.52 * s, 0.10, 0.52 * s), rot(1, 0.25 * np.pi), tone * 0.55, 0)


def delved_house(k: Kit, m, f, wealth) -> None:
    """A home dug into a mound: a cut stone front, a round door, small deep windows and a chimney that comes up through the turf."""
    k.part("mound")
    w0, d0 = 9.5 + 2.5 * wealth, 9.0
    up = crag(k, m, w0, d0, 4.5, (4.6, 2.3, -0.1), np.array([0.06, 0.066, 0.026]), True, m.d.seed % 40)
    y = -0.5 * d0 + 0.95
    rng = k.part("front")
    tone = np.array([0.215, 0.205, 0.190]) * rng.uniform(0.85, 1.15)
    half, high, r = 0.34 * w0, 2.65, 0.86
    step = 0.33
    xs = np.linspace(0, half, 40)
    over = up(xs, np.full(40, y + 1.6)) + 0.12  # the front is as high as the mound behind it
    edge = lambda z: float(xs[np.nonzero(over >= z)[0][-1]]) if (over >= z).any() else 0.0  # noqa: E731
    for i in range(int(high / step)):  # courses of square blocks round a round door
        z = (i + 0.5) * step
        lim = min(half * (1 - 0.05 * i), edge(z + 0.5 * step))
        if lim < 0.3:
            break
        x = -lim
        while x < lim - 0.05:
            L = min(rng.uniform(0.45, 0.85), lim - x)
            for a, b in _cut((x, x + L), [(q - g, q + g) for q, g in [(0.0, math.sqrt(max((r + 0.20) ** 2 - (z - r) ** 2, 0)))] + [(e * 0.66 * half, 0.30) for e in (-1, 1) if 0.9 < z < 1.75]]):
                k.block("cut", (0.5 * (a + b), y, z), (b - a - 0.008, 0.5, step - 0.008), None, tone * rng.uniform(0.82, 1.15), 0.3)
            x += L
    zs = np.linspace(0, high, 12)
    e_ = np.array([min(half * (1 - 0.05 * z / step), edge(z + 0.05)) for z in zs])
    lattice(k, "mortar", np.stack([np.column_stack([-e_, 0 * zs + y + 0.1, zs]), np.column_stack([e_, 0 * zs + y + 0.1, zs])]), (0.012, 0.011, 0.010))
    if edge(high) > 0.6:
        k.block("cut", (0, y - 0.03, high + 0.05), (2 * min(edge(high), 0.66 * half) + 0.3, 0.66, 0.26), None, tone * 1.1, 0.3)
    n = 15
    for j in range(n):
        a = -0.35 + (np.pi + 0.70) * j / (n - 1)
        k.block("cut", ((r + 0.11) * math.cos(a), y - 0.10, r + (r + 0.11) * math.sin(a)), (0.24, 0.62, 0.375), rot(1, -a), tone * rng.uniform(0.95, 1.2), 0.1)
    door = np.array([0.23, 0.065, 0.030]) if m.d.seed % 3 == 0 else np.array([0.045, 0.085, 0.075]) if m.d.seed % 3 == 1 else OAK_OUT * 1.3
    for x in np.arange(-r + 0.03, r - 0.03, 0.215):
        c = x + 0.1
        g = math.sqrt(max(r * r - c * c, 0.01))
        k.plank((c, y - 0.13, r), Z, (0, -1, 0), (2 * g, 0.21, 0.055), door)
    for z in (0.5 * r, 1.5 * r):
        k.block("ironbox", (-0.12, y - 0.175, z), (1.25, 0.02, 0.07), None, (0.1, 0.1, 0.1))
    k.add("hoop", (0.42, y - 0.20, r), rot(0, 0.5 * np.pi), (0.09, 0.09, 0.4), (0.2, 0.2, 0.2))
    for e in (-1, 1):
        x = e * 0.66 * half
        k.block("pane", (x, y + 0.02, 1.32), (0.62, 0.03, 0.62), None, (0.1, 0.1, 0.1))
        for q, s in (((x, y - 0.16, 1.68), (0.86, 0.36, 0.14)), ((x, y - 0.18, 0.93), (0.90, 0.40, 0.12))):
            k.block("cut", q, s, None, tone * 1.15, 0.1)
        for t in (-0.1, 0.1):
            k.add("bar", (x + t, y - 0.10, 1.32), frame(Z, (1, 0, 0)), (0.62, 1.4, 1.4), dims=(1, 1, 1))
        k.add("lamp", (e * 1.32, y - 0.42, 1.75), None, 0.10, (1.0, 0.55, 0.18), 0, (1, 1, 1))
    x, yy = 0.18 * w0, 0.10 * d0
    top = float(up(np.array([x]), np.array([yy]))[0])
    for i in range(6):
        k.block("cut", (x, yy, top - 0.35 + 0.29 * i), (0.78 - 0.02 * i, 0.70 - 0.02 * i, 0.285), None, tone * rng.uniform(0.85, 1.1), 0.3)
    k.block("cut", (x, yy, top + 1.42), (0.94, 0.86, 0.12), None, tone * 1.1, 0.2)
    k.block("cut", (0, y - 0.95, 0.03), (1.7, 1.2, 0.14), None, tone, 0.2)


def _cut(span, holes) -> list[tuple[float, float]]:
    out = [span]
    for lo, hi in holes:
        if hi > lo:
            out = [q for a, b in out for q in ((a, min(b, lo)), (max(a, hi), b)) if q[1] - q[0] > 0.04]
    return out


def mountain_hall(k: Kit, m, f, wealth) -> None:
    """The front of halls that go on under the rock: a great carved gate in a cliff, braziers before it."""
    k.part("cliff")
    w0, d0 = 25.0, 16.0
    w, h = 3.6, 5.0
    crag(k, m, w0, d0, 12.5, (w + 1.0, h + 0.6, 3.6), ROCK * 0.86, False, 7 + m.d.seed % 40)
    y = -0.5 * d0 + 0.75
    rng = k.part("gate")
    tone = np.array([0.235, 0.225, 0.210])
    _tunnel(k, w + 0.6, h + 0.5, y + 0.3, y + 5.0, tone=tone * 0.8)
    _portal(k, m, y, w, h, 1.75, tone)
    for i in range(4):
        k.block("cut", (0, y - 1.7 - 0.42 * i, 0.5 * (0.64 - 0.16 * i) - 0.1), (w + 4.6 + 0.7 * i, 0.44 + 0.01, 0.84 - 0.16 * i), None, tone * rng.uniform(0.85, 1.0), 0.2)
    k.block("cut", (0, y - 0.75, 0.22), (w + 4.4, 1.6, 0.84), None, tone * 0.9, 0.1)
    for e in (-1, 1):
        for d in (0.35,):  # the leaves of the gate stand open
            for j in range(5):
                k.block("ironbox", (e * (0.5 * w - 0.08), y + 0.7 + 0.36 * j, 0.55 + 0.5 * (h - 0.6)), (0.14, d, h - 0.7), None, (0.1, 0.1, 0.1))
        c = np.array([e * (0.5 * w + 2.9), y - 4.0, 0.0])
        k.block("cut", c + Z * 0.55, (0.8, 0.8, 1.2), rot(2, 0.25 * np.pi), tone, 0.2)
        k.add("pot", c + Z * 1.12, None, (3.0, 3.0, 2.0), (0.1, 0.1, 0.1), 0, (1, 1, 1))
        lattice(k, "embers", np.stack([ring(0, 0.52, 17), ring(0.44, 0.40, 17)]) + c + Z * 1.06, (0.1, 0.1, 0.1))
        for j in range(4 if m.wear.age < 0.3 else 0):
            t = np.linspace(0, 1, 9)
            a = rng.uniform(0, 6)
            tube(k, "flame", c + Z * 1.55 + (0.14 * math.cos(a), 0.14 * math.sin(a), 0) + np.column_stack([0.05 * np.sin(5 * t + a), 0.05 * np.cos(4 * t + a), rng.uniform(0.4, 0.8) * t]), 0.11 * np.sin(np.pi * (0.18 + 0.82 * t)) ** 1.2 + 0.003, (1, 0.5, 0.2), 7)


# kind: (its maker, what it covers (x0, y0, x1, y1), where its door is, what it is)
FREE: dict[str, tuple[Callable, tuple[float, float, float, float], tuple[float, float], str]] = {
    "tree house": (tree_house, (-6.0, -6.0, 6.0, 6.0), (1.0, -6.0), "An elven home high in a great silver tree, with a stair that winds up its trunk"),
    "great tree": (great_tree, (-2.6, -2.6, 2.6, 2.6), (0.0, -2.6), "An old silver tree with leaves of green and gold"),
    "bower": (bower, (-4.2, -4.6, 4.2, 4.2), (0.0, -4.4), "A small round elven house of ribs and living wood"),
    "pavilion": (pavilion, (-5.6, -6.2, 5.6, 5.6), (0.0, -6.0), "An open elven hall under a roof like a leaf"),
    "elven hall": (elven_hall, (-12.0, -7.6, 12.0, 7.2), (0.0, -7.4), "The tall hall of the elven elders, with a lower one on each side"),
    "spring": (spring, (-2.4, -2.4, 2.4, 2.4), (0.0, -2.4), "A basin of clear water under slender arches"),
    "hide tent": (hide_tent, (-4.1, -4.6, 4.1, 4.1), (0.0, -4.4), "An orc family's tent: hides on crossed poles, tusks at the door"),
    "great tent": (great_tent, (-6.2, -12.0, 6.2, 8.9), (0.0, -11.6), "The chief's tent, over the ribs of something huge"),
    "trophies": (trophies, (-3.0, -3.0, 3.0, 3.0), (0.0, -3.0), "Skulls and the long dead on pikes round a tall post"),
    "war fire": (war_fire, (-3.6, -3.6, 3.6, 3.6), (0.0, -3.6), "The fire orcs eat at: a beast on the spit, a cauldron, logs to sit on"),
    "orc forge": (orc_forge, (-3.8, -3.4, 3.8, 3.1), (0.0, -3.2), "Anvil, fire and spears under a roof of hides"),
    "lookout": (lookout, (-2.8, -2.8, 2.8, 2.8), (0.0, -2.8), "A tower of lashed trunks with a spiked platform"),
    "beast pen": (beast_pen, (-5.6, -5.9, 5.6, 5.6), (0.0, -5.8), "A ring of sharpened trunks for the beasts"),
    "mine": (mine, (-12.2, -14.9, 12.2, 9.6), (0.0, -14.7), "A timbered way into the rock, with rails, ore carts and lamps"),
    "mine shaft": (shaft, (-7.0, -3.0, 4.2, 3.0), (0.0, -2.9), "A shaft with a windlass under a peaked roof of boards"),
    "spoil heap": (spoil, (-6.4, -5.4, 7.6, 5.2), (0.0, -5.2), "The broken rock a mine throws away"),
    "ore wash": (ore_wash, (-5.6, -3.6, 8.4, 3.2), (0.0, -3.4), "A flight of troughs where ore is washed, and what it sorts"),
    "smelter": (smelter, (-7.8, -3.8, 8.3, 3.2), (0.0, -3.6), "Three furnaces under one roof, with charcoal and slag"),
    "delved house": (delved_house, (-6.2, -5.8, 6.2, 4.6), (0.0, -5.6), "A dwarven home dug into a mound, with a round door in cut stone"),
    "mountain hall": (mountain_hall, (-12.6, -12.4, 12.6, 8.1), (0.0, -12.2), "A carved dwarven gate in a cliff, with braziers before it"),
}  # fmt: skip

# how high each stands, metres (measured on seeds 0 and 1; tests/village keeps it true)
TALL = {
    "tree house": 27.7, "great tree": 19.0, "bower": 10.9, "pavilion": 14.0, "elven hall": 21.2, "spring": 3.3, "hide tent": 6.5,
    "great tent": 7.1, "trophies": 5.8, "war fire": 2.0, "orc forge": 4.2, "lookout": 10.8, "beast pen": 2.7, "mine": 11.5, "mine shaft": 4.8,
    "spoil heap": 2.9, "ore wash": 2.7, "smelter": 4.8, "delved house": 5.0, "mountain hall": 12.3,
}  # fmt: skip


def larger(kind: str, f: float, wealth: float) -> float:
    """How much more room than in the table above one takes that is made for large people."""
    if kind == "hide tent":
        return max(1.0, (1.9 + 1.3 * wealth) * f / 3.25)
    if kind == "bower":
        return max(1.0, ((2.5 + 0.7 * wealth) * (0.4 + 0.6 * f) + 1.1) / 4.6)
    return 1.0


def cold(k: Kit) -> None:
    """Fires and lamps are out where nobody has lived for long."""
    for s in k.sheets:
        if s.look == "embers":
            s.look = "ground"
    k.tone = [(0.02, 0.02, 0.02, t[3]) if n == "lamp" else t for n, t in zip(k.names, k.tone, strict=True)]
