# SPDX-License-Identifier: GPL-3.0-or-later
"""The wood of a plant as points joined to the point they grew from.

A parent always stands before its children, so sums towards the root and spreads away from it go one depth at a time."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def unit(v: np.ndarray, other=(0.0, 0.0, 1.0)) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.maximum(n, 1e-12), np.asarray(other, float))


def across(d: np.ndarray) -> np.ndarray:
    """A direction square to each ``d``, level where it can be."""
    a = np.where(np.abs(d[..., 2:3]) < 0.95, UP, np.array([1.0, 0.0, 0.0]))
    return unit(np.cross(a, d))


def turned(v: np.ndarray, axis: np.ndarray, angle) -> np.ndarray:
    """``v`` turned about unit ``axis`` by ``angle`` (radians), a row each."""
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return v * c + np.cross(axis, v) * s + axis * (np.sum(axis * v, -1, keepdims=True) * (1.0 - c))


def carried(side: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``side`` made square to the new direction ``d``, without twist."""
    s = side - d * np.sum(side * d, -1, keepdims=True)
    bad = np.linalg.norm(s, axis=-1) < 1e-6
    out = unit(s)
    if bad.any():
        out[bad] = across(d[bad])
    return out


@dataclass
class Skeleton:
    P: np.ndarray  # (n, 3) metres
    parent: np.ndarray  # (n,) -1: a root
    main: np.ndarray  # (n,) the axis goes on through this point (False: a branch starts here)
    order: np.ndarray  # (n,) 0 trunk, 1 limb...
    born: np.ndarray  # (n,) when it grew, 0 (sprout) .. 1 (now)
    side: np.ndarray  # (n, 3) square to the wood, carried along without twist
    R: np.ndarray  # (n,) metres
    dead: np.ndarray  # (n,) bare wood

    def __len__(self) -> int:
        return len(self.P)

    @classmethod
    def of(cls, P, parent, main=None, order=None, born=None, side=None, R=None, dead=None) -> Skeleton:
        P, parent = np.asarray(P, float).reshape(-1, 3), np.asarray(parent, np.int64)
        n = len(P)
        fill = lambda a, v, t: np.full(n, v, t) if a is None else np.asarray(a, t)  # noqa: E731
        s = cls(P, parent, fill(main, True, bool), fill(order, 0, np.int64), fill(born, 0.0, float),
                np.zeros((n, 3)) if side is None else np.asarray(side, float), fill(R, 0.01, float), fill(dead, False, bool))
        if side is None:
            s.side = across(s.dirs())
        else:  # a root faces as the joint after it does, so the first length of wood isn't wrung
            kid = np.flatnonzero((parent >= 0) & s.main)
            kid = kid[parent[parent[kid]] < 0]
            if len(kid):
                s.side = s.side.copy()
                s.side[parent[kid]] = carried(s.side[kid], s.dirs()[parent[kid]])
        return s

    def dirs(self) -> np.ndarray:
        """Which way the wood runs into each point; a root looks to its first child."""
        d = np.zeros((len(self), 3))
        has = self.parent >= 0
        d[has] = self.P[has] - self.P[self.parent[has]]
        roots = np.flatnonzero(~has)
        if len(roots):
            first = np.full(len(self), -1)
            kids = np.flatnonzero(has)[::-1]
            first[self.parent[kids]] = kids
            ok = first[roots] >= 0
            d[roots[ok]] = self.P[first[roots[ok]]] - self.P[roots[ok]]
        return unit(d)

    def lengths(self) -> np.ndarray:
        has = self.parent >= 0
        out = np.zeros(len(self))
        out[has] = np.linalg.norm(self.P[has] - self.P[self.parent[has]], axis=1)
        return out

    def depth(self) -> np.ndarray:
        return depths(self.parent)

    def path_length(self) -> np.ndarray:
        """Metres of wood from the root to each point."""
        return outward(self.parent, self.lengths(), lambda above, own: above + own)

    def tips(self) -> np.ndarray:
        t = np.ones(len(self), bool)
        t[self.parent[self.parent >= 0]] = False
        return t

    def only(self, keep: np.ndarray) -> Skeleton:
        """The points in ``keep`` and, of those, only what still hangs together."""
        keep = np.asarray(keep, bool).copy()
        keep = outward(self.parent, keep, np.logical_and)
        new = np.cumsum(keep) - 1
        par = self.parent[keep]
        out = {f.name: getattr(self, f.name)[keep] for f in fields(self)}
        out["parent"] = np.where(par >= 0, new[par], -1)
        return Skeleton(**out)

    def moved(self, P: np.ndarray) -> Skeleton:
        return replace(self, P=np.asarray(P, float))


def groups(parent: np.ndarray) -> list[np.ndarray]:
    """Points by depth, roots first."""
    d = depths(parent)
    if not len(d):
        return []
    order = np.argsort(d, kind="stable")
    return np.split(order, np.cumsum(np.bincount(d))[:-1])


def depths(parent: np.ndarray) -> np.ndarray:
    """How many joints lie between each point and its root, by pointer jumping."""
    parent = np.asarray(parent, np.int64)
    up = np.where(parent >= 0, parent, np.arange(len(parent)))
    d = (parent >= 0).astype(np.int64)
    while True:
        more = d[up]
        if not more.any():
            return d
        d, up = d + more, up[up]


def outward(parent: np.ndarray, own: np.ndarray, join, by=None) -> np.ndarray:
    """``out[i] = join(out[parent of i], own[i])``, from the roots out."""
    out = np.array(own)
    for g in (groups(parent) if by is None else by)[1:]:
        out[g] = join(out[parent[g]], out[g])
    return out


def inward(parent: np.ndarray, own: np.ndarray, by=None) -> np.ndarray:
    """What each point and everything beyond it add up to."""
    out = np.array(own, float)
    for g in (groups(parent) if by is None else by)[:0:-1]:
        np.add.at(out, parent[g], out[g])
    return out


def radii(sk: Skeleton, tip: float, power: float, base: float, flare: float = 1.0, flare_height: float = 0.0) -> np.ndarray:
    """Pipe model: the thickness of a joint, to ``power``, is the sum of what it carries. ``base`` is the trunk's radius at
    breast height. A tip of the skeleton stands for all the twigs beyond it, so it is as thick as the sum asks, and the last
    joints run out to ``tip``."""
    if len(sk) < 2:
        return np.full(len(sk), base)
    by = groups(sk.parent)
    L = sk.lengths()
    own = np.where(sk.tips(), 1.0, 0.0) + 0.05 * L / max(float(np.median(L[1:])), 1e-9)
    r = inward(sk.parent, own, by) ** (1.0 / power)
    path = outward(sk.parent, L, np.add, by)
    trunk = sk.order == 0
    at = np.flatnonzero(trunk & (path <= max(1.3, 0.06 * path.max())))
    r = np.maximum(r * base / r[at[-1] if len(at) else 0], tip)
    # how far the wood still runs from here
    left = np.zeros(len(sk))
    for g in by[:0:-1]:
        np.maximum.at(left, sk.parent[g], left[g] + L[g])
    out = np.clip(left / np.maximum(r * 55.0, 1e-9), 0.0, 1.0)
    r = tip + (r - tip) * np.sqrt(out)
    if flare > 1.0 and flare_height > 0.0:
        r = np.where(trunk, r * (1.0 + (flare - 1.0) * np.clip(1.0 - path / flare_height, 0.0, 1.0) ** 2), r)
    return r


def bent(sk: Skeleton, amount: float, up: float = 0.0, load: float = 0.02) -> Skeleton:
    """``sk`` hanging under its own weight. Each joint turns by the weight beyond it times how far out that hangs, over the
    fourth power of its thickness, so thick wood stays and long thin wood droops. ``up``: tips that turn up again.
    ``load``: what each tip carries, kg."""
    if amount <= 0.0 and up <= 0.0:
        return sk
    by, par = groups(sk.parent), sk.parent
    L = sk.lengths()
    mass = 900.0 * np.pi * sk.R**2 * L + load * sk.tips()
    M = inward(par, mass, by)
    C = np.column_stack([inward(par, mass * sk.P[:, k], by) for k in range(3)]) / np.maximum(M, 1e-12)[:, None]
    arm = C - sk.P
    out = np.hypot(arm[:, 0], arm[:, 1])
    stiff = 8.0e9 * np.pi / 4.0 * np.maximum(sk.R, 1e-4) ** 4
    curve = np.clip(amount * 9.81 * M * out * L / stiff, 0.0, 0.5)
    curve = np.where(sk.order == 0, 0.0, curve)
    axis = unit(np.column_stack([-arm[:, 1], arm[:, 0], np.zeros(len(sk))]), (1.0, 0.0, 0.0))  # turns an outward arm down
    if up > 0.0:
        thin = np.clip(1.0 - sk.R / np.maximum(sk.R[np.maximum(par, 0)].max() * 0.2, 1e-6), 0.0, 1.0)
        curve = curve - up * thin * L
    seg = np.where(par[:, None] >= 0, sk.P - sk.P[np.maximum(par, 0)], 0.0)
    # small turns add up as a vector along the wood; past straight down there is nothing left to turn
    turn = outward(par, axis * curve[:, None], lambda a, b: a + b, by)
    ang = np.linalg.norm(turn, axis=1)
    ax = unit(turn, (1.0, 0.0, 0.0))
    d0 = unit(seg)
    d1 = turned(d0, ax, ang)
    down = np.arccos(np.clip(-d0[:, 2], -1.0, 1.0))
    d1 = np.where((ang > down)[:, None] & (amount > 0.0), unit(d1 * [0.3, 0.3, 0.0] - UP), d1)
    P = sk.P.copy()
    for g in by[1:]:
        P[g] = P[par[g]] + d1[g] * L[g, None]
    s2 = sk.moved(P)
    s2.side = carried(turned(sk.side, ax, ang), s2.dirs())
    return s2
