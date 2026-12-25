# SPDX-License-Identifier: GPL-3.0-or-later
"""Leaves, flowers and fruit on the wood: where each one sits, which way it faces, and the sheets that makes."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .leaf import Leaf, Sheet, joined, leaf_sheet, placed
from .skeleton import UP, Skeleton, across, carried, turned, unit
from .species import Species


NEEDLES = ("needle", "scale")


@dataclass
class Organs:
    """Many copies of one sheet: where, turned how, how large."""

    sheet: Sheet
    P: np.ndarray  # (n, 3)
    X: np.ndarray  # (n, 3) along the leaf
    Z: np.ndarray  # (n, 3) its face
    size: np.ndarray  # (n,)
    rand: np.ndarray  # (n,) 0..1
    sun: np.ndarray  # (n,) 0 deep in the crown .. 1 at its edge
    on: np.ndarray  # (n,) the joint each hangs on
    dry: np.ndarray | None = None  # (n,) 0 green .. 1 straw, for those that dried before the rest

    def __len__(self) -> int:
        return len(self.P)

    def take(self, keep) -> Organs:
        return Organs(self.sheet, *(getattr(self, k)[keep] for k in ("P", "X", "Z", "size", "rand", "sun", "on")), None if self.dry is None else self.dry[keep])


@dataclass
class Foliage:
    parts: dict[str, Organs] = field(default_factory=dict)  # leaf, flower, fruit; a digit after the name for more of a kind
    twigs: Skeleton | None = None  # the thin shoots leaves sit on, joined to the wood by ``twig_on``
    twig_on: np.ndarray | None = None


def shoot_joints(sk: Skeleton, tip: float, thin: float = 3.2) -> np.ndarray:
    """Joints young and thin enough to bear leaves."""
    ok = (sk.parent >= 0) & ~sk.dead & (sk.R < max(thin * 3.0 * tip, 0.004) * 2.2)
    if not ok.any():
        ok = sk.tips() & (sk.parent >= 0)
    return np.flatnonzero(ok)


FEW = 8_000  # shoots of a tree that isn't seen up close


@lru_cache(maxsize=64)
def spray(L: Leaf, per: int, tip: float) -> Sheet:
    """One shoot with ``per`` of its needles, in metres: from the origin along x, its side along z. Fewer than it has are larger,
    with the area of them all. ``tip``: the radius of its wood."""
    rng = np.random.default_rng(29)
    full = max(1, int(L.per_shoot))
    group = {"opposite": 2, "whorl": 3}.get(L.order, 1)
    one, grow = leaf_sheet(L, 1), float(np.sqrt(full / per))
    k = np.arange(per)
    ring = k // group
    u = np.clip((ring + 0.6 + rng.uniform(-0.2, 0.2, per)) / max(1, -(-per // group)), 0.02, 1.0)
    turn = np.radians({"opposite": ring * 90.0 + (k % 2) * 180.0, "whorl": ring * 60.0 + (k % 3) * 120.0, "two rows": k * 180.0}.get(L.order, k * 137.5) + rng.normal(0, 9, per))
    ang = np.radians(np.clip(L.angle * (1.15 - 0.45 * u) + rng.normal(0, 8, per), 3, 120))
    X = np.column_stack([np.cos(ang), -np.sin(turn) * np.sin(ang), np.cos(turn) * np.sin(ang)])
    along = np.array([1.0, 0.0, 0.0])
    Z = np.cross(X, np.cross(along, X))  # facing up the shoot, or up where the shoot lies flat
    Z = unit(Z * (1.0 - L.face_up) + np.array([0.0, -1.0, 0.0]) * (L.face_up if L.order == "two rows" else 0.0) + rng.normal(0, 0.16, (per, 3)))
    bend = lambda x: np.column_stack([x, 0.05 * L.shoot * (x / L.shoot) ** 2, 0 * x])  # noqa: E731
    parts = [placed(one, p, x, z, grow * f) for p, x, z, f in zip(bend(u * L.shoot), X, Z, np.exp(rng.normal(0, 0.8 * L.vary, per)), strict=True)]
    a, at = np.arange(3) * 2 * np.pi / 3, bend(np.array([0.0, 0.5, 1.0]) * L.shoot)
    r = np.array([1.1, 0.75, 0.35]) * tip
    P = (at[:, None] + r[:, None, None] * np.column_stack([0 * a, np.cos(a), np.sin(a)])[None]).reshape(-1, 3)
    T = np.array([t for j in (0, 3) for i in range(3) for t in ([j + i, j + (i + 1) % 3, j + 3 + (i + 1) % 3], [j + i, j + 3 + (i + 1) % 3, j + 3 + i])])
    return joined([*parts, Sheet(P, T, np.zeros((9, 3)), np.ones(9))])


def leaves(s: Species, sk: Skeleton, reach: float, seed: int, amount: float = 1.0, detail: int = 1, budget: int | None = None, open_: float = 0.0) -> Foliage:
    """Leafy twigs over the thin wood. As many leaves as the species' leaf area index asks for over the ground the crown
    covers. With a ``budget`` there are fewer leaves, larger ones, with the same area in all. Needles come as whole shoots
    (``spray``), except far away, and the budget counts those."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 73])
    L = s.leaf
    sheet = leaf_sheet(L, detail)
    each = max(leaf_sheet(L, 1).area(), 1e-9)
    at = shoot_joints(sk, s.wood.tip)
    if not len(at) or amount <= 0:
        return Foliage()
    P = sk.P[at]
    mid = np.median(P[:, :2], 0)
    ground = np.pi * max(float(np.quantile(np.hypot(*(P[:, :2] - mid).T), 0.93)), 0.05) ** 2
    want = L.area_index * (1.0 + 0.35 * open_) * ground / each * amount
    area = want * each
    grow = 1.0
    per = max(1, int(L.per_shoot))
    shoots = L.outline in NEEDLES and detail > 0 and per > 1
    if shoots and budget:
        budget = budget * per
    if budget and want > budget:
        grow = float(np.sqrt(want / budget))
        want = budget
    if grow > 1.6 and per > 4 and not shoots:
        per = max(3, int(per / grow))
    n = max(1, int(round(want / per)))
    # tips first, then further back along the young wood
    tips = sk.tips()[at]
    w = np.where(tips, 3.0, 1.0) * np.clip(1.3 - sk.R[at] / max(float(sk.R[at].max()), 1e-9), 0.1, 1.0)
    on = at[_spread(w, n, rng)]
    d0 = unit(sk.P[on] - sk.P[sk.parent[on]])
    f = np.where(tips[np.searchsorted(at, on)] & (rng.uniform(size=n) < 0.3), 1.0, rng.uniform(0.0, 1.0, n))
    p0 = sk.P[sk.parent[on]] + (sk.P[on] - sk.P[sk.parent[on]]) * f[:, None]
    end = f >= 1.0
    # which way each twig goes
    side = carried(sk.side[on], d0)
    phi = rng.uniform(0, 2 * np.pi, n)
    if L.order == "two rows":  # flat sprays: twigs keep to the level
        side = unit(np.cross(UP, d0), (1.0, 0.0, 0.0))
        phi = np.where(rng.uniform(size=n) < 0.5, 0.0, np.pi) + rng.normal(0, 0.35, n)
    o = turned(side, d0, phi)
    a = np.radians(np.where(end, rng.normal(0, 8, n), rng.normal(s.branching.angle, 12, n)))[:, None]
    d = unit(d0 * np.cos(a) + o * np.sin(a) + UP * (0.10 - 0.35 * L.hang))
    length = L.shoot * grow**0.5 * rng.uniform(0.55, 1.25, n) * (0.6 + 0.4 * min(1.0, reach / 2.0))
    J = 3 if per > 2 else 1
    side = carried(o, d)
    if L.order == "two rows":
        side = unit(np.cross(UP, d), (1.0, 0.0, 0.0))
    nodes, dirs, sides = [p0], [d], [side]
    for _ in range(J):
        d = unit(d - UP * (0.22 * L.hang + 0.02) + rng.normal(0, 0.07, (n, 3)))
        side = carried(side, d)
        nodes.append(nodes[-1] + d * (length / J)[:, None])
        dirs.append(d)
        sides.append(side)
    if shoots:
        some = per if grow < 2.0 else max(per // 3, min(per, 5))
        if budget and budget <= FEW * per:  # seen from some way off: a few larger needles do, and every tree of a forest holds these
            some = min(some, max(per // 6, 5))
        size = length / L.shoot
        size *= np.sqrt(area / max(float((size**2).sum()) * per * each, 1e-12))
        X = unit(nodes[-1] - p0)
        S = sides[0] - X * np.sum(sides[0] * X, 1, keepdims=True)
        fol = Foliage()
        fol.parts["leaf"] = Organs(spray(L, some, s.wood.tip), p0, X, unit(S), size, rng.uniform(size=n), _sun(p0), on)
        _blossom(s, fol, np.stack(nodes, 1), np.stack(dirs, 1), on, rng, detail)
        return fol
    # leaves along the twig
    k = np.tile(np.arange(per), n)
    t = np.repeat(np.arange(n), per)
    group = {"opposite": 2, "whorl": 3}.get(L.order, 1)
    ring = k // group
    rings = max(1, -(-per // group))
    u = np.clip((ring + 0.6 + rng.uniform(-0.2, 0.2, len(k))) / rings, 0.02, 1.0) if per > 1 else np.ones(len(k))
    if L.order == "spiral" and L.outline not in ("needle", "scale"):
        u = u**0.7  # leaves crowd to the end of a shoot
    x = u * J
    j = np.minimum(x.astype(int), J - 1)
    N, D, S = np.stack(nodes, 1), np.stack(dirs, 1), np.stack(sides, 1)
    at_p = N[t, j] + (N[t, j + 1] - N[t, j]) * (x - j)[:, None]
    dd, ss = D[t, j + 1], S[t, j + 1]
    turn = {"opposite": ring * 90.0 + (k % 2) * 180.0, "whorl": ring * 60.0 + (k % 3) * 120.0, "two rows": k * 180.0}.get(L.order, k * 137.5)
    out = turned(ss, dd, np.radians(turn + rng.normal(0, 9, len(k)) + np.repeat(rng.uniform(0, 360, n) if L.order == "spiral" else np.zeros(n), per)))
    ang = np.radians(np.clip(L.angle * (1.15 - 0.45 * u) + rng.normal(0, 8, len(k)), 3, 120))[:, None]
    X = unit(dd * np.cos(ang) + out * np.sin(ang) - UP * L.hang * (0.6 if L.outline not in ("needle", "scale") else 0.0))
    Z0 = unit(np.cross(X, np.cross(dd, X)), (0.0, 0.0, 1.0))  # facing up the twig
    Z = unit(Z0 * (1.0 - L.face_up) + UP * L.face_up + rng.normal(0, 0.16, (len(k), 3)))
    Z = unit(Z - X * np.sum(Z * X, 1, keepdims=True))
    size = grow * np.exp(rng.normal(0, L.vary, len(k)) * 0.8) * (0.75 + 0.25 * np.repeat(rng.uniform(size=n), per))
    size *= np.sqrt(area / max(float((size**2).sum()) * each, 1e-12)) if n * per else 1.0
    fol = Foliage()
    fol.parts["leaf"] = Organs(sheet, at_p, X, Z, size, rng.uniform(size=len(k)), _sun(at_p), np.repeat(on, per))
    # the twigs themselves
    m = J + 1
    par = np.arange(n * m) - 1
    par[::m] = -1
    base = np.minimum(sk.R[on], s.wood.tip * 1.1)
    r = np.linspace(1.0, 0.35, m)[None] * base[:, None]
    fol.twigs = Skeleton.of(N.reshape(-1, 3), par, side=S.reshape(-1, 3), R=r.ravel(), born=np.ones(n * m), order=np.full(n * m, 9))
    fol.twig_on = np.repeat(on, m)
    _blossom(s, fol, N, D, on, rng, detail)
    return fol


def _spread(w: np.ndarray, n: int, rng) -> np.ndarray:
    """``n`` places drawn by weight, spread evenly: no joint is passed over while another gets many."""
    c = np.cumsum(w)
    return np.minimum(np.searchsorted(c, (np.arange(n) + rng.uniform(size=n)) * c[-1] / n), len(w) - 1)


def _sun(P: np.ndarray) -> np.ndarray:
    """How near the outside of the crown each place is."""
    lo, hi = np.quantile(P, 0.02, 0), np.quantile(P, 0.98, 0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
    q = (P - c) / h
    return np.clip(np.linalg.norm(q, axis=1) * 0.75 + 0.25 * q[:, 2], 0.0, 1.0)


def _blossom(s: Species, fol: Foliage, N, D, on, rng, detail: int) -> None:
    from .bloom import flower_sheet, fruit_sheet

    F, n = s.flower, len(N)
    for name, rate, size, make in (("flower", F.per_shoot, F.size, flower_sheet), ("fruit", F.fruit_per_shoot, F.fruit_size, fruit_sheet)):
        kind = F.kind if name == "flower" else F.fruit
        if kind == "none" or rate <= 0:
            continue
        many = rng.poisson(rate, n)
        t = np.repeat(np.arange(n), many)
        if not len(t):
            continue
        m = N.shape[1] - 1
        x = rng.uniform(0.35, 1.0, len(t)) * m
        j = np.minimum(x.astype(int), m - 1)
        p = N[t, j] + (N[t, j + 1] - N[t, j]) * (x - j)[:, None]
        hang = kind in ("catkin", "bell", "cone", "ball", "drop", "lantern", "winged", "pod")
        X = unit(rng.normal(0, 0.5 if not hang else 0.18, (len(t), 3)) + D[t, j + 1] * (0.7 if not hang else 0.0) + UP * (0.4 if not hang else -1.0))
        Z = across(X)
        fol.parts[name] = Organs(make(F, max(detail - 1, 0) if n > 400 else detail), p, X, Z, np.exp(rng.normal(0, 0.12, len(t))), rng.uniform(size=len(t)), _sun(p), on[t])


def sheets(o: Organs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All the copies as one mesh: points, triangles, ``at`` and part of each point, and (random, sun) of its leaf."""
    n, S = len(o), o.sheet
    Y = np.cross(o.Z, o.X)
    M = np.stack([o.X, Y, o.Z], 1) * o.size[:, None, None]  # rows
    P = np.einsum("vk,nkj->nvj", S.P, M) + o.P[:, None]
    T = S.T[None] + (np.arange(n) * len(S.P))[:, None, None]
    own = np.repeat(np.column_stack([o.rand, o.sun]), len(S.P), 0)
    return P.reshape(-1, 3), T.reshape(-1, 3), np.tile(S.at, (n, 1)), np.tile(S.part, n), own


def tubes(sk: Skeleton, sides: int = 4, keep: np.ndarray | None = None, radius: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The wood as a mesh of tubes: points, triangles, the joint each point belongs to, where round it (0..1) and whether it is where
    a branch begins, inside its parent. ``keep``: which joints (the wood
    from their parent to them) are drawn. ``radius``: of each joint, when not its own."""
    n = len(sk)
    d = sk.dirs()
    b = np.cross(d, sk.side)
    a = np.arange(sides) * 2 * np.pi / sides
    ring = sk.P[:, None] + (sk.side[:, None] * np.cos(a)[None, :, None] + b[:, None] * np.sin(a)[None, :, None]) * (sk.R if radius is None else radius)[:, None, None]
    # a branch starts with a ring of its own size inside its parent
    start = np.flatnonzero((sk.parent >= 0) & ~sk.main)
    p = sk.P[sk.parent[start]]
    first = p[:, None] + (ring[start] - sk.P[start][:, None])
    P = np.concatenate([ring.reshape(-1, 3), first.reshape(-1, 3)])
    who = np.concatenate([np.repeat(np.arange(n), sides), np.repeat(start, sides)])
    low = np.where(sk.parent >= 0, sk.parent, 0) * sides
    low[start] = n * sides + np.arange(len(start)) * sides
    j = np.flatnonzero(sk.parent >= 0) if keep is None else np.flatnonzero((sk.parent >= 0) & keep)
    k = np.arange(sides)
    k1 = (k + 1) % sides
    A, B = low[j][:, None], (j * sides)[:, None]
    T = np.concatenate([np.stack([A + k, A + k1, B + k1], -1).reshape(-1, 3), np.stack([A + k, B + k1, B + k], -1).reshape(-1, 3)])
    used, T = np.unique(T, return_inverse=True)
    turn = np.tile(np.arange(sides) / sides, len(who) // sides)
    return P[used], T.reshape(-1, 3), who[used], turn[used], used >= n * sides


__all__ = ["Foliage", "Organs", "joined", "leaves", "sheets", "tubes"]
