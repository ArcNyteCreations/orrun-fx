# SPDX-License-Identifier: GPL-3.0-or-later
"""Branches drawn by hand (docs/PLANTS.md "By hand"): each line becomes wood where it was drawn, starting at the nearest wood the
plant has, with side shoots of the species so that leaves have somewhere to grow."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .skeleton import UP, Skeleton, across, radii, turned, unit
from .species import PlantError, Species


@dataclass(frozen=True)
class Limb:
    """One drawn line, in the plant's own metres."""

    points: tuple  # ((x, y, z), ...), from the wood out
    shoots: float = 1.0  # 0 bare .. 1 as many side shoots as the species would have
    after: int = 0  # how many cuts were made before it was drawn; only later ones cut it


def limb(points, shoots: float = 1.0, after: int = 0) -> Limb:
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2 or not np.isfinite(P).all():
        raise PlantError("a drawn branch is two or more places [x, y, z]")
    if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 1e-3:
        raise PlantError("a drawn branch is at least a millimetre long")
    return Limb(tuple(map(tuple, P.tolist())), float(np.clip(shoots, 0.0, 1.0)), int(after))


def _even(P: np.ndarray, n: int) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = np.linspace(0.0, s[-1], n + 1)
    P = np.column_stack([np.interp(u, s, P[:, k]) for k in range(3)])
    for _ in range(max(1, n // 6)):  # a hand's corners, eased
        P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:])
    return P


def _shoots(s: Species, on: Skeleton, first: int, length: float, amount: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Side shoots along the points of ``on`` from ``first`` out: (places (n, 5, 3), the joint each starts from)."""
    room = np.arange(first, len(on))
    n = int(round(amount * 13))
    if n < 1 or not len(room):
        return np.zeros((0, 5, 3)), np.zeros(0, np.int64)
    u = (np.arange(n) + rng.uniform(0.2, 0.8, n)) / n
    at = room[np.minimum((u * len(room)).astype(int), len(room) - 1)]
    d = on.dirs()[at]
    a = np.radians(np.clip(s.branching.angle + rng.normal(0.0, 8.0, n), 15.0, 100.0))[:, None]
    out = turned(across(d), d, np.radians(np.arange(n) * 137.5 + rng.uniform(0, 360)))
    v = unit(d * np.cos(a) + out * np.sin(a) + UP * 0.15)
    L = length * (1.0 - 0.6 * u) * rng.uniform(0.7, 1.2, n)
    P = [on.P[at]]
    for _ in range(4):
        v = unit(v + d * 0.10 + UP * 0.04 + rng.normal(0.0, 0.09, (n, 3)))
        P.append(P[-1] + v * (L / 4)[:, None])
    return np.stack(P, 1), at


def _grown(base: Skeleton, P: np.ndarray, at: np.ndarray, order: int) -> Skeleton:
    """``base`` with the shoots ``P`` (n, k, 3) on its joints ``at``; the first place of each is the joint itself."""
    n, k = len(P), P.shape[1] - 1
    if not n:
        return base
    ids = len(base) + np.arange(n * k).reshape(n, k)
    par = np.column_stack([at, ids[:, :-1]])
    more = Skeleton.of(P[:, 1:].reshape(-1, 3), np.full(n * k, -1), np.tile(np.arange(k) > 0, n), np.full(n * k, order), np.ones(n * k), np.zeros((n * k, 3)))
    return joined(base, more, par.ravel())


def joined(a: Skeleton, b: Skeleton, parent: np.ndarray) -> Skeleton:
    """``a`` and ``b`` as one, the joints of ``b`` with these parents (numbers in the whole)."""
    kw = {k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("P", "main", "order", "born", "side", "R", "dead")}
    return Skeleton(parent=np.concatenate([a.parent, parent]), **kw)


def one(s: Species, line: Limb, seed: int, order: int, base: float) -> Skeleton:
    """The wood of one drawn line, its root where the line starts."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 79])
    P = np.asarray(line.points, float)
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    n = int(np.clip(L / 0.12, 8, 80))
    sk = Skeleton.of(_even(P, n), np.arange(n + 1) - 1, order=np.full(n + 1, order), born=np.linspace(0.4, 1.0, n + 1))
    Q, at = _shoots(s, sk, max(1, int((0.5 if order == 0 else 0.22) * n)), 0.34 * L, line.shoots, rng)
    stem = len(sk)
    sk = _grown(sk, Q, at, order + 1)
    if len(Q) and L > 0.8:  # and shoots on those
        for k in range(3):
            tip = stem + np.arange(len(Q)) * 4 + k
            v = unit(sk.dirs()[tip] + turned(across(sk.dirs()[tip]), sk.dirs()[tip], rng.uniform(0, 6.28, len(tip))) * 0.9 + UP * 0.1)
            l2 = 0.11 * L * rng.uniform(0.6, 1.2, len(tip))
            sk = _grown(sk, sk.P[tip][:, None] + v[:, None] * (l2[:, None] * np.linspace(0, 1, 4))[..., None], tip, order + 2)
    sk.side = across(sk.dirs())
    sk.R = np.minimum(radii(sk, s.wood.tip, s.wood.power, base, s.wood.flare if order == 0 else 1.0, s.wood.flare_height if order == 0 else 0.0), base * max(1.0, s.wood.flare if order == 0 else 1.0))
    return sk


def with_limbs(sk: Skeleton | None, s: Species, age: float, seed: int, limbs, cuts=None) -> Skeleton:
    """``sk`` with the drawn lines grown onto it; without ``sk`` the first line is the trunk. ``cuts(P, after)`` says which places
    the cuts made after a line leave."""
    for i, line in enumerate(limbs):
        P = np.asarray(line.points, float)
        if sk is None:
            on, base = -1, max(s.trunk(age) / 200.0, s.wood.tip * 1.5)
        else:
            on = int(np.argmin(np.linalg.norm(sk.P - P[0], axis=1)))
            gap = sk.P[on] - P[0]  # it starts at the wood, and is where it was drawn from a quarter of its length on
            c = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            P = P + gap * np.clip(1.0 - c / (0.25 * c[-1]), 0.0, 1.0)[:, None]
            tall, thick = max(float(sk.P[:, 2].max()), 0.1), max(float(sk.R[sk.parent >= 0].max(initial=s.wood.tip)), s.wood.tip)
            base = float(np.clip(1.1 * thick * c[-1] / tall, s.wood.tip * 1.5, max(0.85 * sk.R[on], s.wood.tip * 1.5)))
        new = one(s, Limb(tuple(map(tuple, P)), line.shoots, line.after), seed + 31 * i, 0 if sk is None else int(sk.order[on]) + 1, base)
        if cuts is not None:
            new = new.only(cuts(new.P, line.after) | (new.parent < 0))
        if sk is None:
            sk = new
        elif len(new) > 1:
            rest = Skeleton(**{f.name: getattr(new, f.name)[1:] for f in fields(new)})  # (its first joint is the one it grows from)
            sk = joined(sk, rest, np.where(rest.parent > 0, rest.parent - 1 + len(sk), on))
    if sk is None:
        raise PlantError("no branch is drawn, and there is no other wood")
    return sk
