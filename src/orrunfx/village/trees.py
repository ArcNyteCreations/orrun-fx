# SPDX-License-Identifier: GPL-3.0-or-later
"""The great trees of the elves. The plant system grows each one from a seed of its own (plants/grow.py): how old and crooked it is, how
far it leans, where it divides. Its limbs find their way round what is built in it, so no two are alike and none is a pattern."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..plants.grow import grow
from ..plants.presets import preset
from ..plants.skeleton import Skeleton, across, bent, radii
from ..plants.species import Species, changed

BARKED = 1.0  # added to the fourth number of a tone: rough bark, where wood that was led into shape is smooth


@dataclass(frozen=True)
class Tree:
    wood: Skeleton  # its trunk passes the deck above the middle of its plot
    girth: float  # radius of the trunk, m
    gold: float  # how far its leaves have turned, 0..1
    bark: tuple  # its own shade


@dataclass(frozen=True)
class Room:
    """What is built in a tree, which its wood grows round."""

    deck: float = 0.0  # how high the platform is, m
    wide: float = 0.0  # its radius
    hall: float = 0.0  # the radius of the hall on it
    high: float = 0.0  # and its height
    gaps: tuple = ()  # the ways out of it: angles

    def round(self, P: np.ndarray, reach: float) -> np.ndarray:
        """The wood led round the hall: from the middle outwards, all of it moves over to make room."""
        r, z = np.hypot(P[:, 0], P[:, 1]), P[:, 2] - self.deck
        ease = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((z - a) / (b - a), 0.0, 1.0))  # noqa: E731
        much = ease(-3.8, -0.2) * (1.0 - ease(self.high, self.high + 4.0))
        clear = self.hall + 0.45
        far = clear + r * max(1.0 - clear / max(1.6 * reach, clear + 1.0), 0.2)
        return P * np.column_stack([*(2 * [1.0 + much * (np.maximum(far, r) - r) / np.maximum(r, 1e-3)]), np.ones(len(P))])

    def outside(self, P: np.ndarray) -> np.ndarray:
        """``P`` with whatever still leans into the hall pushed just clear of it."""
        r, z = np.hypot(P[:, 0], P[:, 1]), P[:, 2] - self.deck
        up = np.clip((z + 2.4) / 2.2, 0.0, 1.0) * np.clip((self.high + 1.5 - z) / 1.2, 0.0, 1.0)
        least = (self.hall + 0.30) * up * up * (3 - 2 * up)
        return P * np.column_stack([*(2 * [np.maximum(r, least) / np.maximum(r, 1e-6)]), np.ones(len(P))])

    def holds(self, P: np.ndarray, spare: float = 0.0) -> np.ndarray:
        r, z = np.hypot(P[:, 0], P[:, 1]), P[:, 2] - self.deck
        out = (r < self.hall + spare) & (z > -0.1 - spare) & (z < self.high + spare)
        a = np.arctan2(P[:, 1], P[:, 0])
        for g in self.gaps:
            off = np.abs((a - g + np.pi) % (2 * np.pi) - np.pi) * r
            out |= (off < 0.75 + spare) & (r < self.wide + 1.5) & (z > -0.3 - spare) & (z < 2.5 + spare)
        return out


@lru_cache(None)
def _silver() -> Species:
    return changed(preset("oak"), name="Silver tree", latin="", measured="", source="invented", age=300.0, most_age=2000.0)


@lru_cache(96)
def great(seed: int, wealth: float, room: Room | None = None) -> Tree:
    """One great tree. ``room``: what stands in it; a tree without one is lower."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 83])
    deck = room.deck if room else rng.uniform(3.2, 7.0)
    high = deck + (rng.uniform(12.5, 18.0) if room else rng.uniform(7.0, 12.5))
    reach = (rng.uniform(7.5, 11.0) if room else rng.uniform(5.5, 9.0)) + 0.6 * wealth
    girth = (rng.uniform(0.95, 1.45) if room else rng.uniform(0.55, 1.10)) + 0.2 * wealth
    broad = rng.uniform(0.35, 0.75)  # share of the crown's height where it is widest
    profile = tuple(float(np.exp(-(((u - broad) / 0.62) ** 2)) * (1.0 if u < 0.95 else 0.45)) for u in np.linspace(0, 1, 7))
    s = _silver()
    c = s.crown
    s = changed(
        s,
        crown={"height": high, "height_rate": 1.0, "width": reach / s.trunk(300.0) ** c.width_power, "clear": min(0.95, max(deck - 1.6, 0.4) / high / 0.6), "profile": profile, "uneven": rng.uniform(0.25, 0.5)},
        branching={"fork": (deck - 1.0) / high, "gnarl": rng.uniform(0.16, 0.34), "angle": rng.uniform(42, 66), "angle_top": rng.uniform(30, 48), "lead": rng.uniform(0.50, 0.57), "up": rng.uniform(0.02, 0.16), "twist": rng.uniform(-5, 5), "cycles": 22, "segment": 0.5, "shed": 0.3, "most_orders": 4},
        wood={"lean": rng.uniform(6.0, 20.0)},
    )  # fmt: skip

    def grown(seed):
        sk = grow(s, 300.0, seed)
        sk.R = radii(sk, 0.010, 2.35, girth)
        return bent(sk, 0.35, 0.0, 0.5)

    if room is None:
        sk = grown(seed)
    else:
        sk = max((_round(grown(seed + 7919 * j), room, deck, reach) for j in range(3)), key=lambda q: q[1])[0]
    sk.R = radii(sk, 0.010, 2.35, girth)
    shade = rng.uniform(0.82, 1.14) * np.array([1.0, rng.uniform(0.95, 1.0), rng.uniform(0.86, 0.98)])
    return Tree(sk, float(girth), float(rng.beta(1.3, 2.6)), tuple(shade))


def _round(sk: Skeleton, room: Room, deck: float, reach: float) -> tuple[Skeleton, float]:
    """``sk`` led round what is built in it, turned the way that costs it the least of its crown, and how full that leaves it."""
    t = np.flatnonzero(sk.order == 0)
    # it leans, so its foot stands beside the middle: the trunk comes up under what is built in it
    P = room.round(sk.P - (*sk.P[t[np.argmin(np.abs(sk.P[t, 2] - (deck - 0.8)))], :2], 0.0), reach)
    root = sk.parent < 0
    up = np.maximum(sk.parent, 0)
    for _ in range(4):  # and the bends that made are eased
        total, many = np.zeros_like(P), np.zeros(len(P))
        np.add.at(total, up[~root], P[~root])
        np.add.at(many, up[~root], 1.0)
        mean = np.where(many[:, None] > 0, 0.5 * (P[up] + total / np.maximum(many, 1.0)[:, None]), P)
        P = np.where(root[:, None], P, 0.5 * (P + mean))
        P = room.outside(P)
    best, got = sk, -1.0
    for a in np.arange(16) * np.pi / 8:
        c, s = math.cos(a), math.sin(a)
        Q = P @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        q = sk.moved(Q).only(~room.holds(Q, 0.10) | root)
        ends = q.P[q.tips() & (q.P[:, 2] > deck + 2.0)]
        if not len(ends):
            continue
        sides = len(np.unique((np.arctan2(ends[:, 1], ends[:, 0]) // (np.pi / 4)).astype(int)))  # of eight
        full = len(ends) * (0.3 + sides / 8)
        if full > got:
            best, got = q, full
    best.side = across(best.dirs())
    return best, got


def runs(sk: Skeleton) -> list[np.ndarray]:
    """The wood as whole branches: joints from where each begins (in its parent) to its end."""
    after = np.full(len(sk), -1)
    kid = np.flatnonzero((sk.parent >= 0) & sk.main)
    after[sk.parent[kid]] = kid
    out = []
    for j in np.flatnonzero((sk.parent < 0) | ~sk.main):
        run = [j] if sk.parent[j] < 0 else [sk.parent[j], j]
        while after[run[-1]] >= 0 and (len(run) < 2 or after[run[-1]] != run[1]):
            run.append(after[run[-1]])
        if len(run) > 1:
            out.append(np.array(run))
    return out


def ribs(rng, foot: float):
    """The outline of old wood: flutes that wander, a few burrs, and at the foot the swelling where the roots leave. For ``folk.tube``."""
    n = np.array([2, 3, 5, 7, 11])
    ph, twist = rng.uniform(0, 6.28, 5), rng.normal(0, 1.6, 5)
    much = np.array([0.055, 0.060, 0.045, 0.030, 0.016]) * rng.uniform(0.6, 1.4, 5)
    burr = np.column_stack([rng.uniform(0, 6.28, 5), rng.uniform(0.12, 0.95, 5), rng.uniform(0.05, 0.17, 5), rng.uniform(0.25, 0.5, 5)])

    def f(a, s):
        w = 1.0 + sum(m * np.sin(k * a + p + t * s * 3.0 + 0.7 * math.sin(5 * s + p)) for k, p, t, m in zip(n, ph, twist, much, strict=True))
        for b, at, high, wide in burr:
            w = w + high * np.exp(-((((a - b + np.pi) % (2 * np.pi) - np.pi) / wide) ** 2) - ((s - at) / 0.05) ** 2)
        if foot:
            w = w * (1.0 + foot * math.exp(-s * 13) * (0.55 + 0.45 * np.sin(5 * a + ph[1] + 1.1 * np.sin(2 * a + ph[0]))))
        return w

    return f
