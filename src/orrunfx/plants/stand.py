# SPDX-License-Identifier: GPL-3.0-or-later
"""Many plants together: which grow where in this climate, how large and in what season each is, and few enough shapes
that a forest is light.

A plant's size, its season and its health are worked out for every single one. Then plants that come out nearly the same
share a shape (a few seeds, ages and states of each species), turned and scaled to be themselves."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .. import climate as C
from ..scatter import Layer, Placed, ScatterError, scatter
from ..terrain.fmath import hash2, rehash, unit
from .plant import State
from .leaf import leaf_sheet
from .shape import LEVELS, NEEDLES, made, most_leaves
from .species import Species

LOW = ("grass", "moss", "rosette", "stem", "mushroom")  # small enough to stand in patches


@dataclass
class Mix:
    """One layer of a plant community: a scatter of species."""

    name: str
    species: tuple[Species, ...]
    layer: Layer  # its density, spacing and rules; its weights are the shares of the species
    seeds: int = 3  # shapes of each species and age
    ages: int = 4
    size: tuple = (0.45, 1.0)  # smallest and largest, as shares of the full height
    age: float = 0.0  # years of the largest; 0: each species' own
    open_: float = 0.2  # 0 grown close together .. 1 alone in the open
    patch: float = 0.0  # m across: low plants are laid as patches this large
    tufts: float = 25.0  # plants a square metre inside a patch
    seen_to: float = 0.0  # m from the eye: small plants fade out before this, where the ground's own colour does; 0: never
    spread: float = 7.0  # days plants differ in their season


@dataclass
class Now:
    """When, where from, and in what climate the plants are looked at."""

    climate: object = "temperate"  # what climate.here takes
    when: float = 0.5  # of the year
    year: C.Year = C.EARTH
    eye: tuple | None = None  # plants further off are made more simply
    fine: float = 1.0  # above 1: more detail further away
    maps: object = None
    whole: bool = False  # the nearest trees have every leaf, others near the eye as many as show; else large ones stand for many


def age_of(s: Species, share, most: float) -> np.ndarray:
    """The age at which the species has ``share`` of the height it has at ``most`` years."""
    a = most * np.linspace(0.02, 1.0, 64) ** 1.5
    h = np.maximum.accumulate([s.tall(x) for x in a])
    return np.interp(np.asarray(share) * h[-1], h, a)


def largest(m: Mix, s: Species) -> float:
    return m.age or s.age


def _radius(m: Mix, s: Species) -> float:
    if m.patch:
        return m.patch * 0.5
    return max(float(s.reach(largest(m, s))), 0.02)


def _here(p, now: Now) -> C.Here:
    """The climate at some Spots, or where a layer stands."""
    k = p.know
    return C.here(now.climate, p.P[:, 0], p.P[:, 1], k.get("height"), p.N, k.get("wetness"), now.maps, k.get("to_water"))


def lay(ground, m: Mix, now: Now, before: Sequence[Placed] = ()) -> Placed:
    """Where the plants of a layer stand: only where the climate lets them, mixed by how well each does there."""
    seen: dict = {}

    def suits(k):
        def fit(spots):
            if seen.get("of") is not spots:
                seen.update(of=spots, h=_here(spots, now))
            return C.fits(m.species[k], seen["h"])

        return fit

    L = Layer.of(m.layer)
    if len(L.weights) != len(m.species):
        raise ScatterError(f"{m.name}: give one share for each of the {len(m.species)} species")
    small = (1.0, 1.0) if m.patch else tuple(m.size)
    L = replace(L, name=m.name, suits=tuple(map(suits, range(len(m.species)))), size=tuple(_radius(m, s) for s in m.species), scale=small)
    if m.patch:
        L = replace(L, density=1.0 / m.patch**2, apart=0.0, room=0.0, align=1.0, lean=0.0)
    if m.seen_to and now.eye is not None and not L.camera:
        to = m.seen_to * now.fine
        L = replace(L, camera={"eye": now.eye, "fade_from": 0.55 * to, "fade_to": to})
    return scatter(ground, L, before, now.maps)


WHOLE = 2.5  # heights away within which a tree may have more leaves than "near" gives it, in a final
SHARED = 1_000_000  # leaves (or shoots of needles) the trees of a layer have between them there


def _level(d, tall, fine) -> np.ndarray:
    """0 close .. 3 far, from how large the plant is in the view."""
    q = d / np.maximum(tall, 0.15) / max(fine, 1e-3)
    return np.digitize(q, [0.0, 2.2, 9.0])


def _leaves(p: Placed, m: Mix, now: Now, dist: np.ndarray) -> np.ndarray:
    """How many leaves each tree near the eye gets, 0 for the usual levels. The nearest have every one, at its true size; further away
    they are fewer and larger, so that a leaf looks as large in the picture as on the nearest trees that had to give some up."""
    full, q, cap = np.zeros(len(p)), np.full(len(p), np.inf), np.ones(len(p))
    for k, s in enumerate(m.species):
        rows = np.flatnonzero(p.thing == k)
        if s.form not in ("tree", "palm") or m.patch or not len(rows):
            continue
        age = largest(m, s)
        q[rows] = np.maximum(dist[rows] / np.maximum(p.scale[rows] * s.tall(age), 0.15) / max(now.fine, 1e-3), 0.2)
        cap[rows] = most_leaves(s)
        each = leaf_sheet(s.leaf, 1).area() * (max(1, int(s.leaf.per_shoot)) if s.leaf.outline in NEEDLES else 1)
        full[rows] = np.minimum(s.leaf.area_index * np.pi * (p.scale[rows] * s.reach(age)) ** 2 / max(each, 1e-9), cap[rows])
    full[q >= WHOLE] = 0.0
    if not full.any():
        return np.zeros(len(p), np.int64)
    lo, hi = 0.0, float((full * np.minimum(q, WHOLE) ** 2).max())
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if np.minimum(full, mid / q**2).sum() > SHARED else (mid, hi)
    have = np.minimum(full, hi / q**2)
    # halves of all there can be, so that trees share shapes
    step = np.where(have >= 0.99 * full, 0, np.round(np.log2(cap / np.maximum(have, 1.0))))
    out = (cap / 2.0**step).astype(np.int64)
    out[(full <= 0) | (out < 1.4 * LEVELS["near"].budget)] = 0
    return out


def grown(p: Placed, m: Mix, now: Now):
    """The plants of a layer as light copies (Geometry). Each point says its ``species``, ``layer``, ``id``, ``radius``,
    ``height``, ``health`` and ``stage`` (its season)."""
    from ..core import instances as I
    from ..core.geometry import Geometry

    if not len(p):
        return Geometry()
    h = _here(p, now)
    key = hash2(p.id & 0xFFFFFFFF, p.id >> 32, 7, 401)
    n = len(p)
    ref: dict = {}
    refs: list = []
    which, A = np.full(n, -1, np.int64), np.array(p.A)
    tall, health = np.zeros(n), np.ones(n)
    names = list(LEVELS)
    stage = np.zeros(n)
    dist = None if now.eye is None else np.linalg.norm(p.P - np.asarray(now.eye, float), axis=1)
    own_leaves = _leaves(p, m, now, dist) if now.whole and dist is not None else np.zeros(n, np.int64)
    for k, s in enumerate(m.species):
        rows = np.flatnonzero(p.thing == k)
        if not len(rows):
            continue
        here = C.Here(*(getattr(h, f)[rows] for f in ("warm", "swing", "wet", "wet_swing", "latitude")))
        fit = C.fits(s, here)
        vig = C.vigour(fit)
        most = largest(m, s)
        share = np.ones(len(rows)) if m.patch else p.scale[rows]
        top = s.tall(most)
        # plants short of what they need are smaller, and look it
        size = share * vig
        tall[rows] = size * top
        hp = np.clip(0.45 + 0.55 * fit + 0.25 * (unit(rehash(key[rows], 3)) - 0.7), 0.15, 1.0)
        hp[fit > 0.6] = np.maximum(hp[fit > 0.6], 0.85)
        health[rows] = hp
        early = (unit(rehash(key[rows], 4)) + unit(rehash(key[rows], 5)) - 1.0) * 2.0 * m.spread
        season = C.season(s, here, now.when, now.year, early) | {"health": hp}
        stage[rows] = season["open"] + season["turned"] + (1 - season["left"])
        states, st = C.groups(season)
        states, st = _fewer(states, st, 3 if len(rows) > 40 else 6)
        ages = 1 if m.patch else m.ages
        lo, hi = float(m.size[0]), float(m.size[1])
        step = np.clip(((share - lo) / max(hi - lo, 1e-9) * ages).astype(int), 0, ages - 1)
        mid = np.array([1.0]) if m.patch else lo + (hi - lo) * (np.arange(ages) + 0.75) / ages
        years = age_of(s, mid, most)
        seed = (unit(rehash(key[rows], 6)) * m.seeds).astype(int)
        lv = np.full(len(rows), 1 if len(rows) < 60 else 2) if dist is None else _level(dist[rows], tall[rows] if not m.patch else np.maximum(tall[rows], m.patch), now.fine)
        far = lv == 3
        seed[far] = 0
        near = np.flatnonzero(own_leaves[rows])  # their leaves can be told apart
        lv[near], seed[near] = -own_leaves[rows][near], 0 if s.leaf.outline in NEEDLES else seed[near] % 2
        if m.patch:
            lv = np.maximum(lv, 1)
        combo = np.stack([step, seed, st, lv], 1)
        kinds, own = np.unique(combo, axis=0, return_inverse=True)
        own = own.reshape(-1)
        for i, (a, sd, si, level) in enumerate(kinds):
            q = (k, a, sd, si, level)
            if q not in ref:
                ref[q] = len(refs)
                refs.append((s, int(sd), states[si], names[level], m.patch, m.tufts, float(years[a])) if m.patch else (s, float(years[a]), int(sd) + 101 * int(a), states[si], names[level] if level >= 0 else int(-level), 1.0, m.open_))
            r = rows[own == i]
            which[r] = ref[q]
            # the shape stands at its own height; A already holds the share
            fix = (vig[own == i] if m.patch else size[own == i] / (mid[a] * share[own == i]))
            if m.patch:
                A[r] = A[r] * np.stack([np.ones(len(r)), np.ones(len(r)), fix], 1)[:, None, :]
            else:
                A[r] = A[r] * fix[:, None, None]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        refs = list(pool.map(lambda j: patch(*j) if m.patch else made(*j), refs))
    pts = Geometry.from_points(p.P)
    for name, v in (("species", np.array([s.name for s in m.species], object)[p.thing]), ("layer", np.full(n, p.name, object))):
        pts.set_attrib("point", name, v, type="string")
    pts.set_attrib("point", "id", p.id, type="int")
    pts.set_attrib("point", "thing", p.thing, type="int")  # (with share: what the hand tools need to pin a plant)
    pts.set_attrib("point", "share", np.asarray(p.scale, float), type="float")
    for name, v in (("radius", p.radius), ("height", tall), ("health", health), ("stage", stage)):
        pts.set_attrib("point", name, np.asarray(v, float), type="float")
    return I.make(pts, refs, which, A)


def _fewer(states: list[State], which: np.ndarray, most: int) -> tuple[list[State], np.ndarray]:
    """At most ``most`` states: rare ones go with the common one most like them."""
    if len(states) <= most:
        return states, which
    n = np.bincount(which, minlength=len(states))
    keep = np.argsort(-n, kind="stable")[:most]
    V = np.array([list(s.__dict__.values()) for s in states])
    to = np.argmin(np.abs(V[:, None] - V[keep][None]).sum(2), 1)
    return [states[i] for i in keep], to[which]


_PATCH: dict = {}


def patch(s: Species, seed: int, state: State, level: str, size: float, tufts: float, age: float):
    """A square of low plants as one mesh, ``size`` across. Its edges are uneven, so that patches grow into each other."""
    from ..core import instances as I
    from ..core.geometry import Geometry

    k = repr((s, seed, state, level, size, tufts, age))
    if k in _PATCH:
        return _PATCH[k]
    n = max(1, int(round(tufts * size * size * {"far": 0.3}.get(level, 1.0))))
    side = int(np.ceil(n**0.5))
    i, j = (a.ravel()[:n] for a in np.meshgrid(np.arange(side), np.arange(side)))
    h = hash2(i, j, seed, 77)
    x, y = (((i + unit(rehash(h, 1))) / side - 0.5) * size * 1.08, ((j + unit(rehash(h, 2))) / side - 0.5) * size * 1.08)
    many = 9 if s.herb.worn > 0 else 3  # different tufts
    some = [made(s, age, 11 * seed + v, state, level) for v in range(many)]
    a, big = 2 * np.pi * unit(rehash(h, 3)), 0.6 + 0.7 * unit(rehash(h, 4))
    if s.herb.worn > 0:
        big = big * (1.0 + s.herb.worn * (0.8 * unit(rehash(h, 6)) - 0.4))
    if level == "far":
        big = big * 1.35
    A = np.zeros((n, 3, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1], A[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0
    g = I.make(Geometry.from_points(np.stack([x, y, 0 * x], 1)), some, (unit(rehash(h, 5)) * many).astype(int), A * big[:, None, None])
    g = I.realize(g)
    if len(_PATCH) > 200:
        _PATCH.clear()
    _PATCH[k] = g
    return g


def stand(ground, mixes: list[Mix], now: Now, before=()) -> tuple[list, list[Placed]]:
    """A whole community, layer by layer: the geometry of each, and where everything stands."""
    down: list[Placed] = list(before)
    out = []
    for m in mixes:
        p = lay(ground, m, now, down)
        down.append(p)
        out.append(grown(p, m, now))
    return out, down


def suits(mixes, kind) -> float:
    """How well these layers do in a climate, 0..1: the best species of the best layer."""
    h = C.here(kind, [0.0], [0.0])
    return max((float(C.fits(s, h)[0]) for m in mixes for s in m.species), default=0.0)


def home(mixes) -> str:
    """The climate these layers do best in; temperate when nothing does clearly better."""
    return max(C.KINDS, key=lambda k: suits(mixes, k) + 0.1 * (k == "temperate"))
