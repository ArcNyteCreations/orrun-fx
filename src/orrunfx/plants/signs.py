# SPDX-License-Identifier: GPL-3.0-or-later
"""What age, weather and animals leave in a wood: fallen trees and stumps in every stage of rot, dead trees still standing,
broken branches, litter, burrows, nests and tracks.

Rot follows the five classes foresters log dead wood by (Maser and others, 1979): 1 bark and twigs still on, 2 fine twigs
gone and bark loose, 3 bark coming off and limbs broken to stubs, 4 no limbs, soft and sinking, 5 a low mossy bank."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .looks import flower_look
from .mesh import Piece, wood_mesh
from .plant import Plant, State, plant, wood_of
from .skeleton import Skeleton, across, turned, unit
from .species import Species

HOWS = ("uprooted", "snapped", "cut")
MARKS = ("hoof", "paw", "boot", "bird")


@dataclass(frozen=True)
class Rot:
    least: float  # wood thinner than this has gone (radius, m)
    stub: float  # share of each limb's length that is left
    bark: float  # how deep the bark still is
    grey: float  # how far its colour has gone towards grey, soft wood
    moss: float
    sink: float  # share of the trunk's thickness that is in the ground
    flat: float  # how much it has slumped
    fungi: float  # brackets a metre
    young: float  # saplings a metre
    leaves: float  # how many of its leaves still hang


STAGES = {1: Rot(0.0, 1.0, 1.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.5), 2: Rot(0.006, 0.9, 0.9, 0.15, 0.1, 0.1, 0.0, 0.3, 0.0, 0.0),
          3: Rot(0.02, 0.35, 0.55, 0.45, 0.35, 0.18, 0.06, 1.0, 0.05, 0.0), 4: Rot(0.05, 0.06, 0.25, 0.75, 0.7, 0.45, 0.22, 0.6, 0.35, 0.0),
          5: Rot(0.08, 0.0, 0.1, 1.0, 0.95, 0.75, 0.4, 0.1, 0.7, 0.0)}  # fmt: skip


def stage_of(years: float, warm: float = 10.0, girth: float = 0.4) -> int:
    """The stage of rot after some years: thick trunks and cold places take longer. A 40 cm trunk in a mild climate is gone in
    about sixty years."""
    rate = 0.033 * 2.0 ** ((warm - 10.0) / 10.0) * (0.4 / max(girth, 0.05)) ** 0.5
    return int(np.clip(1 + np.floor(rate * years / 0.42), 1, 5))


def rotten(s: Species, r: Rot) -> Species:
    """The species' wood as it looks at this stage."""
    W = s.wood
    grey, soft = np.array([0.20, 0.175, 0.15]), np.array([0.10, 0.062, 0.035])
    to = grey * (1 - r.grey) + soft * r.grey
    mix = lambda c: tuple(float(v) for v in np.asarray(c) * (1 - 0.8 * r.grey) + to * 0.8 * r.grey)  # noqa: E731
    return replace(s, wood=replace(W, bark_depth=W.bark_depth * r.bark, young=mix(W.young), old=mix(W.old), crack=mix(np.asarray(W.crack) * 1.3),
                                   moss=max(W.moss, r.moss), rough=max(W.rough, 0.9), glow_strength=W.glow_strength * (1 - r.grey)))  # fmt: skip


def _above(sk: Skeleton, first: int) -> np.ndarray:
    """The joint ``first`` and everything that grew from it."""
    on = np.zeros(len(sk), bool)
    on[first] = True
    for i in range(first + 1, len(sk)):  # parents stand before their children
        on[i] = sk.parent[i] >= 0 and on[sk.parent[i]]
    return on


def _split(sk: Skeleton, trunk: np.ndarray, height: float) -> tuple[Skeleton, int]:
    """The tree with a joint more, where its trunk is ``height`` m up, and which joint that is."""
    z = sk.P[:, 2]
    i = next((int(j) for j in trunk if sk.parent[j] >= 0 and z[j] > height and z[sk.parent[j]] < height), None)
    if i is None:  # lower than its foot or higher than its top: the joint nearest
        j = trunk[sk.parent[trunk] >= 0]
        return sk, int(j[np.argmin(np.abs(z[j] - height))])
    p = int(sk.parent[i])
    f = (height - z[p]) / (z[i] - z[p])
    new = {k: np.insert(getattr(sk, k), i, getattr(sk, k)[i], axis=0) for k in ("P", "parent", "main", "order", "born", "side", "R", "dead")}
    new["parent"] = np.where(new["parent"] >= i, new["parent"] + 1, new["parent"])
    new["parent"][i], new["parent"][i + 1] = p, i
    new["P"][i], new["R"][i] = sk.P[p] + f * (sk.P[i] - sk.P[p]), sk.R[p] + f * (sk.R[i] - sk.R[p])
    return Skeleton(**new), i


def _rooted(sk: Skeleton, on: np.ndarray) -> Skeleton:
    """The joints ``on`` as wood of their own."""
    new = np.cumsum(on) - 1
    p = sk.parent[on]
    par = np.where((p >= 0) & on[np.maximum(p, 0)], new[np.maximum(p, 0)], -1)
    return Skeleton(*(getattr(sk, k)[on] if k != "parent" else par for k in ("P", "parent", "main", "order", "born", "side", "R", "dead")))


def _turn(sk: Skeleton, M: np.ndarray, about, to) -> Skeleton:
    return replace(sk, P=(sk.P - about) @ M.T + to, side=sk.side @ M.T)


def _tilt(angle: float) -> np.ndarray:
    """Falls over towards +x."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _worn(sk: Skeleton, r: Rot, rng) -> Skeleton:
    """Without the wood that has rotted off or broken: thin wood, the ends of limbs."""
    path = sk.path_length()
    keep = (sk.R >= r.least) | (sk.order == 0) & (sk.R >= r.least * 0.6)
    if r.stub < 1.0:
        start = np.zeros(len(sk))  # where each limb leaves the trunk
        left = np.ones(len(sk))
        longest = max(float(path.max()), 1e-6)
        for i in range(len(sk)):
            p = sk.parent[i]
            if p < 0 or sk.order[i] == 0:
                continue
            if sk.order[p] == 0:
                start[i] = path[p]
                left[i] = longest * 0.3 * r.stub * rng.uniform(0.3, 1.5)
            else:
                start[i], left[i] = start[p], left[p]
        keep &= (sk.order == 0) | (path - start <= left)
    keep[sk.parent < 0] = True
    for i in range(len(sk)):  # what hung on lost wood is lost too
        p = sk.parent[i]
        if p >= 0 and not keep[p]:
            keep[i] = False
    return _rooted(sk, keep)


def _rough(x, y, size: float, seed: int, finer: int = 4) -> np.ndarray:
    """Lumps about ``size`` across, -1..1, and ``finer`` - 1 sizes of smaller ones on them."""
    from ..terrain.noise import fbm

    return np.clip(fbm(np.asarray(x) + 71.3 * seed, np.asarray(y) - 13.7 * seed, int(seed) & 0xFFFF, size, finer) * 1.6, -1, 1)


def _tone(P, base, rng, by=0.25):
    return np.clip(np.asarray(base)[None] * (1 - by / 2 + by * rng.random((len(P), 1))), 0, 1)


def _painted(s: Species, name: str, P, T, colour) -> Piece:
    n = len(P)
    c = np.asarray(colour, np.float32).reshape(n, 3)
    return Piece(name, np.asarray(P, float), np.asarray(T, np.int64), {"at": np.zeros((n, 3), np.float32), "part": np.ones(n, np.float32), "reflect": c, "through": c * 0},
                 flower_look(s, "stem"), tuple(float(v) for v in c.mean(0)))  # fmt: skip


def _disc(rings: int, around: int) -> np.ndarray:
    """Triangles of a middle point and rings about it."""
    a = np.arange(around)
    b = (a + 1) % around
    T = [np.stack([0 * a, 1 + a, 1 + b], 1)]
    for k in range(rings - 1):
        i, o = 1 + k * around, 1 + (k + 1) * around
        T += [np.stack([i + a, o + a, o + b], 1), np.stack([i + a, o + b, i + b], 1)]
    return np.concatenate(T)


def broken_end(s: Species, at, way, radius: float, seed: int, how: str = "snapped", grey: float = 0.0) -> Piece:
    """The end of a trunk that broke: long splinters, or a sawn face with its rings."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 81])
    way = unit(np.asarray(way, float))
    u = across(way[None])[0]
    v = np.cross(way, u)
    rings, around = (6, 28) if how != "cut" else (9, 36)
    a = np.arange(around) * 2 * np.pi / around
    f = np.concatenate([[0.0], np.repeat((np.arange(rings) + 1) / rings, around)])
    t = np.concatenate([[0.0], np.tile(a, rings)])
    if how == "cut":
        high = 0.0 * f
        light = 0.75 + 0.25 * np.concatenate([[1.0], np.repeat(np.arange(rings) % 2, around)])
    else:
        # splinters: some fibres tore far out, their neighbours did not; the break leans to one side
        spike = rng.random(len(f)) ** 3.0 * 1.7 * (0.35 + 0.65 * f)
        high = radius * (spike + 0.8 * f * np.cos(t - rng.uniform(0, 6.28)))
        high[f >= 1.0] = np.maximum(high[f >= 1.0], -0.15 * radius)
        light = 0.65 + 0.35 * spike / max(spike.max(), 1e-9)
    r = f * radius * 1.0
    P = np.asarray(at, float) + r[:, None] * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) + high[:, None] * way
    fresh, old = np.array([0.52, 0.36, 0.19]), np.array([0.11, 0.075, 0.05])
    c = (fresh * (1 - grey) + old * grey)[None] * light[:, None]
    return _painted(s, "break", P, _disc(rings, around), c)


def root_plate(s: Species, radius: float, seed: int, rot: Rot) -> list[Piece]:
    """The roots of a tree that went over, with the ground they tore up: a disc standing square to the trunk (along +z)."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 82])
    big = 0.55 + 5.0 * radius
    rings, around = 16, 64
    a = np.arange(around) * 2 * np.pi / around
    edge = 1 + 0.22 * np.sin(3 * a + rng.uniform(0, 6)) + 0.12 * np.sin(7 * a + rng.uniform(0, 6)) + rng.normal(0, 0.05, around)
    f = np.repeat((np.arange(rings) + 1) / rings, around)
    t = np.tile(a, rings)
    r = np.concatenate([[0], f * big * np.tile(edge, rings)]) * (1 - 0.25 * (rot.grey > 0.6))
    t, f = np.concatenate([[0], t]), np.concatenate([[0], f])
    out = []
    thick = 0.38 * big * (1 - 0.6 * rot.grey)
    for up in (1, -1):  # the top, where moss and grass grew, and the torn underside
        z = up * thick * np.sqrt(np.clip(1 - f**2.2, 0, 1)) * (0.45 if up > 0 else 1.0)
        z += _rough(r * np.cos(t), r * np.sin(t), 0.33 * big, seed + 5 * up) * 0.34 * thick * (1.0 if up < 0 else 0.5) * (f < 1)
        P = np.stack([r * np.cos(t), r * np.sin(t), z], 1)
        T = _disc(rings, around)
        soil = np.array([0.085, 0.055, 0.034]) if up < 0 else np.array([0.07, 0.075, 0.03])
        out.append(_painted(s, "soil", P, T if up > 0 else T[:, ::-1], _tone(P, soil, rng, 0.5)))
    P, par, R, main, order = [np.zeros(3)], [-1], [radius * 0.9], [True], [0]
    n = int(9 + 10 * min(radius / 0.3, 1.5))
    for k in range(n):
        ang = 2 * np.pi * (k + rng.uniform(-0.3, 0.3)) / n
        way = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.45, 0.05)])
        last, rr, at = 0, radius * rng.uniform(0.18, 0.42), np.zeros(3)
        steps = 9
        for j in range(steps):
            way = unit(way + rng.normal(0, 0.23, 3) * [1, 1, 0.8])
            at = at + way * big * rng.uniform(1.0, 1.45) / steps
            P.append(at)
            par.append(last)
            main.append(j > 0)
            order.append(1)
            R.append(rr * (1 - 0.88 * (j + 1) / steps) + 0.002)
            last = len(P) - 1
            if j in (3, 5) and rng.random() < 0.8:  # a fork
                w2, l2, q = unit(way + rng.normal(0, 0.6, 3)), last, at
                for m in range(4):
                    q = q + unit(w2 + rng.normal(0, 0.25, 3)) * big * 0.13
                    P.append(q)
                    par.append(l2)
                    main.append(m > 0)
                    order.append(2)
                    R.append(rr * 0.4 * (1 - 0.8 * (m + 1) / 4) + 0.002)
                    l2 = len(P) - 1
    P = np.asarray(P)
    d = np.zeros_like(P)
    i = np.arange(1, len(P))
    d[i] = unit(P[i] - P[np.asarray(par)[i]])
    d[0] = [0, 0, 1]
    sk = Skeleton.of(P, par, np.array(main), np.array(order), None, across(d), np.array(R))
    w = wood_mesh(Plant(replace(s, form="tree"), 1.0, sk), 5, twigs=False, least=max(rot.least * 0.3, 0.0))
    if w is not None:
        w.name = "roots"
        out.append(w)
    return out


@dataclass
class Fallen:
    """A dead tree in pieces: what lies, what stands, and what grows on it (as places for scatter)."""

    pieces: list[Piece]
    length: float  # m, along +x from the foot
    radius: float
    stage: int
    grows: dict  # {"bracket fungus": (P, N), "moss": ..., "sapling": ...}


def _pieces_of(s: Species, sk: Skeleton, sides: int = 8) -> list[Piece]:
    w = wood_mesh(Plant(replace(s, form="tree"), 1.0, sk), sides, twigs=False)
    return [w] if w is not None else []


def _moved(ps: list[Piece], M=None, by=(0, 0, 0)) -> list[Piece]:
    M = np.eye(3) if M is None else M
    return [replace(q, P=q.P @ M.T + np.asarray(by, float)) for q in ps]


def fallen(s: Species, age: float | None = None, seed: int = 0, stage: int = 1, how: str = "uprooted", break_at: float = 0.0, hung: float = 0.0, vigour: float = 1.0,
           leaves: int = 4000) -> Fallen:
    """A fallen tree, lying along +x from its foot at the origin. ``break_at``: height of the break, m (0: by chance).
    ``hung``: degrees it leans on its stump or its neighbours instead of lying flat.
    ``leaves``: how many a fresh one has at most; fewer than it would have are larger."""
    if stage not in STAGES:
        raise ValueError("the stage of rot is 1 (just fallen) to 5 (a mossy bank)")
    if how not in HOWS:
        raise ValueError(f"a tree falls {', '.join(HOWS)}; not {how!r}")
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 80])
    r = STAGES[stage]
    q = rotten(s, r)
    age = s.age if age is None else age
    sk = wood_of(q, age, seed, vigour)
    trunk = np.flatnonzero((sk.order == 0) | (sk.parent < 0))
    girth = float(np.interp(1.3, sk.P[trunk, 2], sk.R[trunk])) if len(trunk) > 1 else float(sk.R.max())
    out: list[Piece] = []
    grey = r.grey
    foot = np.zeros(3)
    if how == "uprooted":
        lying = sk
        about = np.zeros(3)
        cut = 0.0
    else:
        top = float(sk.P[trunk, 2].max())
        cut = min(break_at, 0.9 * top) or (rng.uniform(0.25, 0.5) if how == "cut" else float(np.clip(rng.lognormal(0.35, 0.6), 0.4, 0.45 * top)))
        sk, i = _split(sk, trunk, cut)
        up = _above(sk, i)
        cut = float(sk.P[i, 2])
        below = ~up
        below[i] = True  # (the joint at the cut ends the stump and begins the log)
        stub = _worn(_rooted(sk, below), replace(r, stub=r.stub * 0.3), rng)
        out += _pieces_of(q, stub)
        out.append(broken_end(q, sk.P[i], sk.P[i] - sk.P[sk.parent[i]], float(sk.R[i]) * 0.99, seed, how, grey))
        lying = _rooted(sk, up)
        about = sk.P[i]
        # a snapped top lands beside its stump or still hangs on it when it is fresh
        foot = np.array([girth * 0.6 if stage <= 2 and how == "snapped" else rng.uniform(0.3, 1.2), rng.normal(0, 0.5 * girth), 0.0])
    # leaves on the last twigs, brown, of a tree that has just come down
    leafy: list[Piece] = []
    if stage == 1:
        p = plant(q, age, seed, State(open=1.0, left=r.leaves, turned=0.3, flower=0.0, fruit=0.0, health=0.4, dry=0.6), 1, leaves, vigour)
        from .mesh import pieces

        leafy = [x for x in pieces(p, thinner=0.0) if x.name != "wood"]
        if cut:
            leafy = [_only(x, x.P[:, 2] > cut) for x in leafy]
    ang = np.radians(90.0 - max(hung, 0.0))
    on_stump = how == "snapped" and hung == 0 and stage == 1 and cut > 1.0
    if on_stump:  # its foot is still on the stump and its crown on the ground
        reach = lying.P[(lying.order == 0) | (lying.parent < 0)]
        ang += np.arcsin(min(cut / max(float(np.linalg.norm(reach - about, axis=1).max()), 1e-6), 0.8))
    M = _tilt(ang)
    lay = _worn(_turn(lying, M, about, np.zeros(3)), r, rng)
    own = (lay.order == 0) | (lay.parent < 0)
    # down until the trunk rests on the ground, as deep as it has sunk
    thick = float(lay.R[own].max())
    level = np.quantile(lay.P[own, 2] - lay.R[own], 0.1)
    lift = -level - 2 * thick * r.sink
    if on_stump:
        lift = cut
    lay = replace(lay, P=lay.P + foot + [0, 0, lift])
    if stage >= 3:  # slumped: lower and wider
        lay = replace(lay, P=np.where(own[:, None], lay.P, lay.P * [1, 1, 1 - r.flat]), R=lay.R * (1 + 0.15 * r.flat))
    # limbs that would be under the ground broke when it came down
    low = lay.P[:, 2] < -0.12
    low &= ~own
    if low.any():
        keep = ~low
        for i in range(len(lay)):
            p = lay.parent[i]
            if p >= 0 and not keep[p] and not own[i]:
                keep[i] = False
        own = own[keep]
        lay = _rooted(lay, keep)
    out += _pieces_of(q, lay, 9)
    first = int(np.flatnonzero(lay.parent < 0)[0])
    if how != "uprooted":
        d = lay.dirs()[min(first + 1, len(lay) - 1)]
        out.append(broken_end(q, lay.P[first], -d, float(lay.R[first]) * 0.99, seed + 1, how, grey))
    out += [_only(x, x.P[:, 2] > -0.08) for x in _moved(leafy, M, foot + [0, 0, lift] - about @ M.T)]  # (what is under the ground broke off)
    if how == "uprooted":
        plate = root_plate(q, max(girth, 0.03), seed, r)
        out += _moved(plate, M, lay.P[first] - [0.05 * girth, 0, 0])
    line, R = lay.P[own], lay.R[own]
    order = np.argsort(line[:, 0])
    line, R = line[order], R[order]
    return Fallen(out, float(line[-1, 0]), girth, stage, _growing(r, line, R, rng))


def _only(q: Piece, on: np.ndarray) -> Piece:
    T = q.T[on[q.T].all(1)]
    used, T = np.unique(T, return_inverse=True)
    return replace(q, P=q.P[used], T=T.reshape(-1, 3), attrs={k: v[used] for k, v in q.attrs.items()})


def _growing(r: Rot, line, R, rng) -> dict:
    """Places on a lying trunk for what lives on it: brackets on its sides, moss and saplings on top."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    long = max(float(s[-1]) * 0.75, 1e-6)
    way = unit(line[-1] - line[0])
    out = {}
    for name, per, lo, hi in (("bracket fungus", r.fungi, 35, 95), ("moss", 14 * r.moss, 0, 55), ("sapling", r.young, 0, 12)):
        n = rng.poisson(per * long)
        at = rng.uniform(0, long, n)
        P = np.stack([np.interp(at, s, line[:, k]) for k in range(3)], 1)
        rad = np.interp(at, s, R)
        side = unit(np.cross(way, [0, 0, 1.0]))
        up = np.cross(side, way)
        a = np.radians(rng.uniform(lo, hi, n)) * rng.choice([-1, 1], n)
        N = np.cos(a)[:, None] * up + np.sin(a)[:, None] * side
        out[name] = (P + N * rad[:, None] * 0.97, N)
    return out


def stump(s: Species, age: float | None = None, seed: int = 0, stage: int = 1, how: str = "cut", height: float = 0.0) -> Fallen:
    """What is left standing where the rest has gone."""
    f = fallen(s, age, seed, stage, how if how != "uprooted" else "snapped", height)
    # the standing part comes first: its wood and its broken face
    k = next(i for i, p in enumerate(f.pieces) if p.name == "break")
    keep = f.pieces[: k + 1]
    top = max(float(p.P[:, 2].max()) for p in keep)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 83])
    r = STAGES[stage]
    n = rng.poisson(20 * r.moss)
    a, z = rng.uniform(0, 6.283, n), rng.uniform(0.0, max(top, 0.05), n)
    N = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    return Fallen(keep, 0.0, f.radius, stage, {"moss": (N * f.radius + z[:, None] * [0, 0, 1.0], N)})


def snag(s: Species, age: float | None = None, seed: int = 0, stage: int = 2, top: float = 0.0, charred: float = 0.0, vigour: float = 1.0) -> list[Piece]:
    """A dead tree still standing. ``top``: share of its height that has broken off. ``charred``: how burnt it is."""
    r = STAGES[stage]
    q = rotten(s, replace(r, moss=r.moss * 0.4))
    if charred:
        W = q.wood
        k = 1 - 0.93 * float(charred)
        q = replace(q, wood=replace(W, young=tuple(v * k for v in W.young), old=tuple(v * k for v in W.old), crack=tuple(v * k * 0.6 for v in W.crack), moss=0.0))
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 84])
    sk = _worn(wood_of(q, s.age if age is None else age, seed, vigour), r, rng)
    out = []
    if top > 0:
        trunk = np.flatnonzero((sk.order == 0) | (sk.parent < 0))
        h = sk.P[trunk, 2].max() * (1 - min(top, 0.95))
        i = trunk[np.argmin(np.abs(sk.P[trunk, 2] - h))]
        if sk.parent[i] >= 0:
            p = sk.parent[i]
            out.append(broken_end(q, sk.P[p], sk.P[i] - sk.P[p], float(sk.R[p]) * 0.99, seed, "snapped", max(r.grey, charred)))
            sk = _rooted(sk, ~_above(sk, int(i)))
    return _pieces_of(q, sk) + out


def limb(s: Species, age: float | None = None, seed: int = 0, stage: int = 2, size: float = 0.03) -> list[Piece]:
    """A branch on the ground, lying along +x. ``size``: its radius where it broke, m."""
    r = STAGES[stage]
    q = rotten(s, r)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 85])
    r = replace(r, least=min(r.least, 0.35 * size))  # (a branch this thick is still there)
    sk = wood_of(q, s.age if age is None else age, seed % 7)
    starts = np.flatnonzero((sk.parent >= 0) & ~sk.main)
    near = np.argsort(np.abs(np.log(sk.R[starts] / size)))[:8]
    i = int(starts[rng.choice(near)])
    b = _rooted(sk, _above(sk, i))
    d = unit(b.P.mean(0) - b.P[0] + 1e-9)
    x = np.array([1.0, 0, 0])
    ax = np.cross(d, x)
    n = np.linalg.norm(ax)
    M = np.eye(3)
    if n > 1e-6:
        M = np.stack([turned(e[None], (ax / n)[None], np.array([np.arctan2(n, d @ x)]))[0] for e in np.eye(3)], 1)
    b = _turn(b, M, b.P[0], np.zeros(3))
    b = replace(b, P=b.P * [1, 1, 0.35])  # its twigs give way under it
    b = _worn(b, replace(r, stub=max(r.stub, 0.5)), rng)
    b = replace(b, P=b.P - [0, 0, float(np.quantile(b.P[:, 2] - b.R, 0.15))])
    e = b.dirs()[min(1, len(b) - 1)]
    return _pieces_of(q, b, 5) + [broken_end(q, b.P[0], -e, float(b.R[0]) * 0.98, seed, "snapped", r.grey)]


def litter(s: Species, size: float = 1.0, cover: float = 0.8, seed: int = 0, detail: int = 1) -> list[Piece]:
    """Fallen leaves over a square of ground ``size`` across, curled and browned."""
    from . import foliage as fo
    from .leaf import leaf_sheet
    from .mesh import _organ

    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 86])
    L = replace(s.leaf, curl=s.leaf.curl + 14, fold=s.leaf.fold + 6, wave=min(s.leaf.wave * 1.5 + 0.03, 0.12))
    sheet = leaf_sheet(L, detail)
    each = max(sheet.area(), 1e-9)
    n = int(np.clip(1.6 * cover * size * size / each, 1, 40_000))
    grow = max(1.0, (1.6 * cover * size * size / each / n) ** 0.5)
    a, tip = rng.uniform(0, 2 * np.pi, n), np.radians(np.abs(rng.normal(0, 7, n)))
    X = np.stack([np.cos(a) * np.cos(tip), np.sin(a) * np.cos(tip), np.sin(tip)], 1)
    lean = rng.normal(0, 0.16, (n, 3)) * [1, 1, 0] + [0, 0, 1]
    lean[rng.random(n) < 0.4] *= -1  # many land face down
    Z = unit(lean - X * (lean * X).sum(1)[:, None])
    P = np.column_stack([rng.uniform(-0.54, 0.54, (n, 2)) * size, rng.uniform(0.002, 0.03, n)])
    o = fo.Organs(sheet, P, X, Z, grow * np.exp(rng.normal(0, 0.2, n)), rng.random(n), rng.random(n), np.zeros(n, int))
    q = replace(s, leaf=replace(L, chlorophyll=L.autumn[0], carotenoid=L.autumn[1], anthocyanin=0.08 * L.autumn[2], brown=min(L.autumn[3] + 0.5, 1.0)))
    return [_organ(Plant(q, 1.0, None, state=State(turned=0.0, dry=0.55, health=1.0)), "leaf", o)]


def _heap(s, name, r, high, seed, colour, long=1.0, rings=60, hole=0.0) -> Piece:
    """A heap of earth, ``long`` times as long as wide along x. ``hole``: radius of a mouth in its -x side that leads into the dark."""
    around = 200
    a = np.arange(around) * 2 * np.pi / around
    edge = 0.92 + 0.10 * _rough(3 * np.cos(a), 3 * np.sin(a), 2.5, seed + 5)  # its outline is uneven
    f = np.concatenate([[0.0], np.repeat((np.arange(rings) + 1) / rings, around)])
    turn = np.concatenate([[0.0], np.tile(a, rings)])
    wide = np.concatenate([[1.0], np.tile(edge, rings)]) * f
    x, y = wide * np.cos(turn) * r * long, wide * np.sin(turn) * r
    lumps = _rough(x, y, 0.7 * r, seed)
    z = high * np.clip(1 - f**2, 0, 1) ** 1.3 * (1 + 0.45 * lumps) + 0.03 * r * _rough(x, y, 0.18 * r, seed + 3, 2) * np.clip(4 * (1 - f), 0, 1)
    clods = 0.6 * _rough(x, y, 0.5 * r, seed + 8, 2) + 0.4 * _rough(x, y, 0.13 * r, seed + 9, 1)
    c = np.asarray(colour)[None] * (0.95 + 0.17 * clods[:, None])
    if hole > 0:  # the heap is cut back to a face, and the mouth goes in and down behind it
        at = -0.30 * r * long
        d = np.hypot((x - at) / 1.5, y) / hole
        k = np.clip((1.2 - d) / 0.45, 0, 1)
        k = k * k * (3 - 2 * k)
        z = z * (1 - k) - 2.2 * hole * k
        z = np.where(x < at, z * (0.25 + 0.75 * np.clip(1 - (at - x) / (0.5 * r), 0, 1)), z)
        c = c * (1 - 0.95 * k)[:, None]
    z = z - 0.42 * r * f**3  # it thins out into the ground, which is seldom flat
    return _painted(s, name, np.stack([x, y, z], 1), _disc(rings, around), c)


def burrow(s: Species, size: float = 0.12, seed: int = 0, earth=(0.16, 0.10, 0.055)) -> list[Piece]:
    """The mouth of a burrow with the earth thrown out of it, looking to -x. ``size``: radius of the hole (0.08 rabbit, 0.15 fox or badger, 0.4 a den)."""
    fan = _heap(s, "earth", size * 4.6, size * 0.95, seed + 1, earth, 1.5)
    return [_heap(s, "burrow", size * 5.8, size * 2.5, seed, earth, 1.1, 72, size), replace(fan, P=fan.P + [-size * 5.2, 0, 0])]


def nest(s: Species, size: float = 0.09, seed: int = 0) -> list[Piece]:
    """A bowl of twigs. ``size``: radius of its rim, m (0.05 a small songbird, 0.12 a crow, 0.6 an eagle)."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 88])
    n, k = 170, 7
    a0, span = rng.uniform(0, 6.283, n), rng.uniform(0.5, 1.7, n)
    rad, high = size * rng.uniform(0.72, 1.2, n), size * rng.uniform(-0.55, 0.35, n)
    rad = rad * (0.62 + 0.42 * np.clip((high / size + 0.55) / 0.7, 0, 1))
    P, par, R = [], [], []
    for i in range(n):
        t = np.linspace(-0.5, 0.5, k)
        a = a0[i] + t * span[i]
        rr = rad[i] * (1 + 0.35 * np.abs(t) ** 2 * rng.uniform(0, 2.2))
        z = high[i] + size * 0.5 * t * rng.normal(0, 0.35)
        for j in range(k):
            par.append(-1 if j == 0 else len(P) - 1)
            P.append([rr[j] * np.cos(a[j]), rr[j] * np.sin(a[j]), z[j] + size * 0.6])
            R.append(size * 0.017 * (1.2 - 0.8 * j / k) * rng.uniform(0.6, 1.3))
    P, par = np.asarray(P), np.asarray(par)
    d = np.zeros_like(P)
    on = par >= 0
    d[on] = unit(P[on] - P[par[on]])
    d[~on] = d[np.flatnonzero(~on) + 1]
    sk = Skeleton.of(P, par, on, np.zeros(len(P), int), None, across(d), np.asarray(R))
    return _pieces_of(rotten(s, STAGES[2]), sk, 4)


_PRINTS = {  # what presses into the ground: (x along the way, y, radius along, radius across), for a print 1 long
    "hoof": ((0.0, 0.13, 0.5, 0.11), (0.0, -0.13, 0.5, 0.11)),
    "paw": ((-0.2, 0, 0.26, 0.3), (0.22, 0.13, 0.15, 0.09), (0.22, -0.13, 0.15, 0.09), (0.08, 0.33, 0.14, 0.09), (0.08, -0.33, 0.14, 0.09)),
    "boot": ((-0.32, 0, 0.18, 0.13), (0.18, 0.0, 0.32, 0.17)),
    "bird": ((0.2, 0, 0.32, 0.035), (0.1, 0.17, 0.26, 0.035), (0.1, -0.17, 0.26, 0.035), (-0.25, 0, 0.2, 0.03)),
}


def track(s: Species, kind: str = "paw", size: float = 0.09, deep: float = 0.02, seed: int = 0, ground=(0.11, 0.075, 0.045)) -> list[Piece]:
    """One footprint pressed into soft ground, pointing along +y, with the rim it pushed up. ``size``: its length, m."""
    if kind not in _PRINTS:
        raise ValueError(f"tracks are of a {', '.join(MARKS)}; not {kind!r}")
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 89])
    n = 41
    g = np.linspace(-0.95, 0.95, n)
    X, Y = (v.ravel() for v in np.meshgrid(g, g))
    down = np.full(len(X), 9.0)
    for cx, cy, a, b in _PRINTS[kind]:
        down = np.minimum(down, np.hypot((X - cx) / a, (Y - cy) / b))
    pit = np.clip((1.12 - down) / 0.3, 0, 1)
    pit = pit * pit * (3 - 2 * pit)
    rim = np.exp(-(((down - 1.45) / 0.35) ** 2)) * 0.35
    out = np.hypot(X, Y)
    fade = np.clip((0.95 - out) / 0.25, 0, 1)
    z = deep * ((1 - pit) * 1.0 + rim) * fade + rng.normal(0, 0.02 * deep, len(X))
    # it lies on the ground: the sole of the print is at the ground's own height, its edges run out below it
    z = z - deep * 0.6 * (1 - fade)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    T = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    T = T[(out[T] < 0.95).all(1)]
    col = np.asarray(ground)[None] * (1 - 0.35 * pit[:, None]) * (0.92 + 0.16 * rng.random((len(X), 1)))
    P = np.stack([-Y * size, X * size, z], 1)
    used, T = np.unique(T, return_inverse=True)
    return [_painted(s, "track", P[used], T.reshape(-1, 3), col[used])]
