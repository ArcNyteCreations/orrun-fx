# SPDX-License-Identifier: GPL-3.0-or-later
"""Which places get a thing, which thing, and how it stands there.

A :class:`Layer` is a plain set of numbers. Layers are laid in order, and a later one can keep away from, or gather
around, what earlier ones put down. Every choice comes from the place's own random bits, so changing one rule only changes
what that rule is about: a denser forest keeps the trees it had."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from ..terrain.fmath import hash2, rehash, unit
from .ground import ScatterError, Spots

ROUNDS = 40
FACES = ("", "downhill", "uphill", "along", "point", "away")


@dataclass
class Layer:
    name: str = "things"
    density: float = 0.1  # places a square metre (a metre on curves, a cubic metre inside a mesh)
    even: bool = True  # spread out, or wholly by chance
    seed: int = 1
    weights: tuple = (1.0,)  # how often each thing is picked
    size: tuple = (1.0,)  # radius of each thing, m: what it keeps free and what shades
    suits: tuple = ()  # for each thing, what says how well a place suits it (0..1): the name of a map or a fact, "", or a function of the Spots
    in_order: bool = False  # things take turns instead of being picked by chance
    patches: float = 0.0  # m: the same kind grows together in patches about this large
    apart: float = 0.0  # least distance between two, m
    room: float = 0.0  # least distance as a share of both radii (1: they just touch)
    clump: float = 0.0  # 0 spread .. 1 only in clumps
    clump_size: float = 10.0  # m between clumps
    where: tuple = ()  # ({"what", "low", "high", "soft", "strength", "invert"}, ...): all must allow a place
    near: tuple = ()  # ({"layer", "within", "soft", "keep"}, ...): keep "away" from an earlier layer, or stay "by" it
    camera: dict = field(default_factory=dict)  # eye, look, angle, margin, fade_from, fade_to, least, behind
    scale: tuple = (0.8, 1.2)
    scale_even: float = 0.0  # 0: every size as common; towards 1 most are near the middle
    scale_axes: tuple = (0.0, 0.0, 0.0)  # extra change along each axis by chance, a share
    scale_by: tuple = ()  # ({"what", "low", "high", "from", "to"}, ...)
    align: float = 0.0  # 0 upright .. 1 square to the ground
    lean: float = 0.0  # degrees by chance
    lean_least: float = 0.0  # and never less than this
    turn: tuple = (0.0, 360.0)
    face: str = ""  # one of FACES: what a turn of 0 looks at
    face_at: tuple = (0.0, 0.0, 0.0)
    up: float = 0.0  # m along the ground's normal
    sink: float = 0.0  # share of its size it is sunk by
    move: tuple = (0.0, 0.0, 0.0)  # m each may be moved by chance, along the ground and up
    flip: float = 0.0  # share that is mirrored
    # by hand: {"erase": [{"at", "size", "soft"}], "add": [{"at", "thing", "scale", "turn"}], "move": {id: {...}}, "remove": [id]}
    by_hand: dict = field(default_factory=dict)

    @classmethod
    def of(cls, d) -> Layer:
        if isinstance(d, Layer):
            return d
        d = {k.rstrip("_"): v for k, v in dict(d).items()}
        known = {f.name for f in fields(cls)}
        if bad := set(d) - known:
            raise ScatterError(f"a scatter layer has no {', '.join(sorted(bad))} (it has {', '.join(sorted(known))})")
        own: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**own)


@dataclass
class Placed:
    """What a layer put down."""

    name: str
    P: np.ndarray
    A: np.ndarray  # (n, 3, 3) turn and scale; a thing's point p lands at P + A @ p
    thing: np.ndarray
    id: np.ndarray
    N: np.ndarray
    radius: np.ndarray
    scale: np.ndarray
    know: dict

    def __len__(self):
        return len(self.P)

    def take(self, keep) -> Placed:
        return Placed(self.name, *(getattr(self, k)[keep] for k in ("P", "A", "thing", "id", "N", "radius", "scale")), {k: v[keep] for k, v in self.know.items()})


def band(v, low=None, high=None, soft: float = 0.0) -> np.ndarray:
    """1 between low and high, easing to 0 over ``soft`` past each."""
    out = np.ones(len(v))
    if low is not None:
        out = np.minimum(out, _step((v - (low - soft)) / soft) if soft > 0 else (v >= low) * 1.0)
    if high is not None:
        out = np.minimum(out, _step(((high + soft) - v) / soft) if soft > 0 else (v <= high) * 1.0)
    return out


def _step(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tree(p: Placed, flat: bool = True):
    from scipy.spatial import KDTree

    return KDTree(p.P[:, :2] if flat else p.P)


def _known(s: Spots, what: str, maps, layer: str, before) -> np.ndarray:
    if what in s.know:
        return s.know[what]
    if what == "shade":
        s.know["shade"] = shade(s.P, before)
        return s.know["shade"]
    if maps is not None:
        v = maps(what, s.P[:, 0], s.P[:, 1])
        if v is not None:
            s.know[what] = np.asarray(v, float)
            return s.know[what]
    raise ScatterError(f"{layer}: nothing here is called {what!r}. This ground knows {', '.join(sorted(s.know))}, shade, and the maps you added")


def shade(P, before) -> np.ndarray:
    """How much of the sky the crowns of earlier layers cover, 0..1."""
    open_ = np.ones(len(P))
    if not len(P):
        return 1.0 - open_
    for b in before:
        if not len(b) or not b.radius.any():
            continue
        r = b.radius
        near = _tree(b).query_ball_point(P[:, :2], r.max())
        n = np.fromiter((len(k) for k in near), int, len(P))
        i = np.repeat(np.arange(len(P)), n)
        k = np.concatenate([np.asarray(q, int) for q in near]) if n.sum() else np.zeros(0, int)
        d = np.linalg.norm(P[i, :2] - b.P[k, :2], axis=1)
        np.multiply.at(open_, i, 1.0 - 0.8 * _step((r[k] - d) / np.maximum(0.3 * r[k], 1e-6)))
    return 1.0 - open_


def _clumps(x, y, size, seed) -> np.ndarray:
    """1 at the middle of a clump, 0 between clumps. Clump middles sit one in every cell of the world."""
    i, j = np.floor(x / size).astype(np.int64), np.floor(y / size).astype(np.int64)
    best = np.full(len(x), np.inf)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            h = hash2(i + a, j + b, seed, 71)
            cx, cy = (i + a + unit(rehash(h, 1))) * size, (j + b + unit(rehash(h, 2))) * size
            big = 0.35 + 0.55 * unit(rehash(h, 3))
            best = np.minimum(best, np.hypot(x - cx, y - cy) / (size * 0.5 * big))
    return _step(1.6 - best)


def _weights(L: Layer) -> np.ndarray:
    w = np.maximum(np.asarray(L.weights, float), 0.0)
    if not w.sum():
        raise ScatterError(f"{L.name}: every weight is 0, so there is nothing to scatter")
    if L.suits and len(L.suits) != len(w):
        raise ScatterError(f"{L.name}: suits needs one name for each of the {len(w)} things")
    return w


def _pick(L: Layer, s: Spots, suit: np.ndarray | None = None) -> np.ndarray:
    """Which thing each place gets."""
    w = _weights(L)
    if len(w) == 1:
        return np.zeros(len(s), np.int64)
    if L.in_order and suit is None:
        return np.argsort(np.argsort(s.id, kind="stable"), kind="stable") % len(w)
    u = unit(rehash(s.key, 11))
    if L.patches > 0:  # the nearest of points strewn over the land decides, and some mix in at the edges
        x, y, c = s.P[:, 0], s.P[:, 1], L.patches
        i, j = np.floor(x / c).astype(np.int64), np.floor(y / c).astype(np.int64)
        best, own = np.full(len(s), np.inf), np.zeros(len(s))
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                h = hash2(i + a, j + b, L.seed, 73)
                d = np.hypot(x - (i + a + unit(rehash(h, 1))) * c, y - (j + b + unit(rehash(h, 2))) * c) + 0.25 * c * u
                on = d < best
                best, own = np.where(on, d, best), np.where(on, unit(rehash(h, 4)), own)
        u = np.where(unit(rehash(s.key, 12)) < 0.12, u, own)
    if suit is not None:  # what grows badly here gives way to what grows well
        c = np.cumsum(w * suit, 1)
        return np.minimum((c <= (u * c[:, -1])[:, None]).sum(1), len(w) - 1)
    return np.minimum(np.searchsorted(np.cumsum(w) / w.sum(), u, side="right"), len(w) - 1)


def _apart(P, need, rank) -> np.ndarray:
    """Which places stay when each needs its own distance ``need`` (half of it from either side): the first in ``rank``."""
    from scipy.spatial import KDTree

    n = len(P)
    keep = np.zeros(n, bool)
    left = np.arange(n)
    for _ in range(ROUNDS):
        if not len(left):
            break
        t = KDTree(P[left])
        pairs = t.query_pairs(float(need[left].max()) * 1.0, output_type="ndarray")
        i, j = left[pairs[:, 0]], left[pairs[:, 1]]
        d = np.linalg.norm(P[i] - P[j], axis=1)
        close = d < 0.5 * (need[i] + need[j])
        i, j = i[close], j[close]
        lose = np.where(rank[i] < rank[j], j, i)
        win = np.where(rank[i] < rank[j], i, j)
        beaten = np.zeros(n, bool)
        beaten[lose] = True
        first = left[~beaten[left]]
        keep[first] = True
        gone = np.zeros(n, bool)  # whoever is too close to one that stays goes
        gone[lose[keep[win]]] = True
        left = left[~(keep[left] | gone[left])]
    return keep


def _camera(c: dict, P, radius) -> np.ndarray:
    eye = np.asarray(c.get("eye", (0, 0, 0)), float)
    to = P - eye
    d = np.linalg.norm(to, axis=1)
    out = np.ones(len(P))
    if c.get("look") is not None and not c.get("behind", False):
        look = np.asarray(c["look"], float)
        look = look / max(np.linalg.norm(look), 1e-12)
        a = np.degrees(np.arccos(np.clip((to @ look) / np.maximum(d, 1e-9), -1, 1)))
        room = np.degrees(np.arctan2(radius + float(c.get("margin", 5.0)), np.maximum(d, 1e-6)))
        out *= a <= 0.5 * float(c.get("angle", 60.0)) + room
    if c.get("fade_to") is not None:
        a, b = float(c.get("fade_from", 0.0)), float(c["fade_to"])
        least = float(c.get("least", 0.0))
        out *= least + (1 - least) * (1 - _step((d - a) / max(b - a, 1e-9)))
    return out


def _reach(L: Layer):
    """(eye, metres) beyond which the camera leaves nothing, with room for those outside to have kept their neighbours away."""
    c = L.camera
    if not c or c.get("fade_to") is None or float(c.get("least", 0.0)) > 0:
        return None
    big = max(L.size) * max(L.scale) * float(np.prod([max(r.get("from", 1.0), r.get("to", 1.0), 0.0) for r in L.scale_by]))
    return tuple(map(float, c.get("eye", (0, 0, 0)))), float(c["fade_to"]) + 8.0 * max(L.apart, 2.0 * L.room * big)


def _spin(axis, angle):
    """Turns by ``angle`` (n,) about ``axis`` (n, 3)."""
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    x, y, z = axis.T
    o = np.zeros(len(x))
    K = np.stack([np.stack([o, -z, y], 1), np.stack([z, o, -x], 1), np.stack([-y, x, o], 1)], 1)
    return np.eye(3)[None] * c + s * K + (1 - c) * axis[:, :, None] * axis[:, None, :]


def _stand(L: Layer, s: Spots, scale) -> tuple[np.ndarray, np.ndarray]:
    """Where each thing is and how it is turned."""
    n = len(s)
    u = lambda k: unit(rehash(s.key, k))  # noqa: E731
    up = np.array([0.0, 0.0, 1.0])
    z = (1 - L.align) * up + L.align * s.N
    size = np.linalg.norm(z, axis=1)
    z = np.where(size[:, None] > 1e-6, z / np.maximum(size, 1e-12)[:, None], up)
    # what a turn of 0 looks at
    if L.face not in FACES:
        raise ScatterError(f"{L.name}: face must be one of {', '.join(f or 'nothing' for f in FACES)}")
    way = np.tile([0.0, 1.0, 0.0], (n, 1))
    if L.face in ("downhill", "uphill"):
        way = np.column_stack([s.N[:, :2], np.zeros(n)]) * (1.0 if L.face == "downhill" else -1.0)
    elif L.face == "along" and s.along is not None:
        way = s.along
    elif L.face in ("point", "away"):
        way = (np.asarray(L.face_at, float) - s.P) * (1.0 if L.face == "point" else -1.0)
    y = way - (way * z).sum(1)[:, None] * z
    size = np.linalg.norm(y, axis=1)
    other = np.cross(z, np.where(np.abs(z[:, :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    y = np.where(size[:, None] > 1e-6, y, other)
    y = y / np.linalg.norm(y, axis=1)[:, None]
    R = np.stack([np.cross(y, z), y, z], 2)
    a, b = L.turn
    R = _spin(z, np.radians(a + (b - a) * u(21))) @ R
    if L.lean or L.lean_least:
        w = 2 * np.pi * u(22)
        R = _spin(np.column_stack([np.cos(w), np.sin(w), 0 * w]), np.radians(np.sqrt(L.lean_least**2 + (max(L.lean, L.lean_least) ** 2 - L.lean_least**2) * u(23)))) @ R
    S = np.repeat(scale[:, None], 3, 1)
    if any(L.scale_axes):
        S = S * np.stack([1 + float(v) * (2 * u(24 + k) - 1) for k, v in enumerate(L.scale_axes)], 1)
    if L.flip:
        S[:, 0] *= np.where(u(27) < L.flip, -1.0, 1.0)
    P = s.P + s.N * L.up - z * (L.sink * scale)[:, None]
    if any(L.move):
        m = np.stack([float(v) * (2 * u(28 + k) - 1) for k, v in enumerate(L.move)], 1)
        P = P + np.einsum("nij,nj->ni", np.stack([np.cross(y, z), y, z], 2), m)
    return P, R * S[:, None, :]


def _rubbed(L: Layer, x, y) -> np.ndarray:
    """How much an eraser left at each place."""
    from ..usermaps import _ease, nearest

    out = np.ones(len(x))
    for e in L.by_hand.get("erase") or []:
        r, soft = float(e.get("size", 2.0)), float(e.get("soft", 0.0))
        pts = np.asarray(e.get("points") or [e["at"]], float)[:, :2]
        out *= 1.0 - np.clip(float(e.get("strength", 1.0)) * _ease(nearest(pts, x, y, r)[0], r, soft), 0, 1)
    return out


def _added(L: Layer, ground) -> tuple[Spots | None, np.ndarray, np.ndarray, np.ndarray]:
    """Things put down by hand. Their ids are below zero, so they never meet a scattered one."""
    add = L.by_hand.get("add") or []
    if not add:
        return None, np.zeros(0, int), np.zeros(0), np.zeros(0)
    P = np.array([list(a["at"]) + [np.nan] * (3 - len(a["at"])) for a in add], float)
    ids = np.array([int(a.get("id", -1 - i)) for i, a in enumerate(add)], np.int64)
    if hasattr(ground, "at"):
        Q, N, know = ground.at(P[:, 0], P[:, 1])
        P = np.where(np.isfinite(P), P, Q)
    else:
        from .ground import _plain

        P[:, 2] = np.where(np.isfinite(P[:, 2]), P[:, 2], [float(a.get("z", 0.0)) for a in add])
        N = np.array([a.get("normal", (0, 0, 1)) for a in add], float)
        know = _plain(P, N)
    s = Spots(P, N, ids, know, hash2(ids, ids * 0, L.seed, 91), None if not hasattr(ground, "curves") else np.tile([0.0, 1.0, 0.0], (len(P), 1)))
    return s, np.array([int(a.get("thing", 0)) for a in add]), np.array([float(a.get("scale", 1.0)) for a in add]), np.array([float(np.nan if a.get("turn") is None else a["turn"]) for a in add])


def _hand(L: Layer) -> None:
    """Says what is wrong with changes by hand, before any is made."""
    d = L.by_hand
    if not isinstance(d, dict) or (bad := set(d) - {"erase", "add", "move", "remove"}):
        raise ScatterError(f"{L.name}: changes by hand are erase, add, move and remove" + (f"; not {', '.join(map(str, bad))}" if isinstance(d, dict) else ""))

    def numbers(v, least, what):
        try:
            a = np.asarray(v, float)
        except (TypeError, ValueError):
            a = np.zeros(0)
        if a.ndim != 1 or len(a) < least or not np.isfinite(a).all():
            raise ScatterError(f"{L.name}: a {what} by hand needs {'a place, x and y' if least == 2 else 'a number' if least == 1 else f'{least} numbers'}; got {v!r}")

    def thing(k):
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or not 0 <= k < len(L.weights):
            raise ScatterError(f"{L.name}: there is no thing number {k!r}; there {'is only number 0' if len(L.weights) == 1 else f'are 0 to {len(L.weights) - 1}'}")

    if not isinstance(d.get("move") or {}, dict) or not all(isinstance(d.get(k) or [], list | tuple) for k in ("erase", "add", "remove")):
        raise ScatterError(f"{L.name}: erase, add and remove by hand are lists, and move is by the thing's id")
    for e in d.get("erase") or []:
        pts = (e.get("points") or [e.get("at")]) if isinstance(e, dict) else [None]
        for q in pts:
            numbers(q, 2, "rubbed place")
        for k in ("size", "soft", "strength"):
            numbers([e.get(k, 1.0)], 1, f"rubber's {k}")
    for e in d.get("add") or []:
        numbers(e.get("at") if isinstance(e, dict) else None, 2, "thing added")
        thing(e.get("thing", 0))
        for k in ("scale", "turn", "z"):
            if e.get(k) is not None:
                numbers([e[k]], 1, k)
        if e.get("axes") is not None:
            numbers(e["axes"], 9, "pinned thing's axes")
    try:
        [int(i) for i in [*(d.get("remove") or []), *(d.get("move") or {})]]
    except (TypeError, ValueError):
        raise ScatterError(f"{L.name}: things changed by hand are found by their id, a whole number") from None
    for m in (d.get("move") or {}).values():
        if not isinstance(m, dict):
            raise ScatterError(f"{L.name}: a thing changed by hand has at, turn, scale or thing; got {m!r}")
        if m.get("at") is not None:
            numbers(m["at"], 2, "thing moved")
        if m.get("thing") is not None:
            thing(m["thing"])
        for k in ("scale", "turn"):
            if m.get(k) is not None:
                numbers([m[k]], 1, k)


def scatter(ground, layer, before: Sequence[Placed] = (), maps=None) -> Placed:
    """Put ``layer`` on ``ground``. ``before``: the layers already down. ``maps(name, x, y)``: maps the user made (None: no such map)."""
    L = Layer.of(layer)
    if not (np.isfinite(L.density) and L.density >= 0):
        raise ScatterError(f"{L.name}: the density must be 0 or more; got {L.density}")
    if len(L.scale) != 2 or min(L.scale) <= 0:
        raise ScatterError(f"{L.name}: scale is the smallest and the largest, both above 0")
    if L.by_hand:
        _hand(L)
    maps = maps or getattr(ground, "maps", None)
    first = None
    if L.clump or L.by_hand.get("erase"):
        first = lambda x, y: _rubbed(L, x, y) > 0 if not L.clump else (_rubbed(L, x, y) > 0) & ((L.clump < 1) | (_clumps(x, y, L.clump_size, L.seed) > 0))  # noqa: E731
    s = ground.places(L.density, L.seed, L.even, first, _reach(L))
    chance = np.ones(len(s))
    if L.clump:
        chance *= 1 - L.clump * (1 - _clumps(s.P[:, 0], s.P[:, 1], L.clump_size, L.seed))
    if L.by_hand.get("erase"):
        chance *= _rubbed(L, s.P[:, 0], s.P[:, 1])
    for r in L.where:
        v = _known(s, r["what"], maps, L.name, before)
        if r["what"] == "facing" and r.get("low", 0) > r.get("high", 360):  # across north
            v = np.where(v < r["low"] - r.get("soft", 0), v + 360, v)
            r = dict(r, high=r["high"] + 360)
        b = np.clip(v, 0, 1) if r.get("low") is None and r.get("high") is None else band(v, r.get("low"), r.get("high"), float(r.get("soft", 0.0)))
        if r.get("invert"):
            b = 1 - b
        chance *= 1 - float(r.get("strength", 1.0)) * (1 - b)
    suit = None
    if any(L.suits):
        suit = np.stack([np.clip(k(s) if callable(k) else _known(s, k, maps, L.name, before), 0, 1) if k else np.ones(len(s)) for k in L.suits], 1)
        w = _weights(L)
        chance *= np.where(w > 0, suit, 0).max(1)
    kept = unit(rehash(s.key, 5)) < chance
    s = s.take(kept)
    thing = _pick(L, s, None if suit is None else suit[kept])
    radii = np.asarray(L.size if len(L.size) == len(L.weights) else (L.size[0],) * len(L.weights), float)
    u = unit(rehash(s.key, 6))
    if L.scale_even:
        u = u + L.scale_even * ((unit(rehash(s.key, 7)) + unit(rehash(s.key, 8)) + u) / 3 - u)
    scale = L.scale[0] + (L.scale[1] - L.scale[0]) * u
    for r in L.scale_by:
        v = _known(s, r["what"], maps, L.name, before)
        t = _step((v - r.get("low", 0.0)) / ((r.get("high", 1.0) - r.get("low", 0.0)) or 1e-9))
        scale = scale * (r.get("from", 1.0) + (r.get("to", 1.0) - r.get("from", 1.0)) * t)
    radius = radii[thing] * scale
    ok = scale > 1e-6
    for r in L.near:
        old = [b for b in before if b.name == r["layer"]]
        if not old:
            raise ScatterError(f"{L.name}: there is no earlier layer called {r['layer']!r}")
        d = np.full(len(s), np.inf)
        for b in old:
            if len(b) and len(s):
                e, i = _tree(b).query(s.P[:, :2])
                d = np.minimum(d, e - (b.radius[i] if r.get("from_edge") else 0.0))
        near = band(d, None, float(r.get("within", 1.0)), float(r.get("soft", 0.0)))
        ok &= unit(rehash(s.key, 9)) < (near if r.get("keep", "away") == "by" else 1 - near)
    need = np.maximum(L.apart, 2.0 * L.room * radius)
    if need.any() and ok.any():
        i = np.flatnonzero(ok)
        k = _apart(s.P[i], need[i], np.argsort(np.argsort(s.key[i] * np.uint64(1 << 20) + np.arange(len(i), dtype=np.uint64) % np.uint64(1 << 20), kind="stable")))
        ok[i[~k]] = False
    if L.camera:  # last, so that what stays does not depend on the camera
        ok &= unit(rehash(s.key, 10)) < _camera(L.camera, s.P, radius)
    gone = np.asarray(list(L.by_hand.get("remove") or []), np.int64)
    if len(gone):
        ok &= ~np.isin(s.id, gone)
    s, thing, scale, radius = s.take(ok), thing[ok], scale[ok], radius[ok]
    P, A = _stand(L, s, scale)
    out = Placed(L.name, P, A, thing, s.id, s.N, radius, scale, s.know)
    out = _moved(L, out, ground)
    more, what, big, turn = _added(L, ground)
    if more is not None:
        if what.max() >= len(L.weights) or what.min() < 0:
            raise ScatterError(f"{L.name}: a thing added by hand is number {what.max()}, and there are only {len(L.weights)}")
        P, A = _stand(L, more, big)
        given = np.isfinite(turn)
        if given.any():
            B = _stand(Layer.of({**{f.name: getattr(L, f.name) for f in fields(L)}, "turn": (0.0, 0.0)}), more, big)[1]
            A[given] = _spin(np.tile([0.0, 0.0, 1.0], (int(given.sum()), 1)), np.radians(turn[given])) @ B[given]
        for i, a in enumerate(L.by_hand["add"]):
            if a.get("axes") is not None:  # pinned: just as it stood, and what was done to it since
                A[i] = _spin(np.array([[0.0, 0.0, 1.0]]), np.radians([float(a.get("turn") or 0.0)]))[0] @ np.reshape(a["axes"][:9], (3, 3)) * big[i]
                if len(a["at"]) > 2:
                    P[i] = a["at"][:3]
        add = Placed(L.name, P, A, what, more.id, more.N, radii[what] * big, big, more.know)
        out = _join(out, add)
    return out


def _join(a: Placed, b: Placed) -> Placed:
    know = {k: np.concatenate([a.know[k], b.know[k]]) for k in a.know if k in b.know}
    return Placed(a.name, *(np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("P", "A", "thing", "id", "N", "radius", "scale")), know)


def _moved(L: Layer, p: Placed, ground) -> Placed:
    """Single things changed by hand, found by their id."""
    for key, m in (L.by_hand.get("move") or {}).items():
        i = np.flatnonzero(p.id == int(key))
        if not len(i):
            continue  # another rule took it away; it comes back changed when the rule lets it
        i = i[0]
        if m.get("at") is not None:
            at = list(m["at"])
            if len(at) < 3:
                at = ground.at(np.array([at[0]]), np.array([at[1]]))[0][0] if hasattr(ground, "at") else [*at, p.P[i, 2]]
            p.P[i] = at
        if m.get("turn"):
            p.A[i] = _spin(np.array([[0.0, 0.0, 1.0]]), np.radians([float(m["turn"])]))[0] @ p.A[i]
        if m.get("scale"):
            k = float(m["scale"])
            p.A[i], p.scale[i], p.radius[i] = p.A[i] * k, p.scale[i] * k, p.radius[i] * k
        if m.get("thing") is not None:
            p.thing[i] = int(m["thing"])
    return p
