# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants as geometry the app can hold, show, edit and render, at the detail their distance asks for."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import astuple, dataclass
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from .foliage import NEEDLES
from .plant import Plant, State, plant
from .species import Species

if TYPE_CHECKING:
    from ..core.geometry import Geometry


@dataclass(frozen=True)
class Level:
    """How finely a plant is made. Fewer leaves are larger ones, so every level has the same area of leaf and the same colour."""

    detail: int
    budget: int  # leaves at most
    sides: int
    twigs: bool
    wood: int  # joints of thin wood at most; fewer are thicker ones. 0: all of it
    apart: bool = False  # each leaf a copy of a finely made one
    held: bool = False  # wood, leaves and flowers stay things of their own, each with only the attributes it needs (apart: always)


LEVELS = {
    "close": Level(2, 60_000, 6, True, 0, True),
    "near": Level(1, 7_000, 4, True, 0, held=True),
    "middle": Level(0, 4_000, 3, True, 5_000),
    "far": Level(0, 1_200, 3, True, 2_000),
}


def _geo(q) -> Geometry:
    """A piece of a plant (mesh.py) as Geometry with its look."""
    from ..core.geometry import Geometry
    from ..core.look_nodes import put

    g = Geometry.from_polys(q.P, np.asarray(q.T, np.int64))
    for k, v in q.attrs.items():
        g.set_attrib("point", k, np.asarray(v, np.float32))
    g.set_attrib("prim", "part_of", np.full(len(q.T), q.name, object), type="string")
    return put(g, q.look)


def _apart(p: Plant, name: str, o) -> Geometry:
    """Every leaf as a light copy of one finely made leaf, with colours of its own."""
    from ..core import instances as I
    from ..core.geometry import Geometry
    from ..core.look_nodes import put
    from .looks import leaf_look
    from .mesh import leaf_colours

    S = o.sheet
    one = Geometry.from_polys(S.P, np.asarray(S.T, np.int64))
    one.set_attrib("point", "at", np.asarray(S.at, float), type="float")
    one.set_attrib("point", "part", np.asarray(S.part, float), type="float")
    one.set_attrib("prim", "part_of", np.full(len(S.T), "leaf", object), type="string")
    put(one, leaf_look(p.species))
    pts = Geometry.from_points(o.P)
    for k, v in zip(("reflect", "through"), leaf_colours(p, o), strict=True):
        pts.set_attrib("point", k, np.asarray(v, float), type="float")
    A = np.stack([o.X, np.cross(o.Z, o.X), o.Z], 2) * o.size[:, None, None]
    return I.make(pts, [one], np.zeros(len(o), np.int64), A)


def geometry(p: Plant, level: str | Level = "near", thinner: float = np.inf):
    """The plant as Geometry. ``thinner``: leave out wood thicker than this radius (it is drawn as a field model)."""
    from ..core.geometry import Geometry
    from .match import fit_for
    from .mesh import pieces

    L = LEVELS[level] if isinstance(level, str) else level
    fit = fit_for(p.species, next((k for k, v in LEVELS.items() if v == L), "close"))
    parts = []
    if L.apart:
        kept = dict(p.leafy.parts)
        for name in [n for n in kept if n.startswith("leaf")]:
            o = p.leafy.parts.pop(name)
            if len(o):
                parts.append(_apart(p, name, o))
        try:
            parts += [_geo(q) for q in pieces(p, L.sides, thinner, L.twigs, budget=L.wood, fit=fit)]
        finally:
            p.leafy.parts.clear()
            p.leafy.parts.update(kept)
    else:
        parts += [_geo(q) for q in pieces(p, L.sides, thinner, L.twigs, budget=L.wood, fit=fit)]
    if not parts:
        return Geometry()
    if len(parts) == 1:
        return parts[0]
    if L.held or L.apart:
        from ..core import instances as I

        return I.make(Geometry.from_points(np.zeros((len(parts), 3))), parts, np.arange(len(parts)), np.eye(3))
    return Geometry.merge(parts)


_MADE: OrderedDict = OrderedDict()
_MOST = 400
_KEEPING = Lock()  # (a stand makes its shapes side by side)


def most_leaves(s: Species) -> int:
    """All the leaves a tree is ever drawn with: about as many as a large beech has. Needles count by the shoot, some forty at a time."""
    return 120_000 if s.leaf.outline in NEEDLES else 90_000


def whole(s: Species, leaves: int) -> Level:
    """A plant with its own leaves, ``leaves`` at most, every one (of needles: every shoot of them) a copy of a finely made one."""
    return Level(1, leaves, 4, True, 0, apart=True)


def made(s: Species, age: float, seed: int, state: State, level: str | int, vigour: float = 1.0, open_: float = 0.0, thinner: float = np.inf):
    """A plant's geometry, kept for the next one who wants the same. ``level``: one of LEVELS, or how many leaves of its own it has (see whole)."""
    k = (s, round(age, 6), seed, astuple(state), level, vigour, open_, thinner)
    try:
        hash(k)
    except TypeError:
        k = repr(k)
    g = _MADE.get(k)
    if g is None:
        L = whole(s, level) if not isinstance(level, str) else LEVELS[level]
        g = geometry(plant(s, age, seed, state, L.detail, L.budget, vigour, open_), L, thinner)
        with _KEEPING:
            _MADE[k] = g
            while len(_MADE) > _MOST:
                _MADE.popitem(last=False)
            for old in [q for q in _MADE if isinstance(q, tuple) and not isinstance(q[4], str)][:-96]:  # (these are large)
                del _MADE[old]
    return g

