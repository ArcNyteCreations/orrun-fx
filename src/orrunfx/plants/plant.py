# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole plant from its species, age and seed: the wood, and everything on it."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from threading import Lock

import numpy as np

from ..terrain.fmath import hash2, unit
from . import drawn, herbs, rules
from . import foliage as fo
from .grow import Around, grow
from .skeleton import Skeleton, bent, radii
from .species import PlantError, Species


@dataclass(frozen=True)
class State:
    """How a plant stands today: its season and its health, each 0..1."""

    open: float = 1.0  # how far leaves have unfolded
    left: float = 1.0  # share of the leaves still on
    turned: float = 0.0  # share of the leaves in autumn colour
    flower: float = 1.0
    fruit: float = 1.0
    health: float = 1.0
    dry: float = 0.0  # grass and leaves dried brown

    def __post_init__(self):
        for k, v in self.__dict__.items():
            if not (isinstance(v, (int, float)) and 0.0 <= v <= 1.0):
                raise PlantError(f"a plant's {k} runs from 0 to 1; got {v!r}")


def summer(s: Species) -> State:
    """A healthy plant in full leaf in the middle of its warm season; a small one that flowers is in flower."""
    F = s.flower
    return State(flower=float(F.at <= 0.5 <= F.at + F.lasts or s.form not in ("tree", "palm", "vine")), fruit=float(F.fruit_at <= 0.55 or s.form == "palm"))


@dataclass
class Plant:
    species: Species
    age: float
    wood: Skeleton | None
    leafy: fo.Foliage = field(default_factory=fo.Foliage)
    state: State = State()

    def height(self) -> float:
        tops = [float(self.wood.P[:, 2].max())] if self.wood is not None and len(self.wood) else []
        tops += [float((o.P[:, 2] + np.maximum(o.X[:, 2] * o.sheet.P[:, 0].max(), 0.0) * o.size).max()) for o in self.leafy.parts.values() if len(o)]
        return max(tops, default=0.0)


def wood_of(s: Species, age: float, seed: int = 0, vigour: float = 1.0, open_: float = 0.0, around: Around | None = None, detail: float = 1.0) -> Skeleton:
    """Trunk and branches of a tree or shrub, with thickness, bent under their weight; then what was drawn by hand."""
    b = s.branching
    if around is not None and around.limbs and around.instead:
        return drawn.with_limbs(None, s, age, seed, around.limbs, around.left)
    if b.how == "rules":
        r = rules.rules_from(s.rules)
        h, w = s.grown_size(age, vigour, open_)
        if open_ > 0:  # in the open the crown comes further down
            r = replace(r, base=r.base * (1.0 - 0.6 * open_))
        few = min(1.0, 2.0 * s.tall(age) / max(s.tall(s.age), 1e-6)) ** 0.6
        if few < 1.0:  # a young tree hasn't grown all its branches yet
            r = replace(r, branches=(r.branches[0], *(max(2, int(round(n * few))) if n else 0 for n in r.branches[1:])), rings=max(3, int(round(r.rings * few))) if r.rings else 0)
        sk = rules.sized(r, h, w, seed)
        if around is not None and around.prune is not None:
            sk = sk.only(np.asarray(around.prune(sk.P), bool) | (sk.parent < 0))
        thick = r.ratio <= 0
        if thick:
            sk.R = radii(sk, s.wood.tip, s.wood.power, max(s.trunk(age) / 200.0 * vigour, s.wood.tip * 1.5), s.wood.flare, s.wood.flare_height)
    else:
        sk = grow(s, age, seed, vigour, open_, around, detail)
        sk.R = radii(sk, s.wood.tip, s.wood.power, max(s.trunk(age) / 200.0 * vigour, s.wood.tip * 1.5) / max(1, b.stems) ** (1.0 / s.wood.power), s.wood.flare, s.wood.flare_height)
    # (the shoots of a young tree are light)
    young = min(1.0, (float(sk.R.max()) / 0.08) ** 2) if b.how == "rules" and len(sk) else 1.0
    sk = bent(sk, b.droop, b.tips_up, 0.02 * young)
    if b.how == "rules" and r.hang_to > 0:  # every shoot at its own height, so the hem is ragged
        low = r.hang_to * h * (0.4 + 1.2 * unit(hash2(np.floor(sk.P[:, 0] / 0.12), np.floor(sk.P[:, 1] / 0.12), int(seed))))
        sk = sk.only((sk.P[:, 2] >= low) | (sk.order == 0) | (sk.parent < 0))
    if around is not None and (around.prune is not None or around.eaten > 0):  # again, for what hangs into the cut
        on = (sk.P[:, 2] >= around.eaten) | (sk.R > 0.015) | (sk.order == 0)
        if around.prune is not None:
            on &= np.asarray(around.prune(sk.P), bool)
        sk = sk.only(on | (sk.parent < 0))
    if around is not None and around.limbs:
        sk = drawn.with_limbs(sk, s, age, seed, around.limbs, around.left)
    return sk


_WOOD: OrderedDict = OrderedDict()
_KEEPING = Lock()


def _kept_wood(s: Species, age: float, seed: int, vigour: float, open_: float) -> Skeleton:
    """The wood is the same at every distance and in every season, and growing it is most of the work."""
    k = repr((s, age, int(seed), vigour, open_))
    sk = _WOOD.get(k)
    if sk is None:
        sk = wood_of(s, age, seed, vigour, open_)
        for a in vars(sk).values():
            if isinstance(a, np.ndarray):
                a.flags.writeable = False
        with _KEEPING:
            _WOOD[k] = sk
            while len(_WOOD) > 64:
                _WOOD.popitem(last=False)
    return sk


def plant(s: Species, age: float | None = None, seed: int = 0, state: State | None = None, detail: int = 1, budget: int | None = 60_000, vigour: float = 1.0,
          open_: float = 0.0, around: Around | None = None, along: np.ndarray | None = None) -> Plant:  # fmt: skip
    """``detail`` 0 far, 1 middle, 2 close up. ``budget``: most leaves; fewer are then larger, with the same area in all.
    ``open_``: 0 grown in a wood, 1 in the open. ``along``: a path for a vine."""
    age = s.age if age is None else float(age)
    if not 0.0 < age <= 10_000 or not np.isfinite(age):
        raise PlantError("a plant's age is in years, above 0")
    if detail not in (0, 1, 2):
        raise PlantError("detail is 0, 1 or 2")
    vigour = float(np.clip(vigour, 0.05, 1.5))
    state = summer(s) if state is None else state
    if s.form == "tree":
        sk = _kept_wood(s, age, seed, vigour, open_) if around is None else wood_of(s, age, seed, vigour, open_, around)
        amount = state.open**0.8 * (0.35 + 0.65 * state.health)
        lv = fo.leaves(s, sk, s.reach(age), seed, max(amount, 1e-3), detail, budget, open_)
    else:
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 74])
        more = {"along": along} if s.form == "vine" else {}
        sk, lv = herbs.FORMS[s.form](s, age, rng, detail, vigour, **more)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 75])
    keep = {"leaf": state.left if state.open > 0.02 else 0.0, "flower": state.flower, "fruit": state.fruit, "cap": 1.0}
    for name in list(lv.parts):
        o, k = lv.parts[name], keep[name.rstrip("0123456789")]
        if name.startswith("leaf") and state.open < 1.0:
            o.size = o.size * (0.25 + 0.75 * state.open)
        if k < 1.0:
            # leaves fall from the outside and the top first
            o = o.take(0.75 * rng.uniform(size=len(o)) + 0.25 * o.sun < k) if k > 0 else o.take(np.zeros(len(o), bool))
        if len(o):
            lv.parts[name] = o
        else:
            del lv.parts[name]
    return Plant(s, age, sk, lv, state)
