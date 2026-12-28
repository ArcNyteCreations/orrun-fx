# SPDX-License-Identifier: GPL-3.0-or-later
"""What a species is: numbers, and a few words. So species can be saved, edited in the graph and mixed.

Lengths are metres and angles degrees unless a name says otherwise."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np

FORMS = ("tree", "palm", "rosette", "grass", "stem", "vine", "mushroom", "moss")
BRANCHING = ("grow", "rules")
LEAF_ORDER = ("spiral", "two rows", "opposite", "whorl")
OUTLINES = ("ellipse", "egg", "spear", "heart", "wedge", "round", "lobed", "hand", "strap", "needle", "scale", "fan", "drop", "triangle")
COMPOUND = ("single", "feather", "twice feather", "hand", "fascicle")
BARKS = ("smooth", "furrowed", "plates", "peeling", "fibrous", "rings", "scaly", "crystal")
FRUITS = ("none", "ball", "nut", "cone", "pod", "winged", "drop")
GLOW_BY = ("always", "near", "map")  # near: as someone comes (Plant Collision); map: your own map, written as "glow" (Paint Map to Attribute)
FLOWERS = ("none", "open", "bell", "daisy", "catkin", "plume", "star", "lantern")


class PlantError(ValueError):
    """A plant that can't be grown as asked; the message says why."""


@dataclass(frozen=True)
class Crown:
    height: float = 22.0  # m, of a tree with a very thick trunk
    height_rate: float = 24.0  # cm of trunk by which 63 % of that height is reached
    width: float = 0.45  # crown radius = width x trunk cm ^ width_power
    width_power: float = 0.6
    girth: float = 0.55  # cm of trunk diameter a year
    clear: float = 0.28  # share of the height without branches when grown
    profile: tuple = (0.45, 0.85, 1.0, 0.95, 0.72, 0.15)  # crown radius from its foot to its top, evenly spaced
    uneven: float = 0.15  # lumps in the outline
    room: float = 1.0  # how much standing alone changes it; 0: its sizes are those of trees that stand alone


@dataclass(frozen=True)
class Branching:
    how: str = "grow"
    order: str = "spiral"  # how buds stand on a shoot
    turn: float = 137.5  # degrees from one bud to the next on a spiral
    ring: int = 5  # buds in a whorl
    angle: float = 50.0  # between a branch and its parent
    angle_top: float = 35.0  # the same near the top
    vary: float = 9.0
    lead: float = 0.52  # above 0.5 the main shoot takes more than its share, below it the side shoots do
    trunk_lead: float = 0.50  # the same for the trunk: high feeds the top of the crown, low its foot
    fork: float = 0.55  # share of the height at which the trunk stops leading and breaks up into limbs; 1: one stem to the top
    space: float = 1.0  # how strongly shoots turn into free space
    up: float = 0.10  # turning up (or down, below 0)
    level: float = 0.0  # side branches turning level
    gnarl: float = 0.10
    twist: float = 0.0  # degrees of corkscrew a joint
    segment: float = 0.18  # m between buds on a strong shoot of a grown plant
    cycles: int = 26  # rounds of growth from sprout to now
    most_orders: int = 5
    shed: float = 0.22  # branches that get less light than this for their size die
    keep_dead: float = 0.10  # share of dead branches still on the tree
    stems: int = 1  # trunks from one root
    droop: float = 1.0  # 1: real wood bends under its weight
    tips_up: float = 0.0  # ends that turn up again


@dataclass(frozen=True)
class Wood:
    tip: float = 0.0022  # m, radius of a twig's end
    power: float = 2.4  # pipe model exponent
    flare: float = 1.5  # how much wider the foot is
    flare_height: float = 0.9
    roots: int = 6  # ridges of roots at the foot
    lean: float = 2.0
    bark: str = "furrowed"
    bark_depth: float = 0.018  # m, on the thickest wood
    bark_size: float = 0.055  # m between ridges
    bark_long: float = 5.0  # how much longer than wide the pattern is
    young: tuple = (0.20, 0.16, 0.10)  # colour of twigs, linear RGB
    old: tuple = (0.13, 0.105, 0.08)
    crack: tuple = (0.03, 0.024, 0.018)
    moss: float = 0.0
    glow: tuple = (0.0, 0.0, 0.0)  # light from the cracks
    glow_strength: float = 0.0
    glow_by: str = "always"  # near: wakes as someone comes (Plant Collision); map: follows an attribute called glow (Paint Map to Attribute)
    glow_rest: float = 0.0  # share of the glow it keeps when nothing wakes it
    rough: float = 0.85


@dataclass(frozen=True)
class Leaf:
    outline: str = "ellipse"
    compound: str = "single"
    leaflets: int = 1
    leaflet: float = 0.0  # length of a feather's leaflets over the leaf's; 0: by how many there are
    length: float = 0.09
    wide: float = 0.5  # width over length
    lobes: int = 0  # a side
    lobe_depth: float = 0.0
    teeth: float = 0.0  # depth of the teeth, share of the width
    stalk: float = 0.02
    fold: float = 14.0  # degrees up from flat, each half
    curl: float = 18.0  # degrees the tip hangs over the length
    arch: float = 0.0  # degrees a leaf of many leaflets (a frond) bends over its length
    wave: float = 0.03
    vary: float = 0.22
    order: str = "spiral"
    per_shoot: int = 7  # leaves on a twig
    shoot: float = 0.16  # m, length of a leafy twig
    angle: float = 55.0  # between leaf and twig
    hang: float = 0.25  # how much leaves hang down
    face_up: float = 0.6  # how much they turn to the sky
    area_index: float = 4.0  # m2 of leaf over each m2 of ground under the crown
    kept: float = 1.0  # years a leaf stays; above 1 the plant is evergreen
    # pigment amounts, micrograms a cm2 (carotenoids, anthocyanin and chlorophyll) and a 0..1 share of brown
    chlorophyll: float = 42.0
    carotenoid: float = 9.0
    anthocyanin: float = 1.0
    brown: float = 0.0
    autumn: tuple = (3.0, 8.0, 2.0, 0.15)  # the same four when it turns
    thick: float = 1.5  # leaf structure number (PROSPECT N): more reflects more, lets less through
    gloss: float = 0.35
    veins: float = 0.5  # how clearly they show
    vein_pairs: int = 8
    hair: float = 0.0  # pale down on the back
    tint: tuple = (1.0, 1.0, 1.0)  # for plants not of this Earth: a filter over the pigments
    glow: tuple = (0.0, 0.0, 0.0)  # light from the veins
    glow_strength: float = 0.0
    glow_by: str = "always"  # near: wakes as someone comes (Plant Collision); map: follows an attribute called glow (Paint Map to Attribute)
    glow_rest: float = 0.0  # share of the glow it keeps when nothing wakes it


@dataclass(frozen=True)
class Flower:
    kind: str = "none"
    size: float = 0.03
    petals: int = 5
    wide: float = 0.7
    cup: float = 35.0  # degrees petals stand up
    rows: int = 1
    nod: float = 0.0  # degrees the flower turns from its stalk's way to the side
    colour: tuple = (0.85, 0.82, 0.8)
    inner: tuple = (0.75, 0.55, 0.08)
    per_shoot: float = 0.0  # how many on a leafy twig
    at: float = 0.30  # share of the warm season gone when it opens
    lasts: float = 0.12
    glow_strength: float = 0.0
    glow_by: str = "always"  # near: wakes as someone comes (Plant Collision); map: follows an attribute called glow (Paint Map to Attribute)
    glow_rest: float = 0.0  # share of the glow it keeps when nothing wakes it
    fruit: str = "none"
    fruit_size: float = 0.02
    fruit_colour: tuple = (0.35, 0.03, 0.02)
    fruit_per_shoot: float = 0.0
    fruit_at: float = 0.75


@dataclass(frozen=True)
class Herb:
    """Plants without wood: grasses, ferns, rosettes, stems, vines, mushrooms, moss."""

    count: int = 40  # blades, fronds or stems in one tuft
    spread: float = 0.05  # m, radius of the foot
    height: float = 0.4
    lean: float = 22.0
    arch: float = 60.0  # degrees a blade bends over
    pairs: int = 0  # pinnae a side of a frond
    pinna: float = 0.3  # their length over the frond's
    head: str = "none"  # what sits on top: none, ear, plume, flower
    head_size: float = 0.06
    leaves: int = 4  # leaves on a flower's stem
    cap: float = 0.05  # a mushroom's cap radius
    cap_tall: float = 0.6
    stalk: float = 0.35  # a mushroom's stalk radius over its cap's
    warts: int = 0  # flecks on a cap
    worn: float = 0.0  # share of a grass's blades that weather and animals have got at: bent over, snapped, bitten off, dry


@dataclass(frozen=True)
class Needs:
    """Where it lives and when it moves (climate.py)."""

    warm: tuple = (-2.0, 14.0)  # mean year temperature it grows well in, C
    warm_most: tuple = (-6.0, 19.0)  # and the ends past which it doesn't live
    wet: tuple = (0.35, 0.9)  # moisture, 0 desert .. 1 swamp
    wet_most: tuple = (0.15, 1.0)
    shade: float = 0.4  # how much shade it bears
    bud_heat: float = 160.0  # degree days above 5 C before leaves open
    full_heat: float = 380.0
    turn_day: float = 11.6  # hours of day under which leaves start to turn
    turn_time: float = 32.0  # days it takes


HEADS = ("none", "ear", "plume", "flower")
# numbers a plant can't grow outside of
LIMITS = {"crown.height": (0.02, 300.0), "crown.height_rate": (0.1, 10_000.0), "crown.girth": (0.001, 50.0), "crown.width": (0.001, 50.0), "crown.width_power": (0.0, 3.0),
          "branching.vary": (0.0, 180.0), "branching.gnarl": (0.0, 180.0), "branching.stems": (1, 200), "branching.space": (0.02, 5.0),
          "wood.power": (1.0, 6.0), "wood.tip": (0.0001, 0.5), "wood.flare": (0.0, 20.0), "rules.levels": (1, 4), "herb.worn": (0.0, 1.0)}  # fmt: skip


# plants without wood: their radius from their height and from their foot
LOW = {"grass": (1.15, 0.0), "rosette": (1.05, 0.0), "stem": (0.3, 1.5), "vine": (0.75, 0.0), "mushroom": (0.0, 1.15), "moss": (0.0, 1.35)}


@dataclass(frozen=True)
class Species:
    name: str = "Plant"
    latin: str = ""
    form: str = "tree"
    age: float = 60.0  # years, when nothing else is said
    most_age: float = 300.0
    crown: Crown = field(default_factory=Crown)
    branching: Branching = field(default_factory=Branching)
    wood: Wood = field(default_factory=Wood)
    leaf: Leaf = field(default_factory=Leaf)
    flower: Flower = field(default_factory=Flower)
    herb: Herb = field(default_factory=Herb)
    needs: Needs = field(default_factory=Needs)
    rules: dict = field(default_factory=dict)  # settings of rules.py that differ from its own
    measured: str = ""  # the species in data/tallo.json its size is checked against
    source: str = ""  # where its numbers come from
    tags: tuple = ()

    def trunk(self, age: float) -> float:
        """Trunk diameter at breast height, cm."""
        c = self.crown
        big = 2.2 * c.height_rate + 25.0  # growth slows as the trunk nears its largest
        return float(big * (1.0 - np.exp(-c.girth * max(age, 0.0) / big)))

    def young(self, age: float) -> float:
        """Share of its full size a plant without wood has at ``age``."""
        return float((1.0 - np.exp(-3.0 * max(age, 0.02) / max(self.age, 0.05))) / (1.0 - np.exp(-3.0)))

    def tall(self, age: float) -> float:
        if self.form in LOW:
            return float(self.herb.height * self.young(age))
        c = self.crown
        d = self.trunk(age)
        base = min(1.3, 0.5 * c.height)  # (trunks are measured 1.3 m up; a low bush has no such place)
        return float(min(base, 0.35 * age + 0.1) + (c.height - base) * (1.0 - np.exp(-d / c.height_rate)))

    def grown_size(self, age: float, vigour: float = 1.0, open_: float = 0.0) -> tuple[float, float]:
        """Height and crown radius with this much room: a tree alone puts its growth into its crown (Hasenauer 1997: an
        open-grown tree is about two thirds as tall for its trunk, and half as wide again)."""
        k = open_ * self.crown.room
        return self.tall(age) * vigour * (1.0 - 0.3 * k), self.reach(age) * vigour * (1.0 + 0.45 * k)

    def reach(self, age: float) -> float:
        """Crown radius in a wood, m."""
        if self.form in LOW:
            by_height, by_foot = LOW[self.form]
            return float((by_height * self.herb.height + by_foot * self.herb.spread) * self.young(age))
        return float(self.crown.width * max(self.trunk(age), 0.3) ** self.crown.width_power)


PARTS = {"crown": Crown, "branching": Branching, "wood": Wood, "leaf": Leaf, "flower": Flower, "herb": Herb, "needs": Needs}


def to_dict(s: Species) -> dict:
    return asdict(s)


def from_dict(d: dict) -> Species:
    """A species from its saved numbers. Names it doesn't know are refused, so a typing mistake can't pass."""
    if not isinstance(d, dict):
        raise PlantError("a species is a set of named settings")
    d = dict(d)
    out = {}
    for k, cls in PARTS.items():
        out[k] = _part(cls, d.pop(k, {}) or {}, k)
    known = {f.name for f in fields(Species)}
    extra = set(d) - known
    if extra:
        raise PlantError(f"a species has no setting {sorted(extra)[0]!r}")
    if "tags" in d:
        d["tags"] = tuple(d["tags"])
    s = Species(**d, **out)
    check(s)
    return s


def _part(cls, d: dict, what: str):
    known = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in known:
            raise PlantError(f"{what} has no setting {k!r}")
        default = known[k].default
        if isinstance(default, str):
            ok = isinstance(v, str)
        elif isinstance(default, tuple):
            ok = isinstance(v, (list, tuple)) and len(v) == len(default) and all(_num(x) for x in v)
        else:
            ok = _num(v)
        if not ok:
            raise PlantError(f"{what} {k} can't be {v!r}")
    fix = lambda k, v: tuple(map(float, v)) if isinstance(known[k].default, tuple) else int(round(v)) if isinstance(known[k].default, int) else v  # noqa: E731
    return cls(**{k: fix(k, v) for k, v in d.items()})


def _num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and bool(np.isfinite(v))


def check(s: Species) -> None:
    for value, allowed, what in ((s.form, FORMS, "form"), (s.branching.how, BRANCHING, "branching"), (s.branching.order, LEAF_ORDER, "bud order"),
                                 (s.leaf.order, LEAF_ORDER, "leaf order"), (s.leaf.outline, OUTLINES, "leaf outline"),
                                 (s.leaf.compound, COMPOUND, "leaf kind"), (s.wood.bark, BARKS, "bark"), (s.flower.kind, FLOWERS, "flower"),
                                 (s.flower.fruit, FRUITS, "fruit"),
                                 *((part.glow_by, GLOW_BY, "glow by") for part in (s.wood, s.leaf, s.flower))):  # fmt: skip
        if value not in allowed:
            raise PlantError(f"{what} must be one of {', '.join(allowed)}; got {value!r}")


def changed(s: Species, **parts) -> Species:
    """``s`` with some settings changed: ``changed(oak, leaf={"length": 0.2}, age=90)``."""
    out = {}
    for k, v in parts.items():
        if k in PARTS:
            out[k] = replace(getattr(s, k), **{a: tuple(b) if isinstance(b, list) else b for a, b in v.items()})
        else:
            out[k] = v
    new = replace(s, **out)
    check(new)
    return new


def blended(a: Species, b: Species, t: float) -> Species:
    """A species between two: numbers mix, words come from the nearer one."""
    t = float(np.clip(t, 0.0, 1.0))
    if t in (0.0, 1.0):
        return b if t else a
    near = b if t >= 0.5 else a

    def mix(x, y, n):
        if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y) and all(_num(v) for v in x + y):
            return tuple((1 - t) * p + t * q for p, q in zip(x, y, strict=True))
        if _num(x) and _num(y):
            v = (1 - t) * x + t * y
            return int(round(v)) if isinstance(x, int) and isinstance(y, int) else float(v)
        return n

    out: dict[str, Any] = {}
    for k, cls in PARTS.items():
        p, q, n = getattr(a, k), getattr(b, k), getattr(near, k)
        out[k] = cls(**{f.name: mix(getattr(p, f.name), getattr(q, f.name), getattr(n, f.name)) for f in fields(cls)})
    ra, rb = a.rules, b.rules
    rules = {k: mix(ra.get(k, near.rules.get(k)), rb.get(k, near.rules.get(k)), near.rules.get(k)) for k in near.rules}
    return Species(name=f"{a.name} and {b.name}", form=near.form, age=mix(a.age, b.age, 0), most_age=mix(a.most_age, b.most_age, 0), rules=rules,
                   source="mixed", tags=tuple(sorted(set(a.tags) | set(b.tags))), **out)
