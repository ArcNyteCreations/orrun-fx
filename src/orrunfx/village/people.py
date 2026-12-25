# SPDX-License-Identifier: GPL-3.0-or-later
"""Who lives in a place, and what that makes them build. The rules are a table anyone can change: how many of a building there are, where it
likes to stand, and why it is there (docs/VILLAGES.md "The rules")."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .kit import named_rng
from .style import STYLES, among


@dataclass(frozen=True)
class People:
    """A people's bodies and habits, for doors, ceilings, stairs and beds. Metres."""

    name: str = "own"
    height: float = 1.72
    breadth: float = 0.48
    household: float = 5.0  # how many live in one house
    style: str = "timber and stone"
    apart: float = 1.0  # how much room houses leave each other
    level: float = 1.0  # how much they mind steep ground
    trees: float = 0.5  # how many trees they leave standing

    @property
    def door(self) -> tuple[float, float]:
        """How wide and high their doors are."""
        return round(max(0.62, self.breadth + 0.42), 2), round(self.height * 1.10 + 0.05, 2)

    @property
    def storey(self) -> float:
        return round(self.height * 1.40 + 0.12, 2)

    @property
    def rise(self) -> float:
        """The height of a stair."""
        return 0.108 * self.height

    @property
    def scale(self) -> float:
        """Against a person of 1.72 m, for furniture."""
        return self.height / 1.72


PEOPLES = {p.name: p for p in (
    People("human"),
    People("elf", 1.88, 0.42, 3.5, "elven", 1.6, 0.6, 1.0),
    People("dwarf", 1.34, 0.56, 6.0, "dwarven", 0.6, 0.5, 0.1),
    People("orc", 2.05, 0.66, 8.0, "orcish", 1.3, 0.9, 0.2),
)}  # fmt: skip

SIZES = {"village": (40, 400), "town": (400, 5000), "city": (5000, 40000), "capital": (40000, 200000)}
WORK = ("farming", "herding", "fishing", "mining", "logging", "crafts", "trade", "war", "faith")
LEADERS = ("none", "elder", "lord", "council", "priest")
FAITHS = ("none", "shrine", "temple")


@dataclass(frozen=True)
class Settlement:
    """Who lives here. Every later step reads this."""

    people: str | People = "human"
    size: str = "village"
    count: int = 120
    work: tuple = (("farming", 1.0),)  # (work, share) pairs
    wealth: float = 0.4  # 0 poor, 1 rich
    evenness: float = 0.6  # 0 one rich house and many poor ones, 1 all alike
    leader: str = "elder"
    threat: float = 0.2  # 0 peace, 1 raided every year
    faith: str = "shrine"
    age: float = 0.3  # how long they have been here: 0 founded last year, 1 many centuries
    style: str = ""  # "": what its people build
    seed: int = 1
    variety: float = 0.5  # 0 every house by the same hand, 1 each in its own way

    @property
    def built_in(self) -> str:
        """The name of the style they build in."""
        return self.style if isinstance(self.style, str) and self.style else getattr(self.style, "name", "") or self.folk.style

    @property
    def folk(self) -> People:
        if isinstance(self.people, People):
            return self.people
        if self.people not in PEOPLES:
            raise ValueError(f"there are no people called {self.people!r}: {', '.join(PEOPLES)}, or one of your own")
        return PEOPLES[self.people]

    def share(self, what: str) -> float:
        w = dict(self.work)
        t = sum(max(0.0, x) for x in w.values()) or 1.0
        return max(0.0, w.get(what, 0.0)) / t

    def checked(self) -> Settlement:
        if self.size not in SIZES:
            raise ValueError(f"size is one of {', '.join(SIZES)}, not {self.size!r}")
        for name, lists, v in (("leader", LEADERS, self.leader), ("faith", FAITHS, self.faith)):
            if v not in lists:
                raise ValueError(f"{name} is one of {', '.join(lists)}, not {v!r}")
        bad = [w for w, _ in self.work if w not in WORK]
        if bad:
            raise ValueError(f"no work called {bad[0]!r}: {', '.join(WORK)}")
        if self.count < 1:
            raise ValueError("a place needs at least one person")
        _ = self.folk
        return self


@dataclass(frozen=True)
class Rule:
    """One row of the table. ``many`` is how many there are: ``per`` people to one (0: a fixed ``least``), only where ``when`` holds."""

    kind: str
    why: str
    per: float = 0.0  # people to one of them
    least: int = 0
    most: int = 9999
    when: str = ""  # conditions joined with &: "work:mining>0.1", "wealth>0.5", "threat>0.4", "style=orcish", "leader=lord", "faith=temple", "size>=town", "count>150", "people=orc"
    near: tuple = ()  # (what, weight): centre, road, water, edge, high, flat, wind, field, or a building kind; a negative weight keeps away
    wants: str = ""  # work whose share multiplies how many there are
    room: float = 1.0  # how much ground of its own it has, against a house


_SIZES = list(SIZES)
RULES: tuple[Rule, ...] = (
    Rule("mine", "The seam is here, and everyone lives from it", 300, 1, 6, "work:mining>0.3", (("edge", 0.7), ("high", 0.9), ("road", 0.3)), "mining", 1.2),
    Rule("mine shaft", "Where the seam runs deep they go straight down after it", 45, 1, 14, "work:mining>0.3", (("mine", 0.8), ("edge", 0.6)), "mining"),
    Rule("spoil heap", "Rock without ore has to lie somewhere", 45, 1, 14, "work:mining>0.3", (("mine", 0.9), ("mine shaft", 0.8), ("edge", 0.6)), "mining", 0.6),
    Rule("ore wash", "Broken ore is washed downhill in running water", 160, 1, 8, "work:mining>0.3", (("water", 0.8), ("mine", 0.6)), "mining"),
    Rule("smelter", "Charcoal and ore go in, metal and slag come out; it stinks, so it stands off", 140, 1, 8, "work:mining>0.3", (("ore wash", 0.5), ("road", 0.4), ("centre", -0.2)), "mining"),
    Rule("war fire", "They eat, boast and settle quarrels round the fire", 45, 1, 12, "people=orc & style=orcish", (("centre", 1.2),), room=0.7),
    Rule("trophies", "Whoever comes here is to see first what became of the others", 40, 2, 10, "people=orc & style=orcish & threat>0.15", (("road", 1.0), ("centre", 0.4)), room=0.6),
    Rule("great tree", "The old trees were here first: they build round them", 5, 3, 200, "people=elf & style=elven", (("road", 0.25),), room=0.7),
    Rule("well", "People need water within a short walk of every door", 90, 1, 60, near=(("centre", 1.0), ("flat", 0.3)), room=0.3),
    Rule("shrine", "They keep a small holy place among the houses", 0, 1, 1, "faith=shrine", (("centre", 0.8), ("high", 0.3)), room=0.8),
    Rule("temple", "Faith matters enough to build its largest house", 4000, 1, 8, "faith=temple", (("centre", 1.2), ("high", 0.6)), room=1.6),
    Rule("meeting house", "The elder calls everyone together under one roof", 0, 1, 1, "leader=elder & count>50", (("centre", 1.3),), room=1.2),
    Rule("hall", "A council sits here, and feasts are held here", 0, 1, 1, "leader=council", (("centre", 1.4),), room=1.4),
    Rule("manor", "A lord lives here and takes a share of the harvest", 0, 1, 1, "leader=lord & size<=town", (("high", 0.9), ("centre", 0.3), ("smithy", -0.3)), room=2.2),
    Rule("keep", "A lord of a whole city needs a stronghold", 0, 1, 1, "leader=lord & size>=city", (("high", 1.2), ("centre", 0.6)), room=3.0),
    Rule("market hall", "Trade has a roof over it, next to the open square", 6000, 1, 6, "count>300 | work:trade>0.2", (("centre", 1.5), ("road", 0.5)), room=1.6),
    Rule("tavern", "Travellers and neighbours drink here", 450, 1, 60, "count>100", (("road", 1.0), ("centre", 0.6)), room=1.2),
    Rule("smithy", "Tools, nails and horseshoes; it stands off because sparks set thatch alight", 350, 1, 80, "count>50", (("road", 0.6), ("edge", 0.4), ("centre", -0.2))),
    Rule("bakery", "One oven serves many houses", 500, 1, 80, "count>250", (("centre", 0.5), ("road", 0.5))),
    Rule("mill", "Grain is ground where the wind blows or the water runs", 700, 1, 20, "work:farming>0.2 & count>120", (("high", 1.0), ("wind", 1.0), ("edge", 0.8)), room=1.3),
    Rule("granary", "The harvest is kept dry and safe from mice", 160, 1, 40, "work:farming>0.15", (("edge", 0.2), ("centre", 0.2)), "farming"),
    Rule("barn", "Hay, carts and beasts in winter", 45, 1, 200, "work:farming>0.1 | work:herding>0.1", (("field", 1.0), ("edge", 0.6)), "farming+herding", 1.4),
    Rule("smokehouse", "Fish and meat hang in smoke, near the water and away from the middle", 110, 1, 30, "work:fishing>0.1", (("water", 1.0), ("edge", 0.4)), "fishing", 0.6),
    Rule("storehouse", "Ore, planks or goods wait here for the carts", 130, 1, 60, "work:mining>0.1 | work:logging>0.1 | work:trade>0.15", (("road", 0.9), ("edge", 0.3)), "mining+logging+trade"),
    Rule("workshop", "Weavers, potters and joiners work at home and sell at the door", 60, 1, 400, "work:crafts>0.05 | size>=town", (("road", 0.9), ("centre", 0.4)), "crafts"),
    Rule("barracks", "Fighters sleep, train and keep their arms here", 220, 1, 30, "work:war>0.1 | threat>0.7", (("edge", 0.5), ("road", 0.4)), "war", 1.5),
    Rule("watchtower", "Someone always looks out for raiders", 300, 1, 12, "threat>0.35", (("high", 1.2), ("edge", 1.2)), room=0.5),
    Rule("manor", "Rich families build large, away from the smoke", 9000, 1, 20, "size>=city & wealth>0.3", (("high", 0.7), ("smithy", -0.5)), room=2.0),
)  # fmt: skip


@dataclass
class Need:
    """One building the place will have."""

    kind: str
    why: str
    name: str
    wealth: float = 0.4
    people: int = 0  # who live in it
    near: tuple = ()
    room: float = 1.0
    seed: int = 0
    style: str = ""
    pinned: tuple | None = None  # (x, y, turn in degrees): it stands here whatever else changes
    changes: dict = field(default_factory=dict)  # what a person changed by hand on it
    variety: float = 0.0  # how far it goes its own way in colours, timber and roof

    def to_dict(self) -> dict:
        return asdict(self)


def holds(when: str, s: Settlement) -> bool:
    """Whether a rule's condition holds."""
    if not when.strip():
        return True
    if "|" in when:
        return any(holds(w, s) for w in when.split("|"))
    if "&" in when:
        return all(holds(w, s) for w in when.split("&"))
    for op in (">=", "<=", ">", "<", "="):
        if op in when:
            a, b = (x.strip() for x in when.split(op, 1))
            break
    else:
        raise ValueError(f"can't read the condition {when!r}: write it like threat>0.4")
    if a == "size":
        if b not in _SIZES:
            raise ValueError(f"no size called {b!r}")
        x, y = _SIZES.index(s.size), _SIZES.index(b)
    elif a in ("leader", "faith", "people", "style"):
        got = s.folk.name if a == "people" else s.built_in if a == "style" else getattr(s, a)
        return got == b
    else:
        x = s.share(a[5:]) if a.startswith("work:") else getattr(s, a, None)
        if x is None:
            raise ValueError(f"a condition can't ask about {a!r}")
        y = float(b)
    return {">=": x >= y, "<=": x <= y, ">": x > y, "<": x < y, "=": x == y}[op]


def how_many(r: Rule, s: Settlement) -> int:
    if not holds(r.when, s):
        return 0
    n = r.least if not r.per else s.count / r.per
    if r.per and r.wants:
        n *= sum(s.share(w) for w in r.wants.split("+"))
    return int(min(r.most, max(r.least, math.floor(n + 0.5))))


# What a people who build in their own way have instead of the usual buildings, and why (folk.py makes them)
_TENT = ("hide tent", "Hides on poles: up in an hour, gone in an hour")
_HALL = ("pavilion", "They work and meet under a roof on open arches, among the trees")
_BOWER = ("bower", "A round house of living wood, for those who would rather stay on the ground")
OWN: dict[tuple[str, str], dict[str, tuple[str, str]]] = {
    ("elf", "elven"): {
        "house": ("tree house", "A family lives high in a great tree, where its trunk divides"), "farmhouse": _BOWER, "cottage": _BOWER, "hut": _BOWER, "townhouse": _BOWER, "well": ("spring", "Water rises here, and they built arches over it"),
        "manor": ("elven hall", "The eldest live here and keep the songs"), "keep": ("elven hall", "The eldest live here and keep the songs"), "hall": ("elven hall", "Everyone sits in council under one tall roof"),
        "meeting house": ("elven hall", "The elder calls everyone together under one tall roof"), "workshop": _HALL, "tavern": _HALL, "market hall": _HALL, "bakery": _HALL, "smithy": ("pavilion", "They work silver and steel under open arches"), "storehouse": _BOWER, "granary": _BOWER, "barracks": _BOWER,
        "watchtower": ("tree house", "Someone always looks out from the tree tops"), "shrine": ("great tree", "The oldest tree of all is holy to them"),
    },
    ("orc", "orcish"): {
        **dict.fromkeys(("house", "farmhouse", "cottage", "hut", "townhouse", "longhouse", "barracks", "storehouse", "granary", "workshop", "bakery", "tavern", "market hall"), _TENT), "smithy": ("orc forge", "Blades first, then everything else"),
        **dict.fromkeys(("manor", "hall", "keep", "meeting house"), ("great tent", "The strongest live large, where everybody can see it")), "watchtower": ("lookout", "Someone always looks out, for enemies or for prey"),
        "barn": ("beast pen", "The beasts they ride and eat are kept behind stakes"), **dict.fromkeys(("shrine", "temple"), ("trophies", "Their gods are shown whom they have beaten")),
    },
    ("dwarf", "dwarven"): {
        **dict.fromkeys(("house", "farmhouse", "cottage", "hut"), ("delved house", "A family lives inside the hill, behind a front of cut stone")),
        **dict.fromkeys(("manor", "hall", "keep", "meeting house"), ("mountain hall", "The gate of the halls their fathers cut into the rock")),
    },
}  # fmt: skip


def whose(kind: str) -> str:
    """Which people a kind of building belongs to."""
    return next((folk for (folk, _style), swaps in OWN.items() if any(kind == k for k, _why in swaps.values())), "orc" if kind == "war fire" else "human")


HOMES = ((0.75, "house"), (0.25, "cottage"), (-1.0, "hut"))


def households(s: Settlement) -> list[float]:
    """How rich each household is, richest first: all alike at evenness 1, a few rich and many poor at 0."""
    n = max(1, round(s.count / s.folk.household))
    rng = named_rng(s.seed, "households")
    x = np.sort(rng.random(n))[::-1]
    spread = (1 - s.evenness) * 1.6
    w = s.wealth * np.exp(spread * (np.sqrt(2) * _erfinv(2 * np.clip(x, 0.01, 0.99) - 1)) - 0.5 * spread**2 * (1 - s.evenness))
    return [float(v) for v in np.clip(w, 0.02, 1.0)]


def _erfinv(x):
    a = 0.147
    L = np.log(1 - x * x)
    t = 2 / (math.pi * a) + L / 2
    return np.sign(x) * np.sqrt(np.sqrt(t * t - L / a) - t)


def _shared(s: Settlement) -> float:
    """How well built the buildings everyone uses are."""
    return min(1.0, s.wealth + 0.15)


def _need(s: Settlement, kind, why, name, wealth, people=0, near=(), room=1.0) -> Need:
    """A building with the style and the chance numbers its name gives it."""
    plain = isinstance(s.style, str) or STYLES.get(s.style.name) == s.style  # a style changed by hand is kept to
    variety = s.variety * (0.45, 1.0, 1.0, 1.0)[_SIZES.index(s.size)]  # a village's houses went up together
    style = among(s.built_in, wealth, variety, named_rng(s.seed, name, "style")) if plain else ""
    style = style if plain and style != s.built_in else s.style or s.folk.style
    return Need(kind, why, name, wealth, people, near, room, int(named_rng(s.seed, name).integers(1 << 30)), style, variety=variety)


def kept(s: Settlement, kind: str, name: str) -> Need:
    """One you changed, when the rules no longer ask for it: built as it was."""
    mine = OWN.get((s.folk.name, s.built_in), {})
    shared = {mine.get(r.kind, (r.kind,))[0] for r in RULES}
    return _need(s, kind, "You changed it, so it stays", name, _shared(s) if kind in shared else s.wealth)


def what_they_build(s: Settlement, rules: Iterable[Rule] = RULES) -> list[Need]:
    """Every building of the place and why it is there, the shared ones first."""
    s.checked()
    out: list[Need] = []
    seen: dict[str, int] = {}

    mine = OWN.get((s.folk.name, s.built_in), {})
    crowd = _SIZES.index(s.size)

    def add(kind, why, wealth, people=0, near=(), room=1.0, theirs=True):
        if theirs:
            kind, why = mine.get(kind, (kind, why))
        seen[kind] = seen.get(kind, 0) + 1
        name = f"{kind} {seen[kind]}"
        out.append(_need(s, kind, why, name, wealth, people, near, room))

    for r in rules:
        for _ in range(how_many(r, s)):
            add(r.kind, r.why, _shared(s), 0, r.near, r.room, r in RULES)  # (a rule of your own means the kind it names)
    farm = s.share("farming") + s.share("herding")
    for i, w in enumerate(households(s)):
        farmer = named_rng(s.seed, "farmer", i).random() < farm and crowd < 2
        kind = next(k for t, k in HOMES if w > t)
        if s.folk.name == "orc" and i % 3 == 0:
            kind, why = "longhouse", "A whole clan sleeps under one roof"
        elif crowd and not farmer:
            kind, why = "townhouse", "Room by the street is dear, so they build narrow and high"
        elif farmer:
            kind = "farmhouse" if w > 0.3 else kind
            why = "A family that works the land; the beasts live next door" if kind == "farmhouse" else "A family that works for others"
        else:
            why = {"house": "A family that does well", "cottage": "A family that gets by", "hut": "A poor family, one room and a fire"}[kind]
        near = (("field", 0.6), ("road", 0.4)) if farmer else (("road", 0.9), ("centre", 0.2 + 0.6 * w), ("smithy", -0.15 - 0.3 * w))
        add(kind, why, w, max(1, round(s.folk.household)), near, 1.6 if farmer else 1.0 if not crowd else 0.5)
    return out


def rule_from(d: dict) -> Rule:
    """A row of the table from its plain form."""
    known = set(Rule.__dataclass_fields__)
    bad = [k for k in d if k not in known]
    if bad or "kind" not in d:
        raise ValueError(f"a rule needs a kind and has only {', '.join(sorted(known))}" + (f", not {bad[0]!r}" if bad else ""))
    given: dict = {"why": "", **{k: tuple(tuple(x) for x in v) if k == "near" else v for k, v in d.items()}}
    return Rule(**given)


def changed(s: Settlement, **kw) -> Settlement:
    return replace(s, **kw).checked()
