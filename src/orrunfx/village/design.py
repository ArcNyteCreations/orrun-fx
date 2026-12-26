# SPDX-License-Identifier: GPL-3.0-or-later
"""A building as numbers: its parts (each a plan with storeys and a roof), the holes in its walls, its rooms, stairs and hearths. Made from
who lives in it, how rich they are and how they build; :mod:`build` turns it into shapes. Metres, front towards -y, ground floor at 0."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .folk import FREE, TALL, larger
from .kit import named_rng
from .people import PEOPLES, People
from .roofs import PITCH
from .style import STYLES, Style
from .walls import THICK, Hole


@dataclass
class Storey:
    z: float
    high: float
    kind: str  # its walls
    thick: float
    grow: tuple = (0.0, 0.0, 0.0, 0.0)  # how far each side stands out past the ground plan (front, right, back, left)


@dataclass
class Part:
    """One box or round tower of a building."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    storeys: list[Storey]
    roof: str = "gable"
    cover: str = "thatch"
    pitch: float = 50.0
    along: int = 0  # the side its ridge runs beside (a lean-to: its low side)
    eave: float = 0.5
    verge: float = 0.3
    round_: int = 0  # corners of a round part
    joined: tuple = ()  # sides with no wall, open to the part it leans on
    posts: tuple = ()  # sides that are open between posts
    holes: dict = field(default_factory=dict)  # {(storey, side): [Hole]}
    gable_holes: dict = field(default_factory=dict)  # {side: [Hole]}
    attic: bool = False  # people use the room under the roof
    parapet: float = 0.0
    floors: bool = True

    def corners(self, i: int = 0) -> list[tuple[float, float]]:
        """The outside corners of a storey, walking with the outside on the right."""
        if self.round_:
            cx, cy = 0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)
            n = self.round_
            r = 0.5 * (self.x1 - self.x0) / math.cos(math.pi / n)
            a0 = -math.pi / 2 - math.pi / n
            return [(cx + r * math.cos(a0 + 2 * math.pi * k / n), cy + r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]
        f, r, b, le = self.storeys[i].grow
        return [(self.x0 - le, self.y0 - f), (self.x1 + r, self.y0 - f), (self.x1 + r, self.y1 + b), (self.x0 - le, self.y1 + b)]

    @property
    def eaves(self) -> float:
        s = self.storeys[-1]
        return s.z + s.high

    def inside(self, i: int = 0) -> tuple[float, float, float, float]:
        """The clear room of a storey: x0, y0, x1, y1."""
        t = self.storeys[i].thick
        if self.round_:
            c = 0.5 * (self.x1 - self.x0) - t
            h = c * 0.70
            cx, cy = 0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)
            return cx - h, cy - h, cx + h, cy + h
        f, r, b, le = self.storeys[i].grow
        k = [0.0 if e in self.joined else t for e in range(4)]
        return self.x0 - le + k[3], self.y0 - f + k[0], self.x1 + r - k[1], self.y1 + b - k[2]


@dataclass
class Room:
    use: str
    part: int
    storey: int
    x0: float
    y0: float
    x1: float
    y1: float
    doors: list = field(default_factory=list)  # (x, y, other room or -1 for outside)

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)


@dataclass
class Partition:
    part: int
    storey: int
    a: tuple[float, float]
    b: tuple[float, float]
    holes: list[Hole] = field(default_factory=list)


@dataclass
class Stair:
    """Goes up along +x or -x from (x0 or x1) beside a wall; ``going`` and ``rise`` of one step."""

    part: int
    storey: int
    x0: float
    y0: float
    x1: float
    y1: float
    up: int  # 1: it climbs towards +x, -1: towards -x
    steps: int
    rise: float
    going: float
    ladder: bool = False


CHIMNEYS = ("stack", "hood", "forge", "oven")  # the hearths that send a chimney up through the roof (an open one has a louvre)


@dataclass
class Hearth:
    part: int
    x: float
    y: float
    way: tuple[float, float]  # the way its opening looks
    wide: float
    kind: str = "stack"  # stack, hood, open, forge, oven
    room: int = -1
    lit: bool = True


@dataclass
class Design:
    kind: str
    people: People
    style: Style
    wealth: float
    seed: int
    parts: list[Part] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    partitions: list[Partition] = field(default_factory=list)
    stairs: list[Stair] = field(default_factory=list)
    hearths: list[Hearth] = field(default_factory=list)
    extras: list[tuple] = field(default_factory=list)  # (what, numbers ...): sails, a bell, a well head, a fence ...
    door: tuple = (0.0, 0.0)  # where its front door is, for the path to it
    reach: tuple[float, float, float, float] | None = None  # what it covers, for one with no walls of its own (folk.py)

    def tall(self) -> float:
        """How high it stands: to its eaves, or to its top for one with no walls of its own."""
        if self.kind in TALL:
            return TALL[self.kind] * larger(self.kind, self.people.scale, self.wealth)
        return max((p.eaves for p in self.parts), default=2.0)

    def box(self) -> tuple[float, float, float, float]:
        """What it covers with its eaves."""
        if self.reach is not None:
            return self.reach
        if not self.parts:
            return -1.1, -1.1, 1.1, 1.1
        q = [(p.x0 - g, p.y0 - g, p.x1 + g, p.y1 + g) for p in self.parts for g in [max(p.eave * math.cos(math.radians(p.pitch)) if p.roof != "flat" else 0, p.verge, max(max(s.grow) for s in p.storeys)) + 0.05]]
        return min(a[0] for a in q), min(a[1] for a in q), max(a[2] for a in q), max(a[3] for a in q)


# wide, deep, storeys, rooms of each storey as (use, share), wing (share of the front, storeys), extras
KINDS: dict[str, dict] = {
    "hut": dict(size=(4.6, 3.8), up=1, rooms=(("hall", 1.0),)),
    "cottage": dict(size=(7.2, 4.8), up=1, rooms=(("hall", 0.62), ("bedroom", 0.38)), loft=0.5, shed=0.4),
    "house": dict(size=(8.8, 5.4), up=2, rooms=(("hall", 0.55), ("kitchen", 0.45)), above=(("bedroom", 0.5), ("bedroom", 0.5)), shed=0.4, wing=0.25),
    "townhouse": dict(size=(5.6, 8.6), up=3, rooms=(("shop", 0.5), ("kitchen", 0.5)), above=(("parlour", 0.55), ("bedroom", 0.45)), across=True),
    "farmhouse": dict(size=(11.5, 5.4), up=1, rooms=(("hall", 0.40), ("bedroom", 0.24), ("byre", 0.36)), loft=0.7, shed=0.5),
    "longhouse": dict(size=(17.0, 6.4), up=1, rooms=(("great hall", 0.7), ("store", 0.3)), loft=0.0),
    "hall": dict(size=(14.0, 7.6), up=1, rooms=(("great hall", 0.78), ("parlour", 0.22)), high=1.7, wing=0.6),
    "meeting house": dict(size=(11.0, 6.6), up=1, rooms=(("great hall", 1.0),), high=1.45),
    "manor": dict(size=(15.0, 7.4), up=2, rooms=(("great hall", 0.5), ("parlour", 0.25), ("kitchen", 0.25)), above=(("bedroom", 0.35), ("bedroom", 0.35), ("study", 0.30)), wing=1.0, tower=0.6),
    "keep": dict(size=(13.0, 12.0), up=3, rooms=(("great hall", 0.55), ("kitchen", 0.25), ("store", 0.20)), above=(("bedroom", 0.4), ("study", 0.3), ("armoury", 0.3)), high=1.3, battlements=True, corner_towers=True, walls="ashlar"),
    "shrine": dict(size=(5.4, 7.2), up=1, rooms=(("shrine", 1.0),), high=1.35, across=True, bell=True, steep=8.0),
    "temple": dict(size=(9.0, 18.0), up=1, rooms=(("temple", 1.0),), high=2.6, across=True, tower=1.0, steep=8.0, arches=0.9),
    "market hall": dict(size=(13.0, 7.0), up=2, rooms=(("market", 1.0),), above=(("store", 1.0),), open_=True),
    "tavern": dict(size=(12.0, 6.6), up=2, rooms=(("taproom", 0.66), ("kitchen", 0.34)), above=(("bedroom", 0.34), ("bedroom", 0.33), ("bedroom", 0.33)), wing=0.6, sign=True),
    "smithy": dict(size=(8.4, 5.6), up=1, rooms=(("forge", 0.68), ("store", 0.32)), awning=True, sign=True),
    "bakery": dict(size=(8.6, 6.0), up=2, rooms=(("bakehouse", 0.6), ("shop", 0.4)), above=(("bedroom", 0.5), ("bedroom", 0.5)), sign=True),
    "workshop": dict(size=(7.6, 6.0), up=2, rooms=(("workshop", 0.62), ("shop", 0.38)), above=(("bedroom", 0.5), ("hall", 0.5)), sign=True, awning=True),
    "granary": dict(size=(5.2, 4.2), up=1, rooms=(("granary", 1.0),), raised=0.75, windows=0.0, walls="plank", chimney=False),
    "barn": dict(size=(13.5, 7.2), up=1, rooms=(("barn", 0.68), ("byre", 0.32)), high=1.5, wide_door=2.6, windows=0.4, walls="plank", chimney=False),
    "smokehouse": dict(size=(4.2, 3.8), up=1, rooms=(("smokehouse", 1.0),), high=1.3, windows=0.0, walls="plank"),
    "storehouse": dict(size=(11.0, 6.2), up=1, rooms=(("store", 1.0),), high=1.35, wide_door=2.0, windows=0.4, chimney=False),
    "barracks": dict(size=(15.0, 6.2), up=2, rooms=(("mess", 0.55), ("armoury", 0.45)), above=(("dormitory", 1.0),)),
    "watchtower": dict(size=(4.8, 4.8), up=4, rooms=(("guardroom", 1.0),), above=(("store", 1.0),), battlements=True, windows=0.5, walls="ground", chimney=False),
    "mill": dict(size=(6.8, 6.8), up=3, rooms=(("mill", 1.0),), above=(("store", 1.0),), round_=12, sails=True, windows=0.7, walls="ground", chimney=False),
    "gatehouse": dict(size=(9.5, 5.6), up=2, rooms=(("gate", 1.0),), above=(("guardroom", 1.0),), gate=3.0, battlements=True, walls="ashlar", chimney=False),
    "well": dict(size=(1.7, 1.7), up=0, rooms=()),
    **{k: dict(size=(b[2] - b[0], b[3] - b[1]), up=0, rooms=()) for k, (_make, b, _door, _about) in FREE.items()},
}  # fmt: skip
USES = {"house": ("hut", "cottage", "house", "townhouse", "farmhouse", "longhouse", "manor", "keep")}
OUTSIDE = -1


def design(kind: str, people: People | str = "human", style: Style | str = "", wealth: float = 0.4, seed: int = 1, **change) -> Design:
    """A building of a ``kind`` for its people. ``change``: wide, deep, storeys, roof, cover, pitch, wing (yes/no), shed (yes/no), loft (yes/no),
    chimney (yes/no) set by hand; what is not said follows from the rest."""
    folk = PEOPLES[people] if isinstance(people, str) else people
    if kind not in KINDS:
        raise ValueError(f"there is no building called {kind!r}: {', '.join(KINDS)}")
    st = STYLES[style or folk.style] if isinstance(style, str) else style
    K = KINDS[kind]
    d = Design(kind, folk, st, wealth, seed)
    if kind == "well":
        d.extras.append(("well", 0.62 * max(0.8, folk.scale)))
        d.door = (0.0, -1.4)
        return d
    if kind in FREE:
        if bad := next((w for w in ("wing", "shed", "loft", "chimney") if change.get(w) is True), None):
            raise ValueError(f"a {kind} can't have a {bad}")
        g = larger(kind, folk.scale, wealth)
        _, box, door, _ = FREE[kind]
        x0, y0, x1, y1 = box
        d.reach, d.door = (g * x0, g * y0, g * x1, g * y1), (g * door[0], g * door[1])
        return d
    rng = named_rng(seed, kind, "plan")
    say = lambda name, chance: bool(change[name]) if change.get(name) is not None else rng.random() < chance  # noqa: E731
    f = folk.scale
    grow = (0.86 + 0.36 * wealth) * rng.uniform(0.94, 1.08) * (0.55 + 0.45 * f)
    wide, deep = (float(change.get(n) or s * grow) for n, s in zip(("wide", "deep"), K["size"], strict=True))
    up = int(change.get("storeys") or max(1, K["up"] + (1 if kind == "townhouse" and wealth > 0.75 else 0) - (1 if K["up"] > 1 and wealth < 0.2 and not K.get("battlements") else 0)))
    if st.roof == "flat" and not change.get("storeys"):
        up = min(up, 2) if kind not in ("watchtower", "keep") else up
    ground = st.ground if K.get("walls", "own") in ("own", "ground") else K["walls"] if st.ground not in ("mud", "panel") else st.ground
    upper = ground if K.get("walls") else st.upper
    if kind == "hut" and wealth < 0.12 and st.ground == "rubble":
        ground = upper = "frame"
    battle = bool(K.get("battlements")) and st.ground != "panel"
    n = int(K.get("round_", 0))
    walls = 2 * THICK[ground] * (1.3 if battle or n else 1.0)
    if not change.get("wide"):
        wide = max(wide, walls + 2 * folk.breadth + (2.3 if up > 1 else 1.6))
    if not change.get("deep"):
        deep = max(deep, walls + 2.1)
    if n:
        deep = wide
    if bad := next((w for w in ("wing", "shed", "loft", "chimney") if change.get(w) is True and (n or K.get("gate") or K.get("open_"))), None):
        raise ValueError(f"a {kind} can't have a {bad}")
    high = folk.storey * st.high
    storeys, z = [], float(K.get("raised", 0.0)) * f
    for i in range(up):
        w = ground if i == 0 else upper
        h = high * (float(K.get("high", 1.0)) if i == 0 else 0.94)
        t = THICK[w] * (1.3 if battle or n else 1.0) * (0.8 + 0.2 * f)
        j = st.jetty * i if w == "frame" and st.jetty and not n else 0.0
        side = 0 if not K.get("across") else 0
        storeys.append(Storey(z, h, w, t, tuple(j if e == side else 0.0 for e in range(4))))
        z += h
    cover = str(change.get("cover") or (st.cover if not (kind == "smithy" and st.cover == "thatch") else "slate"))
    if K.get("walls") == "ashlar" and cover == "thatch":
        cover = "slate"
    if kind in ("temple", "manor", "hall") and cover == "thatch" and wealth > 0.5:
        cover = "slate"
    pitch = float(change.get("pitch") or st.pitch or PITCH[cover])
    if cover != st.cover and not change.get("pitch"):
        pitch = PITCH[cover]
    pitch += float(K.get("steep", 0.0)) if st.roof != "flat" and cover != "metal" else 0.0
    roof = str(change.get("roof") or ("flat" if battle else "cone" if n else st.roof))
    if roof == "flat" or battle:
        cover = "board" if cover not in ("metal",) else cover
    main = Part("main", -wide / 2, -deep / 2, wide / 2, deep / 2, storeys, roof, cover, pitch, 1 if K.get("across") else 0, st.eave if roof != "flat" else 0.0, st.verge, n, parapet=(0.55 * f + 0.35 if battle else 0.35) if roof == "flat" else 0.0)
    main.attic = roof in ("gable", "hip") and (K.get("loft") is not None or change.get("loft") is True and not n) and say("loft", float(K.get("loft") or 0.0))
    d.parts.append(main)
    _plan(d, 0, K, rng, folk)
    # the front door
    door_w, door_h = folk.door
    entry = next((r for r in d.rooms if r.storey == 0 and r.use not in ("byre", "store", "kitchen")), d.rooms[0])
    if K.get("gate"):
        gw, gh = K["gate"] * f, storeys[0].high - 0.35
        for side in (0, 2):
            main.holes[(0, side)] = [Hole(wide / 2 - gw / 2, wide / 2 + gw / 2, 0.0, gh, "gap", 0.3 * gw, "gate")]
        d.door = (0.0, main.y0 - 1.2)
    elif K.get("open_"):
        main.posts = (0, 1, 2, 3)
        d.door = (0.0, main.y0 - 1.0)
    else:
        w = float(K.get("wide_door", 0.0)) * (0.8 + 0.2 * f) or door_w * (1.0 + 0.45 * (kind in ("temple", "hall", "keep", "meeting house")) + 0.1 * wealth)
        a = _door_at(d, entry, main, 0, w, rng, 0.5 if kind in ("temple", "shrine", "barn", "storehouse", "watchtower", "mill", "keep") else None)
        hi = min(main.storeys[0].z + (door_h if w < 1.8 else storeys[0].high * 0.80), main.storeys[0].z + storeys[0].high - 0.35)
        arch = min(0.45 * w, 0.25 * door_h) * _arches(st, K, ground)
        side = 0
        L = _side_length(main, side)
        c = a - main.x0 if not n else L / 2
        main.holes.setdefault((0, side), []).append(Hole(c - w / 2, c + w / 2, main.storeys[0].z, hi, "door", arch, "front"))
        x = a if not n else 0.0
        entry.doors.append((x, main.inside(0)[1], OUTSIDE))
        d.door = (x, main.y0)
        byre = next((r for r in d.rooms if r.use == "byre" and r.storey == 0 and r is not entry), None)
        if byre is not None:
            a = _door_at(d, byre, main, 0, door_w * 1.25, rng, 0.5)
            front = main.holes[(0, side)][-1]
            clear = lambda x: x - main.x0 + door_w * 0.62 < front.a - 0.35 or x - main.x0 - door_w * 0.62 > front.b + 0.35  # noqa: E731
            if not clear(a):  # beside the front door, if the byre has a stretch of the front to itself
                lo, hi = byre.x0 + door_w * 0.62 + 0.1, byre.x1 - door_w * 0.62 - 0.1
                a = next((x for x in np.linspace(lo, hi, 25) if clear(x)), None) if hi > lo else None
        if byre is not None and a is not None:
            main.holes[(0, 0)].append(Hole(a - main.x0 - door_w * 0.62, a - main.x0 + door_w * 0.62, main.storeys[0].z, main.storeys[0].z + door_h, "door", 0.0, "byre"))
            byre.doors.append((a, main.inside(0)[1], OUTSIDE))
    _add_parts(d, K, rng, say, st, folk, wealth, change)
    _hearths(d, K, rng, st, wealth, change)
    _windows(d, K, rng, st, folk)
    for what in ("bell", "sails", "sign", "awning"):
        if K.get(what):
            d.extras.append((what,))
    return d


def unmet(d: Design, change: dict) -> list[str]:
    """What was asked for by hand and found no room (a wing behind a stair, a loft under a flat roof)."""
    names = {p.name for p in d.parts}
    has = {"wing": "wing" in names, "shed": "shed" in names, "loft": any(p.attic for p in d.parts), "chimney": bool(d.hearths)}
    return [k for k, v in has.items() if change.get(k) is True and not v]


def _arches(st, K, wall) -> float:
    a = max(st.arches, float(K.get("arches", 0.0)))
    return a if wall in ("rubble", "ashlar", "brick", "mud") else 0.0


def _side_length(p: Part, side: int, i: int = 0) -> float:
    c = p.corners(i)
    return math.dist(c[side], c[(side + 1) % len(c)])


def _door_at(d: Design, r: Room, p: Part, side: int, w: float, rng, middle=None) -> float:
    """Where along x a door goes into a room from the front."""
    lo, hi = r.x0 + w / 2 + 0.15, r.x1 - w / 2 - 0.15
    if hi <= lo:
        return 0.5 * (r.x0 + r.x1)
    return lo + (hi - lo) * (middle if middle is not None else rng.uniform(0.25, 0.75))


# -- rooms -----------------------------------------------------------------------------------------------------------------------
WALL = 0.13  # between rooms


def _plan(d: Design, n: int, K: dict, rng, folk: People) -> None:
    """The rooms of a part on every storey, the stairs between them and the doors."""
    p = d.parts[n]
    levels = len(p.storeys) + (1 if p.attic else 0)
    stair = None
    if levels > 1:
        stair = _stairs(d, n, folk, levels)
    for i in range(levels):
        box = p.inside(min(i, len(p.storeys) - 1))
        if i == len(p.storeys):  # under the roof, as far as one can stand
            low = 0.45 * folk.height / math.tan(math.radians(p.pitch))
            t = p.storeys[-1].thick
            x0, y0, x1, y1 = box
            box = (x0, max(y0, y0 - t + low), x1, min(y1, y1 + t - low)) if p.along % 2 == 0 else (max(x0, x0 - t + low), y0, min(x1, x1 + t - low), y1)
            want = (("loft", 1.0),)
        else:
            want = K["rooms"] if i == 0 else K.get("above", (("bedroom", 1.0),))
        if p.round_:
            want = want[:1]
        first = len(d.rooms)
        _split(d, n, i, box, list(want), stair, folk)
        _connect(d, first, n, i, stair, folk, rng)


def _stairs(d: Design, n: int, folk: People, levels: int):
    """One flight above another, along the back wall; steep ladders where a stair won't fit."""
    p = d.parts[n]
    boxes = [p.inside(min(i, len(p.storeys) - 1)) for i in range(levels)]
    x0, y0, x1, y1 = max(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), min(b[3] for b in boxes)
    w = max(0.62, folk.breadth + 0.32) if min(x1 - x0, y1 - y0) > 3.2 else max(0.55, folk.breadth + 0.12)
    clear = folk.breadth + 0.35
    out = None
    for i in range(levels - 1):
        rise = p.storeys[i].high
        steps = max(3, math.ceil(rise / folk.rise))
        going = 0.142 * folk.height
        attic = i == len(p.storeys) - 1
        ladder = attic or steps * going > (x1 - x0) - 2 * clear or steps * going > 0.62 * (x1 - x0) and (y1 - y0) < 3.4
        if ladder:
            steps = max(3, math.ceil(rise / (1.35 * folk.rise)))
            going = min(0.62 * going, ((x1 - x0) - 2 * clear) / steps)
        run = steps * going
        top = p.storeys[-1].z + p.storeys[-1].high if attic else 0
        yb = y1
        if attic and p.along % 2 == 0:  # where one can stand under the roof
            yb = min(y1, 0.5 * (y0 + y1) + 0.5 * w + 0.15)
        del top
        a = x0 + clear if out is None or attic else out[0]
        s = Stair(n, i, a, yb - w, a + run, yb, 1, steps, rise / steps, going, ladder)
        d.stairs.append(s)
        r = (s.x0 - clear, s.y0, s.x1 + clear, s.y1)
        out = r if out is None else (min(out[0], r[0]), min(out[1], r[1]), max(out[2], r[2]), max(out[3], r[3]))
        out = (out[0] + 0.0, *out[1:])
        if i == 0:
            hold = s.x0
        out = (hold, out[1], max(out[2], s.x1 + clear), out[3])
    first = d.stairs[-(levels - 1)]
    return first.x0 - clear, min(s.y0 for s in d.stairs if s.part == n), max(s.x1 for s in d.stairs if s.part == n) + clear, y1


def _split(d: Design, n: int, i: int, box, want: list, stair, folk: People) -> None:
    """A storey cut into the rooms it wants, never across the stairs."""
    x0, y0, x1, y1 = box
    least = max(1.7, 1.25 * folk.height)

    def go(b, w):
        if len(w) == 1:
            d.rooms.append(Room(w[0][0], n, i, *b))
            return
        half = 1 if len(w) < 4 else len(w) // 2
        a = sum(q[1] for q in w[:half]) / sum(q[1] for q in w)
        for ax in (0, 1) if b[2] - b[0] >= b[3] - b[1] else (1, 0):
            lo, hi = b[ax], b[ax + 2]
            c = lo + (hi - lo) * a
            bad = []
            if stair is not None and stair[1 - ax] < b[3 - ax] and stair[3 - ax] > b[1 - ax]:
                bad = [(stair[ax] - WALL, stair[ax + 2] + WALL)]
            for s, e in bad:
                if s < c < e:
                    c = s if c - s < e - c and s - lo > least else e
            if c - lo < least or hi - c < least:
                continue
            l1, l2 = list(b), list(b)
            l1[ax + 2], l2[ax] = c - WALL / 2, c + WALL / 2
            q = ((c, b[1]), (c, b[3])) if ax == 0 else ((b[0], c), (b[2], c))
            d.partitions.append(Partition(n, i, *q))
            go(tuple(l1), w[:half])
            go(tuple(l2), w[half:])
            return
        d.rooms.append(Room(w[0][0], n, i, *b))

    go((x0, y0, x1, y1), want)


def _connect(d: Design, first: int, n: int, i: int, stair, folk: People, rng) -> None:
    """Doors between rooms, so that one can walk to all of them."""
    rooms = d.rooms[first:]
    w = folk.door[0] * 0.92
    z = d.parts[n].storeys[i].z if i < len(d.parts[n].storeys) else d.parts[n].eaves
    done, left = [0], list(range(1, len(rooms)))
    while left:
        best = None
        for a in done:
            for b in left:
                A, B = rooms[a], rooms[b]
                for ax in (0, 1):
                    q0, q1 = ("x0", "x1") if ax == 0 else ("y0", "y1")
                    r0, r1 = ("y0", "y1") if ax == 0 else ("x0", "x1")
                    for P, Q in ((A, B), (B, A)):
                        if abs(getattr(P, q1) + WALL - getattr(Q, q0)) < 0.02:
                            lo, hi = max(getattr(P, r0), getattr(Q, r0)) + 0.12, min(getattr(P, r1), getattr(Q, r1)) - 0.12
                            if stair is not None and ax == 0:  # not into the side of the stairs
                                c = getattr(P, q1) + WALL / 2
                                if stair[0] - 0.3 < c < stair[2] + 0.3:
                                    hi = min(hi, stair[1] - 0.05)
                            if hi - lo > w and (best is None or hi - lo > best[0]):
                                best = (hi - lo, a, b, ax, getattr(P, q1) + WALL / 2, lo, hi)
        if best is None:
            break
        _, a, b, ax, c, lo, hi = best
        m = lo + w / 2 + (hi - lo - w) * rng.uniform(0.0, 0.35)
        for q in d.partitions:
            if q.part == n and q.storey == i and abs(q.a[ax] - c) < 0.03 and abs(q.b[ax] - c) < 0.03 and min(q.a[1 - ax], q.b[1 - ax]) - 0.05 < m < max(q.a[1 - ax], q.b[1 - ax]) + 0.05:
                s = abs(m - q.a[1 - ax])
                q.holes.append(Hole(s - w / 2, s + w / 2, z, z + folk.door[1] * 0.97, "door", 0.0, f"{first + a}-{first + b}"))
                break
        at = (c, m) if ax == 0 else (m, c)
        rooms[a].doors.append((*at, first + b))
        rooms[b].doors.append((*at, first + a))
        done.append(b)
        left.remove(b)


# -- wings, sheds and towers -----------------------------------------------------------------------------------------------------
def _join(d: Design, room: Room, other: Room, at, side: int, main: Part, w: float, folk: People) -> None:
    """A door through the main part's outside wall into something built against it."""
    c = main.corners(0)
    a, b = np.array(c[side]), np.array(c[(side + 1) % 4])
    u = (b - a) / np.linalg.norm(b - a)
    s = float((np.array(at) - a) @ u)
    z = main.storeys[0].z
    main.holes.setdefault((0, side), []).append(Hole(s - w / 2, s + w / 2, z, z + folk.door[1], "door", 0.0, "through"))
    i, j = d.rooms.index(room), d.rooms.index(other)
    room.doors.append((*at, j))
    other.doors.append((*at, i))


def _add_parts(d: Design, K: dict, rng, say, st: Style, folk: People, wealth: float, change: dict) -> None:
    main = d.parts[0]
    f = folk.scale
    if main.round_ or K.get("gate"):
        return
    main_pitch = main.pitch
    if K.get("corner_towers"):
        r = 1.9 * (0.6 + 0.4 * f)
        for x, y in ((main.x0, main.y0), (main.x1, main.y0), (main.x1, main.y1), (main.x0, main.y1)):
            sts = [Storey(s.z, s.high, s.kind, 0.7) for s in main.storeys]
            sts.append(Storey(main.eaves, folk.storey, main.storeys[-1].kind, 0.7))
            d.parts.append(Part(f"tower {len(d.parts)}", x - r, y - r, x + r, y + r, sts, "cone", "slate" if st.cover != "tile" else "tile", 58.0, 0, 0.3, 0.0, 10, floors=False))
    if (K.get("wing") or change.get("wing") is True and not K.get("open_")) and say("wing", float(K.get("wing") or 0.0) * (0.4 + wealth)):
        # across the back at one end, its ridge no higher than the main one's
        deep = (main.y1 - main.y0) * rng.uniform(0.62, 0.80)
        long_ = rng.uniform(3.4, 5.2) * (0.6 + 0.4 * f)
        left = rng.random() < 0.5
        back = [r for r in d.rooms if r.part == 0 and r.storey == 0 and r.y1 > main.inside(0)[3] - 0.1]
        stair = [s for s in d.stairs if s.part == 0]
        room = (min if left else max)(back, key=lambda r: r.x0)
        x0 = main.x0 if left else main.x1 - deep
        use = {"manor": "study", "tavern": "store", "hall": "kitchen"}.get(d.kind, "bedroom")
        ups = main.storeys if d.kind == "manor" else main.storeys[:1]
        if d.kind == "hall":
            ups = [Storey(0.0, folk.storey * st.high, main.storeys[0].kind, main.storeys[0].thick)]
        w = Part("wing", x0, main.y1, x0 + deep, main.y1 + long_, [Storey(s.z, s.high, s.kind, s.thick) for s in ups], main.roof, main.cover, main_pitch, 1, main.eave, main.verge, joined=(0,), parapet=main.parapet)
        lo, hi = max(room.x0, w.inside(0)[0]) + 0.5, min(room.x1, w.inside(0)[2]) - 0.5
        for s in stair:
            if s.x0 - 0.7 < hi and s.x1 + 0.3 > lo:  # not behind the stairs
                if s.x0 - 0.7 - lo > hi - s.x1 - 0.3:
                    hi = s.x0 - 0.7
                else:
                    lo = s.x1 + 0.3
        if hi - lo > 0.1:
            d.parts.append(w)
            n = len(d.parts) - 1
            for i in range(len(w.storeys)):
                b = w.inside(i)
                r = Room(use if i == 0 else "bedroom", n, i, b[0], b[1], b[2], b[3])
                d.rooms.append(r)
                if i == 0:
                    _join(d, room, r, (0.5 * (lo + hi), main.y1), 2, main, folk.door[0], folk)
                else:
                    up = [q for q in d.rooms if q.part == 0 and q.storey == i and q.x0 < 0.5 * (lo + hi) < q.x1]
                    if up:
                        at = (0.5 * (lo + hi), main.y1)
                        s = main.x1 - at[0]
                        main.holes.setdefault((i, 2), []).append(Hole(s - folk.door[0] / 2, s + folk.door[0] / 2, main.storeys[i].z, main.storeys[i].z + folk.door[1], "door", 0.0, "through"))
                        up[0].doors.append((*at, d.rooms.index(r)))
                        r.doors.append((*at, d.rooms.index(up[0])))
    if K.get("tower") and say("tower", float(K["tower"]) * (0.3 + wealth)):
        s = 3.2 * (0.5 + 0.5 * f)
        n = len(main.storeys) + (2 if d.kind == "temple" else 1)
        h = main.eaves / len(main.storeys)
        sts = [Storey(i * h, h, main.storeys[0].kind, main.storeys[0].thick) for i in range(n)]
        if d.kind == "temple":
            d.parts.append(Part("tower", -s / 2 - 0.3, main.y1 - 0.1, s / 2 + 0.3, main.y1 + s + 0.5, sts, "pyramid", main.cover, 62.0, 0, 0.35, 0.0, floors=False))
        else:
            d.parts.append(Part("tower", main.x1 - 0.1, main.y0 + 0.4, main.x1 + s, main.y0 + 0.5 + s, sts, "pyramid" if st.roof != "flat" else "flat", main.cover, 58.0, 0, 0.35, 0.0, floors=False, parapet=0.4))
    if (K.get("shed") or change.get("shed") is True and not K.get("open_")) and say("shed", float(K.get("shed") or 0.0)) and st.ground != "panel":
        # a lean-to for wood at one end, open in front
        h = min(main.storeys[0].high * 0.80, 2.05 * f)
        deep = min(main.y1 - main.y0 - 0.8, 3.0)
        flat = st.roof == "flat"
        long_ = rng.uniform(1.7, 2.4)
        y0 = main.y0 + 0.35
        t = Part("shed", main.x1, y0, main.x1 + long_, y0 + deep, [Storey(0.0, h, "plank", 0.12)], "flat" if flat else "leanto", "slate" if main.cover == "thatch" else main.cover, 26.0, 1, 0.3, 0.12, joined=(3,), posts=(0,), floors=False)
        rise = 0.0 if flat else long_ * math.tan(math.radians(26.0))
        if h + rise < main.storeys[0].high + main.storeys[0].z - 0.1 or main.roof == "gable":
            d.parts.append(t)
            d.extras.append(("firewood", t.x0 + 0.15, y0 + deep - 0.95, t.x1 - 0.1, y0 + deep - 0.15, h * 0.62))


# -- hearths ---------------------------------------------------------------------------------------------------------------------
WARM = ("hall", "kitchen", "great hall", "taproom", "parlour", "forge", "bakehouse", "mess", "smokehouse", "guardroom")


def _hearths(d: Design, K: dict, rng, st: Style, wealth: float, change: dict) -> None:
    main = d.parts[0]
    want = change.get("chimney") is True
    if change.get("chimney") is False or not want and (st.chimney == "none" or K.get("chimney") is False):
        return
    kind = "stack" if want and st.chimney in ("none", "vent") else st.chimney
    if kind == "stack" and wealth < 0.18 and change.get("chimney") is not True:
        kind = "open"
    warm = [i for i, r in enumerate(d.rooms) if r.storey == 0 and r.part == 0 and r.use in WARM]
    if not warm and want and not main.round_ and not main.posts:  # by hand: in the largest room
        warm = [max((i for i, r in enumerate(d.rooms) if r.storey == 0 and r.part == 0), key=lambda i: d.rooms[i].area)]
    if not warm:
        return
    f = d.people.scale
    b = main.inside(0)
    most = 2 if wealth > 0.45 and len(warm) > 1 else 1
    for i in sorted(warm, key=lambda i: WARM.index(d.rooms[i].use) if d.rooms[i].use in WARM else 99)[:most]:
        r = d.rooms[i]
        what = {"forge": "forge", "bakehouse": "oven"}.get(r.use, kind)
        if what in ("open", "vent") or main.roof == "flat" and what not in ("forge", "oven"):
            d.hearths.append(Hearth(0, 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1) - 0.15, (0.0, -1.0), 0.9 * f, "open", i))
            continue
        wide = {"great hall": 1.7, "forge": 1.5, "oven": 1.6}.get(r.use, 1.25) * (0.6 + 0.4 * f)
        spots = []
        if abs(r.x1 - b[2]) < 0.05:
            spots.append((r.x1, 0.5 * (r.y0 + r.y1), (-1.0, 0.0)))
        if abs(r.x0 - b[0]) < 0.05:
            spots.append((r.x0, 0.5 * (r.y0 + r.y1), (1.0, 0.0)))
        spots.append((0.5 * (r.x0 + r.x1), r.y1, (0.0, -1.0)))
        for x, y, way in spots:
            u = (abs(way[1]), abs(way[0]))
            box = (x - u[0] * wide * 0.75 + min(0, way[0]) * 1.0, y - u[1] * wide * 0.75 + min(0, way[1]) * 1.0, x + u[0] * wide * 0.75 + max(0, way[0]) * 1.0, y + u[1] * wide * 0.75 + max(0, way[1]) * 1.0)
            hit = any(s.part == 0 and s.x0 - 0.6 < box[2] and s.x1 + 0.6 > box[0] and s.y0 - 0.3 < box[3] and s.y1 + 0.3 > box[1] for s in d.stairs)
            hit |= any(box[0] - 0.4 < q[0] < box[2] + 0.4 and box[1] - 0.4 < q[1] < box[3] + 0.4 for q in r.doors)
            for o in d.rooms:  # what is above it must not be cut in two by it
                if o.part == 0 and o.storey > 0:
                    hit |= any(box[0] - 0.3 < q[0] < box[2] + 0.3 and box[1] - 0.3 < q[1] < box[3] + 0.3 for q in o.doors)
            if not hit:
                d.hearths.append(Hearth(0, x, y, way, wide, what, i))
                break


# -- windows ---------------------------------------------------------------------------------------------------------------------
def _windows(d: Design, K: dict, rng, st: Style, folk: People) -> None:
    much = st.windows * float(K.get("windows", 1.0)) * (0.65 + 0.7 * d.wealth)
    f = folk.scale
    for n, p in enumerate(d.parts):
        if p.name == "shed":
            continue
        for i, s in enumerate(p.storeys):
            if s.high < 1.5:
                continue
            c = p.corners(i)
            for side in range(len(c)):
                if side in p.joined or (i == 0 and side in p.posts):
                    continue
                r = named_rng(d.seed, d.kind, "windows", n, i, side)
                L = math.dist(c[side], c[(side + 1) % len(c)])
                slit = st.window == "slit" or (K.get("battlements") and i < 2) or p.round_ and p.name != "main"
                w = (0.24 if slit else 0.62 + 0.42 * d.wealth) * (0.7 + 0.3 * f)
                if st.window == "leaded" and not slit:
                    w *= 1.2
                step = (2.9 if side % 2 == 0 or p.round_ else 3.4) / max(much, 0.05)
                m = max(0, math.floor((L - 0.9) / step + r.uniform(0.15, 0.85)))
                if p.round_:
                    m = int((side + 2 * i) % 3 == 0 and much > 0)
                tall = K.get("high", 1.0) > 2
                lo = s.z + folk.height * (0.55 if i else 0.58) + (0.6 if tall else 0.0)
                hi = min(s.z + s.high - 0.36, lo + (1.0 if not tall else 2.6) * (0.55 + 0.45 * f) * (0.75 + 0.25 * d.wealth) * (1.15 if slit else 1.0))
                if hi - lo < 0.35:
                    continue
                holes = p.holes.setdefault((i, side), [])
                bad = [(h.a - 0.55, h.b + 0.55) for h in holes]
                bad += _behind(d, n, i, c[side], c[(side + 1) % len(c)])
                wall = s.kind
                arch = 0.42 * w * _arches(st, K, wall)
                for j in range(m):
                    a = L * (j + 0.5) / m + r.normal(0, 0.10)
                    a = min(max(a, 0.55 + w / 2), L - 0.55 - w / 2)
                    for shift in (0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9):
                        x = a + shift
                        if 0.5 + w / 2 <= x <= L - 0.5 - w / 2 and not any(x + w / 2 > q0 and x - w / 2 < q1 for q0, q1 in bad):
                            holes.append(Hole(x - w / 2, x + w / 2, lo, hi, "window", arch, f"window {i}{side}{j}"))
                            bad.append((x - w / 2 - 0.7, x + w / 2 + 0.7))
                            break
        if p.roof == "gable" and p.attic:  # light for the loft
            for side in ((1, 3) if p.along % 2 == 0 else (0, 2)):
                c = p.corners(len(p.storeys) - 1)
                L = math.dist(c[side], c[(side + 1) % 4])
                x = L / 2
                if any(h.kind in CHIMNEYS and h.part == n and (h.way[0] < 0 if side == 1 else h.way[0] > 0 if side == 3 else False) for h in d.hearths):
                    x += 0.95 * f
                w = 0.5 * f
                z = p.eaves + 0.55 * f
                if (min(x, L - x) - w / 2) * math.tan(math.radians(p.pitch)) > z + 0.7 * f - p.eaves + 0.25:
                    p.gable_holes[side] = [Hole(x - w / 2, x + w / 2, z, z + 0.62 * f, "window", 0.0, f"loft {side}")]


def _behind(d: Design, n: int, i: int, a, b) -> list[tuple[float, float]]:
    """Stretches of a wall with something against them: another part, a chimney, a partition's end, the stairs."""
    a, b = np.array(a), np.array(b)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    out = np.array([u[1], -u[0]])
    bad = []

    def span(box, near):
        """How much of the wall a box covers that comes within ``near`` (outside, inside) of it."""
        q = np.array([(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]) - a
        s, o = q @ u, q @ out
        if o.max() > -near[1] and o.min() < near[0] and s.max() > 0 and s.min() < L:
            bad.append((float(s.min()) - 0.12, float(s.max()) + 0.12))

    top = d.parts[n].storeys[i].z + 0.6 * d.parts[n].storeys[i].high
    for m, p in enumerate(d.parts):
        if m != n and p.eaves > top - 1.0:
            span((p.x0 - 0.35, p.y0 - 0.35, p.x1 + 0.35, p.y1 + 0.35), (0.5, -0.02))
    for h in d.hearths:
        if h.part == n and h.kind != "open":
            k = 0.75 * h.wide
            span((h.x - k, h.y - k, h.x + k, h.y + k), (0.8, 0.85))
    for q in d.partitions:
        if q.part == n and q.storey == i:
            span((min(q.a[0], q.b[0]) - 0.1, min(q.a[1], q.b[1]) - 0.1, max(q.a[0], q.b[0]) + 0.1, max(q.a[1], q.b[1]) + 0.1), (0.5, 0.75))
    for s in d.stairs:
        if s.part == n and s.storey == i:
            span((s.x0 + 0.3, s.y0, s.x1 + 0.3, s.y1), (0.5, 0.75))
    return bad


def reachable(d: Design) -> set[int]:
    """The rooms one can walk to from outside, through doors and up stairs."""
    seen = {i for i, r in enumerate(d.rooms) if any(q[2] == OUTSIDE for q in r.doors)}
    if d.parts and (d.parts[0].posts or any(h.kind == "gap" for v in d.parts[0].holes.values() for h in v)):
        seen |= {i for i, r in enumerate(d.rooms) if r.part == 0 and r.storey == 0}
    todo = list(seen)
    while todo:
        i = todo.pop()
        r = d.rooms[i]
        nxt = [q[2] for q in r.doors if q[2] >= 0]
        for s in d.stairs:
            foot, head = (s.x0 if s.up > 0 else s.x1), (s.x1 if s.up > 0 else s.x0)
            y = 0.5 * (s.y0 + s.y1)
            lo = next((j for j, q in enumerate(d.rooms) if q.part == s.part and q.storey == s.storey and q.x0 <= foot <= q.x1 and q.y0 <= y <= q.y1), None)
            hi = next((j for j, q in enumerate(d.rooms) if q.part == s.part and q.storey == s.storey + 1 and q.x0 <= head <= q.x1 and q.y0 <= y <= q.y1), None)
            if i in (lo, hi):
                nxt += [q for q in (lo, hi) if q is not None]
        for j in nxt:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return seen
