# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes for plants, the climate they live in, and the signs of life round them (docs/PLANTS.md).

A ``plant`` wire carries a recipe: a species (numbers only), its age and seed, and what was cut from it. Nothing is grown
until Generate Plant or a scatter of plants asks. A ``climate`` wire carries areas of climate and the time of year."""

from __future__ import annotations

import inspect
import re
import zlib
from dataclasses import dataclass, fields, replace

import numpy as np

from .. import climate as C
from ..plants import rules as R
from ..plants import signs as SG
from ..plants import species as SP
from ..plants.communities import COMMUNITIES, community
from ..plants.drawn import limb
from ..plants.grow import Around
from ..plants.motion import ONE
from ..plants.plant import State, plant, summer
from ..plants.presets import preset, presets
from ..plants.shape import LEVELS, NEEDLES, geometry, most_leaves
from ..plants.skeleton import Skeleton
from ..plants.species import PARTS, PlantError, Species
from ..plants.stand import Mix, Now, grown, lay
from ..scatter import Layer, Skin
from . import instances as I
from .geometry import Geometry
from .nodegraph import Bundle, GraphError, Socket
from .scatter_nodes import (BEFORE, GROUND, HAND, MAPS, RULES, OwnMap, Below, box_of, box_param, flag, from_json, ground_of, maps_of, num, pick,
                            placed_of, rules_in, said, text, vec, whole)  # fmt: skip
from .value_geo_nodes import GEO, geo_node

PLANT = Socket("plant", "plant")
PLANTS = Socket("plants", "plant", multi=True)
CLIMATE = Socket("climate", "climate")
FIELD = Socket("trunk", "field")
PART_LABEL = {"crown": "Crown", "branching": "Branching", "wood": "Wood and bark", "leaf": "Leaf", "flower": "Flower and fruit", "herb": "Low plant", "needs": "Needs", "rules": "Rules"}


# -- every setting of a plant, by name --------------------------------------------------------------------------------
@dataclass(frozen=True)
class Setting:
    path: str  # leaf.length, crown.shape.2, rules.length.1
    default: object
    help: str = ""
    choices: tuple = ()


CHOICES = {"wood.glow_by": SP.GLOW_BY, "leaf.glow_by": SP.GLOW_BY, "flower.glow_by": SP.GLOW_BY,
           "branching.how": SP.BRANCHING, "branching.order": SP.LEAF_ORDER, "leaf.order": SP.LEAF_ORDER, "leaf.outline": SP.OUTLINES, "leaf.compound": SP.COMPOUND,
           "wood.bark": SP.BARKS, "flower.kind": SP.FLOWERS, "herb.head": SP.HEADS, "flower.fruit": SP.FRUITS, "rules.shape": R.SHAPES, "rules.side_shape": R.SHAPES}  # fmt: skip


def _notes(cls) -> dict[str, str]:
    """What the comment beside each field says."""
    out = {}
    for line in inspect.getsource(cls).splitlines():
        m = re.match(r"    (\w+): [^#]+# (.+)", line)
        if m:
            out[m[1]] = m[2]
    return out


def _all_settings() -> dict[str, Setting]:
    out = {}
    for part, cls in {**PARTS, "rules": R.Rules}.items():
        notes = _notes(cls)
        for f in fields(cls):
            base = cls()
            v, k = getattr(base, f.name), f"{part}.{f.name}"
            if isinstance(v, tuple) and len(v) != 3:
                for i, x in enumerate(v):
                    out[f"{k}.{i + 1}"] = Setting(f"{k}.{i + 1}", x, notes.get(f.name, ""))
            else:
                out[k] = Setting(k, v, notes.get(f.name, ""), tuple(CHOICES.get(k, ())))
    for k in ("rules.height", "rules.length.2"):  # the crown's height and width say these
        del out[k]
    return out


SETTINGS = _all_settings()


def read_setting(s: Species, path: str):
    part, name, *i = path.split(".")
    v = getattr(R.rules_from(s.rules) if part == "rules" else getattr(s, part), name)
    return v[int(i[0]) - 1] if i else v


def write_setting(s: Species, path: str, v) -> Species:
    if path not in SETTINGS:
        raise PlantError(f"a plant has no setting {path!r}")
    part, name, *i = path.split(".")
    if (lim := SP.LIMITS.get(f"{part}.{name}")) and not lim[0] <= float(v) <= lim[1]:
        raise PlantError(f"{path} is {lim[0]:g} to {lim[1]:g}; got {float(v):g}")
    if (c := SETTINGS[path].choices) and v not in c:
        raise PlantError(f"{path} is one of {', '.join(c)}; got {v!r}")
    if i:
        old = list(read_setting(s, f"{part}.{name}"))
        old[int(i[0]) - 1] = v
        v = tuple(old)
    was = getattr({**PARTS, "rules": R.Rules}[part](), name)
    if isinstance(was, bool):
        v = bool(v)
    elif isinstance(was, int) and not isinstance(v, str):
        v = int(round(float(v)))  # ty: ignore[invalid-argument-type]
    if part == "rules":
        new = {**s.rules, name: v}
        R.rules_from(new)
        return replace(s, rules=new)
    return SP.changed(s, **{part: {name: v}})


@dataclass(frozen=True)
class Recipe:
    """A plant that hasn't been grown yet."""

    species: Species
    age: float
    seed: int = 1
    vigour: float = 1.0
    open_: float = 0.2
    state: State | None = None  # None: full summer
    cuts: tuple = ()  # ((x, y, z, radius), ...): balls cut out of it
    below: float = 0.0  # animals have eaten everything lower than this, m
    above: float = 0.0  # topped at this height; 0: not
    path: tuple = ()  # what a vine climbs along
    limbs: tuple = ()  # branches drawn by hand (drawn.Limb)
    instead: bool = False  # they are all its wood

    def around(self) -> Around | None:
        if not self.cuts and self.below <= 0 and self.above <= 0 and not self.limbs:
            return None
        cuts = np.asarray(self.cuts, float).reshape(-1, 4)

        def kept(P, after=0):
            on = np.ones(len(P), bool)
            for x, y, z, r in cuts[after:]:
                on &= np.linalg.norm(P - [x, y, z], axis=1) > r
            return on & (P[:, 2] < self.above) if self.above > 0 else on

        return Around(prune=kept if len(cuts) or self.above > 0 else None, eaten=self.below, limbs=self.limbs, instead=self.instead, left=kept)

    def grow(self, level="near"):
        L = LEVELS[level] if isinstance(level, str) else level
        along = np.asarray(self.path, float).reshape(-1, 3) if self.path else None
        return plant(self.species, self.age, self.seed, self.state, L.detail, L.budget, self.vigour, self.open_, self.around(), along)


def need_plant(ctx, G, name="plant") -> Recipe:
    p = G.get(name)
    if not isinstance(p, Recipe):
        raise GraphError(f"node {ctx.node_id!r}: wire a Plant into {name!r}")
    return p


# -- making a plant --------------------------------------------------------------------------------------------------
@geo_node("plant", "Plant", options={"species": pick("Species", presets(), "oak"), "age": num("Age", 0.0, 0.0, 10_000.0, (0.0, 200.0), "yr", "0: a grown one of its kind", 1.0, 2),
          "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000), "Another seed, another plant of the same kind"), "vigour": num("Vigor", 1.0, 0.05, 1.5, (0.3, 1.2), help="Size for its age: poor ground gives small trees"),
          "alone": num("Free Space", 0.2, 0.0, 1.0, (0.0, 1.0), help="0 grew in a dense wood: tall and narrow; 1 alone in the open: wide and low"),
          "settings": text("Custom Settings", "", 'Any setting that differs from the species, as JSON: {"leaf.length": 0.2} (the Plant panel writes them)', 200_000)},
          geos=(), outs=(PLANT,), category="plants", cls="geometry", wanted=False, summary="{species}, {age}")  # fmt: skip
def _plant(G, S, p, ctx):
    """A plant to start from. Every number that makes it an oak or a fern can be changed, here or with Edit Plant."""

    def make():
        s = preset(p["species"])
        for k, v in from_json(p["settings"], "the plant's own settings", {}).items():
            s = write_setting(s, k, tuple(v) if isinstance(v, list) else v)
        return Recipe(s, p["age"] or s.age, p["seed"], p["vigour"], p["alone"])

    return said(ctx, make)


@geo_node("plant_change", "Edit Plant", options={"setting": pick("Setting", SETTINGS, "leaf.length", "Which of its numbers. A last number is the level of branch or the place in a list"),
          "how": pick("Mode", ("set to", "times", "plus"), "times"), "value": num("Value", 1.0, -1e6, 1e6, (0.0, 2.0), dec=4), "colour": vec("Color", (0.1, 0.2, 0.05), help="For settings that are colors", soft=(0.0, 1.0), lo=0.0),
          "word": text("Word", "", "For settings that are a choice, such as leaf.outline", 60)},
          geos=(PLANT,), outs=(PLANT,), category="plants", cls="geometry", summary="{setting} {how} {value}")  # fmt: skip
def _change(G, S, p, ctx):
    """Changes one setting of a plant. The value can be animated or come from an expression, and nodes can follow each other."""

    def make():
        r = need_plant(ctx, G)
        k = SETTINGS[p["setting"]]
        old = read_setting(r.species, k.path)
        if isinstance(old, str):
            if k.choices and p["word"].strip() not in k.choices:
                raise PlantError(f"{k.path} is one of {', '.join(k.choices)}")
            v = p["word"].strip()
        elif isinstance(old, tuple):
            v = tuple(np.asarray(p["colour"], float) if p["how"] == "set to" else np.asarray(old) * p["value"] if p["how"] == "times" else np.asarray(old) + p["value"])
        else:
            v = {"set to": p["value"], "times": old * p["value"], "plus": old + p["value"]}[p["how"]]
        return replace(r, species=write_setting(r.species, k.path, v))

    return said(ctx, make)


@geo_node("plant_blend", "Blend Plants", options={"mix": num("Blending Mode", 0.5, 0.0, 1.0, (0.0, 1.0), help="0 the first plant, 1 the second"), "name": text("Name", "", "What the new kind is called", 60)},
          geos=(Socket("a", "plant"), Socket("b", "plant")), outs=(PLANT,), category="plants", cls="geometry", summary="{mix} of the way from one to the other")  # fmt: skip
def _blend(G, S, p, ctx):
    """A species between two others: every number is mixed; choices such as the bark's kind come from the nearer one."""
    a, b = need_plant(ctx, G, "a"), need_plant(ctx, G, "b")
    return said(ctx, lambda: replace(a, species=blend(a.species, b.species, p["mix"], p["name"].strip()), age=a.age * (b.age / a.age) ** p["mix"]))


def blend(a: Species, b: Species, t: float, name: str = "") -> Species:
    near = a if t < 0.5 else b
    out = {}
    for part in PARTS:
        x, y, n = getattr(a, part), getattr(b, part), getattr(near, part)
        kw = {}
        for f in fields(type(x)):
            u, v = getattr(x, f.name), getattr(y, f.name)
            if isinstance(u, str) or isinstance(u, bool):
                kw[f.name] = getattr(n, f.name)
            elif isinstance(u, tuple):
                kw[f.name] = tuple(float(i + (j - i) * t) for i, j in zip(u, v, strict=True))
            else:
                w = u + (v - u) * t
                kw[f.name] = int(round(w)) if isinstance(u, int) and isinstance(v, int) else float(w)
        out[part] = type(x)(**kw)
    ra, rb = R.rules_from(a.rules), R.rules_from(b.rules)
    both = a.branching.how == b.branching.how == "rules"
    rules = dict(near.rules)
    if both:
        for f in fields(R.Rules):
            u, v = getattr(ra, f.name), getattr(rb, f.name)
            if isinstance(u, (str, bool)):
                rules[f.name] = u if t < 0.5 else v
            elif isinstance(u, tuple):
                rules[f.name] = tuple(float(i + (j - i) * t) for i, j in zip(u, v, strict=True))
            else:
                w = u + (v - u) * t
                rules[f.name] = int(round(w)) if isinstance(u, int) else float(w)
    s = replace(near, name=name or f"{a.name} and {b.name}", latin="", measured="", source="", age=a.age * (b.age / a.age) ** t, most_age=a.most_age * (b.most_age / a.most_age) ** t, rules=rules, **out)
    SP.check(s)
    return s


@geo_node("plant_trim", "Trim Plant", options={"cuts": text("Cuts", "", "Balls cut out of it, as JSON [[x, y, z, radius], ...] in the plant's own meters (the Trim brush writes them)", 2_000_000),
          "below": num("Browse Height", 0.0, 0.0, 100.0, (0.0, 3.0), "m", "A browse line: leaves and twigs lower than this are gone"), "above": num("Max Height", 0.0, 0.0, 1000.0, (0.0, 30.0), "m", "0: not topped")},
          geos=(PLANT,), outs=(PLANT,), category="plants", cls="geometry", summary="Trimmed")  # fmt: skip
def _trim(G, S, p, ctx):
    """Cuts branches away by hand, at a browse line or at the top. A plant that competes for light fills the gap."""

    def make():
        r = need_plant(ctx, G)
        cuts = from_json(p["cuts"], "the cuts", [])
        if any(len(c) != 4 for c in cuts):
            raise PlantError("each cut is [x, y, z, radius]")
        return replace(r, cuts=r.cuts + tuple(tuple(map(float, c)) for c in cuts), below=max(r.below, p["below"]), above=min((v for v in (r.above, p["above"]) if v > 0), default=0.0))

    return said(ctx, make)


@geo_node("plant_branches", "Draw Branches", options={"lines": text("Lines", "", "Branches as JSON [[[x, y, z], ...], ...] in the plant's own meters, each from the wood out (the Branch brush writes them)", 2_000_000),
          "shoots": num("Side Shoots", 1.0, 0.0, 1.0, (0.0, 1.0), help="0 bare, 1 as many as the species would have"),
          "only": flag("Only Drawn Branches", False, "On: the plant has no other wood, and the first line is its trunk")},
          geos=(PLANT, Socket("curves", "geometry")), outs=(PLANT,), category="plants", cls="geometry", wanted=False, summary="Branches by hand")  # fmt: skip
def _branches(G, S, p, ctx):
    """Adds branches where you draw them: by hand, or along curves from any node. They start at the nearest wood, get the
    species' thickness and side shoots, and leaves grow on them. A Trim Plant wired before it doesn't cut them; one after does."""

    def make():
        r = need_plant(ctx, G)
        if r.species.form != "tree":
            raise PlantError(f"{r.species.name} has no branches; draw them on a tree or a shrub")
        lines = list(from_json(p["lines"], "the lines", []))
        g = G.get("curves")
        if g is not None:
            from .scatter_nodes import curves_of

            lines += [np.asarray(c, float) for c in curves_of(I.real(g))]
        if len(r.limbs) + len(lines) > 2000:
            raise PlantError("a plant takes at most 2,000 drawn branches")
        new = tuple(limb(q, p["shoots"], len(r.cuts)) for q in lines)
        return replace(r, limbs=r.limbs + new, instead=r.instead or bool(p["only"] and new))

    return said(ctx, make)


@geo_node("plant_season", "Plant Season", options={"by": pick("From", ("climate", "hand"), "climate", "climate: from the climate and the date wired in; hand: from the numbers below"),
          "place": vec("Place", (0.0, 0.0, 0.0), "m", "Where it stands, for a climate with areas", (-1000.0, 1000.0)),
          **{k: num(label, d, 0.0, 1.0, (0.0, 1.0), help=h) for k, label, d, h in (("open", "Leaf Opening", 1.0, ""), ("left", "Leaves Remaining", 1.0, ""), ("turned", "Turned", 0.0, "Autumn color"),
          ("flower", "Flowering", 0.0, ""), ("fruit", "Fruiting", 0.0, ""), ("dry", "Dryness", 0.0, ""), ("health", "Health", 1.0, ""))}},
          geos=(PLANT, CLIMATE), outs=(PLANT,), category="plants", cls="geometry", summary="Season from {by}")  # fmt: skip
def _season(G, S, p, ctx):
    """What time of year it is for the plant: buds, blossom, leaf, fruit, autumn colour, bare twigs."""

    def make():
        r = need_plant(ctx, G)
        if p["by"] == "hand":
            return replace(r, state=State(**{k: float(p[k]) for k in ("open", "left", "turned", "flower", "fruit", "dry", "health")}))
        w = weather_in(G)
        h = C.here(list(w.areas), [p["place"][0]], [p["place"][1]], [p["place"][2]], maps=w.map)
        fit = float(C.fits(r.species, h)[0])
        s = {k: float(v[0]) for k, v in C.season(r.species, h, w.when, w.year).items()}
        return replace(r, state=State(**s, health=min(p["health"], max(0.15, min(1.0, 0.45 + 0.7 * fit)))), vigour=r.vigour * float(C.vigour(fit)))

    return said(ctx, make)


@geo_node("grow_plant", "Generate Plant", options={"level": pick("Detail", LEVELS, "near", "close: every leaf finely made; near; middle; far"), "trunk": flag("Trunk as Field Model", True, "Thick wood comes out of 'trunk' with real bark in its shape; the geometry has the rest"),
          "cell": num("Trunk Detail", 0.008, 0.001, 1.0, (0.003, 0.05), "m", "Size of the trunk's bricks' cells", 0.001, 4), "leaves": whole("Max Leaves", 0, 0, 2_000_000, (0, 100_000), "0: what the detail level has. Fewer leaves are larger ones, with the same area in all"),
          "sides": whole("Sides of Twigs", 0, 0, 64, (0, 16), "0: what the detail level has"),
          "full": pick("Full Leaves", ("in finals", "always", "never"), "in finals", "All its leaves at their true size, where Detail is close or near and Leaves at most is 0")},
          geos=(PLANT,), outs=(GEO, FIELD, Socket("wood", "geometry")), category="plants", cls="geometry", copies=True, summary="{level}")  # fmt: skip
def _grow(G, S, p, ctx):
    """Grows the plant: its leaves, flowers and thin wood as geometry with looks, its trunk and limbs as a field model with real
    bark, and its wood as plain curves for your own nodes."""

    def make():
        r = need_plant(ctx, G)
        L = LEVELS[p["level"]]
        every = p["level"] in ("close", "near") and (p["full"] == "always" or p["full"] == "in finals" and bool(ctx.final))
        L = replace(L, budget=p["leaves"] or (max(L.budget, most_leaves(r.species)) if every else L.budget), sides=p["sides"] or L.sides)
        P = r.grow(L)
        field, thinner = None, np.inf
        if p["trunk"] and P.wood is not None and len(P.wood) and r.species.form in ("tree", "palm"):
            field, thinner = trunk_field(ctx.node_id, r, P.wood, p["cell"])
        g = geometry(P, L, thinner)
        if g.count("point"):  # its parts belong together: wind bends them as one
            g.set_attrib("point", ONE, np.full(g.count("point"), zlib.crc32(ctx.node_id.encode()) | 1), type="int")
        return g, field, wood_curves(P.wood)

    return said(ctx, make)


def trunk_field(node: str, r: Recipe, sk: Skeleton, cell: float):
    """The thick wood as a field model, and the radius under which wood is left to the mesh."""
    import hashlib

    from ..fields.core.recipe import EXTERNALS

    from ..fields.model import FieldModel
    from ..plants.wood import bake
    from .import_nodes import StoreShape

    thinnest = 2.2 * cell
    if float(sk.R.max()) < 1.5 * thinnest:
        return None, np.inf
    key = hashlib.sha1(repr((r, cell)).encode() + sk.P.tobytes() + sk.R.tobytes()).hexdigest()[:20]
    shape = EXTERNALS.get("import-plant-" + key)
    if shape is None:
        st, thinnest = bake(r.species, sk, cell, r.seed, thinnest)
        shape = StoreShape(st, "plant-" + key).register()
    return FieldModel({node: {"kind": "external", "ref": shape.ref}}, node), thinnest


def wood_curves(sk: Skeleton | None) -> Geometry:
    """Branches as open curves with ``radius``, ``order`` (0 the trunk) and ``born`` (0 sprout .. 1 now)."""
    if sk is None or len(sk) < 2:
        return Geometry()
    kid = np.full(len(sk), -1)
    j = np.flatnonzero((sk.parent >= 0) & sk.main)
    kid[sk.parent[j]] = j
    P, polys, at = [], [], 0
    for s in np.flatnonzero((sk.parent < 0) | ~sk.main):
        line = [sk.parent[s]] if sk.parent[s] >= 0 else []
        i = s
        while i >= 0:
            line.append(i)
            i = kid[i]
        if len(line) > 1:
            P.append(line)
            polys.append(np.arange(at, at + len(line)))
            at += len(line)
    if not P:
        return Geometry()
    i = np.concatenate(P)
    g = Geometry.from_polys(sk.P[i], polys, closed=False)
    for name, v in (("radius", sk.R), ("born", sk.born)):
        g.set_attrib("point", name, v[i], type="float")
    g.set_attrib("point", "order", sk.order[i], type="int")
    return g


@geo_node("plant_vine", "Vine on Path", geos=(PLANT, Socket("path", "geometry")), outs=(PLANT,), category="plants", cls="geometry", summary="Climbs along a curve")
def _vine(G, S, p, ctx):
    """Lets a vine climb along a curve: up a trunk, over a wall, along a rope."""
    r, g = need_plant(ctx, G), G.get("path")
    if r.species.form != "vine":
        raise GraphError(f"node {ctx.node_id!r}: {r.species.name} doesn't climb; use ivy, liana or a plant whose form is a vine")
    from .scatter_nodes import curves_of

    lines = curves_of(I.real(g)) if g is not None else []
    if not lines:
        raise GraphError(f"node {ctx.node_id!r}: wire a curve into 'path'")
    return replace(r, path=tuple(map(float, max(lines, key=len).ravel())))


# -- climate ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Weather:
    """Areas of climate and the time of year."""

    areas: tuple
    when: float = 0.5
    year: C.Year = C.EARTH
    maps: tuple = ()  # OwnMaps the areas use

    def map(self, name, x, y):
        return maps_of(self.maps)(name, x, y)


def weather_in(G) -> Weather:
    w = G.get("climate")
    return w if isinstance(w, Weather) else Weather(({"climate": "temperate"},), 0.5)


_CLIMATE = {"kind": pick("Climate", C.KINDS, "temperate"), "own": flag("Custom Values", help="Use the numbers below in place of the kind's"), "warm": num("Mean Temperature", 10.0, -80.0, 80.0, (-20.0, 35.0), "°C", step=0.5, dec=1),
            "swing": num("Summer Offset", 9.0, 0.0, 80.0, (0.0, 25.0), "°C", step=0.5, dec=1), "wet": num("Moisture", 0.6, 0.0, 1.0, (0.0, 1.0), help="0 desert, 1 swamp"), "wet_swing": num("Summer Moisture Offset", 0.0, -1.0, 1.0, (-0.5, 0.5), help="Below 0: dry summers"),
            "latitude": num("Latitude", 50.0, -90.0, 90.0, (-90.0, 90.0), "°", "Day length; below 0 the seasons are turned round", 1.0, 1)}  # fmt: skip


def _numbers(p) -> dict:
    out = {"kind": p["kind"]}
    if p["own"]:
        out |= {k: p[k] for k in ("warm", "swing", "wet", "wet_swing", "latitude")}
    return out


@geo_node("climate", "Climate", options={**_CLIMATE, "by_height": num("Altitude Cooling", 6.5, 0.0, 100.0, (0.0, 12.0), "°C/km", "0: height makes no difference", 0.5, 1), "ground": num("Reference Height", 0.0, -20_000.0, 20_000.0, (0.0, 3000.0), "m", step=10.0, dec=0),
          "by_sun": num("Sun Exposure", 0.0, 0.0, 30.0, (0.0, 5.0), "°C", step=0.1, dec=1), "month": whole("Month", 7, 1, 12, (1, 12)), "day": num("Day", 1.0, 1.0, 31.0, (1.0, 31.0), step=1.0, dec=1),
          "year_days": num("Days in a Year", 365.25, 1.0, 1e5, (100.0, 1000.0), help="For other worlds", step=1.0), "tilt": num("Axial Tilt", 23.44, 0.0, 90.0, (0.0, 45.0), "°", "0: no seasons in day length", 0.5)},
          geos=(), outs=(CLIMATE,), category="plants", cls="terrain", wanted=False, summary="{kind}, day {day} of month {month}")  # fmt: skip
def _climate(G, S, p, ctx):
    """What it is like here, as plain data, and the date. Plants, snow and dry grass follow it; nothing is simulated. Animate the
    month and day to run through a year."""
    c = _numbers(p) | {"by_height": p["by_height"] / 1000.0, "ground": p["ground"], "by_sun": p["by_sun"]}
    before = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    when = (sum(before[: p["month"] - 1]) + p["day"] - 1) / 365.25 % 1.0
    return said(ctx, lambda: Weather(({"climate": C.climate(c)},), when, C.Year(p["year_days"], p["tilt"])))


@geo_node("climate_area", "Climate Area", options={**_CLIMATE, "shape": pick("Shape", ("circle", "outline", "map"), "circle", "map: wherever your own map is strong"), "at": vec("Center", (0.0, 0.0, 0.0), "m", "x, y", (-1000.0, 1000.0)),
          "size": num("Radius", 100.0, 0.0, 1e6, (1.0, 5000.0), "m", step=1.0, dec=1), "outline": text("Outline", "", '"x y; x y; x y" in meters', 400_000), "soft": num("Falloff", 50.0, 0.0, 1e6, (0.0, 1000.0), "m", "Over this much one climate becomes the other", 1.0, 1)},
          geos=(CLIMATE, Socket("map", "own_map")), outs=(CLIMATE,), category="plants", cls="terrain", summary="{kind} in a {shape}")  # fmt: skip
def _climate_area(G, S, p, ctx):
    """Another climate in a part of the land. Areas blend into each other at their edges."""

    def make():
        w = weather_in(G)
        first = w.areas[0]["climate"]
        a = {"climate": replace(C.climate(_numbers(p)), by_height=first.by_height, by_sun=first.by_sun, ground=first.ground), "soft": p["soft"]}
        maps = w.maps
        if p["shape"] == "circle":
            a |= {"at": tuple(p["at"][:2]), "size": p["size"]}
        elif p["shape"] == "outline":
            from .scatter_nodes import _points

            a["points"] = tuple(tuple(q[:2]) for q in _points(p["outline"]))
            if len(a["points"]) < 3:
                raise PlantError("an outline needs three points or more: 'x y; x y; x y'")
        else:
            m = G.get("map")
            if not isinstance(m, OwnMap):
                raise PlantError("wire your map in to use it as the area")
            a["map"], maps = m.name, (*maps, m)
        return replace(w, areas=(*w.areas, a), maps=maps)

    return said(ctx, make)


@geo_node("climate_ground", "Climate to Attributes", geos=(GEO, CLIMATE), category="plants", copies=True, summary="snow, dry, warm and wet on every point")
def _climate_ground(G, S, p, ctx):
    """Writes the climate of the day on every point: ``snow`` (0..1), ``dry`` (0..1, how brown the grass is), ``warm`` (°C now) and
    ``wet`` (0..1), so the ground's look can follow the same seasons as the plants."""
    g, w = G["geometry"].copy(), weather_in(G)
    if not g.count("point"):
        return g
    from .value_use import normals

    P = np.asarray(g.P, float)
    N = normals(g, "point") if g.count("prim") else None
    h = said(ctx, lambda: C.here(list(w.areas), P[:, 0], P[:, 1], P[:, 2], N, maps=w.map))
    for k, v in (("snow", C.snow(h, w.when, w.year)), ("dry", C.dryness(h, w.when, w.year)), ("warm", C.warmth(h.warm, h.swing, h.latitude, w.when, w.year)), ("wet", C.moisture(h, w.when, w.year))):
        g.set_attrib("point", k, v, type="float")
    return g


# -- many plants ------------------------------------------------------------------------------------------------------
def now_of(ctx, w: Weather, by_camera: bool, fine: float, leaves: str = "never") -> Now:
    eye = tuple(ctx.view["eye"]) if by_camera and ctx.view else None
    return Now(list(w.areas), w.when, w.year, eye, fine, w.map, whole=leaves == "always" or leaves == "in finals" and bool(ctx.final))


_MANY = {"by_camera": flag("Level of Detail", True, "Plants far from the render camera are made more simply"), "fine": num("Detail", 1.0, 0.05, 20.0, (0.25, 4.0), help="Above 1, more detail further away"),
         "leaves": pick("Full Leaves Up Close", ("in finals", "always", "never"), "in finals", "Trees near the render camera have all their leaves; else fewer, larger ones stand for them"), **box_param()}


@geo_node("grow_plants", "Scatter Plants", options={"name": text("Layer Name", "trees", "", 60), "shares": text("Weights", "", "How many of each plant, in the order they are wired: 3, 1. Empty: all the same"),
          "per_ha": num("Plants per Hectare", 300.0, 0.0, 1e9, (0.0, 5000.0), help="A grown wood has 200 to 1,200 trees; shrubs, 1,000 to 10,000", step=10.0, dec=1), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)),
          "patch": num("Patch Area", 0.0, 0.0, 100.0, (0.0, 4.0), "m", "For grass and other low plants: squares this wide are laid side by side; 0: every plant by itself"), "tufts": num("Plants per m² in Patches", 22.0, 0.0, 10_000.0, (1.0, 200.0), step=1.0, dec=1),
          "seen_to": num("Small Plant Distance", 0.0, 0.0, 1e6, (0.0, 1000.0), "m", "Fades them out by this distance from the camera; 0: never", 1.0, 0), "smallest": num("Scale Min", 0.45, 0.02, 10.0, (0.05, 1.0), help="Share of a grown one's size"), "largest": num("Scale Max", 1.0, 0.02, 10.0, (0.05, 1.5)),
          "room": num("Avoid Overlap", 0.5, 0.0, 10.0, (0.0, 1.5), help="1: crowns just touch"), "patches": num("Species Patches", 20.0, 0.0, 1e5, (0.0, 200.0), "m", "The same species grows together in patches this large"), "clump": num("Clumps", 0.0, 0.0, 1.0, (0.0, 1.0)), "clump_size": num("Clump Size", 15.0, 0.01, 1e5, (1.0, 100.0), "m"),
          "lean": num("Lean", 2.0, 0.0, 90.0, (0.0, 20.0), "°"), "seeds": whole("Shape Variants", 3, 1, 1000, (1, 12), "How many different plants of the same age and kind"), "ages": whole("Age Variants", 3, 1, 100, (1, 8)), "spread": num("Season Variation", 7.0, 0.0, 100.0, (0.0, 20.0), "days"),
          **_MANY, "by_hand": (HAND, "")},
          geos=(PLANTS, *GROUND, CLIMATE, RULES, MAPS, BEFORE), category="plants", copies=True, wanted=False, summary="{name}: {per_ha} a hectare")  # fmt: skip
def _grow_plants(G, S, p, ctx):
    """Scatters plants where the climate lets them live. Each has its own size, health and time of year; those that look alike
    share a shape, so a forest stays light. Rules and earlier layers work as in Scatter Objects."""

    def make():
        ps = [r for r in G["plants"] or [] if isinstance(r, Recipe)]
        if not ps:
            raise PlantError("wire one plant or more into 'plants'")
        if any(r.cuts or r.limbs or r.below > 0 or r.above > 0 for r in ps):
            raise PlantError("trimmed plants and drawn branches are one plant's own: grow it with Generate Plant and wire that into Scatter Objects")
        w = [float(v) for v in p["shares"].replace(",", " ").split()] or [1.0] * len(ps)
        where, near, own = rules_in(G["rules"])
        L = Layer(p["name"].strip() or "plants", p["per_ha"] * 1e-4, seed=p["seed"], weights=tuple(w), where=where, near=near, room=p["room"], patches=p["patches"], clump=p["clump"], clump_size=p["clump_size"],
                  lean=p["lean"], by_hand=from_json(p["by_hand"], "the hand edits", {}))  # fmt: skip
        m = Mix(L.name, tuple(replace(r.species, age=r.age) for r in ps), L, p["seeds"], p["ages"], (min(p["smallest"], p["largest"]), max(p["smallest"], p["largest"])), 0.0, float(np.mean([r.open_ for r in ps])),
                p["patch"], p["tufts"], p["seen_to"], p["spread"])  # fmt: skip
        return _stand(G, ctx, p, [m], own)

    return said(ctx, make)


def _stand(G, ctx, p, mixes, own=()):
    w = weather_in(G)
    maps = maps_of([*(G["maps"] or []), *own, *w.maps])
    ground, now = ground_of(G, "surface", box_of(p, G), maps=maps), replace(now_of(ctx, w, p["by_camera"], p["fine"], p["leaves"]), maps=maps)
    down, out = placed_of(G["before"]), []
    for m in mixes:
        d = lay(ground, m, now, down)
        down.append(d)
        out.append(grown(d, m, now))
    out = [g for g in out if g.count("point")]
    return Geometry.merge(out) if len(out) > 1 else out[0] if out else Geometry()


@geo_node("plant_community", "Plant Community", options={"kind": pick("Community", COMMUNITIES, "broadleaf forest"), "density": num("Density", 1.0, 0.0, 100.0, (0.0, 2.0), help="1: as it is found in nature"), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)),
          "layers": text("Layers", "", "Only these of its layers, such as: trees, grass. Empty: all", 400), "grass_to": num("Small Plant Distance", 140.0, 0.0, 1e6, (0.0, 1000.0), "m", "Distance from the camera by which grass has faded out; 0: never", 1.0, 0), **_MANY, "by_hand": (HAND, "")},
          geos=(*GROUND, CLIMATE, RULES, MAPS, BEFORE), category="plants", copies=True, wanted=False, summary="{kind}")  # fmt: skip
def _community(G, S, p, ctx):
    """A whole plant community at once: trees, young trees, shrubs, the forest floor and grass, laid in that order. For your own
    mix, use Scatter Plants."""

    def make():
        want = [x.strip() for x in p["layers"].split(",") if x.strip()]
        ms = community(p["kind"])
        if want and (bad := set(want) - {m.name for m in ms}):
            raise PlantError(f"{p['kind']} has no layer {', '.join(sorted(bad))}; it has {', '.join(m.name for m in ms)}")
        where, near, own = rules_in(G["rules"])
        hand = from_json(p["by_hand"], "the hand edits", {})  # erase: for every layer; the rest under each layer's name
        out = []
        for k, m in enumerate(ms):
            if want and m.name not in want:
                continue
            mine = hand.get(m.name) or {}
            mine = {**mine, "erase": [*(hand.get("erase") or []), *(mine.get("erase") or [])]}
            L = replace(m.layer, density=m.layer.density * p["density"], seed=p["seed"] + 1000 * k, by_hand=mine, where=(*m.layer.where, *where), near=(*m.layer.near, *near))
            out.append(replace(m, layer=L, tufts=m.tufts * p["density"], seen_to=p["grass_to"] if m.seen_to else 0.0))
        return _stand(G, ctx, p, out, own)

    return said(ctx, make)


# -- signs of life and age -------------------------------------------------------------------------------------------
def _joined(pieces) -> Geometry:
    from ..plants.shape import _geo

    gs = [_geo(q) for q in pieces if len(q.T)]
    return Geometry.merge(gs) if len(gs) > 1 else gs[0] if gs else Geometry()


@geo_node("dead_wood", "Dead Wood", options={"kind": pick("Type", ("fallen tree", "stump", "standing dead tree", "broken branch"), "fallen tree"), "how": pick("Fall Type", SG.HOWS, "uprooted", "uprooted with its roots, snapped off in a storm, or cut"),
          "by": pick("Age Mode", ("stage", "years"), "stage"), "stage": whole("Decay Stage", 1, 1, 5, (1, 5), "1 just down, 2 twigs gone, 3 bark coming off and moss, 4 soft and sinking, 5 a mossy bank"), "years": num("Years Dead", 5.0, 0.0, 10_000.0, (0.0, 100.0), "yr", step=1.0, dec=1),
          "warm": num("Mean Temperature", 10.0, -40.0, 50.0, (-10.0, 30.0), "°C", "Wood rots faster where it is warm"), "break_at": num("Break Height", 0.0, 0.0, 200.0, (0.0, 10.0), "m", "Height of the break or cut; 0: by chance"), "hung": num("Leans", 0.0, 0.0, 80.0, (0.0, 60.0), "°", "It hangs in its neighbours instead of lying flat"),
          "top": num("Broken Top", 0.0, 0.0, 0.95, (0.0, 0.9), help="Of a standing dead tree"), "charred": num("Charred", 0.0, 0.0, 1.0, (0.0, 1.0)), "branch": num("Branch Radius", 0.03, 0.002, 1.0, (0.01, 0.15), "m", dec=3),
          "grown_over": flag("Overgrown", True, "Bracket fungus, moss and young trees, as its stage has them")},
          geos=(PLANT,), outs=(GEO,), category="plants", cls="geometry", copies=True, summary="{kind}, stage {stage}")  # fmt: skip
def _dead(G, S, p, ctx):
    """Fallen trees fresh or old, stumps, dead trees still standing and branches on the ground, from any plant with wood. It lies
    along x from its foot."""

    def make():
        r = need_plant(ctx, G)
        s = r.species
        if s.form != "tree":
            raise PlantError(f"{s.name} has no wood to fall")
        stage = p["stage"] if p["by"] == "stage" else SG.stage_of(p["years"], p["warm"], s.trunk(r.age) / 100)
        grows = {}
        if p["kind"] == "fallen tree":
            leaves = 4000 if not ctx.final else 8000 if s.leaf.outline in NEEDLES else most_leaves(s)  # (needles: shoots of them)
            f = SG.fallen(s, r.age, r.seed, stage, p["how"], p["break_at"], p["hung"], r.vigour, leaves)
            pieces, grows = f.pieces, f.grows
        elif p["kind"] == "stump":
            f = SG.stump(s, r.age, r.seed, stage, "cut" if p["how"] == "cut" else "snapped", p["break_at"])
            pieces, grows = f.pieces, f.grows
        elif p["kind"] == "standing dead tree":
            pieces = SG.snag(s, r.age, r.seed, stage, p["top"], p["charred"], r.vigour)
        else:
            pieces = SG.limb(s, r.age, r.seed, stage, p["branch"])
        g = _joined(pieces)
        return on_it(g, grows, r.seed) if p["grown_over"] and grows else g

    return said(ctx, make)


def on_it(g: Geometry, grows: dict, seed: int) -> Geometry:
    """What grows on dead wood, as copies beside it."""
    from ..plants.shape import made
    from ..scatter.rules import _spin

    kinds = {"bracket fungus": ("bracket fungus", 1.0), "moss": ("moss", 1.0), "sapling": ("spruce", 0.0)}
    out = [g]
    for name, (P, N) in grows.items():
        if not len(P):
            continue
        s = preset(kinds[name][0])
        young = name == "sapling"
        refs = [made(s, 4.0 if young else s.age, 5 * seed + k, summer(s), "near" if young else "middle", open_=float(young)) for k in range(3)]
        rng = np.random.default_rng([seed, len(P), 17])
        n = len(P)
        up = np.array([0.0, 0.0, 1.0])
        if name == "bracket fungus":  # shelves stand out level from the side they grow on
            x = N * [1, 1, 0]
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
            A = np.stack([x, np.cross(np.tile(up, (n, 1)), x), np.tile(up, (n, 1))], 2)
        else:
            z = N * kinds[name][1] + up * (1 - kinds[name][1])
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
            x = np.cross([0.0, 1.0, 0.0], z)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
            A = _spin(z, rng.uniform(0, 6.283, n)) @ np.stack([x, np.cross(z, x), z], 2)
        out.append(I.make(Geometry.from_points(P), refs, rng.integers(0, 3, n), A * (rng.uniform(0.25, 0.9, n) if name == "sapling" else rng.uniform(0.6, 1.3, n))[:, None, None]))
    return Geometry.merge(out) if len(out) > 1 else g


@geo_node("life_sign", "Animal Signs", options={"kind": pick("Type", ("leaf litter", "burrow", "nest", "footprint"), "leaf litter"), "size": num("Size", 0.0, 0.0, 100.0, (0.0, 2.0), "m", "Width of the litter, radius of the hole or nest, length of the print; 0: usual", dec=3),
          "cover": num("Cover", 0.8, 0.0, 4.0, (0.0, 1.5), help="Of the litter; above 1 leaves lie on each other"), "animal": pick("Animal", SG.MARKS, "paw"), "deep": num("Depth", 0.02, 0.0, 1.0, (0.0, 0.1), "m", "Of the print", dec=3),
          "ground": vec("Ground Color", (0.11, 0.075, 0.045), help="For earth and prints", soft=(0.0, 1.0), lo=0.0, hi=1.0), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(PLANT,), outs=(GEO,), category="plants", cls="geometry", wanted=False, summary="{kind}")  # fmt: skip
def _sign(G, S, p, ctx):
    """Small things that show a place is lived in: fallen leaves of the plant wired in, a burrow with its earth, a nest, a
    footprint. Scatter them like anything else."""

    def make():
        r = G.get("plant")
        s = r.species if isinstance(r, Recipe) else preset("oak")
        k, z = p["kind"], p["size"]
        if k == "leaf litter":
            return _joined(SG.litter(s, z or 1.0, p["cover"], p["seed"]))
        if k == "burrow":
            return _joined(SG.burrow(s, z or 0.12, p["seed"], p["ground"]))
        if k == "nest":
            return _joined(SG.nest(s, z or 0.1, p["seed"]))
        return _joined(SG.track(s, p["animal"], z or 0.09, p["deep"], p["seed"], p["ground"]))

    return said(ctx, make)


@geo_node("footprints", "Footprints on Path", options={"stride": num("Stride", 0.6, 0.02, 20.0, (0.1, 2.0), "m"), "side": num("Stance Width", 0.08, 0.0, 5.0, (0.0, 0.5), "m"), "feet": pick("Feet", ("2", "4"), "4"), "times": whole("Animals", 1, 1, 100, (1, 10)),
          "wander": num("Random Offset", 0.1, 0.0, 10.0, (0.0, 1.0), "m"), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(Socket("line", "geometry"), Socket("print", "geometry", multi=True), *GROUND), category="plants", copies=True, summary="Steps of {stride}")  # fmt: skip
def _footprints(G, S, p, ctx):
    """Puts prints where feet came down along a trail or any curve, left and right in turn."""
    from ..scatter.rules import _spin
    from ..scatter.trails import steps
    from .scatter_nodes import curves_of

    def make():
        things = [g for g in G["print"] or [] if g is not None and g.count("point")]
        if not things:
            raise PlantError("wire a print in (Animal Signs makes them)")
        line = I.real(G["line"])
        try:
            ground = ground_of(G)
            ground = Below(ground) if isinstance(ground, Skin) else ground
        except ValueError:
            ground = _OnLine(np.concatenate(curves_of(line)))
        Ps, As = [], []
        rng = np.random.default_rng([p["seed"], 3])
        for c in curves_of(line):
            for k in range(p["times"]):
                off = rng.normal(0, p["wander"], 2)
                P, N, turn = steps(c[:, :2] + off, ground, p["stride"], p["side"], p["seed"] + 7 * k, int(p["feet"]))
                x = np.cross(np.tile([0.0, 1.0, 0.0], (len(N), 1)), N)
                x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
                Ps.append(P)
                As.append(_spin(N, turn) @ np.stack([x, np.cross(N, x), N], 2))
        P, A = np.concatenate(Ps), np.concatenate(As)
        return I.make(Geometry.from_points(P), things, np.arange(len(P)) % len(things), A)

    return said(ctx, make)


class _OnLine:
    """Without ground: the height of the line itself."""

    def __init__(self, P):
        self.P = P

    def at(self, x, y):
        from scipy.spatial import KDTree

        i = KDTree(self.P[:, :2]).query(np.stack([x, y], 1))[1]
        return np.stack([x, y, self.P[i, 2]], 1), np.tile([0.0, 0.0, 1.0], (len(x), 1)), {}


# -- motion ----------------------------------------------------------------------------------------------------------
@geo_node("plant_wind", "Plant Wind", options={"speed": num("Wind", 5.0, 0.0, 100.0, (0.0, 25.0), "m/s", "The node's own wind, on top of the forces wired in: 2 a light breeze, 5 leaves and twigs move, 10 whole branches, 20 a storm", 0.5, 1), "way": num("Wind Direction", 0.0, -36000.0, 36000.0, (-180.0, 180.0), "°", "From +x, turning left", 1.0, 0),
          "gusts": num("Gusts", 0.5, 0.0, 1.0, (0.0, 1.0)), "gust_size": num("Gust Size", 30.0, 0.1, 1e5, (2.0, 200.0), "m", step=1.0, dec=1), "bend": num("Bend", 1.0, 0.0, 10.0, (0.0, 3.0), help="How much whole plants give"), "branches": num("Branches", 1.0, 0.0, 10.0, (0.0, 3.0)),
          "leaves": num("Leaves", 1.0, 0.0, 10.0, (0.0, 3.0), help="Flutter"), "poses": whole("Shared Poses", 4, 1, 64, (1, 12), "How many moments of its sway each shape has at once. More looks livelier and takes longer"),
          "own_within": num("Unique Pose Distance", 8.0, 0.0, 1e4, (0.0, 50.0), "m", "Plants this near the camera each move on their own"), "most_own": whole("Max Unique Poses", 60, 0, 100_000, (0, 500))},
          geos=(GEO, Socket("forces", "objects", multi=True)), category="plants", copies=True, time_dependent=True, summary="{speed} towards {way}")  # fmt: skip
def _wind(G, S, p, ctx):
    """Wind through plants: trunks bend from the foot, branches sway, leaves flutter, and gusts run over the land. Works on
    anything scattered, and on a single plant standing on its foot. Wire the scene's Force nodes into ``forces`` and the plants
    feel the same Wind, Fan, Whirlwind and Turbulence as the simulations do."""
    from ..plants.motion import Wind, air_of, blow, travelled

    g, t = G["geometry"], ctx.frame / max(ctx.fps, 1e-6)
    air = air_of(Bundle.merge(G["forces"] or []).forces, ctx.fps, t, ctx.node_id)
    if not g.count("point") or p["speed"] <= 0 and air is None:
        return g
    w = Wind(p["speed"], p["way"], p["gusts"], p["gust_size"], p["bend"], p["branches"], p["leaves"], gone=travelled(ctx.keys["speed"], ctx.frame, ctx.fps) if ctx.keys.get("speed") else None)
    return blow(g, w, t, p["poses"], tuple(ctx.view["eye"]) if ctx.view else None, p["own_within"], p["most_own"], air,
                0.25 / max(ctx.fps, 1e-6) if ctx.final else 0.0)


@geo_node("plant_react", "Plant Collision", options={"reach": num("Distance", 1.5, 0.0, 1e5, (0.1, 20.0), "m"), "how": pick("Reaction", ("away", "towards", "not at all"), "away"), "most": num("Max", 40.0, 0.0, 90.0, (0.0, 90.0), "°", step=1.0, dec=0),
          "soft": num("Falloff", 0.6, 0.0, 1.0, (0.0, 1.0))}, geos=(GEO, Socket("by", "geometry")), category="plants", copies=True, summary="{how} within {reach}")  # fmt: skip
def _react(G, S, p, ctx):
    """Plants that notice someone: they lean away from (or towards) whatever is wired into 'by', a character, an animal, a light,
    and each one's ``near`` (0 to 1) can drive its look, so leaves can glow or change colour as someone comes."""
    from ..plants.motion import react

    g, by = G["geometry"], G.get("by")
    I.need_copies(g, "Plant Collision")
    if by is None or not g.count("point"):
        return g
    B = np.asarray(I.real(by).P, float)
    if len(B) > 20_000:
        B = B[:: len(B) // 20_000 + 1]
    return react(g, B, p["reach"], 0.0 if p["how"] == "not at all" else p["most"], "towards" if p["how"] == "towards" else "away", p["soft"])[0]


@geo_node("plant_spores", "Drifting Spores", options={"number": whole("Count", 400, 0, 1_000_000, (0, 5000), "In the air at once"), "size": num("Size", 0.008, 0.0, 100.0, (0.001, 0.1), "m", "Across, at its widest", dec=4), "vary": num("Random Size", 0.5, 0.0, 3.0, (0.0, 1.5)),
          "life": num("Lifetime", 8.0, 0.01, 1e5, (1.0, 60.0), "s", dec=1), "rise": num("Rise Speed", 0.15, -100.0, 100.0, (-1.0, 1.0), "m/s", "Below 0 it sinks, as pollen and falling leaves do"), "wander": num("Turbulence", 0.5, 0.0, 1e4, (0.0, 3.0), "m", "How far eddies carry it off its way"),
          "eddy": num("Eddy Size", 1.5, 0.01, 1e5, (0.1, 10.0), "m", "Their size: motes closer together than this drift together"), "wind": num("Wind", 0.3, 0.0, 100.0, (0.0, 5.0), "m/s"), "way": num("Wind Direction", 0.0, -36000.0, 36000.0, (-180.0, 180.0), "°", "From +x, turning left", 1.0, 0),
          "high": num("Emission Height", 0.3, 0.0, 1.0, (0.0, 1.0), help="Share of the plant's height that lets nothing go"), "colour": vec("Color", (0.55, 1.0, 0.75), soft=(0.0, 1.0), lo=0.0, hi=1.0), "glow": num("Emission", 6.0, 0.0, 1e6, (0.0, 30.0), help="0: only the light that falls on it"),
          "tumble": num("Tumble Speed", 0.0, 0.0, 100.0, (0.0, 2.0), "/s", "Turns a second, for leaves and seeds"), "keep": flag("Follow Plants", True, "Off: only what drifts"), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(GEO, Socket("thing", "geometry")), category="plants", copies=True, timed=lambda p: p.get("number", 1) > 0, summary="{number} in the air")  # fmt: skip
def _spores(G, S, p, ctx):
    """Spores, pollen, fluff or lights that leave plants and drift on the air, each fading in and out. Wire anything into 'thing'
    to have that drift instead: a seed, a leaf, a petal. Any frame can be rendered by itself."""
    from ..plants.looks import spore_look
    from ..plants.motes import Drift, motes, speck
    from .look_nodes import put

    g, thing = G["geometry"], G.get("thing")
    if not g.count("point") or not p["number"]:
        return g if p["keep"] else Geometry()
    if thing is None or not thing.count("point"):
        thing = put(speck(), spore_look(p["colour"], p["glow"]))
    d = Drift(p["life"], p["rise"], p["wander"], p["eddy"], p["wind"], p["way"], p["size"], p["vary"])
    out = motes(g, thing, int(p["number"]), d, ctx.frame / max(ctx.fps, 1e-6), int(p["seed"]), p["high"], p["tumble"])
    return Geometry.merge([g, out]) if p["keep"] else out


NODES = ("plant", "plant_change", "plant_blend", "plant_trim", "plant_branches", "plant_season", "grow_plant", "plant_vine", "climate", "climate_area", "climate_ground", "grow_plants", "plant_community",
         "dead_wood", "life_sign", "footprints", "plant_wind", "plant_react", "plant_spores")  # fmt: skip
