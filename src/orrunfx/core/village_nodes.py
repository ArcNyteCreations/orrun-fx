# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes for villages, towns, single buildings, their parts and their ruins (docs/VILLAGES.md).

Three steps you can stop at and change: who lives there (``settlement``), what they build and why (``buildings``), where it stands
(``village``). Build Village turns the last into copies of a few hundred shapes. Building makes one house by itself."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

from ..scatter import Ground
from ..scatter.ground import Land
from ..terrain.core import Terrain
from ..terrain.shapes import TerrainError
from ..village import age as VA
from ..village import design as VD
from ..village import layout as VL
from ..village import people as VP
from ..village import roofs as VR
from ..village import style as VS
from ..village import town as VT
from ..village import walls as VW
from ..village.kit import MODELS
from .geometry import Geometry
from .nodegraph import KEY_EXTRA, GraphError, Socket
from .scatter_nodes import box_of, box_param, flag, from_json, ground_of, num, pick, said, text, vec, whole
from .value_geo_nodes import GEO, geo_node

SETTLEMENT, BUILDINGS, VILLAGE, STYLE = Socket("people", "settlement"), Socket("buildings", "buildings"), Socket("village", "village"), Socket("style", "building_style")
TERRAIN = Socket("terrain", "terrain")
AGE = {"age": num("Age", 0.0, 0.0, 1.0, (0.0, 1.0), help="0 new, 0.2 lived in, 0.4 worn, 0.7 abandoned, 1 a ruin"), "cause": pick("Cause", VA.CAUSES, "time", "What ruined it: time rots the wood first, fire takes roof and floors and leaves the walls, an attack opens breaches"),
       "keep": text("Maintenance", "", f"What is kept whole, whatever the age: {', '.join(VA.KEEP)}", 200)}  # fmt: skip
WORK = {w: "serving" if w == "faith" else w for w in VP.WORK}  # the work, and its setting (faith is a setting of its own)
OPEN = num("Open Doors and Shutters", 0.25, 0.0, 1.0, (0.0, 1.0), help="How many stand open")


@dataclass(frozen=True)
class Buildings:
    """What a place will have, and who lives there."""

    s: VP.Settlement
    needs: tuple
    rules: tuple = VP.RULES

    def describe(self) -> list[dict]:
        return [{"name": n.name, "kind": n.kind, "why": n.why, "wealth": round(n.wealth, 2), "people": n.people, **({"pinned": list(n.pinned)} if n.pinned else {}), **({"changes": n.changes} if n.changes else {})} for n in self.needs]


def _keep(s: str) -> tuple:
    return tuple(x.strip() for x in s.replace(";", ",").split(",") if x.strip())


def _need(ctx, G, name, cls, what):
    v = G.get(name)
    if not isinstance(v, cls):
        raise GraphError(f"node {ctx.node_id!r}: wire {what} into '{name}'")
    return v


# -- the three steps --------------------------------------------------------------------------------------------------------------
@geo_node("village_people", "Village Population", options={
          "people": pick("People", VP.PEOPLES, "human", "Doors, ceilings, stairs, beds and the style of building follow from who they are"), "size": pick("Size", VP.SIZES, "village"),
          "count": whole("Population", 120, 1, 200_000, (10, 2000), "A house holds a household; the shared buildings follow from the number"),
          **{k: num("Clergy" if w == "faith" else w.capitalize(), 1.0 if w == "farming" else 0.0, 0.0, 1.0, (0.0, 1.0), help="How many of them live from it, against the other kinds of work") for w, k in WORK.items()},
          "wealth": num("Wealth", 0.4, 0.0, 1.0, (0.0, 1.0)), "evenness": num("Wealth Equality", 0.6, 0.0, 1.0, (0.0, 1.0), help="0: a few rich houses and many poor ones; 1: all alike"),
          "variety": num("Variety", 0.5, 0.0, 1.0, (0.0, 1.0), help="0: every house by the same hand; 1: each with its own style, colors, timber and roof. Towns show it most"),
          "leader": pick("Leader", VP.LEADERS, "elder"), "threat": num("Threat", 0.2, 0.0, 1.0, (0.0, 1.0), help="Watchtowers from 0.35, a palisade or a wall with them, barracks from 0.7"), "faith": pick("Faith", VP.FAITHS, "shrine"),
          "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)),
          "tall": num("Body Height", 0.0, 0.0, 4.0, (0.0, 2.6), "m", "0: as this people is. Doors, storeys, stairs and furniture are measured by it"), "household": num("People per House", 0.0, 0.0, 200.0, (0.0, 20.0), help="0: as this people is", step=1.0, dec=1)},
          geos=(STYLE,), outs=(SETTLEMENT,), category="village", cls="geometry", wanted=False, summary="{count} {people}, a {size}")  # fmt: skip
def _people(G, S, p, ctx):
    """Who lives here: what they work at, how rich they are, who leads them, what they fear and believe. What they build follows from it."""

    def make():
        folk = VP.PEOPLES[p["people"]]
        if p["tall"] > 0:
            k = p["tall"] / folk.height
            folk = replace(folk, name=folk.name, height=p["tall"], breadth=folk.breadth * k)
        if p["household"] > 0:
            folk = replace(folk, household=p["household"])
        work = tuple((w, p[k]) for w, k in WORK.items() if p[k] > 0) or (("farming", 1.0),)
        return VP.Settlement(folk, p["size"], p["count"], work, p["wealth"], p["evenness"], p["leader"], p["threat"], p["faith"], 0.3, G.get("style") or "", p["seed"], p["variety"]).checked()

    return said(ctx, make)


@geo_node("village_buildings", "Village Buildings", options={
          "rules": text("Custom Rules", "", 'Rows of the table that replace or add to the usual ones, as JSON: [{"kind": "tavern", "why": "...", "per": 200, "least": 1, "when": "count>80", "near": [["road", 1]]}]', 200_000),
          "only": flag("Custom Rules Only", False, "Leave the usual table out"),
          "without": text("Exclude", "", "Kinds or single names that are not built: mill, tavern 2", 2000),
          "changes": text("Changes", "", 'What you changed on single buildings, by name, as JSON: {"house 2": {"wealth": 0.9, "pinned": [12, 5, 90], "roof": "hip"}}', 2_000_000),
          "extra": text("Extra Buildings", "", 'More buildings, as JSON: [{"kind": "watchtower", "name": "old tower", "pinned": [40, 0, 0]}]', 2_000_000)},
          geos=(SETTLEMENT,), outs=(BUILDINGS,), category="village", cls="geometry", summary="the list, each with its why")  # fmt: skip
def _buildings(G, S, p, ctx):
    """The list of buildings these people need, each with the reason. Change the table, single buildings, or add your own."""

    def make():
        s = _need(ctx, G, "people", VP.Settlement, "Village Population")
        own = tuple(VP.rule_from(r) for r in from_json(p["rules"], "the rules", []))
        for r in own:
            if r.kind not in VD.KINDS:
                raise ValueError(f"there is no building called {r.kind!r}: {', '.join(VD.KINDS)}")
        mine = {r.kind for r in own}
        rules = own if p["only"] else (*[r for r in VP.RULES if r.kind not in mine], *own)
        needs = VP.what_they_build(s, rules)
        out = _keep(p["without"])
        for k, d in enumerate(from_json(p["extra"], "the added buildings", [])):
            d = dict(d)
            if d.get("kind") not in VD.KINDS:
                raise ValueError(f"there is no building called {d.get('kind')!r}: {', '.join(VD.KINDS)}")
            n = VP.Need(d.pop("kind"), str(d.pop("why", "Added by hand")), str(d.pop("name", f"added {k + 1}")), float(d.pop("wealth", s.wealth)), int(d.pop("people", 0)), seed=int(d.pop("seed", s.seed * 1000 + k)), style=s.style or s.folk.style)
            needs.append(_with(n, d))
        change = from_json(p["changes"], "the changes", {})
        known = {n.name for n in needs}
        for name in change:  # one you changed stays when the others grow fewer
            kind = str(name).rstrip("0123456789").strip()
            if name not in known and kind in VD.KINDS:
                needs.append(VP.kept(s, kind, name))
        needs = [n for n in needs if n.kind not in out and n.name not in out]
        needs = [_with(n, change[n.name]) if n.name in change else n for n in needs]
        return Buildings(s, tuple(needs), tuple(rules))

    return said(ctx, make)


HAND = ("wide", "deep", "storeys", "roof", "cover", "pitch", "wing", "shed", "loft", "chimney", "age")


def _with(n: VP.Need, d: dict) -> VP.Need:
    """A building with what a person changed on it."""
    d = dict(d)
    pin = d.pop("pinned", n.pinned)
    kw = {k: d.pop(k) for k in ("kind", "wealth", "style", "seed", "why", "room") if k in d}
    if kw.get("kind", n.kind) not in VD.KINDS:
        raise ValueError(f"there is no building called {kw['kind']!r}: {', '.join(VD.KINDS)}")
    if isinstance(kw.get("style"), str) and kw["style"] not in VS.STYLES:
        raise ValueError(f"there is no style called {kw['style']!r}: {', '.join(VS.STYLES)}")
    bad = [k for k in d if k not in HAND]
    if bad:
        raise ValueError(f"a building has no setting {bad[0]!r}: {', '.join((*HAND, 'pinned', 'kind', 'wealth', 'style', 'seed'))}")
    for k, most in (("wide", 60.0), ("deep", 60.0), ("storeys", 12), ("pitch", 75.0), ("age", 1.0)):
        if d.get(k) is not None and not (isinstance(d[k], (int, float)) and 0 <= d[k] <= most):
            raise ValueError(f"{k} is a number from 0 to {most:g}, not {d[k]!r}")
    for k, known in (("roof", VS.ROOFS), ("cover", VS.COVERS)):
        if d.get(k) and d[k] not in known:
            raise ValueError(f"there is no {k} called {d[k]!r}: {', '.join(known)}")
    for k in ("wing", "shed", "loft", "chimney"):
        if d.get(k) is not None:
            if d[k] not in (True, False, "yes", "no"):
                raise ValueError(f"{k} is true or false, not {d[k]!r}")
            d[k] = d[k] in (True, "yes")
    return replace(n, pinned=None if pin is None else tuple(float(x) for x in (*pin, 0.0)[:3]), changes={**n.changes, **d}, **kw)


class VillageMap:
    """Where the village is, as a map for scatters, looks and rules."""

    def __init__(self, layout, name, what):
        self.layout, self.name, self.what = layout, name, what

    def at(self, x, y):
        return self.layout.map(self.what, np.asarray(x, float), np.asarray(y, float))


@geo_node("village_layout", "Village Layout", options={
          "middle": vec("Center", (0.0, 0.0, 0.0), "m", "Where its middle is (x, y), when Find a good spot is off", (-1000.0, 1000.0)), "find": flag("Find Location", True, "Looks for flat ground near water"),
          "wall": pick("Village Wall", ("as they need", "none", "palisade", "wall"), "as they need"), "fields": flag("Fields", True, "Ploughed and sown strips round it, where they farm"), "yards": flag("Yards", True, "Fenced yards behind the houses"),
          "spread": num("Building Spacing", 1.0, 0.3, 4.0, (0.5, 2.0), help="1: the usual room between buildings"), "seed": whole("Seed", 0, 0, 2**31 - 1, (0, 1000), "Another seed, the same buildings on other spots; 0: the people's own"),
          "flat": num("Flatten Ground", 0.0, 0.0, 1e5, (0.0, 2000.0), "m", "Width of flat ground to use where no terrain is wired in; 0: as much as it needs", 10.0, 0), **{k: v for k, v in box_param().items() if k == "size"}},
          geos=(BUILDINGS, TERRAIN), outs=(VILLAGE, Socket("land", "terrain"), Socket("built", "own_map"), Socket("fields", "own_map"), Socket("ways", "geometry")), category="village", cls="geometry", summary="streets, buildings, yards and fields")  # fmt: skip
def _layout(G, S, p, ctx):
    """Puts every building on a spot that suits it, joins it to the others by the easiest path and levels the ground under both. 'land' is
    your terrain with that done to it; 'built' and 'fields' are maps, so that trees and grass keep off the houses."""

    def make():
        b = _need(ctx, G, "buildings", Buildings, "Village Buildings")
        t = G.get("terrain")
        if t is None:
            half = 0.5 * p["flat"] if p["flat"] > 0 else 60.0 * math.sqrt(len(b.needs)) + 400.0
            m = (0.0, 0.0) if p["find"] else p["middle"]
            ground = Ground((m[0] - half, m[1] - half, m[0] + half, m[1] + half))
        else:
            ground = ground_of(G, "surface", box_of({**p, "center": p["middle"]}, G))
        s = replace(b.s, seed=p["seed"]) if p["seed"] else b.s
        o = VL.layout(s, ground, list(b.needs), None if p["find"] else tuple(p["middle"][:2]), "" if p["wall"] == "as they need" else p["wall"], p["fields"], p["yards"], p["spread"])
        land = t.with_feature(o.grading()) if isinstance(t, Terrain) else None
        return o, land, VillageMap(o, "village", "built"), VillageMap(o, "fields", "field"), _ways(o)

    try:
        return said(ctx, make)
    except TerrainError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def _ways(o) -> Geometry:
    P = [w.points for w in o.ways]
    if not P:
        return Geometry()
    n = np.cumsum([0, *[len(q) for q in P]])
    g = Geometry.from_polys(np.concatenate(P), [np.arange(a, b) for a, b in zip(n[:-1], n[1:], strict=True)], closed=False)
    g.set_attrib("point", "width", np.concatenate([np.full(len(w.points), w.width) for w in o.ways]), type="float")
    return g


@geo_node("village_build", "Build Village", options={
          "detail": pick("Detail", VT.LEVELS, "by distance", "by distance: stones and straw near the camera, plain walls and roofs far from it; hero: rooms, furniture and all, for a few houses"),
          "near": num("Stone Detail Distance", VT.NEAR, 0.0, 1e6, (0.0, 1000.0), "m", "Buildings closer than this to the camera show every stone", 5.0, 0), "from_camera": flag("Use Camera", True, "Off: from the middle of the village, so that nothing changes as the camera moves"),
          "inside": text("Furnished Buildings", "", "Names of buildings with their rooms made and furnished: tavern 1, house 3", 2000), **AGE,
          "uneven": num("Age Variation", 0.3, 0.0, 1.0, (0.0, 1.0), help="0: all as old; 1: some new among ruins"), "open": OPEN, "fine": num("Detail Scale", 1.0, 0.1, 4.0, (0.3, 2.0), help="How finely the stones, boards and straw are made", dec=2),
          "ground": pick("Ground", ("patch", "whole", "none"), "patch", "patch: the trodden earth of streets and yards on top of your land; whole: all the ground of the village; none"),
          "props": flag("Props", True, "Casks, wood, troughs and benches at the houses"), "furnished": flag("Furnished", True, "Rooms one goes into get their furniture"),
          "models": flag("Library Models", False, "Jars, bowls, plates and barrels are the Library's scanned ones where those are on this computer (Library > Get missing models fetches them)")},
          geos=(VILLAGE,), category="village", cls="geometry", copies=True, summary="{detail}, age {age}")  # fmt: skip
def _build_village(G, S, p, ctx):
    """Builds the whole village as copies of a few hundred shapes. Each piece knows its building (the point attribute ``building``)."""

    def make():
        o = _need(ctx, G, "village", VL.Layout, "Village Layout")
        eye = tuple(ctx.view["eye"]) if p["from_camera"] and p["detail"] == "by distance" and ctx.view else None
        if eye is not None:  # in steps, so that a small move of the camera builds nothing new
            q = max(p["near"] / 4, 5.0)
            eye = tuple(round(v / q) * q for v in eye)
        names = {x.need.name for x in o.places}
        inside = tuple(n for n in _keep(p["inside"]) if n in names)  # (one that is gone comes back with the people who built it)
        return VT.village(o, p["detail"], eye, p["age"], p["cause"], p["uneven"], _keep(p["keep"]), p["open"], p["fine"], p["near"], p["props"], inside, p["ground"], CACHE.at(o), furnish=p["furnished"], models=p["models"])

    return said(ctx, make)


class _Cache:
    """Finished buildings of the last few layouts: moving the camera or a slider makes only what changed."""

    def __init__(self, most=3):
        self.most, self.kept = most, []

    def at(self, o) -> dict:
        for k, (x, d) in enumerate(self.kept):
            if x is o:
                self.kept.insert(0, self.kept.pop(k))
                return d
        self.kept.insert(0, (o, {}))
        del self.kept[self.most :]
        return self.kept[0][1]


CACHE = _Cache()


# -- styles ------------------------------------------------------------------------------------------------------------------------
_LISTS = {"ground": VS.WALLS, "upper": VS.WALLS, "gable": VS.WALLS, "inner": ("frame", "plank", "brick", "mud", "panel"), "pattern": VS.PATTERNS, "cover": VS.COVERS, "roof": VS.ROOFS, "window": VS.WINDOWS, "door": VS.DOORS, "floor": VS.FLOORS,
          "shutters": ("none", "left", "right", "both"), "chimney": ("stack", "hood", "vent", "none"), "fence": ("wattle", "rail", "wall", "mud", "none"), "path": ("earth", "cobbles", "slabs")}  # fmt: skip
STYLE_SETTINGS = [f.name for f in fields(VS.Style) if f.name != "name"]


@geo_node("building_style", "Building Style", options={"base": pick("Base Style", VS.STYLES, "timber and stone"), "name": text("Name", "", "What you call it", 60),
          "settings": text("Custom Settings", "", 'What differs from it, as JSON: {"cover": "slate", "pitch": 40, "wash": [0.6, 0.3, 0.2]}. Settings: ' + ", ".join(STYLE_SETTINGS), 20_000)},
          geos=(Socket("style", "building_style"),), outs=(STYLE,), category="village", cls="geometry", wanted=False, summary="{base}")  # fmt: skip
def _style(G, S, p, ctx):
    """How a people builds: walls, timber pattern, roof, windows, doors, colours. Start from one of nine and change what you like."""
    return said(ctx, lambda: VS.own(G.get("style") or p["base"], **{**from_json(p["settings"], "the style's settings", {}), **({"name": p["name"].strip()} if p["name"].strip() else {})}))


@geo_node("building_style_change", "Edit Building Style", options={"setting": pick("Setting", STYLE_SETTINGS, "cover"), "word": text("Word", "", "For settings that are a choice, such as cover: slate", 60), "value": num("Value", 1.0, -10.0, 100.0, (0.0, 60.0), help="For settings that are a number, such as pitch"),
          "colour": vec("Color", (0.6, 0.55, 0.42), help="For settings that are a color", soft=(0.0, 1.0), lo=0.0)},
          geos=(STYLE,), outs=(STYLE,), category="village", cls="geometry", summary="{setting}")  # fmt: skip
def _style_change(G, S, p, ctx):
    """Changes one setting of a style. The value can be animated or come from an expression."""

    def make():
        s = _need(ctx, G, "style", VS.Style, "Building Style")
        old = getattr(s, p["setting"])
        v = p["word"].strip() if isinstance(old, str) else tuple(float(x) for x in p["colour"]) if isinstance(old, tuple) else p["value"] > 0.5 if isinstance(old, bool) else p["value"]
        return VS.own(s, **{p["setting"]: v})

    return said(ctx, make)


# -- one building, and its parts --------------------------------------------------------------------------------------------------
_AUTO = ("as it comes", "yes", "no")


def designed(p: dict, style=None) -> VD.Design:
    """The design behind a Building node's settings."""
    ch = {k: p[k] for k in ("wide", "deep", "storeys", "pitch") if p[k] > 0} | {k: p[k] for k in ("roof", "cover") if p[k] != "as it comes"} | {k: p[k] == "yes" for k in ("wing", "shed", "loft", "chimney") if p[k] != "as it comes"}
    d = VD.design(p["kind"], p["people"], style or "", p["wealth"], p["seed"], **ch)
    if none := VD.unmet(d, ch):
        raise ValueError(f"there is no room for a {none[0]} on this {p['kind']}: make it larger, or set {none[0]} back to as it comes")
    return d


@geo_node("building", "Building", options={
          "kind": pick("Type", VD.KINDS, "cottage"), "people": pick("People", VP.PEOPLES, "human", "Doors, ceilings, stairs and furniture are made to their size"), "wealth": num("Wealth", 0.5, 0.0, 1.0, (0.0, 1.0)), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)),
          "wide": num("Width", 0.0, 0.0, 60.0, (0.0, 20.0), "m", "0: as it comes"), "deep": num("Depth", 0.0, 0.0, 60.0, (0.0, 20.0), "m", "0: as it comes"), "storeys": whole("Stories", 0, 0, 12, (0, 6), "0: as it comes"),
          "roof": pick("Roof", ("as it comes", *VS.ROOFS), "as it comes"), "cover": pick("Roofing", ("as it comes", *VS.COVERS), "as it comes"), "pitch": num("Roof Pitch", 0.0, 0.0, 75.0, (0.0, 70.0), "°", "0: what suits the cover", 1.0, 0),
          **{k: pick(n, _AUTO, "as it comes") for k, n in (("wing", "Wing"), ("shed", "Lean-to"), ("loft", "Loft"), ("chimney", "Chimney"))},
          "detail": pick("Detail", ("hero", "village", "far"), "village", "hero: rooms, stairs and furniture inside; village: every stone outside; far: plain walls and roofs"), "furnished": flag("Furnished", True, "With Detail at hero"),
          "models": flag("Library Models", False, "Jars, bowls, plates and barrels are the Library's scanned ones where those are on this computer (Library > Get missing models fetches them)"),
          "fine": num("Detail Scale", 1.0, 0.1, 4.0, (0.3, 2.0)), "open": num("Doors and Shutters", 0.0, 0.0, 1.0, (0.0, 1.0), help="0 shut, 1 wide open; can be animated"), **AGE,
          "at": vec("At", (0.0, 0.0, 0.0), "m", "Where it stands; with a terrain wired in, Z is how far over its ground", (-100.0, 100.0)), "turn": num("Rotation", 0.0, -360.0, 360.0, (-180.0, 180.0), "°", "0: its front looks along -Y", 1.0, 1)},
          geos=(STYLE, TERRAIN), outs=(GEO, Socket("plan", "geometry")), category="village", cls="geometry", copies=True, wanted=False, summary="{kind}, {people}, age {age}")  # fmt: skip
def _building(G, S, p, ctx):
    """One building: planned room by room for the people it is for, then built of single stones, beams and bundles of straw. The outside is
    the same at every detail. On a terrain it stands on a level place of banked earth. 'plan' has the outside walls, rooms and doors of every storey as curves."""

    def make():
        d = designed(p, G.get("style"))
        from ..village.build import build
        from ..village.kit import assemble, rot

        b = build(d, p["detail"], VA.wear(d, p["age"], p["cause"], p["seed"], _keep(p["keep"])), p["furnished"], p["fine"])
        if p["open"] > 0:
            b = b.opened(p["open"])
        R, at = rot(2, math.radians(p["turn"])), np.asarray(p["at"], float)
        items = [(b, R, at)]
        t = G.get("terrain")
        if isinstance(t, Terrain):
            from ..village.terrace import terrace, turned

            ground = Land(t, None, 0.5, None, getattr(t, "stand", None))
            up, bank = terrace(b, turned(lambda x, y: ground.at(x, y)[0][:, 2], at, math.radians(p["turn"])), p["seed"], sheets=d.reach is not None)
            at = at + [0.0, 0.0, up]
            items = [(b, R, at), *([(bank, R, at)] if bank else [])]
        g = plan(d)
        if g.count("point"):
            g.attribs["point"]["P"] = np.asarray(g.P, float) @ R.T + at
        return assemble(items, p["fine"], p["models"]), g

    return said(ctx, make)


def openings(d) -> list[tuple]:
    """The windows and open gateways in a building's outside walls, in its own axes: (middle, the way in, wide, high)."""
    out = []
    for x in d.parts:
        for (i, side), holes in [*x.holes.items(), *(((len(x.storeys) - 1, k), hs) for k, hs in x.gable_holes.items())]:
            if i >= len(x.storeys):
                continue
            c = x.corners(i)
            a, b = np.asarray(c[side], float), np.asarray(c[(side + 1) % len(c)], float)
            u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
            for h in holes:
                if h.kind in ("window", "gap") and h.b - h.a > 0.05 and h.hi - h.lo > 0.05:
                    out.append(((*(a + u * 0.5 * (h.a + h.b)), 0.5 * (h.lo + h.hi)), (-u[1], u[0], 0.0), h.b - h.a, h.hi - h.lo))
    return out


def plan(d) -> Geometry:
    """The floor plan: the outside of each storey and its rooms as closed curves, each door as an open one. ``what`` says which it is
    (wall, room, door), ``part`` names it."""
    P: list = []
    polys, what, part, closed = [], [], [], []

    def line(q, z, is_, name):
        polys.append(np.arange(len(P), len(P) + len(q)))
        P.extend((*v[:2], z) for v in q)
        what.append(is_)
        part.append(name)
        closed.append(is_ != "door")

    def doors(a, b, holes, z, name):
        u = (np.asarray(b, float) - a) / max(math.dist(a, b), 1e-9)
        for h in holes:
            if h.kind in ("door", "gap"):
                line([a + u * h.a, a + u * h.b], z, "door", h.name or name)

    for x in d.parts:
        for i, s in enumerate(x.storeys):
            c = x.corners(i)
            line(c, s.z, "wall", f"{x.name} {i}")
            for (storey, side), holes in x.holes.items():
                if storey == i:
                    doors(c[side], c[(side + 1) % len(c)], holes, s.z, f"{x.name} {i}")
    for r in d.rooms:
        z = d.parts[r.part].storeys[min(r.storey, len(d.parts[r.part].storeys) - 1)].z
        line([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)], z, "room", r.use)
    for q in d.partitions:
        doors(q.a, q.b, q.holes, d.parts[q.part].storeys[q.storey].z, "inner")
    if not P:
        return Geometry()
    g = Geometry.from_polys(np.array(P, float), polys, closed=closed)
    g.set_attrib("prim", "what", np.array(what, object), type="string")
    g.set_attrib("prim", "part", np.array(part, object), type="string")
    return g


def _made(k) -> Geometry:
    from ..village.kit import assemble

    return assemble([(k.built(), np.eye(3), (0, 0, 0))], 1.0)


@geo_node("building_wall", "Building Wall", options={
          "kind": pick("Material", VS.WALLS, "rubble"), "length": num("Length", 4.0, 0.2, 100.0, (0.5, 12.0), "m"), "height": num("Height", 2.6, 0.2, 40.0, (0.5, 8.0), "m"), "thick": num("Thickness", 0.0, 0.0, 6.0, (0.0, 1.5), "m", "0: what is usual for it"),
          "pattern": pick("Timber Pattern", VS.PATTERNS, "arched", "For timber frames"),
          "windows": whole("Windows", 1, 0, 40, (0, 6)), "window": pick("Window", VS.WINDOWS, "bars"), "window_wide": num("Window Width", 0.8, 0.1, 6.0, (0.2, 2.0), "m"), "window_high": num("Window Height", 0.9, 0.1, 6.0, (0.2, 2.0), "m"), "sill": num("Sill At", 1.0, 0.0, 30.0, (0.2, 2.0), "m"),
          "panes_across": whole("Panes Across", 2, 1, 12, (1, 5)), "panes_up": whole("Panes Up", 2, 1, 12, (1, 5)), "shutters": pick("Shutters", ("none", "left", "right", "both"), "both"), "arch": num("Arched Heads", 0.0, 0.0, 1.0, (0.0, 1.0), help="0 straight, 1 half circles"),
          "doors": whole("Doors", 1, 0, 10, (0, 2)), "door": pick("Door", VS.DOORS, "plank"), "door_wide": num("Door Width", 0.9, 0.3, 6.0, (0.6, 2.5), "m"), "door_high": num("Door Height", 1.95, 0.5, 8.0, (1.2, 3.0), "m"), "leaves": whole("Door Leaves", 1, 1, 2, (1, 2)),
          "open": num("Open", 0.0, 0.0, 1.0, (0.0, 1.0), help="Doors and shutters: 0 shut, 1 wide open"), "gable": num("Gable", 0.0, 0.0, 30.0, (0.0, 5.0), "m", "How much higher its middle is"), "broken": num("Broken", 0.0, 0.0, 1.0, (0.0, 1.0), help="How much of its top has fallen"),
          "moss": num("Moss", 0.4, 0.0, 1.5, (0.0, 1.0)), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(), category="village", cls="geometry", copies=True, wanted=False, summary="{kind}, {length} m")  # fmt: skip
def _wall(G, S, p, ctx):
    """One wall with its doors and windows, made of the same pieces as the buildings."""

    def make():
        from ..village import openings as O
        from ..village import parts as VPt
        from ..village.kit import Kit

        L, H = p["length"], p["height"]
        n = p["windows"] + p["doors"]
        k = Kit(p["seed"], 0.09, True)
        k.part("wall")
        holes = []
        if n:
            step = L / n
            first = p["windows"] // 2
            for i in range(n):
                door = first <= i < first + p["doors"]
                w, lo, h = (p["door_wide"], 0.0, p["door_high"]) if door else (p["window_wide"], p["sill"], p["window_high"])
                if w + 0.3 > step or lo + h + 0.1 > H:
                    raise ValueError(f"the {'door' if door else 'window'} doesn't fit: make the wall longer or higher, or have fewer of them")
                c = (i + 0.5) * step
                holes.append(VW.Hole(c - w / 2, c + w / 2, lo, lo + h, "door" if door else "window", 0.5 * p["arch"] * w, f"{'door' if door else 'window'} {i}"))
        broken, ga = p["broken"], p["gable"]

        def top(u):
            u = np.asarray(u, float)
            h = H + ga * (1 - np.abs(2 * u / L - 1))
            if broken > 0:
                q = np.column_stack([u.ravel() + 7.3 * p["seed"], 0 * u.ravel(), 0 * u.ravel()])
                h = h * (1 - broken * np.clip(0.5 + 0.7 * VPt.noise(q, 0.5, 3, p["seed"]), 0, 1)).reshape(u.shape)
            return h

        w = VW.Wall("wall", (0.0, 0.0), (L, 0.0), 0.0, H, p["kind"], p["thick"] or VW.THICK.get(p["kind"], 0.3), holes, top if broken or ga else None, moss=p["moss"], corner=(0, 0), inset=0.0, ragged=broken > 0)
        VW.make(k, w, p["pattern"])
        for h in holes:
            if broken and float(top(np.linspace(h.a, h.b, 9)).min()) < h.hi + 0.2:
                continue
            O.lintel(k, w, h)
            if h.kind == "door":
                O.door(k, w, h, p["door"], leaves=p["leaves"])
            else:
                O.window(k, w, h, p["window"], p["shutters"], across=p["panes_across"], up=p["panes_up"])
        from ..village.kit import assemble

        b = k.built()
        return assemble([(b.opened(p["open"]) if p["open"] > 0 else b, np.eye(3), (-L / 2, 0, 0))], 1.0)

    return said(ctx, make)


@geo_node("building_roof", "Building Roof", options={
          "shape": pick("Shape", tuple(r for r in VS.ROOFS if r != "flat"), "gable"), "cover": pick("Cover", VS.COVERS, "thatch"), "wide": num("Width", 7.0, 0.5, 100.0, (2.0, 20.0), "m"), "deep": num("Depth", 4.8, 0.5, 100.0, (2.0, 20.0), "m"), "high": num("Wall Height", 2.4, 0.0, 60.0, (0.0, 10.0), "m"),
          "pitch": num("Pitch", 0.0, 0.0, 75.0, (0.0, 70.0), "°", "0: what suits the cover", 1.0, 0), "eave": num("Eaves", 0.5, 0.0, 4.0, (0.0, 1.2), "m", "How far down past the walls"), "verge": num("Gable Overhang", 0.3, 0.0, 4.0, (0.0, 1.0), "m", "How far past the gables"),
          "gutter": flag("Gutters", False), "lost": num("Collapsed", 0.0, 0.0, 1.0, (0.0, 1.0), help="How much of it has fallen"), "moss": num("Moss", 0.5, 0.0, 1.5, (0.0, 1.0)), "colour": vec("Color Gain", (1.0, 1.0, 1.0), soft=(0.0, 2.0), lo=0.0), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(), category="village", cls="geometry", copies=True, wanted=False, summary="{cover}, {wide} by {deep} m")  # fmt: skip
def _roof(G, S, p, ctx):
    """A roof with its rafters, battens and cover: straw in bundles, or single slates, tiles, shingles and boards."""

    def make():
        from ..village import parts as VPt
        from ..village.kit import Kit

        a, b = p["wide"] / 2, p["deep"] / 2
        k = Kit(p["seed"], 0.10, True)
        k.part("roof")
        r = VR.over([(-a, -b), (a, -b), (a, b), (-a, b)], p["high"], p["shape"], p["pitch"] or VR.PITCH[p["cover"]], p["cover"], p["eave"], p["verge"])
        lost = p["lost"]
        there = (lambda s, x, d, P: 0.5 + 0.7 * VPt.noise(np.asarray(P, float).reshape(-1, 3), 0.35, 3, p["seed"]) >= lost) if lost > 0 else None
        VR.make(k, r, there, None, p["colour"], p["moss"], gutter=p["gutter"])
        return _made(k)

    return said(ctx, make)


@geo_node("building_stairs", "Building Stairs", options={
          "shape": pick("Shape", ("straight", "L", "U", "winding"), "straight"), "rise": num("Total Rise", 2.6, 0.2, 60.0, (0.5, 6.0), "m"), "wide": num("Width", 0.95, 0.3, 10.0, (0.6, 2.5), "m"), "step": num("Step Height", 0.185, 0.05, 0.6, (0.12, 0.26), "m", "The steps are made even, close to this"), "going": num("Step Depth", 0.25, 0.08, 1.5, (0.18, 0.4), "m"),
          "made": pick("Material", ("wood", "stone"), "wood"), "risers": flag("Risers", True), "rail": pick("Rail", ("none", "left", "right", "both"), "right"), "rail_high": num("Rail Height", 0.9, 0.2, 3.0, (0.6, 1.2), "m"), "post": num("Post Spacing", 1.0, 0.15, 10.0, (0.3, 2.0), "m"), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(), category="village", cls="geometry", copies=True, wanted=False, summary="{shape}, {rise} m up")  # fmt: skip
def _stairs(G, S, p, ctx):
    """Stairs of any height: straight, turning a corner, doubling back, or winding round a post."""

    def make():
        from ..village.kit import OAK_IN, Kit

        k = Kit(p["seed"], 0.1, True)
        k.part("stairs")
        rng, Z = k.rng, np.array([0, 0, 1.0])
        n = max(2, round(p["rise"] / p["step"]))
        r, g, w = p["rise"] / n, p["going"], p["wide"]
        turns = {"straight": [], "L": [n // 2], "U": [n // 2], "winding": []}[p["shape"]]
        at, way = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0, 0])
        lines: dict = {1: [], -1: []}

        def tread(c, f, z, deep):
            side = np.array([-f[1], f[0], 0])
            if p["made"] == "stone":
                k.block("cut", c + Z * (z - 0.5 * r), (deep * 1.02, w, r * 1.02), np.column_stack([f, side, Z]), np.array([0.34, 0.30, 0.23]) * rng.uniform(0.85, 1.1))
                return
            k.plank(c + Z * (z - 0.018), side, Z, (w, deep * 1.10, 0.036), OAK_IN * 1.4, 0.0)
            if p["risers"]:
                k.plank(c - f * 0.45 * deep + Z * (z - 0.5 * r - 0.018), side, f, (w - 0.03, r - 0.01, 0.018), OAK_IN * 1.2, 0.0)

        if p["shape"] == "winding":
            R0 = 0.09
            da = min(p["going"] / (R0 + 0.62 * w), 0.7)
            for i in range(n):
                a = da * i
                f, s = np.array([-math.sin(a), math.cos(a), 0]), np.array([math.cos(a), math.sin(a), 0])
                deep = max(0.12, 2 * (R0 + 0.75 * w) * math.tan(da / 2))
                c = s * (R0 + 0.5 * w)
                if p["made"] == "stone":
                    k.block("cut", c + Z * (r * (i + 1) - 0.5 * r), (w, deep * 1.25, r), np.column_stack([s, f, Z]), np.array([0.34, 0.30, 0.23]) * rng.uniform(0.85, 1.1))
                else:
                    k.plank(c + Z * (r * (i + 1) - 0.022), s, Z, (w + 0.05, deep * 1.25, 0.044), OAK_IN * 1.4, 0.0)
                lines[1].append(s * (R0 + w - 0.05) + Z * r * (i + 1))
            k.beam((0, 0, 0), (0, 0, p["rise"] + p["rail_high"]), 2 * R0, up=(0, 1, 0), tone=OAK_IN)
        else:
            start = at.copy()
            for i in range(n):
                z = r * (i + 1)
                side = np.array([-way[1], way[0], 0])
                if i in turns:  # a landing as wide as the stairs
                    new = side
                    if p["shape"] == "L":
                        c = at + way * 0.5 * w
                        tread(c, way, z, w)
                        _carriage(k, p, start, at, way, w)
                        at = c + new * 0.5 * w
                        way = new
                        start = at + Z * z
                        at = start * [1, 1, 0]
                    else:
                        c = at + way * 0.5 * w + side * 0.55 * w
                        if p["made"] == "stone":
                            k.block("cut", c + Z * (z - 0.5 * r), (w, 2.1 * w, r), np.column_stack([way, side, Z]), (0.33, 0.29, 0.22))
                        else:
                            for q in np.arange(-0.5 * w + 0.1, 0.5 * w, 0.2):
                                k.plank(c + way * q + Z * (z - 0.018), side, Z, (2.1 * w, 0.195, 0.036), OAK_IN * 1.4, 0.0)
                        _carriage(k, p, start, at, way, w)
                        at = at + side * 1.1 * w
                        way = -way
                        start = at + Z * z
                    lines[1].append(None)
                    lines[-1].append(None)
                    continue
                c = at + way * 0.5 * g
                tread(c, way, z, g)
                side = np.array([-way[1], way[0], 0])
                for s in (1, -1):
                    lines[s].append(c + side * s * (0.5 * w - 0.04) + Z * z)
                at = at + way * g
            _carriage(k, p, start, at + Z * p["rise"], way, w)
        want = {"none": (), "left": (1,), "right": (-1,), "both": (1, -1)}[p["rail"]]
        if p["shape"] == "winding" and want:
            want = (1,)
        for s in want:
            run: list = []
            for q in [*lines[s], None]:
                if q is not None:
                    run.append(q)
                    continue
                if len(run) > 1:
                    _handrail(k, run, p["rail_high"], p["post"])
                run = []
        return _made(k)

    return said(ctx, make)


def _carriage(k, p, a, b, way, w) -> None:
    """The two beams a wooden flight lies on."""
    from ..village.kit import OAK_IN

    if p["made"] == "stone":
        return
    a, b = np.asarray(a, float), np.asarray(b, float)
    if b[2] <= a[2]:
        n = max(2, round(p["rise"] / p["step"]))
        b = np.array([b[0], b[1], a[2] + np.hypot(*(b - a)[:2]) / p["going"] * p["rise"] / n])
    side = np.array([-way[1], way[0], 0])
    for s in (-1, 1):
        o = side * s * (0.5 * w - 0.06) - np.array([0, 0, 0.10])
        k.beam(a + o + [0, 0, 0.12], b + o, 0.05, 0.20, tone=OAK_IN)


def _handrail(k, run, high, post) -> None:
    from ..village.kit import OAK_IN

    Z = np.array([0, 0, 1.0])
    P = np.array(run)
    for a, b in zip(P[:-1], P[1:], strict=True):
        k.beam(a + Z * high, b + Z * high, 0.06, 0.055, tone=OAK_IN * 1.1)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for s in np.linspace(0, d[-1], max(2, round(d[-1] / post) + 1)):
        i = int(np.argmin(np.abs(d - s)))
        k.beam(P[i], P[i] + Z * high, 0.05, up=(0, 1, 0), tone=OAK_IN)


@geo_node("building_fence", "Building Fence", options={
          "kind": pick("Type", ("wattle", "rail", "wall", "mud", "pickets"), "wattle"), "high": num("Height", 1.05, 0.1, 10.0, (0.4, 2.5), "m"), "post": num("Post Spacing", 2.2, 0.3, 20.0, (0.8, 4.0), "m"), "rails": whole("Rails", 2, 1, 12, (1, 5)),
          "length": num("Length", 8.0, 0.3, 1000.0, (1.0, 30.0), "m", "Used when no curve is wired in"), "moss": num("Moss", 0.4, 0.0, 1.5, (0.0, 1.0)), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(Socket("curve", "geometry"),), category="village", cls="geometry", copies=True, wanted=False, summary="{kind}")  # fmt: skip
def _fence(G, S, p, ctx):
    """A fence, hurdle or dry stone wall along a curve, following its height."""

    def make():
        from ..village.kit import Kit
        from .scatter_nodes import curves_of

        g = G.get("curve")
        lines = curves_of(g) if g is not None else [np.array([[-p["length"] / 2, 0, 0], [p["length"] / 2, 0, 0]], float)]
        if not lines:
            raise ValueError("the fence needs a curve with two points or more")
        k = Kit(p["seed"], 0.1, False)
        for i, P in enumerate(lines):
            k.part("fence", i)
            VT.fence(k, np.asarray(P, float), p["kind"], p["high"], p["post"], p["rails"], p["moss"])
        return _made(k)

    return said(ctx, make)


def _furniture():
    from ..village import furnish as F

    return {n: getattr(F, n) for n in ("table", "bench", "stool", "chair", "bed", "chest", "shelf", "cupboard", "cask", "sacks", "crate", "hay", "manger", "stall", "anvil", "bellows", "trough", "loom", "counter", "altar", "pew", "rack", "millstones", "bunk") if hasattr(F, n)}


@geo_node("building_furniture", "Furniture", options={"kind": pick("Piece", tuple(_furniture()), "table"), "tall": num("Person Height", 1.72, 0.3, 6.0, (0.8, 2.6), "m", "It is made to their size"), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(), category="village", cls="geometry", copies=True, wanted=False, summary="{kind}")  # fmt: skip
def _piece(G, S, p, ctx):
    """One piece of furniture or a thing that stands about in a house, forge, mill or byre."""

    def make():
        from ..village.furnish import Spot
        from ..village.kit import Kit

        k = Kit(p["seed"], 0.05, True)
        k.part(p["kind"])
        _furniture()[p["kind"]](Spot(k, (0, 0, 0), 0.0, p["tall"] / 1.72))
        return _made(k)

    return said(ctx, make)


@geo_node("building_floor", "Building Floor", options={
          "pattern": pick("Pattern", VT.PATTERNS, "flags"), "wide": num("Width", 3.0, 0.1, 200.0, (0.5, 12.0), "m"), "deep": num("Depth", 3.0, 0.1, 200.0, (0.5, 12.0), "m"), "tile": num("Tile", 0.30, 0.03, 5.0, (0.1, 1.0), "m", "How long a tile or board is"), "ratio": num("Aspect", 1.0, 1.0, 12.0, (1.0, 6.0), help="How many times longer than wide: 1 square tiles, 4 boards"),
          "gap": num("Joint Width", 0.004, 0.0, 0.2, (0.0, 0.03), "m", step=0.001, dec=4), "thick": num("Thickness", 0.03, 0.002, 1.0, (0.01, 0.12), "m", step=0.005, dec=3), "uneven": num("Randomness", 0.3, 0.0, 1.0, (0.0, 1.0)), "made": pick("Material", ("stone", "clay", "wood"), "stone"), "colour": vec("Color Gain", (1.0, 1.0, 1.0), soft=(0.0, 2.0), lo=0.0),
          "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000))},
          geos=(), category="village", cls="geometry", copies=True, wanted=False, summary="{pattern}")  # fmt: skip
def _floor(G, S, p, ctx):
    """A floor of single tiles, flags or boards in one of nine patterns."""

    def make():
        from ..village.kit import Kit

        k = Kit(p["seed"], 0.1, True)
        k.part("floor")
        VT.floor(k, p["pattern"], p["wide"], p["deep"], p["tile"], p["ratio"], p["gap"], p["thick"], p["uneven"], p["made"], p["colour"])
        return _made(k)

    return said(ctx, make)


def _models_key(run, node_id: str):
    """Which of the Library's models are here: the node cooks again when one arrives."""
    from ..library import props as LP

    return tuple(k for k in MODELS.values() if k and LP.here(k)) if run.params_of(node_id)["models"] else ()


KEY_EXTRA["building"] = KEY_EXTRA["village_build"] = _models_key


def describe(v) -> dict:
    """What a wire of this file carries, for commands and the app."""
    if isinstance(v, Buildings):
        return {"people": v.s.count, "buildings": v.describe()}
    if isinstance(v, VL.Layout):
        return {"buildings": [{"name": p.need.name, "kind": p.need.kind, "why": p.need.why, "at": [round(p.x, 2), round(p.y, 2), round(p.z, 2)], "turn": round(math.degrees(p.turn), 1)} for p in v.places],
                "no_room_for": [n.name for n in v.left_out], "ways": len(v.ways), "steepest_way": round(max((w.steepest() for w in v.ways), default=0.0), 3), "fields": len(v.fields), "wall": v.circuit.kind if v.circuit else "none", "middle": [round(x, 2) for x in v.centre], "radius": round(v.radius, 1)}  # fmt: skip
    return {}

