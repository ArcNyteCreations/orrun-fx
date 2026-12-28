# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that scatter anything on anything, the user's own maps, and animal trails (docs/PLANTS.md).

An ``own_map`` wire carries a map the user made (usermaps.py) with the land it may fill from; a ``scatter_rule`` wire one rule
of where things go."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import usermaps as M
from ..scatter import Along, Ground, Land, Placed, ScatterError, Skin, Within, scatter, trails
from ..terrain.core import Terrain
from ..terrain.fmath import hash2, unit
from ..terrain.shapes import TerrainError
from . import instances as I
from .geometry import Geometry
from .nodegraph import GraphError, Socket
from .params import ParamSpec
from .value_geo_nodes import GEO, geo_node

GROUND = (Socket("terrain", "terrain"), Socket("surface", "geometry"))
RULES = Socket("rules", "scatter_rule", multi=True)
MAPS = Socket("maps", "own_map", multi=True)
MAP = Socket("map", "own_map")
BEFORE = Socket("before", "geometry", multi=True)
ONS = ("surface", "inside", "along curves")
HAND = ParamSpec("Manual Edits", text=True, max_len=5_000_000, help='What the brushes and the pointer did, as JSON: {"erase": [...], "add": [...], "move": {...}, "remove": [...]}')


@dataclass(frozen=True)
class OwnMap:
    """A map of the user's at one frame, and the land it can fill from."""

    text: str  # the map as JSON
    frame: float = 1.0
    land: Any = None  # a Land

    @property
    def data(self) -> dict:
        return json.loads(self.text)

    @property
    def name(self) -> str:
        return self.data["name"]

    def at(self, x, y) -> np.ndarray:
        return M.value(self.text, x, y, None if self.land is None else self.land.knows, self.frame)

    def adding(self, mark: dict) -> OwnMap:
        d = self.data
        d["marks"] = [*d["marks"], mark]
        return OwnMap(json.dumps(M.check(d)), self.frame, self.land)


def said(ctx, fn):
    """``fn()``, with a mistake in the settings told as this node's."""
    try:
        return fn()
    except (ScatterError, M.MapError, TerrainError, ValueError) as e:
        if isinstance(e, GraphError):
            raise
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def num(label, d, lo, hi, soft, unit="", help="", step=0.01, dec=2):
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help), d


def whole(label, d, lo, hi, soft, help=""):
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help), d


def flag(label, d=False, help=""):
    return ParamSpec(label, toggle=True, help=help), d


def text(label, d="", help="", most=4096):
    return ParamSpec(label, text=True, max_len=most, help=help), d


def pick(label, options, d, help=""):
    return ParamSpec(label, choices=tuple(options), help=help), d


def vec(label, d, unit="", help="", soft=(-10.0, 10.0), lo=-1e6, hi=1e6):
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], 0.01, 3, vector=True, help=help), d


def from_json(s: str, what: str, empty):
    if not (s or "").strip():
        return empty
    try:
        got = json.loads(s)
    except ValueError as e:
        raise ScatterError(f"{what} can't be read: {e}") from None
    if not isinstance(got, type(empty)):
        raise ScatterError(f"{what} should be a {'list' if isinstance(empty, list) else 'set of named values'}")
    return got


def maps_of(wired) -> Callable:
    """``f(name, x, y)`` over the maps wired in."""
    have = {m.name: m for m in wired or [] if m is not None}
    return lambda name, x, y: have[name].at(x, y) if name in have else None


def curves_of(g: Geometry) -> list[np.ndarray]:
    """The curves (or face outlines) of a geometry as lines."""
    P, out = np.asarray(g.P, float), []
    for a, b, c in zip(g.prim_start[:-1], g.prim_start[1:], g.prim_closed, strict=True):
        v = g.vertex_point[a:b]
        out.append(P[np.append(v, v[0]) if c else v])
    return out


def ground_of(G: dict, on: str = "surface", box=None, detail: float = 0.5, maps=None):
    """What things stand on: the terrain that is wired in, else the surface."""
    t, g = G.get("terrain"), G.get("surface")
    if t is not None:
        if not isinstance(t, Terrain):
            raise ScatterError("'terrain' needs a terrain wire")
        if on != "surface":
            raise ScatterError("a terrain only has a surface to scatter on")
        return Land(t, box, detail, maps, getattr(t, "stand", None))  # (Terrain to Field Model knows its finer ground)
    if g is None:
        raise ScatterError("nothing to stand on: wire a terrain or a surface in")
    g = I.real(g)
    if on == "along curves":
        return Along(curves_of(g), maps=maps)
    T, own = g.triangles()
    if not len(T):
        raise ScatterError("the surface has no faces" + (" (for lines, set On to along curves)" if g.count("prim") else ""))
    if on == "inside":
        return Within(g.P, T, maps)
    attrs = {}
    for c in ("prim", "point"):
        for i in g.attrib_info(c):
            a = g.read(c, i.name)
            if a.dtype != object and a.ndim == 1:
                attrs[i.name] = a if c == "point" else np.asarray(a, float)[own]
        for name in g.groups[c]:
            a = g._read_group(c, name).astype(float)
            attrs[name] = a if c == "point" else a[own]
    return Skin(g.P, T, attrs, maps=maps)


def placed_of(gs) -> list[Placed]:
    """What earlier scatters put down, from their geometry: points with ``layer`` and ``radius``."""
    out = []
    for k, g in enumerate(gs or []):
        if g is None or not g.count("point"):
            continue
        n = g.count("point")
        has = lambda x: g.has_attrib("point", x)  # noqa: E731, B023
        names = np.asarray(g.read("point", "layer"), object).astype(str) if has("layer") else np.full(n, f"layer {k + 1}")
        r = np.asarray(g.read("point", "radius"), float) if has("radius") else np.zeros(n)
        i = np.asarray(g.read("point", "id"), np.int64) if has("id") else np.arange(n)
        A = I.axes(g)
        for name in dict.fromkeys(names):
            m = names == name
            P = np.asarray(g.P, float)[m]
            out.append(Placed(name, P, A[m], np.zeros(len(P), np.int64), i[m], np.tile([0, 0, 1.0], (len(P), 1)), r[m], np.ones(len(P)), {}))
    return out


def box_param():
    return {"center": vec("Center", (0.0, 0.0, 0.0), "m", "Middle of the area on a terrain (x, y)", (-1000.0, 1000.0)),
            "size": num("Size", 0.0, 0.0, 1e5, (0.0, 2000.0), "m", "Width of the square area on a terrain; 0 for all of it", 1.0, 1)}  # fmt: skip


def box_of(p, G) -> tuple | None:
    t = G.get("terrain")
    if t is None or not isinstance(t, Terrain):
        return None
    x0, y0, x1, y1 = t.extent()
    if p["size"] <= 0:
        return x0, y0, x1, y1
    (cx, cy), h = p["center"][:2], p["size"] / 2
    return max(cx - h, x0), max(cy - h, y0), min(cx + h, x1), min(cy + h, y1)


# -- the user's own maps ----------------------------------------------------------------------------------------------
@geo_node("own_map", "Paint Map", options={"name": text("Name", "My map", "What you call it. Rules, looks and other nodes find it by this name", 60),
          "join": pick("Overlap", M.JOINS, "add", "add: crossings are stronger; strongest: the stronger one counts"),
          "most": num("Max Value", 1.0, 0.0, 1000.0, (0.0, 4.0), help="The map never goes above this"),
          "marks": text("Marks", "", "What was painted and drawn on it, as JSON (the map card and the shot write it)", 20_000_000)},
          geos=(Socket("terrain", "terrain"),), outs=(MAP,), category="scatter", cls="terrain", wanted=False, timed=lambda p: '"keys"' in str(p.get("marks")), summary="{name}: a map of your own")  # fmt: skip
def _own_map(G, S, p, ctx):
    """A map of your own: a value at every place of the land that you paint, draw or fill, and use for what you need. Nothing
    is made or stored until you add one. A terrain wired in lets it fill from the land."""
    t = G.get("terrain")
    return said(ctx, lambda: OwnMap(json.dumps(M.check({"name": p["name"].strip(), "join": p["join"], "most": p["most"], "marks": from_json(p["marks"], "the map's marks", [])})),
                                    ctx.frame, Land(t) if isinstance(t, Terrain) else None))  # fmt: skip


def _map_in(G, ctx) -> OwnMap:
    m = G.get("map")
    if not isinstance(m, OwnMap):
        raise GraphError(f"node {ctx.node_id!r}: wire a Paint Map into 'map'")
    return m


_STRONG = {"strength": num("Strength", 1.0, 0.0, 1000.0, (0.0, 2.0), help="What it adds in its middle"), "soft": num("Falloff", 0.5, 0.0, 1.0, (0.0, 1.0), help="0 a hard edge, 1 fades from the middle")}


@geo_node("own_map_line", "Paint Map Line", options={"points": text("Points", "-50 0; 50 0", '"x y; x y; ..." in meters. A point can carry its own numbers: "x y width strength soft"', 400_000),
          "width": num("Width", 8.0, 0.0, 1e5, (0.1, 100.0), "m"), **_STRONG, "closed": flag("Cyclic", help="Joins its ends")},
          geos=(MAP, Socket("curve", "geometry")), outs=(MAP,), category="scatter", cls="terrain", summary="A line {width} wide")  # fmt: skip
def _map_line(G, S, p, ctx):
    """Draws a smooth line on your map: a road, a vein, a path of any kind. Its settings can be animated. A curve wired in is used
    in place of the typed points."""
    m, g = _map_in(G, ctx), G.get("curve")

    def add():
        lines = [c[:, :2].tolist() for c in curves_of(I.real(g))] if g is not None else [_points(p["points"])]
        out = m
        for pts in lines:
            out = out.adding({"kind": "line", "points": pts, "width": p["width"], "strength": p["strength"], "soft": p["soft"], "closed": p["closed"]})
        return out

    return said(ctx, add)


def _points(s: str) -> list[list[float]]:
    try:
        return [[float(v) for v in q.replace(",", " ").split()] for q in s.split(";") if q.strip()]
    except ValueError:
        raise ScatterError("points are 'x y; x y; ...' in meters") from None


@geo_node("own_map_spot", "Paint Map Spot", options={"at": vec("Center", (0.0, 0.0, 0.0), "m", "x, y", (-1000.0, 1000.0)), "size": num("Radius", 20.0, 0.0, 1e6, (0.1, 500.0), "m"),
          **_STRONG, "erase": flag("Erase", help="Takes away in place of adding")}, geos=(MAP,), outs=(MAP,), category="scatter", cls="terrain", summary="A spot {size} round")  # fmt: skip
def _map_spot(G, S, p, ctx):
    """A round spot on your map."""
    return said(ctx, lambda: _map_in(G, ctx).adding({"kind": "spot", "at": list(p["at"][:2]), **{k: p[k] for k in ("size", "strength", "soft", "erase")}}))


@geo_node("own_map_fill", "Paint Map Fill", options={"of": pick("Source", M.FILLS, "hollow", "hollow: meters below the land around; flow: how much water runs there (log10 of m²); trees: how much crowns cover"),
          "low": num("From Min", 0.0, -1e6, 1e6, (0.0, 50.0), help="The land's value that gives nothing"), "high": num("From Max", 10.0, -1e6, 1e6, (0.0, 50.0), help="The land's value that gives the full strength"),
          "strength": _STRONG["strength"], "invert": flag("Invert")},
          geos=(MAP, Socket("trees", "geometry", multi=True)), outs=(MAP,), category="scatter", cls="terrain", copies=True, summary="Filled from {of}")  # fmt: skip
def _map_fill(G, S, p, ctx):
    """Fills your map from the land: deep hollows, water courses, heights, or the cover of trees wired in."""
    m = _map_in(G, ctx)
    mark = {"kind": "fill", **{k: p[k] for k in ("of", "low", "high", "strength", "invert")}}
    if p["of"] == "trees":
        layers = placed_of(G.get("trees"))
        if not layers:
            raise GraphError(f"node {ctx.node_id!r}: wire trees in to fill the map from their cover")
        return OwnMap(m.adding(mark).text, m.frame, _WithTrees(m.land, layers))
    if m.land is None:
        raise GraphError(f"node {ctx.node_id!r}: wire a terrain into Paint Map to fill from {p['of']}")
    return said(ctx, lambda: m.adding(mark))


class _WithTrees:
    def __init__(self, land, layers):
        self.land, self.layers = land, layers

    def knows(self, name, x, y):
        from ..scatter.rules import shade

        return shade(np.stack([x, y, 0 * x], 1), self.layers) if name == "trees" else None if self.land is None else self.land.knows(name, x, y)


@geo_node("own_map_attribute", "Paint Map to Attribute", options={"name": text("Name", "", "Attribute to write; empty: the map's own name", 60), "times": num("Multiplier", 1.0, -1e6, 1e6, (0.0, 2.0))},
          geos=(GEO, MAP), category="scatter", copies=True, summary="Your map on every point")  # fmt: skip
def _map_attribute(G, S, p, ctx):
    """Reads your map at every point and keeps it as an attribute, so looks, effects and any other node can use it."""
    m, g = _map_in(G, ctx), G["geometry"].copy()
    if g.count("point"):
        P = np.asarray(g.P, float)
        g.set_attrib("point", p["name"].strip() or _attr_name(m.name), said(ctx, lambda: m.at(P[:, 0], P[:, 1])) * p["times"], type="float")
    return g


def _attr_name(s: str) -> str:
    """A map's name as an attribute can have it."""
    out = "".join(c if c.isalnum() and c.isascii() else "_" for c in s.strip()) or "map"
    return "_" + out if out[0].isdigit() else out


@geo_node("own_map_mask", "Paint Map to Terrain Mask", options={"use": pick("Target", ("strength", "uplift", "erodibility"), "strength", "strength: whatever stage it is wired to; the others steer a Terrain Land"),
          "invert": flag("Invert")}, geos=(MAP,), outs=(Socket("feature", "terrain_feature"),), category="scatter", cls="terrain", summary="Your map steers the terrain")  # fmt: skip
def _map_mask(G, S, p, ctx):
    """Lets your map steer the terrain itself: where a stage works, where land rises, where rock is soft."""
    m = _map_in(G, ctx)
    if any(k["kind"] == "fill" for k in m.data["marks"]):
        raise GraphError(f"node {ctx.node_id!r}: a map that is filled from the land can't shape the same land; use lines, spots or paint")
    return {"kind": "mask", "source": "map", "map": m.text, "frame": m.frame, "use": p["use"], "invert": p["invert"]}


# -- rules -----------------------------------------------------------------------------------------------------------
RULE = Socket("rule", "scatter_rule")


@geo_node("scatter_where", "Scatter Filter", options={
          "what": text("Attribute", "slope", "height, slope (°), facing (° from north), curvature, wetness, to_water (m), under_water (m), hollow (m), flow, rain, snow, shade, rock, scree, dirt, grass, sand, an attribute of the surface, or the name of your map", 60),
          "use_low": flag("Use Min", True), "low": num("Min", 0.0, -1e9, 1e9, (0.0, 90.0)), "use_high": flag("Use Max", True), "high": num("Max", 35.0, -1e9, 1e9, (0.0, 90.0)),
          "soft": num("Falloff", 5.0, 0.0, 1e9, (0.0, 30.0), help="Fades out over this much past each end"), "strength": num("Strength", 1.0, 0.0, 1.0, (0.0, 1.0)), "invert": flag("Invert")},
          geos=(MAP,), outs=(RULE,), category="scatter", cls="attribute", wanted=False, summary="{what} from {low} to {high}")  # fmt: skip
def _where(G, S, p, ctx):
    """One rule of where things go. All the rules wired into a scatter must allow a place. With both ends off, the value itself
    (0 to 1) is the chance: that is how a painted map sets density."""
    r = {"what": p["what"].strip(), "soft": p["soft"], "strength": p["strength"], "invert": p["invert"]}
    r |= {k: p[k] for k in ("low", "high") if p["use_" + k]}
    m = G.get("map")
    if m is not None:
        r["what"], r["map"] = m.name, m
        if not p["use_low"] and not p["use_high"]:
            r.pop("soft")
    return r


@geo_node("scatter_near", "Scatter Proximity", options={"layer": text("Layer", "trees", "The name of an earlier layer", 60), "keep": pick("Keep", ("away", "by"), "away"),
          "within": num("Distance", 1.0, 0.0, 1e6, (0.0, 20.0), "m"), "soft": num("Falloff", 0.0, 0.0, 1e6, (0.0, 10.0), "m"), "from_edge": flag("From Edge", help="Measured from the thing's edge, not its middle")},
          geos=(), outs=(RULE,), category="scatter", cls="attribute", wanted=False, summary="{keep} {layer}, {within}")  # fmt: skip
def _near(G, S, p, ctx):
    """Keeps things away from an earlier layer, or gathers them by it."""
    return {"near": True, **{k: p[k] for k in p}}


def rules_in(wired) -> tuple[tuple, tuple, list]:
    where, near, maps = [], [], []
    for r in wired or []:
        if not isinstance(r, dict):
            continue
        r = dict(r)
        if r.pop("near", None):
            near.append(r)
        else:
            if (m := r.pop("map", None)) is not None:
                maps.append(m)
            where.append(r)
    return tuple(where), tuple(near), maps


def camera_of(ctx, p) -> dict:
    """The render camera's part in a scatter."""
    v = getattr(ctx, "view", None)
    if not v or not (p["cull"] or p["fade_to"] > 0):
        return {}
    out = {"eye": tuple(v["eye"])}
    if p["cull"]:
        high = np.tan(np.radians(v["fov"]) / 2)
        corner = float(np.degrees(2 * np.arctan(high * np.hypot(1.0, v["width"] / max(v["height"], 1)))))  # across the picture's diagonal
        look = np.asarray(v["target"], float) - np.asarray(v["eye"], float)
        out |= {"look": tuple(look), "angle": corner, "margin": p["margin"]}
    if p["fade_to"] > 0:
        out |= {"fade_from": p["fade_from"], "fade_to": p["fade_to"], "least": p["least"]}
    return out


CAMERA = {"cull": flag("Camera Culling", help="Leaves out what the camera doesn't see"), "margin": num("Margin", 10.0, 0.0, 1e5, (0.0, 100.0), "m", "Kept this far outside the picture, for shadows and reflections"),
          "fade_from": num("Fade Start", 50.0, 0.0, 1e6, (0.0, 1000.0), "m"), "fade_to": num("Fade End", 0.0, 0.0, 1e6, (0.0, 2000.0), "m", "Distance from the camera; 0 keeps everything"),
          "least": num("Min Density", 0.0, 0.0, 1.0, (0.0, 1.0), help="Share that stays however far")}  # fmt: skip


# turns that stand a thing's own x, y or -z, -y, -x up
STANDS = {"x": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), "y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
          "-x": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]), "-y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]), "-z": np.diag([1.0, -1.0, -1.0])}  # fmt: skip


@geo_node("scatter_things", "Scatter Objects", options={
          "name": text("Layer Name", "things", "Later layers find this one by its name", 60), "on": pick("Distribute On", ONS, "surface"),
          "density": num("Density", 0.1, 0.0, 1e6, (0.0, 10.0), "", "Places a m² (a meter along curves, a m³ inside)", 0.01, 4),
          "amount": whole("Amount", 0, 0, 20_000_000, (0, 10_000), "How many places in all, before rules take some away; 0: by density"), "shown": num("Viewport Amount", 1.0, 0.0, 1.0, (0.0, 1.0), help="Share of them drawn while you work. Finals always have all"), "even": flag("Even", True, "Spread out, or wholly by chance"),
          "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)), "weights": text("Weights", "", "How often each thing is picked, in the order they are wired: 3, 1, 1. Empty: all the same", 4096),
          "in_order": flag("In Order", help="Things follow each other in place of being picked by chance"), "together": flag("Whole Geometry", help="Every place gets all the things, as they stand to each other"),
          "patches": num("Patch Size", 0.0, 0.0, 1e5, (0.0, 100.0), "m", "The same thing gathers in patches this large"), "apart": num("Min Distance", 0.0, 0.0, 1e5, (0.0, 20.0), "m"),
          "room": num("Avoid Overlap", 0.0, 0.0, 10.0, (0.0, 2.0), help="Least distance as a share of both things' radii; 1: they just touch"),
          "clump": num("Clumps", 0.0, 0.0, 1.0, (0.0, 1.0), help="0 spread, 1 only in clumps"), "clump_size": num("Clump Size", 10.0, 0.01, 1e5, (0.5, 100.0), "m"),
          "scale_low": num("Scale Min", 0.8, 1e-6, 1e6, (0.1, 3.0)), "scale_high": num("Scale Max", 1.2, 1e-6, 1e6, (0.1, 3.0)), "scale_even": num("Scale Bias", 0.0, 0.0, 1.0, (0.0, 1.0), help="0: every size as common"),
          "scale_axes": vec("Random Stretch", (0.0, 0.0, 0.0), help="Extra change along each axis, a share", soft=(0.0, 1.0), lo=0.0, hi=1.0),
          "scale_by": text("Scale by Attribute", "", "A fact, attribute or map that changes the size", 60), "by_low": num("From Min", 0.0, -1e9, 1e9, (0.0, 1.0)), "by_high": num("From Max", 1.0, -1e9, 1e9, (0.0, 1.0)),
          "size_low": num("To Min", 1.0, 0.0, 1e3, (0.0, 2.0)), "size_high": num("To Max", 1.0, 0.0, 1e3, (0.0, 2.0)),
          "align": num("Align to Normal", 0.0, 0.0, 1.0, (0.0, 1.0), help="0 upright, 1 square to it"), "axis": pick("Up Axis", ("z", "y", "x", "-z", "-y", "-x"), "z", "Which way of the thing stands up from the ground"),
          "lean": num("Random Tilt", 0.0, 0.0, 180.0, (0.0, 30.0), "°", step=1.0), "lean_least": num("Min Tilt", 0.0, 0.0, 180.0, (0.0, 30.0), "°", step=1.0),
          "turn_low": num("Rotation Min", 0.0, -1e6, 1e6, (-180.0, 360.0), "°", step=1.0), "turn_high": num("Rotation Max", 360.0, -1e6, 1e6, (-180.0, 360.0), "°", step=1.0),
          "face": pick("Facing", ("any way", "downhill", "uphill", "along", "point", "away"), "any way", "What a turn of 0 looks at (+y of the thing)"), "face_at": vec("Facing Target", (0.0, 0.0, 0.0), "m"),
          "up": num("Offset", 0.0, -1e5, 1e5, (-1.0, 1.0), "m"), "sink": num("Sink", 0.0, -10.0, 10.0, (0.0, 0.5), help="A share of its size"), "move": vec("Random Offset", (0.0, 0.0, 0.0), "m", "Along the ground and up", (0.0, 1.0), 0.0),
          "flip": num("Random Mirror", 0.0, 0.0, 1.0, (0.0, 1.0), help="Share of them"), "keep_turn": flag("Keep Rotation", help="Things keep where they stood, as an offset from the place"),
          **CAMERA, **box_param(), "by_hand": (HAND, "")},
          geos=(Socket("things", "geometry", multi=True), *GROUND, RULES, MAPS, BEFORE), category="scatter", copies=True, wanted=False, summary="{name}: {density} a m²")  # fmt: skip
def _scatter(G, S, p, ctx):
    """Puts copies of anything on a terrain, a surface, inside a closed shape or along curves, by rules. Layers follow each other:
    wire an earlier scatter into 'before' and a rule can keep away from it or gather by it. Without things it gives plain points."""

    def run():
        things = [g for g in G["things"] or [] if g is not None and g.count("point")]
        if p["together"] and len(things) > 1:
            things = [I.make(Geometry.from_points(np.zeros((len(things), 3))), things, np.arange(len(things)), np.eye(3))]
        n = max(len(things), 1)
        w = [float(v) for v in p["weights"].replace(",", " ").split()] or [1.0] * n
        if len(w) != n:
            raise ScatterError(f"give one share for each of the {n} things, or none")
        radii = []
        for g in things or [None]:
            lo, hi = I.box_of(g) if g is not None else (np.zeros(3), np.zeros(3))
            radii.append(float(np.max(np.abs([lo[:2], hi[:2]]))))
        where, near, own = rules_in(G["rules"])
        L = {"name": p["name"].strip() or "things", "weights": w, "size": radii, "where": where, "near": near, "camera": camera_of(ctx, p), "by_hand": from_json(p["by_hand"], "the hand edits", {}),
             "scale": (p["scale_low"], p["scale_high"]), "turn": (p["turn_low"], p["turn_high"]), "face": "" if p["face"] == "any way" else p["face"]}  # fmt: skip
        L |= {k: p[k] for k in ("density", "even", "seed", "in_order", "patches", "apart", "room", "clump", "clump_size", "scale_even", "scale_axes", "align", "lean", "lean_least", "face_at", "up", "sink", "move", "flip")}
        if p["scale_by"].strip():
            L["scale_by"] = ({"what": p["scale_by"].strip(), "low": p["by_low"], "high": p["by_high"], "from": p["size_low"], "to": p["size_high"]},)
        maps = maps_of([*(G["maps"] or []), *own])
        ground = ground_of(G, p["on"], box_of(p, G), maps=maps)
        if p["amount"]:
            size = ground.area()
            L["density"] = p["amount"] / size if size > 0 else 0.0
        used.append(L["density"])
        d = scatter(ground, L, placed_of(G["before"]), maps)
        if p["shown"] < 1.0 and not ctx.final:
            d = d.take(unit(hash2(d.id & 0xFFFFFFFF, d.id >> 32, 7, 409)) < p["shown"])
        if p["axis"] != "z":
            d.A = d.A @ STANDS[p["axis"]]
        return things, d

    used: list = []
    things, d = said(ctx, run)
    pts = Geometry.from_points(d.P)
    pts.set_detail("scatter_density", float(used[-1]))  # what the brush paints with
    pts.set_attrib("point", "id", d.id, type="int")
    pts.set_attrib("point", "N", d.N, type="float")
    pts.set_attrib("point", "pscale", d.scale, type="float")
    pts.set_attrib("point", "radius", d.radius, type="float")
    pts.set_attrib("point", "layer", np.full(len(d), d.name, object), type="string")
    if not things:
        return pts
    return I.make(pts, things, d.thing, d.A)


# -- trails ----------------------------------------------------------------------------------------------------------
@geo_node("trail", "Trail", options={"places": text("Places", "-20 0; 20 0", '"x y; x y; ..." in meters: a den, water, food. The trail joins them in turn', 400_000),
          "find": flag("Find Path", True, "Round hills, water and thick wood. Off: straight from place to place in a smooth line"),
          "steep": num("Max Slope", 12.0, 0.1, 90.0, (2.0, 45.0), "°", step=1.0), "follow": num("Use Existing Paths", 0.6, 0.0, 1.0, (0.0, 1.0)),
          "width": num("Width", 0.5, 0.02, 1000.0, (0.1, 5.0), "m"), "use": num("Use", 0.7, 0.0, 1.0, (0.0, 1.0), help="0.2 brushed aside now and then, 1 worn to bare earth"),
          "wander": num("Randomness", 0.12, 0.0, 1.0, (0.0, 0.5)), "name": text("Name", "trail", "The map's name, for rules", 60), "seed": whole("Seed", 1, 0, 2**31 - 1, (0, 1000)),
          "fine": whole("Search Detail", 220, 16, trails.MOST, (50, 400))},
          geos=(*GROUND, Socket("avoid", "own_map")), outs=(MAP, Socket("line", "geometry")), category="scatter", cls="terrain", wanted=False, summary="A trail {width} wide")  # fmt: skip
def _trail(G, S, p, ctx):
    """An animal trail or footpath: a map of how trodden each place is, and its line. Wire the map into rules (grass where the
    trail is under 0.5), into Flatten Plants, or into the ground's look."""
    from ..usermaps import curve

    def run():
        g = ground_of(G)
        pts = np.asarray([q[:2] for q in _points(p["places"])], float)
        if not p["find"]:
            lines = [curve(pts, max(p["width"] * 0.5, 0.05))]
        else:
            if isinstance(g, Skin):
                g = Below(g)
            lines = trails.easiest(g, pts, G["avoid"].at if G.get("avoid") is not None else None, p["steep"], p["follow"], fine=p["fine"])
        m = OwnMap(json.dumps(trails.trail(lines, p["width"], p["use"], p["name"].strip() or "trail", p["wander"], p["seed"])))
        zs = [g.at(L[:, 0], L[:, 1])[0] for L in lines]
        ends = np.cumsum([len(z) for z in zs])
        return m, Geometry.from_polys(np.concatenate(zs), [np.arange(b - len(z), b) for z, b in zip(zs, ends, strict=True)], closed=False)

    return said(ctx, run)


class Below(Ground):
    """A mesh as land: it has an edge, and is asked for its height at x and y from above."""

    def __init__(self, skin: Skin):
        lo, hi = skin.P.min(0), skin.P.max(0)
        super().__init__((lo[0], lo[1], hi[0], hi[1]))
        self.skin = skin

    def at(self, x, y):
        return self.skin.at(x, y)


@geo_node("press_down", "Flatten Plants", options={"most": num("Max Tilt", 75.0, 0.0, 90.0, (0.0, 90.0), "°", "How far growth is pushed over where the map is 1", 1.0), "bare": num("Remove Above", 0.75, 0.0, 10.0, (0.0, 1.0), help="Where the map is stronger nothing grows"),
          "times": num("Multiplier", 1.0, 0.0, 100.0, (0.0, 2.0))}, geos=(GEO, MAP), category="scatter", copies=True, summary="Pushed over by your map")  # fmt: skip
def _press(G, S, p, ctx):
    """Pushes scattered plants over and aside along a trail, where something lay, or wherever your map says."""
    g, m = G["geometry"], _map_in(G, ctx)
    I.need_copies(g, "Flatten Plants")
    P = np.asarray(g.P, float)
    v, way = said(ctx, lambda: trails.trodden(P, m.data) if m.land is None else (m.at(P[:, 0], P[:, 1]), np.tile([1.0, 0.0], (len(P), 1))))
    v = v * p["times"]
    M4 = I.matrices(g)
    M4[:, :3, :3] = trails.press(M4[:, :3, :3], v, way, p["most"])
    out = I.place(g, M4)
    return out.delete("point", v > p["bare"]) if (v > p["bare"]).any() else out


NODES = ("own_map", "own_map_line", "own_map_spot", "own_map_fill", "own_map_attribute", "own_map_mask", "scatter_where", "scatter_near", "scatter_things", "trail", "press_down")
