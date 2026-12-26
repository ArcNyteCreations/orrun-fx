# SPDX-License-Identifier: GPL-3.0-or-later
"""The procedural node graph.

A graph is plain data: nodes (a type, parameters, a position) and links
between named sockets. Cooking the graph gives the scene the solvers run:

    graph  --cook-->  scene (tank, objects, coupling)  --build-->  simulation

Design (see docs/NODE_GRAPH.md):

* **Node types are small Python functions** registered with ``@node``: a
  parameter schema, typed sockets and a pure ``cook(ctx, inputs, params)``.
  An agent adds a node by writing one function.
* **Data wires and relation wires.** Data wires carry values downstream and
  must not form cycles. Relation wires (coupling) tie two solvers together,
  may point both ways, and are read when the scene is assembled.
* **Cooking is pure and cached by content.** A node's key is a hash of its
  type, id, parameters and the keys of everything upstream, so an edit recooks
  only the nodes downstream of it, and the same graph always cooks to the
  same scene.
* **Objects are named by the node that makes them**, so caches, selections
  and agents can refer to them across recooks.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from functools import partial
from typing import Any

from ..anim import curve as _C
from ..anim import keys as _K
from ..coupling.forces import lengths
from ..coupling.sim_scene import PAIRS
from ..scene.scene import (Breakable, FluidBlock, ForceObject, GasDomain, GasSource, HairObject, LiquidBody, MpmBody, MpmDomain, RigidBox, Scene,
                           TAP_FLOWS, Tank, Weather)
from . import animation as A
from . import instances, scene_view
from . import scene_objects as SO
from . import params as P
from .geometry import GeometryError
from .params import ParamSpec

COUPLING_MODES = ("one_way", "lagged", "strong", "field")
# parameters added after graphs were first saved: a file without them gets the default
_HEAT_PARAMS = ("material", "temperature", "ambient", "convection", "emissivity", "contact")
_MOTION = ("friction", "bounce", "spin", "move_damping", "turn_damping", "asleep")
ADDED_OLD = {("terrain_to_field", "crags"): 0.0, ("terrain_to_field", "stones"): 0.0}  # what a file without the parameter gets where that is not the default: it looks as it did
ADDED_PARAMS = {"terrain_to_field": ("crags", "crags_size", "stones"), "field_transform": ("pivot",), "rigid_box": ("sound_material", "rotation", *_MOTION), "fluid_block": ("velocity", *_HEAT_PARAMS),
                "fluid_emitter": _HEAT_PARAMS, "hair_roots": ("even",),
                "hair_sim": ("hair_friction", "hair_volume", "hair_squash"), "hair_object": ("represents", "dry_time", "fur"),
                "field_melt": ("liquid_until",), "breakable": ("inside", "shards", "dust_cloud", "breaks", "max_pieces", "bend", "rebar", "rebar_size",
                                                             "active_from", "spots", "cracks", "fissure", *_MOTION), "sculpt_layer": ("gens",),
                "gas_source": ("heat_release", "inflow_turbulence", "fire_power", "push_out", "ride_push", "model", "rotation", "grow", "skin", "speed",
                               "spread", "substeps", "trails", "trail_speed", "trail_spread", "trail_size", "trail_time", "trail_least"),
                # no box (Dec 21): every domain is open, old ones too (owner: nothing made needs the box kept)
                "liquid_body": ("viscosity", "tension", "contact_angle", "foam", "foam_life", "ocean_wind",
                                "ocean_fetch", "ocean_direction", "ocean_depth", "ocean_extent", "ocean_reach", "whitecaps", "ocean_height",
                                "ocean_chop", "ocean_shortest", "ocean_alignment", "ocean_against", "ocean_peak", "foam_speed",
                                "foam_rise", "foam_most", "foam_spray", "foam_bubbles", "step_cells", "most_steps",
                                "surface_radius", "surface_smooth", "surface_detail", "flow", "flow_rate",
                                "roughness", "map_cell", "on", "model", "rotation", "attach_to", "litres", "speed",
                                "push_out", "inherit", "spread", "grow", "skin", "least_steps"),
                "gas_domain": ("pad", "max_tiles", "flame_brightness", "time_scale", "min_steps", "gravity_scale",
                               "flame_vorticity", "smoke_color", "smoke_opacity", "smoke_scatter", "flame_tint"),
                "pyro_preset": ("aim", "blast", "blast_spread", "trails"),
                "mpm_domain": ("kill_below", "max_blocks"),
                "mpm_body": P.MPM_POUR,
                "scan_skin_import": ("parts", "normal_map", "recipe"), "field_boolean": ("steps",),
                "field_quad_remesh": ("seams",), "field_spline": ("order", "knots", "knot_vector"),
                "field_retopo": ("radial", "radial_axis"),
                "text_shape": ("marks", "slant", "thicker", "edge", "edge_steps", "bold_font", "italic_font", "both_font", "small", "line_at", "line_thick"),
                "energy_surface": ("tinted",),
                "instance_on_points": ("random_turn", "random_size", "seed", "point_size", "face"),
                "field_paint": ("detail",), "terrain_strata": ("vary",)}  # added with a default that keeps old
# files behaving as before (docs/SCENE_FORMAT.md); a change of behaviour needs a new node version instead
TAP_KEYS = ("on", "lo", "hi", "rotation", "velocity", "litres", "speed", "push_out", "inherit", "spread")  # what a tap or drain plays
SWITCHES = (("liquid_body", "on"), ("force", "on"), ("mpm_body", "on"))  # on/off settings that take keyframes: 0 or 1, held until the next key
SOLVER_KINDS = ("rigid", "fluid", "gas", "hair", "mpm")


class GraphError(ValueError):
    """A graph edit or cook that cannot work; the message says which node and why."""


# ---------------------------------------------------------------------------------------------
# values on the wires
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Bundle:
    """What an ``objects`` wire carries: any mix of rigid bodies, fluids and colliders.

    Items are never changed in place; nodes build new ones with ``dataclasses.replace``.
    ``makers`` records which node made each object, so an error or a UI can point at it.
    """

    rigid_boxes: tuple[RigidBox, ...] = ()
    fluids: tuple[FluidBlock, ...] = ()
    tanks: tuple[Tank, ...] = ()
    makers: tuple[tuple[str, str], ...] = ()
    breakables: tuple[Breakable, ...] = ()  # solids that break (destruction); rigid solver
    gas_domains: tuple[GasDomain, ...] = ()
    gas_sources: tuple[GasSource, ...] = ()
    hair: tuple[HairObject, ...] = ()  # simulated grooms (hair solver)
    mpm_domains: tuple[MpmDomain, ...] = ()  # sand, snow and mud (MPM solver)
    mpm_bodies: tuple[MpmBody, ...] = ()
    liquid_bodies: tuple[LiquidBody, ...] = ()  # water (FLIP liquid solver)
    weathers: tuple[Weather, ...] = ()  # clouds, rain, snow (weather solver)
    forces: tuple[ForceObject, ...] = ()  # wind, vortex, magnet (force solver)

    def objects(self) -> tuple:
        return (*self.rigid_boxes, *self.breakables, *self.fluids, *self.gas_domains, *self.gas_sources, *self.hair,
                *self.mpm_domains, *self.mpm_bodies, *self.liquid_bodies, *self.weathers, *self.forces)

    def map(self, box: Callable | None = None, fluid: Callable | None = None, tank: Callable | None = None,
            breakable: Callable | None = None, domain: Callable | None = None,
            source: Callable | None = None, mpm_domain: Callable | None = None,
            mpm_body: Callable | None = None, liquid: Callable | None = None,
            weather: Callable | None = None, force: Callable | None = None) -> Bundle:
        return Bundle(
            tuple(box(b) for b in self.rigid_boxes) if box else self.rigid_boxes,
            tuple(fluid(f) for f in self.fluids) if fluid else self.fluids,
            tuple(tank(t) for t in self.tanks) if tank else self.tanks,
            self.makers,
            tuple(breakable(b) for b in self.breakables) if breakable else self.breakables,
            tuple(domain(d) for d in self.gas_domains) if domain else self.gas_domains,
            tuple(source(g) for g in self.gas_sources) if source else self.gas_sources,
            self.hair,
            tuple(mpm_domain(d) for d in self.mpm_domains) if mpm_domain else self.mpm_domains,
            tuple(mpm_body(b) for b in self.mpm_bodies) if mpm_body else self.mpm_bodies,
            tuple(liquid(b) for b in self.liquid_bodies) if liquid else self.liquid_bodies,
            tuple(weather(w) for w in self.weathers) if weather else self.weathers,
            tuple(force(f) for f in self.forces) if force else self.forces,
        )

    @staticmethod
    def merge(bundles) -> Bundle:
        bundles = list(bundles)  # one concatenation per field: adding tuples pairwise was quadratic (10k objects)
        return Bundle(*(tuple(x for b in bundles for x in getattr(b, f)) for f in _BUNDLE_FIELDS))


_BUNDLE_FIELDS = ("rigid_boxes", "fluids", "tanks", "makers", "breakables", "gas_domains", "gas_sources", "hair",
                  "mpm_domains", "mpm_bodies", "liquid_bodies", "weathers", "forces")
assert _BUNDLE_FIELDS == tuple(f.name for f in fields(Bundle))


# ---------------------------------------------------------------------------------------------
# node types
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Socket:
    name: str
    type: str  # "objects" | "solver" | "coupling"
    multi: bool = False  # an input that takes any number of wires


RELATION_TYPES = {"coupling"}  # wires of these types tie nodes together instead of carrying data
SHOWN_TYPES = ("geometry", "objects", "field")  # wire types the viewport can show (display and template flags)


@dataclass(frozen=True)
class NodeType:
    name: str
    label: str
    category: str  # "source" | "modify" | "geometry" | "attribute" | "field" | "solver" | "output"
    cls: str  # header colour class in the node editor
    inputs: tuple[Socket, ...]
    outputs: tuple[Socket, ...]
    params: dict[str, ParamSpec]
    defaults: dict[str, Any]
    cook: Callable
    help: str = ""
    makes: str | None = None  # "rigid_box" | "fluid_block": the node makes one object named after its id
    solver: str | None = None  # "rigid" | "fluid" for solver nodes
    time_dependent: bool = False  # its result changes with the frame even with no keys (a simulation node)
    version: int = 1  # a behaviour change ships as a new version; old scenes keep the old one (docs/SCENE_FORMAT.md)
    upgrade: Callable | None = None  # params of version - 1 -> params of this version
    summary: str = ""  # the sentence on the node, from its settings (core/node_story.py): display only
    timed: Callable | None = None  # params -> whether keys kept inside the params change it by frame (Field Edit)

    def input(self, name: str) -> Socket:
        return _socket(self.inputs, name, self, "input")

    def output(self, name: str) -> Socket:
        return _socket(self.outputs, name, self, "output")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "label": self.label, "category": self.category, "help": self.help,
            "inputs": [{"name": s.name, "type": s.type, "multi": s.multi} for s in self.inputs],
            "outputs": [{"name": s.name, "type": s.type} for s in self.outputs],
            "params": {k: {**s.to_dict(), "default": _plain(self.defaults[k])} for k, s in self.params.items()},
            "version": self.version, "summary": self.summary,
        }  # fmt: skip


def _socket(sockets, name, t, what) -> Socket:
    for s in sockets:
        if s.name == name:
            return s
    raise GraphError(f"{t.label} has no {what} {name!r}; it has {[s.name for s in sockets]}")


NODE_TYPES: dict[str, NodeType] = {}  # name -> the newest version (what new nodes get)
# node types whose cook needs the cook pass itself, not only their inputs (zone ends and Bake, core/zones.py):
# name -> cook(run, node_id, value_of) -> outputs, and name -> deps(run, node_id) -> the nodes it reads now
RUN_COOKS: dict[str, Callable] = {}
RUN_DEPS: dict[str, Callable] = {}
KEY_EXTRA: dict[str, Callable] = {}  # name -> extra(run, node_id) -> text hashed into its content key
NODE_VERSIONS: dict[str, dict[int, NodeType]] = {}  # name -> every version still shipped, so old scenes cook


def node_type(type_name: str, version: int | None = None) -> NodeType:
    """A node type by name and version (newest when version is None or missing from an old file)."""
    if type_name not in NODE_VERSIONS:
        raise GraphError(f"unknown node type {type_name!r}; choose from {sorted(NODE_TYPES)}")
    if version is None:
        return NODE_TYPES[type_name]
    got = NODE_VERSIONS[type_name].get(version)
    if got is None:
        newest = NODE_TYPES[type_name].version
        if isinstance(version, int) and not isinstance(version, bool) and version > newest:
            raise GraphError(f"{NODE_TYPES[type_name].label} version {version} comes from a newer Orrun FX "
                             f"(this build has up to version {newest}); update Orrun FX to open it")
        raise GraphError(f"{type_name!r} has no version {version!r}; versions are {sorted(NODE_VERSIONS[type_name])}")
    return got


def type_for(n: dict) -> NodeType:
    """The type of a node as stored in a graph (a node saved before versions existed is version 1)."""
    return node_type(n["type"], n.get("version", 1))


@dataclass
class Ctx:
    """What a cook function may know besides its inputs and parameters."""

    node_id: str
    frame: float = 0.0
    fps: float = 24.0
    dt: float | None = None  # seconds one step covers inside a simulation zone (core/zones.py); else one frame
    iteration: int = 0  # the pass of the innermost for-each or repeat zone this cook is in (0 outside zones)
    view: dict | None = None  # the render camera, when a node of the graph reads it (core/scene_view.py)
    final: bool = False  # cooked for the final picture, not for the viewport
    keys: dict = field(default_factory=dict)  # the node's own keyframes by channel, for what adds up over the shot
    above: Callable[[str, str, str], list[str]] | None = None  # (input, node type, type to stop at) -> the nodes of that type upstream

    @property
    def time(self) -> float:
        return self.frame / self.fps

    @property
    def step(self) -> float:
        """Seconds to advance by: a simulation zone's step (frame / substeps), else one frame."""
        return self.dt if self.dt is not None else 1.0 / self.fps


def node(name: str, label: str, category: str, cls: str, *, inputs=(), outputs=(), params=None, defaults=None,
         help: str = "", makes: str | None = None, solver: str | None = None, time_dependent: bool = False,
         version: int = 1, upgrade: Callable | None = None, summary: str | None = None,
         timed: Callable | None = None):
    """Register a node type. The function is ``cook(ctx, inputs, params) -> {output name: value}``.

    ``inputs[name]`` is the upstream value, ``None`` when nothing is wired in, or a list for a multi input.
    To change how a shipped node behaves, register the same name again with ``version`` one higher and an
    ``upgrade(params) -> params`` from the previous version; never edit the old one (docs/SCENE_FORMAT.md).
    ``summary`` is the sentence the node shows, written from its settings (template rules in core/node_story.py);
    a new version keeps the previous version's sentence unless it gives its own.
    """

    def register(fn):
        missing = set(params or {}) ^ set(defaults or {})
        if missing:
            raise ValueError(f"node {name}: params and defaults differ on {sorted(missing)}")
        if not isinstance(version, int) or version < 1:
            raise ValueError(f"node {name}: version must be a whole number from 1")
        known = NODE_VERSIONS.setdefault(name, {})
        if version in known:
            raise ValueError(f"node {name} version {version} is registered twice")
        if version > 1 and (version - 1 not in known or upgrade is None):
            raise ValueError(f"node {name} version {version} needs version {version - 1} and an upgrade function")
        story = summary if summary is not None else known[version - 1].summary if version - 1 in known else ""
        t = NodeType(name, label, category, cls, tuple(inputs), tuple(outputs), dict(params or {}),
                     dict(defaults or {}), fn, help or (fn.__doc__ or "").strip(), makes, solver,
                     time_dependent, version, upgrade, story, timed)
        known[version] = t
        if name not in NODE_TYPES or version > NODE_TYPES[name].version:
            NODE_TYPES[name] = t
        return fn

    return register


OBJ_IN = Socket("objects", "objects")
OBJ_OUT = Socket("objects", "objects")
_VEC = dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)


def _need(inputs, name, ctx) -> Bundle:
    if inputs[name] is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return inputs[name]


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _check_box(ctx, lo, hi) -> None:
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise GraphError(f"node {ctx.node_id!r}: hi {list(hi)} must be above lo {list(lo)} on every axis")


_STILL = {"bounce": 0.0, "spin": (0.0, 0.0, 0.0), "move_damping": 0.0, "turn_damping": 0.0, "asleep": "off"}


def _motion(p: dict, friction: float) -> dict:
    """How a solid moves and meets others, from a node's parameters (files from before they existed have none)."""
    got = {k: p.get(k, d) for k, d in {"friction": friction, **_STILL}.items()}
    return {**got, "spin": tuple(got["spin"]), "asleep": got["asleep"] == "on"}


def _motion_params(o) -> dict:
    return {**{k: getattr(o, k) for k in _MOTION}, "asleep": "on" if o.asleep else "off"}


# -- sources ---------------------------------------------------------------------------------
@node("rigid_box", "Rigid Box", "source", "geometry", outputs=[OBJ_OUT], makes="rigid_box",
      params=P.SPECS["rigid_box"],
      defaults={"position": (0.0, 0.0, 0.5), "rotation": (0.0, 0.0, 0.0), "half_extents": (0.06, 0.06, 0.06),
                "density": 800.0, "velocity": (0.0, 0.0, 0.0), "sound_material": "auto", "friction": 0.5, **_STILL},
      summary="One {half_extents*2} rigid box, {density}")  # fmt: skip
def _rigid_box(ctx, inputs, p):
    """One rigid box, named after the node."""
    box = RigidBox(ctx.node_id, p["position"], p["half_extents"], p["density"], p["velocity"],
                   sound_material=p["sound_material"], rotation=tuple(p["rotation"]), **_motion(p, 0.5))
    return {"objects": Bundle(rigid_boxes=(box,), makers=((ctx.node_id, ctx.node_id),))}


def _heat(p) -> dict:
    """The heat a liquid carries (FS3): none unless it hardens as a material and starts hot."""
    m = p.get("material", "none")
    if m == "none" or float(p.get("temperature", 0.0)) <= 0.0:
        return {}
    return {"material": m, "temperature": float(p["temperature"]), "ambient": float(p["ambient"]),
            "convection": float(p["convection"]), "emissivity": float(p["emissivity"]),
            "contact": float(p["contact"])}


@node("fluid_block", "Fluid Block", "source", "geometry", outputs=[OBJ_OUT], makes="fluid_block",
      params=P.SPECS["fluid_block"],
      defaults={"lo": (0.0, 0.0, 0.0), "hi": (0.5, 0.5, 0.3), "spacing": 0.04, "density": 1000.0,
                "viscosity": 0.01, "velocity": (0.0, 0.0, 0.0), **P.HEAT_DEFAULTS},
      summary="A block of liquid, particles {spacing} apart, {density}")  # fmt: skip
def _fluid_block(ctx, inputs, p):
    """A box of fluid particles, named after the node. With Hardens as and a Temperature it is molten metal (or
    water) that cools and sets solid where it comes to rest."""
    _check_box(ctx, p["lo"], p["hi"])
    f = FluidBlock(ctx.node_id, p["lo"], p["hi"], p["spacing"], p["density"], p["viscosity"],
                   p.get("velocity", (0.0, 0.0, 0.0)), **_heat(p))
    return {"objects": Bundle(fluids=(f,), makers=((ctx.node_id, ctx.node_id),))}


@node("fluid_emitter", "Liquid From Points", "source", "geometry", inputs=[Socket("geometry", "geometry")],
      outputs=[OBJ_OUT], makes="fluid_block", params=P.SPECS["fluid_emitter"],
      defaults={"spacing": 0.004, "density": 7000.0, "viscosity": 0.05, "velocity": (0.0, 0.0, 0.0),
                **P.HEAT_DEFAULTS},
      summary="Liquid on the incoming points, {spacing} apart, {density}")  # fmt: skip
def _fluid_emitter(ctx, inputs, p):
    """Liquid that pours in over time: each input point (melted metal drops from Field Melt with its Liquid
    until set, or any points with mass and birth) enters the fluid solver at its birth time (s) as particles of
    the same total mass. Named after the node; one fluid per fluid solver."""
    import numpy as np

    g = inputs.get("geometry")
    n = g.count("point") if g is not None else 0
    rows, lo = (), (0.0, 0.0, 0.0)
    if n:  # no points yet (nothing melted by then) is an emitter with nothing to pour, not an error
        have = g.attribs["point"]
        if "mass" not in have:
            raise GraphError(f"node {ctx.node_id!r}: the points need a mass attribute (kg), such as a Field Melt "
                             "node's drops with Liquid until set to the shot's length")
        pts = np.asarray(g.P, np.float64).reshape(-1, 3)
        mass = np.asarray(have["mass"], np.float64).reshape(-1)
        birth = np.asarray(have["birth"], np.float64).reshape(-1) if "birth" in have else np.zeros(n)
        if np.any(mass < 0) or not np.all(np.isfinite(mass)) or not np.all(np.isfinite(birth)):
            raise GraphError(f"node {ctx.node_id!r}: mass must be 0 or more and birth finite")
        rows = tuple(tuple(float(v) for v in r) for r in np.column_stack([birth, pts, mass]))
        lo = tuple(float(v) for v in pts[0])
    # a block smaller than one particle seeds none: every particle comes from the rows
    hi = tuple(v + 0.5 * p["spacing"] for v in lo)
    f = FluidBlock(ctx.node_id, lo, hi, p["spacing"], p["density"], p["viscosity"], p["velocity"], emit=rows,
                   **_heat(p))
    return {"objects": Bundle(fluids=(f,), makers=((ctx.node_id, ctx.node_id),))}


_BREAKABLE_DEFAULTS = {
    "position": (0.0, 0.0, 0.5), "half_extents": (0.5, 0.1, 0.5), "rotation": (0.0, 0.0, 0.0),
    "material": "concrete", "density": 0.0, "velocity": (0.0, 0.0, 0.0), "pieces": 40, "style": "auto", "seed": 0,
    "impact": (0.0, 0.0, 0.5), "impact_focus": 0.0, "grain": (0.0, 0.0, 0.0), "detail": 0.05, "strength": 1.0,
    "debris": 1.0, "dust": 1.0, "glue": "on", "anchored": "on", "sound_material": "auto", "inside": "",
    "shards": 0.0, "dust_cloud": 0.0, "breaks": 0, "max_pieces": 0, "bend": 0.0, "rebar": 0.0, "rebar_size": 0.012,
    "active_from": 0, "spots": "", "cracks": "", "fissure": "", "friction": -1.0, **_STILL,
}  # fmt: skip
_BREAKING = ("shards", "dust_cloud", "breaks", "max_pieces", "bend", "rebar", "rebar_size", "active_from", "spots",
             "cracks", "fissure")


def breakable_from_params(name: str, p: dict) -> Breakable:
    """A box-shaped Breakable from a node's parameters (see params.SPECS["breakable"])."""
    return Breakable(
        name, tuple(p["position"]), tuple(p["half_extents"]), tuple(p["rotation"]), p["material"],
        density=p["density"] or None, velocity=tuple(p["velocity"]), pieces=p["pieces"], style=p["style"],
        seed=p["seed"], impact=tuple(p["impact"]) if p["impact_focus"] > 0 else None,
        impact_focus=p["impact_focus"] if p["impact_focus"] > 0 else 1.0,
        grain=tuple(p["grain"]) if any(p["grain"]) else None, detail=p["detail"], strength=p["strength"],
        debris=p.get("debris", 1.0), dust=p.get("dust", 1.0), glue=p["glue"] == "on", anchored=p["anchored"] == "on",
        sound_material=p["sound_material"], inside=p.get("inside", ""),
        **{k: p.get(k, _BREAKABLE_DEFAULTS[k]) for k in _BREAKING}, **_motion(p, -1.0),
    )


def breakable_params(b: Breakable) -> dict:
    """The node parameters that make this (box-shaped) Breakable: the inverse of breakable_from_params."""
    return {
        "position": b.position, "half_extents": b.half_extents, "rotation": b.rotation, "material": b.material,
        "density": b.density or 0.0, "velocity": b.velocity, "pieces": b.pieces, "style": b.style, "seed": b.seed,
        "impact": b.impact if b.impact is not None else b.position,
        "impact_focus": b.impact_focus if b.impact is not None else 0.0,
        "grain": b.grain if b.grain is not None else (0.0, 0.0, 0.0), "detail": b.detail, "strength": b.strength,
        "debris": b.debris, "dust": b.dust, "glue": "on" if b.glue else "off",
        "anchored": "on" if b.anchored else "off",
        "sound_material": b.sound_material, "inside": b.inside, **{k: getattr(b, k) for k in _BREAKING}, **_motion_params(b),
    }  # fmt: skip


@node("breakable", "Breakable", "source", "geometry", outputs=[OBJ_OUT], makes="breakable",
      params=P.SPECS["breakable"], defaults=_BREAKABLE_DEFAULTS,
      summary="A {half_extents*2} {material} solid that breaks into ~{pieces} pieces")
def _breakable(ctx, inputs, p):
    """A solid that breaks: cut into pieces in its material's pattern, glued until forces break the glue."""
    from ..destruction.build import check

    b = breakable_from_params(ctx.node_id, p)
    try:
        check(b)
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"objects": Bundle(breakables=(b,), makers=((ctx.node_id, ctx.node_id),))}


# version 2: cracks throw shards, and a piece that is hit hard breaks again there (docs/DESTRUCTION.md). The dust cloud
# stays off: it brings a gas simulation with it, which costs more than all the rest
@node("breakable", "Breakable", "source", "geometry", outputs=[OBJ_OUT], makes="breakable", version=2, upgrade=dict,
      params=P.SPECS["breakable"], defaults=_BREAKABLE_DEFAULTS | {"shards": 400.0, "breaks": 1},
      summary="A {half_extents*2} {material} solid that breaks into ~{pieces} pieces, and again where it is hit")
def _breakable_v2(ctx, inputs, p):
    """A solid that breaks: cut into pieces in its material's pattern, glued until forces break the glue. Cracks throw
    shards; Dust cloud adds dust that hangs in the air; a piece hit hard enough breaks again round the hit."""
    return _breakable(ctx, inputs, p)


@node("tank", "Tank", "source", "attribute", outputs=[OBJ_OUT],
      params={"lo": ParamSpec("Min corner", **_VEC, help="Lower corner of the tank"),
              "hi": ParamSpec("Max corner", **_VEC, help="Upper corner of the tank")},
      defaults={"lo": (0.0, 0.0, 0.0), "hi": (1.0, 1.0, 1.0)},
      summary="Walls from {lo:pos} to {hi:pos}")  # fmt: skip
def _tank(ctx, inputs, p):
    """An open-top container: a static collider for every solver it reaches."""
    _check_box(ctx, p["lo"], p["hi"])
    return {"objects": Bundle(tanks=(Tank(p["lo"], p["hi"]),))}


# -- modifiers --------------------------------------------------------------------------------
@node("merge", "Merge", "modify", "attribute", inputs=[Socket("objects", "objects", multi=True)], outputs=[OBJ_OUT],
      summary="Joins every objects wire into one")
def _merge(ctx, inputs, p):
    """Join any number of object streams into one."""
    return {"objects": Bundle.merge(inputs["objects"])}


def _turned_box(b: LiquidBody, pt, s: float) -> dict:
    """A water's box moved and scaled; one that rides on a box only grows, round its own middle."""
    if not b.attach_to:
        return {"lo": pt(b.lo), "hi": pt(b.hi)}
    mid = [0.5 * (p + q) for p, q in zip(b.lo, b.hi, strict=True)]
    return {k: tuple(m + s * (v - m) for m, v in zip(mid, getattr(b, k), strict=True)) for k in ("lo", "hi")}


@node("transform", "Transform", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"translate": ParamSpec("Move", **_VEC, help="Offset added to every object"),
              "scale": ParamSpec("Scale", "", 0.01, 100.0, 0.1, 4.0, 0.01,
                                 help="Uniform scale about the world origin; sizes scale too")},
      defaults={"translate": (0.0, 0.0, 0.0), "scale": 1.0},
      summary="Moves the objects by {translate:pos}[ and scales them {scale}×{?scale!=1}]")  # fmt: skip
def _transform(ctx, inputs, p):
    """Move and scale everything on the wire."""
    from ..destruction.build import places_moved

    t, s = p["translate"], p["scale"]

    def pt(v):
        return tuple(c * s + o for c, o in zip(v, t, strict=True))

    def size(v):
        return tuple(c * s for c in v)

    return {"objects": _need(inputs, "objects", ctx).map(
        box=lambda b: replace(b, position=pt(b.position), half_extents=size(b.half_extents)),
        fluid=lambda f: replace(f, lo=pt(f.lo), hi=pt(f.hi), spacing=f.spacing * s,
                                emit=tuple((r[0], *pt(r[1:4]), r[4] * s ** 3) for r in f.emit)),
        tank=lambda k: replace(k, lo=pt(k.lo), hi=pt(k.hi)),
        breakable=lambda b: replace(places_moved(b, t, s), position=pt(b.position), half_extents=size(b.half_extents),
                                    scale=b.scale * s, impact=None if b.impact is None else pt(b.impact)),
        domain=lambda d: replace(d, lo=pt(d.lo), hi=pt(d.hi), voxel_size=d.voxel_size * s,
                                 turbulence_size=d.turbulence_size * s),
        source=lambda g: replace(g, center=g.center if g.attach_to else pt(g.center), size=size(g.size),
                                 noise_size=g.noise_size * s, **({} if s == 1.0 else {"grow": g.grow * s, "skin": g.skin * s,
                                                                                      "trail_size": g.trail_size * s})),
        mpm_domain=lambda d: replace(d, lo=pt(d.lo), hi=pt(d.hi), cell=d.cell * s),
        mpm_body=lambda b: replace(b, lo=pt(b.lo), hi=pt(b.hi), **({} if b.flow == "body" or s == 1.0 else {
            "velocity": size(b.velocity), "speed": b.speed * s, "push_out": b.push_out * s, "litres": b.litres * s**3})),
        liquid=lambda b: replace(b, **_turned_box(b, pt, s), cell=b.cell * s, velocity=size(b.velocity),
                                 **({} if s == 1.0 else {"speed": b.speed * s, "push_out": b.push_out * s, "grow": b.grow * s,
                                                         "litres": b.litres * s**3})),
        weather=lambda w: replace(w, lo=pt(w.lo), hi=pt(w.hi), cell=w.cell * s, ground_center=pt(w.ground_center),
                                  ground_size=w.ground_size * s, ground_cell=w.ground_cell * s,
                                  patch_size=w.patch_size * s, trigger_radius=w.trigger_radius * s,
                                  trigger_height=w.trigger_height * s),
        force=lambda f: replace(f, position=f.position if f.attach_to else pt(f.position), **{k: getattr(f, k) * s for k in lengths(f)}),
    )}  # fmt: skip


@node("array", "Array", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"count": ParamSpec("Count", "", 1, 10000, 1, 20, 1, 0, integer=True, help="Copies, including the first"),
              "offset": ParamSpec("Offset", **_VEC, help="Step from each copy to the next")},
      defaults={"count": 3, "offset": (0.2, 0.0, 0.0)},
      summary="{count} copies, each {offset:pos} on from the last")  # fmt: skip
def _array(ctx, inputs, p):
    """Copies of every object in a row. The first keeps its name; copies are name.001, name.002, …"""
    from ..destruction.build import places_moved

    src = _need(inputs, "objects", ctx)
    if src.weathers:
        raise GraphError(f"node {ctx.node_id!r}: a scene has one weather, so it cannot be copied; wire it around the Array")
    if src.tanks or src.gas_domains or src.mpm_domains:
        raise GraphError(f"node {ctx.node_id!r}: a tank, gas domain or MPM domain cannot be copied; wire it around "
                         "the Array")
    boxes, fluids, breakables, gas, mpm, liquid, forces, makers = [], [], [], [], [], [], [], list(src.makers)
    used = {o.name for o in src.objects()}

    def name(n: str, i: int) -> str:
        if i == 0:
            return n
        root, _, tail = n.rpartition(".")
        root = root if root and tail.isdigit() else n  # copies of box.001 continue box's numbering
        k = 1
        while f"{root}.{k:03d}" in used:
            k += 1
        used.add(f"{root}.{k:03d}")
        makers.append((f"{root}.{k:03d}", ctx.node_id))
        return f"{root}.{k:03d}"

    for i in range(p["count"]):
        off = tuple(c * i for c in p["offset"])
        boxes += [replace(b, name=name(b.name, i), position=_add(b.position, off)) for b in src.rigid_boxes]
        fluids += [replace(f, name=name(f.name, i), lo=_add(f.lo, off), hi=_add(f.hi, off),
                           emit=tuple((r[0], *_add(r[1:4], off), r[4]) for r in f.emit)) for f in src.fluids]
        breakables += [replace(places_moved(b, off), name=name(b.name, i), position=_add(b.position, off),
                               impact=None if b.impact is None else _add(b.impact, off)) for b in src.breakables]
        gas += [replace(g, name=name(g.name, i), center=_add(g.center, off)) for g in src.gas_sources]
        mpm += [replace(b, name=name(b.name, i), lo=_add(b.lo, off), hi=_add(b.hi, off)) for b in src.mpm_bodies]
        liquid += [replace(b, name=name(b.name, i), lo=_add(b.lo, off), hi=_add(b.hi, off))
                   for b in src.liquid_bodies]
        forces += [replace(f, name=name(f.name, i), position=_add(f.position, off)) for f in src.forces]
    return {"objects": Bundle(tuple(boxes), tuple(fluids), (), tuple(makers), tuple(breakables),
                              gas_sources=tuple(gas), mpm_bodies=tuple(mpm), liquid_bodies=tuple(liquid), forces=tuple(forces))}


@node("randomize", "Randomize", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                                help="Same seed, same result, on every machine"),
              "position": ParamSpec("Position", "m", 0.0, 100.0, 0.0, 0.5, 0.005, vector=True,
                                    help="Largest random offset on each axis"),
              "density": ParamSpec("Density", "", 0.0, 0.95, 0.0, 0.95, 0.01, 2,
                                   help="Random density change, as a fraction: 0.2 is ±20 %")},
      defaults={"seed": 0, "position": (0.02, 0.02, 0.0), "density": 0.0},
      summary="Jitters each object up to {position}[, density ±{density}], seed {seed}")  # fmt: skip
def _randomize(ctx, inputs, p):
    """Jitter rigid bodies' start positions and densities. Each object draws from its own name, so adding
    or removing other objects never changes it."""

    def jitter(b: RigidBox) -> RigidBox:
        r = random.Random(f"{p['seed']}:{b.name}")
        off = tuple(r.uniform(-a, a) for a in p["position"])
        return replace(b, position=_add(b.position, off), density=b.density * (1.0 + r.uniform(-1, 1) * p["density"]))

    return {"objects": _need(inputs, "objects", ctx).map(box=jitter)}


@node("set_density", "Set Density", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"density": P.SPECS["rigid_box"]["density"]}, defaults={"density": 1000.0},
      summary="Every object weighs {density}")
def _set_density(ctx, inputs, p):
    """Give every object on the wire the same density."""
    return {"objects": _need(inputs, "objects", ctx).map(box=lambda b: replace(b, density=p["density"]),
                                                         fluid=lambda f: replace(f, density=p["density"]),
                                                         breakable=lambda b: replace(b, density=p["density"]))}


_FRACTURE_PARAMS = ("pieces", "style", "seed", "impact", "impact_focus", "detail")


@node("fracture", "Fracture", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={k: P.SPECS["breakable"][k] for k in _FRACTURE_PARAMS},
      defaults={k: _BREAKABLE_DEFAULTS[k] for k in _FRACTURE_PARAMS} | {"impact_focus": 1.0},
      summary="Breaks each block into ~{pieces} pieces[, denser near the impact{?impact_focus}]")
def _fracture(ctx, inputs, p):
    """Set how every breakable on the wire breaks: piece count, crack pattern, impact point, rough faces."""

    def f(b: Breakable) -> Breakable:
        return replace(b, pieces=p["pieces"], style=p["style"], seed=p["seed"], detail=p["detail"],
                       impact=tuple(p["impact"]) if p["impact_focus"] > 0 else None,
                       impact_focus=p["impact_focus"] if p["impact_focus"] > 0 else 1.0)

    return {"objects": _need(inputs, "objects", ctx).map(breakable=f)}


@node("glue", "Glue", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={k: P.SPECS["breakable"][k] for k in ("glue", "strength", "anchored")},
      defaults={"glue": "on", "strength": 1.0, "anchored": "on"},
      summary="Glue {glue}, bonds {strength}× the material's strength")
def _glue(ctx, inputs, p):
    """How strongly every breakable on the wire holds together (times its material's strength)."""
    return {"objects": _need(inputs, "objects", ctx).map(breakable=lambda b: replace(
        b, glue=p["glue"] == "on", strength=p["strength"], anchored=p["anchored"] == "on"))}


@node("fissure", "Ground Fissure", "modify", "attribute", inputs=[OBJ_IN, Socket("curve", "field")], outputs=[OBJ_OUT],
      params={"start": ParamSpec("Start frame", "", 0.0, 1e6, 0.0, 240.0, 1.0, 1,
                                 help="The frame the crack starts on: match it to the foot landing"),
              "speed": ParamSpec("Speed", "m/s", 0.05, 500.0, 0.5, 40.0, 0.5, 2, help="How fast the crack runs along the path"),
              "ease": ParamSpec("Ease", "s", 0.0, 60.0, 0.0, 2.0, 0.05, 2,
                                help="Time it takes to get up to speed, and to slow down at the target"),
              "width": ParamSpec("Width", "m", 0.01, 100.0, 0.05, 3.0, 0.01, 3, help="How wide it opens; narrower at both ends"),
              "reach": ParamSpec("Reach", "m", 0.0, 1000.0, 0.0, 10.0, 0.05, 2,
                                 help="How far to each side the ground may move (0: 2.2 widths); further away it stays still"),
              "depth": ParamSpec("Depth", "m", 0.0, 1000.0, 0.0, 10.0, 0.05, 2,
                                 help="How far the middle can fall below the ground's underside (0: 3 widths)"),
              "jag": ParamSpec("Jagged", "", 0.0, 3.0, 0.0, 1.0, 0.05, 2,
                               help="How far the crack strays from the path, in widths; it always ends on the target"),
              "branches": ParamSpec("Branches", "", 0, 40, 0, 12, 1, 0, integer=True, help="Side cracks"),
              "lift": ParamSpec("Lift", "m", 0.0, 20.0, 0.0, 1.0, 0.01, 3, help="How high the edges are thrown up"),
              "burst": ParamSpec("Burst", "m", 0.0, 1000.0, 0.0, 10.0, 0.05, 2,
                                 help="How far round the start the ground cracks at once (0: 2 widths)")},
      defaults={"start": 1.0, "speed": 8.0, "ease": 0.25, "width": 0.35, "reach": 0.0, "depth": 0.0, "jag": 0.35,
                "branches": 4, "lift": 0.12, "burst": 0.0},
      summary="From frame {start} a crack {width} wide runs along the curve at {speed}")
def _fissure(ctx, inputs, p):
    """A crack that runs through the ground along a curve: wire a Breakable into Objects and a Field Spline into Curve.
    It starts on a set frame at the curve's first point and ends at its last. Blocks the curve doesn't start on pass
    through as they are."""
    from ..destruction import fissure as F
    from ..destruction.build import check

    c: Any = _need(inputs, "curve", ctx)
    sweep = c.nodes[c.root]
    if sweep.get("kind") != "sweep":
        raise GraphError(f"node {ctx.node_id!r}: wire a Field Spline straight into Curve")
    if sweep.get("cyclic"):
        raise GraphError(f"node {ctx.node_id!r}: the curve is closed; a crack needs a start and an end")
    path = tuple(tuple(round(float(x), 5) for x in q) for q in sweep["points"])
    src = _need(inputs, "objects", ctx)
    under = F.block_under(src.breakables, path[0])
    if under is None:
        raise GraphError(f"node {ctx.node_id!r}: the curve does not start on a breakable block wired into Objects")

    def crack(b: Breakable) -> Breakable:
        if b.name != under:
            return b
        if b.fissure:
            raise GraphError(f"node {ctx.node_id!r}: a crack already runs through {under!r}; one block takes one")
        try:
            b = replace(b, fissure=F.text(F.Fissure(path, **p)))
            check(b)
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        return b

    return {"objects": src.map(breakable=crack)}


@node("sound_material", "Sound Material", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"material": P.SPECS["rigid_box"]["sound_material"]}, defaults={"material": "steel"},
      summary="Sounds like {material} when hit")
def _sound_material(ctx, inputs, p):
    """Say what everything on the wire sounds like when it hits, slides or rolls (steel, wood, glass...).
    The sound engine reads it; the simulation does not."""
    return {"objects": _need(inputs, "objects", ctx).map(box=lambda b: replace(b, sound_material=p["material"]),
                                                         breakable=lambda b: replace(b, sound_material=p["material"]))}


# -- smoke and fire ------------------------------------------------------------------------------
_SIDES = {"ground": ("-z",), "open": (), "walls": ("-x", "+x", "-y", "+y", "-z")}
# Measured flame temperatures of fires are 1300-1500 K (McCaffrey 1979; the 2200 K before is a premixed flame's)
SOOT_PRESETS = {"wreckage_fire": "soot", "thruster": "soot", "explosion": "soot"}  # fuel-rich: black smoke
FLAME_RISE = 1200.0  # K above ambient, new nodes from Gas Domain v3 / Pyro Preset v3
_DOMAIN_PARAMS = {**{k: v for k, v in P.SPECS["gas_domain"].items() if k not in ("advection", "subgrid", "look", "combustion", "air")},  # v1
                  "sides": ParamSpec("Closed sides", choices=tuple(_SIDES),
                                     help="ground: solid floor, open elsewhere; open: gas leaves on every side; "
                                          "walls: floor and four walls, open top")}
_DOMAIN_DEFAULTS = {f: getattr(GasDomain("x"), f) for f in _DOMAIN_PARAMS if f != "sides"}


def _gas_domain_from(name: str, p: dict, engine: str = "warp") -> GasDomain:
    vals = {k: v for k, v in p.items() if k != "sides"}
    vals.setdefault("advection", "maccormack")  # version 1 nodes have no advection parameter
    return GasDomain(name, closed=_SIDES[p["sides"]], engine=engine, **vals)


@node("gas_domain", "Gas Domain", "source", "geometry", outputs=[OBJ_OUT], makes="gas_domain",
      params=_DOMAIN_PARAMS, defaults={**_DOMAIN_DEFAULTS, "sides": "ground"},
      summary="A smoke box from {lo:pos} to {hi:pos}, {voxel_size} voxels")
def _gas_domain(ctx, inputs, p, engine: str = "warp"):
    """A box of air the gas solver fills with smoke, heat and fire (only busy parts cost memory)."""
    _check_box(ctx, p["lo"], p["hi"])
    d = _gas_domain_from(ctx.node_id, p, engine)
    return {"objects": Bundle(gas_domains=(d,), makers=((ctx.node_id, ctx.node_id),))}


@node("gas_domain", "Gas Domain", "source", "geometry", outputs=[OBJ_OUT], makes="gas_domain", version=2,
      upgrade=lambda p: {**p, "advection": "conservative"},
      params={**_DOMAIN_PARAMS, "advection": P.SPECS["gas_domain"]["advection"]},
      defaults={**_DOMAIN_DEFAULTS, "sides": "ground", "advection": "conservative"})
def _gas_domain_v2(ctx, inputs, p):
    """A box of air the gas solver fills with smoke, heat and fire (only busy parts cost memory). Smoke, heat
    and fuel keep their mass as they move (version 1 lost up to a third of a rising plume)."""
    return _gas_domain(ctx, inputs, p)


@node("gas_domain", "Gas Domain", "source", "geometry", outputs=[OBJ_OUT], makes="gas_domain", version=3,
      upgrade=lambda p: {**p, "subgrid": "deardorff", "look": "soot"},
      params={**_DOMAIN_PARAMS, "advection": P.SPECS["gas_domain"]["advection"],
              "subgrid": P.SPECS["gas_domain"]["subgrid"], "look": P.SPECS["gas_domain"]["look"]},
      defaults={**_DOMAIN_DEFAULTS, "sides": "ground", "advection": "conservative", "subgrid": "deardorff",
                "max_temperature": FLAME_RISE, "look": "smoke"})
def _gas_domain_v3(ctx, inputs, p):
    """A box of air the gas solver fills with smoke, heat and fire (only busy parts cost memory). Runs on the
    sims' Vulkan device, any GPU (version 2 ran on Warp, NVIDIA or CPU), with Deardorff subgrid turbulence, so
    hot plumes mix and spread as measured ones do (version 2's rose as unmixed columns)."""
    return _gas_domain(ctx, inputs, p, engine="simkit")


AIR_FLAME_RISE = 2250.0  # K above ambient: fuel and air in perfect proportion, before the soot radiates (Gas Domain v4)


@node("gas_domain", "Gas Domain", "source", "geometry", outputs=[OBJ_OUT], makes="gas_domain", version=4,
      upgrade=lambda p: {**p, "combustion": "simple", "air": "full"},
      params={**_DOMAIN_PARAMS, "advection": P.SPECS["gas_domain"]["advection"],
              "subgrid": P.SPECS["gas_domain"]["subgrid"], "look": P.SPECS["gas_domain"]["look"],
              "combustion": P.SPECS["gas_domain"]["combustion"], "air": P.SPECS["gas_domain"]["air"]},
      defaults={**_DOMAIN_DEFAULTS, "sides": "ground", "advection": "conservative", "subgrid": "deardorff",
                "max_temperature": AIR_FLAME_RISE, "look": "smoke", "combustion": "oxygen", "air": "full", "expansion": 1.0,
                "soot": 0.2, "cooling": 0.2})
def _gas_domain_v4(ctx, inputs, p):
    """The air the gas solver fills with smoke, heat and fire (only busy parts cost memory). Fuel burns where it meets
    air and stops when the air runs out, and the soot glows by its real temperature (version 3 burned fuel anywhere it
    was hot). Runs on the sims' Vulkan device, any GPU."""
    return _gas_domain(ctx, inputs, p, engine="simkit")


_SOURCE_DEFAULTS = {f: getattr(GasSource("x"), f) for f in P.SPECS["gas_source"]}


@node("gas_source", "Gas Source", "source", "geometry", outputs=[OBJ_OUT], makes="gas_source",
      params=P.SPECS["gas_source"], defaults=_SOURCE_DEFAULTS,
      summary="A {shape} of smoke at {center:pos}, {temperature}")
def _gas_source(ctx, inputs, p):
    """Emits smoke, heat, fuel and push into the gas domain from a sphere, box, cylinder, any field model or the painted parts of a
    My Map; can ride on a body or on the flying pieces of a breakable, blow one way and throw out trails."""
    g = GasSource(ctx.node_id, **p)
    return {"objects": Bundle(gas_sources=(g,), makers=((ctx.node_id, ctx.node_id),))}


def _pyro_choices():
    from ..gas.presets import PYRO_PRESETS

    return tuple(PYRO_PRESETS)


_PYRO_PARAMS = {"preset": ParamSpec("Preset", choices=_pyro_choices(),
                                    help="Campfire, torch, candle, explosion, smoke column, wreckage fire, smoke trail, "
                                         "thruster, spell burst, spell wisp, dust puff, steam vent"),
                "position": ParamSpec("Position", **{**_VEC, "min": -10_000.0, "max": 10_000.0},
                                      help="Where the effect sits (its ground point)"),
                "scale": ParamSpec("Scale", "", 0.01, 100.0, 0.1, 10.0, 0.05, 3,
                                   help="Size of the effect; speeds follow so it looks the same, just bigger"),
                "detail": ParamSpec("Detail", "", 0.1, 8.0, 0.25, 4.0, 0.05, 2,
                                    help="2 = voxels half the size (about 8x the work)"),
                "attach_to": P.SPECS["gas_source"]["attach_to"]}
_PYRO_DEFAULTS = {"preset": "campfire", "position": (0.0, 0.0, 0.0), "scale": 1.0, "detail": 1.0, "attach_to": ""}


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT], params=_PYRO_PARAMS,
      defaults=_PYRO_DEFAULTS,
      summary="A {preset} at {position:pos}, {scale}× size")
def _pyro_preset(ctx, inputs, p, advection: str = "maccormack", engine: str = "warp", subgrid: str = "none",
                 max_temperature: float | None = None, look: str = "soot", build=None):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; tweak it by changing the preset's values or replacing it with Gas Domain and
    Gas Source nodes."""
    from ..gas import presets

    dom, sources = (build or presets.build)(p["preset"], ctx.node_id, p["position"], p["scale"], p["detail"])
    dom = replace(dom, advection=advection, engine=engine, subgrid=subgrid,
                  max_temperature=dom.max_temperature if max_temperature is None else max_temperature,
                  look=SOOT_PRESETS.get(p["preset"], look))
    if p["attach_to"]:
        sources = [replace(s, attach_to=p["attach_to"], center=tuple(c - o for c, o in zip(s.center, p["position"],
                                                                                            strict=True)))
                   for s in sources]
    makers = ((dom.name, ctx.node_id), *((s.name, ctx.node_id) for s in sources))
    return {"objects": Bundle(gas_domains=(dom,), gas_sources=tuple(sources), makers=makers)}


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT], params=_PYRO_PARAMS,
      defaults=_PYRO_DEFAULTS, version=2, upgrade=dict)
def _pyro_preset_v2(ctx, inputs, p):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; tweak it by changing the preset's values or replacing it with Gas Domain and
    Gas Source nodes. Smoke, heat and fuel keep their mass as they move (version 1 lost some as it rose)."""
    return _pyro_preset(ctx, inputs, p, advection="conservative")


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT], params=_PYRO_PARAMS,
      defaults=_PYRO_DEFAULTS, version=3, upgrade=dict)
def _pyro_preset_v3(ctx, inputs, p):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; tweak it by changing the preset's values or replacing it with Gas Domain and
    Gas Source nodes. Runs on the sims' Vulkan device, any GPU (version 2 ran on Warp), with Deardorff subgrid
    turbulence so smoke mixes into the air as it rises."""
    return _pyro_preset(ctx, inputs, p, advection="conservative", engine="simkit", subgrid="deardorff",
                        max_temperature=FLAME_RISE, look="smoke")


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT], params=_PYRO_PARAMS,
      defaults=_PYRO_DEFAULTS, version=4, upgrade=dict)
def _pyro_preset_v4(ctx, inputs, p):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; tweak it by changing the preset's values or replacing it with Gas Domain and
    Gas Source nodes. Small flames (candle, torch, any fire scaled down) glow as brightly as large ones; in
    version 3 they were too thin to see in a render."""
    from ..gas.presets import flame_brightness

    out = _pyro_preset_v3(ctx, inputs, p)["objects"]
    b = flame_brightness(p["preset"], p["scale"])
    return {"objects": replace(out, gas_domains=tuple(replace(d, flame_brightness=b) for d in out.gas_domains))}


# What a ready-made effect lets its user change without taking it apart (Pyro Preset v5). 1 and white leave the preset as made.
_PYRO_TWEAKS = {"smoke": ParamSpec("Smoke", "×", 0.0, 100.0, 0.0, 4.0, 0.05, 2,
                                   help="How much smoke: 0 none, 2 twice the preset's. A candle smokes above 1"),
                "strength": ParamSpec("Fire strength", "×", 0.0, 100.0, 0.1, 4.0, 0.05, 2,
                                      help="How strongly the fire burns: more is taller. Nothing changes where nothing burns"),
                "turbulence": ParamSpec("Turbulence", "×", 0.0, 100.0, 0.0, 4.0, 0.05, 2,
                                        help="Flicker and break-up; less makes a calmer, taller flame"),
                "speed": replace(P.SPECS["gas_domain"]["time_scale"], label="Speed"),
                "wind": P.SPECS["gas_domain"]["wind"],
                "brightness": ParamSpec("Flame brightness", "×", 0.0, 1000.0, 0.0, 4.0, 0.05, 2,
                                        help="How brightly the fire glows; it moves the same"),
                "flame_tint": P.SPECS["gas_domain"]["flame_tint"],
                "smoke_color": P.SPECS["gas_domain"]["smoke_color"]}
_PYRO_AIM = {"aim": ParamSpec("Direction", "", -1000.0, 1000.0, -1.0, 1.0, 0.1, 2, vector=True,
                              help="Which way Blast blows and trails fly: 1, 0, 0 along X. All 0 is straight up"),
             "blast": ParamSpec("Blast", "m/s", 0.0, 500.0, 0.0, 60.0, 0.5, 1,
                                help="Blows the effect in its direction this fast, as an explosion comes out of a doorway"),
             "blast_spread": ParamSpec("Blast spread", "°", 0.0, 85.0, 0.0, 60.0, 1.0, 1, help="How far the blast fans out to each side"),
             "trails": ParamSpec("Trails", "", 0, 500, 0, 60, 1, 0, integer=True,
                                 help="How many burning lumps fly out and draw smoke behind them")}
_PYRO_AIM_OFF = {"aim": (0.0, 0.0, 0.0), "blast": 0.0, "blast_spread": 25.0, "trails": 0}
_PYRO_TWEAKS_OFF = {"smoke": 1.0, "strength": 1.0, "turbulence": 1.0, "speed": 1.0, "wind": (0.0, 0.0, 0.0),
                    "brightness": 1.0, "flame_tint": (1.0, 1.0, 1.0), "smoke_color": (1.0, 1.0, 1.0)}


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT], params={**_PYRO_PARAMS, **_PYRO_TWEAKS, **_PYRO_AIM},
      defaults={**_PYRO_DEFAULTS, **_PYRO_TWEAKS_OFF, **_PYRO_AIM_OFF}, version=5,
      upgrade=lambda p: {**p, **_PYRO_TWEAKS_OFF, **_PYRO_AIM_OFF})
def _pyro_preset_v5(ctx, inputs, p):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; change its smoke, strength, turbulence, speed, wind, colours and brightness here, or
    replace it with Gas Domain and Gas Source nodes for the rest. Campfire, torch, candle and wreckage fire burn with
    the oxygen they meet and glow as hot soot does (version 4 burned fuel wherever it was hot)."""
    from ..gas.presets import REAL_FIRES, adjust, aimed, build

    if p["preset"] not in REAL_FIRES:
        out = _pyro_preset_v4(ctx, inputs, p)["objects"]
    else:
        out = _pyro_preset(ctx, inputs, p, advection="conservative", engine="simkit", subgrid="deardorff",
                           max_temperature=AIR_FLAME_RISE, look="smoke", build=partial(build, real=True))["objects"]
    dom, sources = adjust(out.gas_domains[0], out.gas_sources, **{k: p[k] for k in _PYRO_TWEAKS})
    sources = aimed(sources, p["aim"], p["blast"], p["blast_spread"], p["trails"], p["scale"])
    return {"objects": replace(out, gas_domains=(dom,), gas_sources=sources)}


# -- MPM: sand, snow, mud (docs/MPM.md) -----------------------------------------------------------
_MPM_DOMAIN_DEFAULTS = {f: getattr(MpmDomain("x"), f) for f in P.SPECS["mpm_domain"]}
_MPM_BODY_DEFAULTS = {f: getattr(MpmBody("x"), f) for f in P.SPECS["mpm_body"]}


@node("mpm_domain", "MPM Domain", "source", "geometry", outputs=[OBJ_OUT], makes="mpm_domain",
      params=P.SPECS["mpm_domain"], defaults=_MPM_DOMAIN_DEFAULTS,
      summary="Sand, snow and mud stay in {lo:pos} to {hi:pos}, {cell} cells")
def _mpm_domain(ctx, inputs, p):
    """The box the MPM solver works in and its cell size (detail). Only the cells material is in cost memory."""
    _check_box(ctx, p["lo"], p["hi"])
    d = MpmDomain(ctx.node_id, **p)
    return {"objects": Bundle(mpm_domains=(d,), makers=((ctx.node_id, ctx.node_id),))}


@node("mpm_body", "MPM Body", "source", "geometry", outputs=[OBJ_OUT], makes="mpm_body",
      params=P.MPM_BODY_V1, defaults={k: _MPM_BODY_DEFAULTS[k] for k in P.MPM_BODY_V1},
      summary="A {shape} of {material}")
def _mpm_body(ctx, inputs, p):
    """A body of sand, snow, mud or jelly filling a box (or the ball inside it), named after the node. Every
    value left at 0 comes from the material."""
    _check_box(ctx, p["lo"], p["hi"])
    b = MpmBody(ctx.node_id, **p)
    return {"objects": Bundle(mpm_bodies=(b,), makers=((ctx.node_id, ctx.node_id),))}


def _mpm_body_v1_to_v2(p: dict) -> dict:
    """Version 1's snow (Stomakhin 2013) becomes packed snow (Cam-Clay); its hardening meant something else."""
    new = {k: _MPM_BODY_DEFAULTS[k] for k in P.MPM_POUR}
    if p.get("material") != "snow":
        return {**new, **p}
    return {**new, **p, "material": "packed_snow", "hardening": 0.0}


@node("mpm_body", "MPM Body", "source", "geometry", outputs=[OBJ_OUT], makes="mpm_body", version=2,
      upgrade=_mpm_body_v1_to_v2, params=P.SPECS["mpm_body"], defaults=_MPM_BODY_DEFAULTS,
      summary="[A {shape} of {material}{?flow==body}][{material} pours out of a {shape}{?flow==inflow}]")
def _mpm_body_v2(ctx, inputs, p):
    """A body of sand, powder snow, packed snow, mud or jelly filling a box, a ball, a cylinder or any field model, or
    (Flow inflow) pouring steadily out of it; named after the node. Every value left at 0 comes from the material. Snow is cohesive Cam-Clay (docs/MPM.md "Snow"):
    powder that boots sink into and that puffs apart, packed snow that holds prints and breaks in clumps
    (version 1's snow was Stomakhin et al. 2013's)."""
    return _mpm_body(ctx, inputs, p)


# -- liquids: water on the FLIP solver (docs/LIQUID.md) ------------------------------------------
_LIQUID_DEFAULTS = {f: getattr(LiquidBody("x"), f) for f in P.SPECS["liquid_body"]}


@node("liquid_body", "Water", "source", "geometry", outputs=[OBJ_OUT], makes="liquid_body",
      params=P.SPECS["liquid_body"], defaults=_LIQUID_DEFAULTS,
      summary="[A {shape} of water, {cell} cells{?flow==body}][Water comes in through a {shape}{?flow==inflow}][Water goes out through a {shape}{?flow==outflow}]")
def _liquid_body(ctx, inputs, p):
    """A body of water filling a box (or the ball inside it), named after the node, for the Liquid Solver. No domain
    box: the grid follows the water; floors and walls are colliders (tank, boxes, field models, the ground)."""
    _check_box(ctx, p["lo"], p["hi"])
    if p["attach_to"] and p["flow"] not in TAP_FLOWS:
        raise GraphError(f"node {ctx.node_id!r}: only an inflow or outflow can ride on a box")
    b = LiquidBody(ctx.node_id, **p)
    return {"objects": Bundle(liquid_bodies=(b,), makers=((ctx.node_id, ctx.node_id),))}


# -- weather: clouds, rain, snow, wet ground (docs/WEATHER.md) --------------------------------------
_WEATHER_DEFAULTS = {f: getattr(Weather("x"), f) for f in P.SPECS["weather"]}


@node("weather", "Weather", "source", "geometry", outputs=[OBJ_OUT], makes="weather",
      params=P.SPECS["weather"], defaults=_WEATHER_DEFAULTS,
      summary="{sky} sky, falling: {fall}")
def _weather(ctx, inputs, p):
    """The shot's weather, named after the node, for the Weather Solver: clouds that grow in simulated air, rain or
    snow round the camera, and the wet or snowed-on ground they leave."""
    if any(b <= a for a, b in zip(p["lo"], p["hi"], strict=True)):
        raise GraphError(f"node {ctx.node_id!r}: the sky's max corner must be above its min corner on every axis")
    w = Weather(ctx.node_id, **p)
    return {"objects": Bundle(weathers=(w,), makers=((ctx.node_id, ctx.node_id),))}


# -- force objects: wind, vortex, magnet (docs/FORCES.md) --------------------------------------------
_FORCE_DEFAULTS = {f: getattr(ForceObject("x"), f) for f in P.SPECS["force"]}


@node("force", "Force", "source", "geometry", outputs=[OBJ_OUT], makes="force",
      params=P.SPECS["force"], defaults=_FORCE_DEFAULTS, summary="{type}")
def _force(ctx, inputs, p):
    """Wind, a vortex, a magnet, a push, a spring... at a place in the scene, named after the node. Through the Force Solver every
    simulation near it feels it: solid bodies, cloth, hair, sand, water, smoke. Its keyframes play while they run."""
    return {"objects": Bundle(forces=(ForceObject(ctx.node_id, **p),), makers=((ctx.node_id, ctx.node_id),))}


# -- solvers and output -------------------------------------------------------------------------
_SOLVER_IN = [Socket("objects", "objects", multi=True), Socket("coupled in", "coupling", multi=True)]
_SOLVER_OUT = [Socket("state", "solver"), Socket("coupled out", "coupling")]


def _solver(kind):
    def cook(ctx, inputs, p):
        return {"state": {"solver": kind, "node": ctx.node_id, "bundle": Bundle.merge(inputs["objects"])}}

    return cook


node("rigid_solver", "Rigid Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="rigid",
     help="Simulates the rigid bodies and breakable solids wired into it; tanks wired in are its colliders.",
     summary="Simulates the rigid bodies wired into it")(_solver("rigid"))
node("fluid_solver", "Fluid Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="fluid",
     help="Simulates the fluids wired into it; tanks wired in are its colliders.",
     summary="Simulates the liquids wired into it")(_solver("fluid"))
node("gas_solver", "Gas Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="gas",
     help="Simulates smoke and fire: one gas domain and the gas sources wired into it. Couple a rigid solver "
          "into it so bodies push the smoke (one_way) and the smoke pushes back (lagged).",
     summary="Simulates the smoke and fire wired into it")(_solver("gas"))
node("hair_solver", "Hair Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="hair",
     help="Simulates the Hair Objects wired into it on the shot's clock. Couple a gas solver into it with a "
          "field wire and smoke, blasts and wind blow the hair.",
     summary="Simulates the hair wired into it")(_solver("hair"))
node("mpm_solver", "MPM Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="mpm",
     help="Simulates the sand, snow, mud and jelly bodies wired into it, in one MPM Domain (without one: round "
          "the bodies, or the tank). Rigid bodies, field parts, characters and cloth push it; it pushes rigid "
          "bodies and cloth back.",
     summary="Simulates the sand, snow and mud wired into it")(_solver("mpm"))
node("liquid_solver", "Liquid Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="liquid",
     help="Simulates the water wired into it (FLIP; no domain box: the grid follows the water). Tanks wired in, "
          "rigid bodies, field parts and characters are its walls; it pushes rigid bodies back (they float, sink "
          "and splash).",
     summary="Simulates the water wired into it")(_solver("liquid"))
node("weather_solver", "Weather Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="weather",
     help="Simulates the one Weather wired into it: moist air and clouds, what falls from them, and the ground "
          "getting wet or snowed on.",
     summary="Simulates the weather wired into it")(_solver("weather"))

node("force_solver", "Force Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="force",
     help="Moves the Force objects wired into it (wind, vortex, magnet, push, spring...) through the shot and gives them to every other "
          "solver in the scene; nothing else has to be wired.",
     summary="Gives the forces wired into it to every simulation")(_solver("force"))


_SIM_SCENE_DEFAULTS = {**dict.fromkeys(PAIRS, True), "handovers": 0}


@node("sim_scene", "Sim Scene", "solver", "output", inputs=[Socket("solvers", "solver", multi=True)],
      outputs=[Socket("state", "solver")], params=P.SPECS["sim_scene"], defaults=_SIM_SCENE_DEFAULTS,
      summary="All sims on one clock")
def _sim_scene(ctx, inputs, p):
    """The solvers wired into it as one simulation: which of them act on each other, and how often a frame they hand
    over. Wire it between the solvers and the Output. Without it every pair is on and the rate is automatic."""
    inner = list(inputs["solvers"])
    if any(s["solver"] is None for s in inner):
        raise GraphError(f"{ctx.node_id}: a Sim Scene cannot take another Sim Scene; use one")
    return {"state": {"solver": None, "node": ctx.node_id, "solvers": inner, "handovers": int(p["handovers"]),
                      "off": [k for k in PAIRS if not p[k]]}}


@node("output", "Output", "output", "output", inputs=[Socket("solvers", "solver", multi=True)],
      summary="Sends the solvers to the simulation")
def _output(ctx, inputs, p):
    """Everything the solvers produce: viewport, caches and renders. A graph has one."""
    return {"solvers": list(inputs["solvers"])}


# ---------------------------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------------------------
@dataclass
class Cooked:
    """The result of cooking a graph."""

    tank: Tank | None = None
    rigid_boxes: list[RigidBox] = field(default_factory=list)
    fluids: list[FluidBlock] = field(default_factory=list)
    breakables: list[Breakable] = field(default_factory=list)
    gas_domains: list[GasDomain] = field(default_factory=list)
    gas_sources: list[GasSource] = field(default_factory=list)
    hair: list[HairObject] = field(default_factory=list)
    mpm_domains: list[MpmDomain] = field(default_factory=list)
    mpm_bodies: list[MpmBody] = field(default_factory=list)
    liquid_bodies: list[LiquidBody] = field(default_factory=list)
    weathers: list[Weather] = field(default_factory=list)
    forces: list[ForceObject] = field(default_factory=list)
    coupling: list[dict[str, str]] = field(default_factory=list)
    sim_scene: dict | None = None  # Scene.sim_scene, from a Sim Scene node
    makers: dict[str, str] = field(default_factory=dict)  # object name -> node that made it
    cooked: list[str] = field(default_factory=list)  # nodes that ran this time
    reused: list[str] = field(default_factory=list)  # nodes answered from the cache
    warnings: list[str] = field(default_factory=list)
    times: dict[str, float] = field(default_factory=dict)  # content key -> seconds, for the nodes that ran

    def apply(self, scene: Scene) -> None:
        scene.tank = self.tank
        scene.sim_scene = dict(self.sim_scene) if self.sim_scene else None
        scene.rigid_boxes = list(self.rigid_boxes)
        scene.fluids = list(self.fluids)
        scene.gas_domains = list(self.gas_domains)
        scene.gas_sources = list(self.gas_sources)
        scene.hair = list(self.hair)
        scene.mpm_domains = list(self.mpm_domains)
        scene.mpm_bodies = list(self.mpm_bodies)
        scene.liquid_bodies = list(self.liquid_bodies)
        scene.weathers = list(self.weathers)
        scene.forces = list(self.forces)
        # modeled solids from files live in the scene itself until meshes travel on the graph's wires
        mine = {b.name for b in self.breakables}
        scene.breakables = list(self.breakables) + [b for b in scene.breakables
                                                    if b.shape == "mesh" and b.name not in mine]
        # rules between solvers the graph does not make yet (cloth, animated colliders) stay as they are
        kept = [r for r in scene.coupling if r["source"] not in SOLVER_KINDS or r["target"] not in SOLVER_KINDS]
        scene.coupling = [dict(r) for r in self.coupling] + [r for r in kept if r not in self.coupling]


def empty() -> dict:
    return {"nodes": {}, "links": []}


class Graph:
    """Edits and cooks a graph held as plain data: ``{"nodes": {id: {type, params, pos}}, "links": [...]}``.

    Every edit is checked (types, sockets, cycles, parameter limits) and raises ``GraphError`` without
    changing anything when it cannot work.
    """

    def __init__(self, data: dict | None = None):
        self.data = data if data is not None else empty()
        self._forked = False  # True: node dicts not in _owned are shared with the graph this was forked from
        self._owned: set[str] = set()

    @classmethod
    def fork(cls, data: dict | None) -> Graph:
        """An editable copy of graph ``data`` whose cost does not grow with the graph: nodes stay shared with
        ``data`` until an edit changes one (copy on write), so ``data`` is never changed. Edits must reach a
        node's dict through the Graph's methods or ``edit_node``, never by writing into ``nodes[id]``."""
        if data is None:
            return cls()
        g = cls({**data, "nodes": dict(data["nodes"]), "links": list(data["links"])})
        if "assets" in data:  # store_asset writes one level down
            g.data["assets"] = {t: dict(v) for t, v in data["assets"].items()}
        g._forked = True
        return g

    @property
    def nodes(self) -> dict[str, dict]:
        return self.data["nodes"]

    @property
    def links(self) -> list[dict]:
        return self.data["links"]

    def type_of(self, node_id: str) -> NodeType:
        return type_for(self._node(node_id))

    def _node(self, node_id: str) -> dict:
        if node_id not in self.nodes:
            raise GraphError(f"no node {node_id!r}; nodes are {sorted(self.nodes)}")
        return self.nodes[node_id]

    def _mut(self, node_id: str) -> dict:
        """A node's dict to change in place: in a fork, its own copy (made the first time)."""
        n = self._node(node_id)
        if self._forked and node_id not in self._owned:
            n = self.nodes[node_id] = copy.deepcopy(n)
            self._owned.add(node_id)
        return n

    def touched(self) -> set[str]:
        """In a fork: the nodes it no longer shares with the graph it came from (changed, deleted or added)."""
        return set(self._owned)

    def edit_node(self, node_id: str) -> dict:
        """A node's dict for code outside the Graph to change in place (safe in a fork)."""
        return self._mut(node_id)

    def of_type(self, type_name: str) -> list[str]:
        return [k for k, n in self.nodes.items() if n["type"] == type_name]

    def solver_node(self, kind: str) -> str | None:
        return next((k for k in self.nodes if self.type_of(k).solver == kind), None)

    # -- editing ---------------------------------------------------------------------------------
    def unique_id(self, base: str, numbered: bool = False) -> str:
        nets = self.data.get("nets") or {}  # subnet ids share the namespace (core/nets.py)
        if base not in self.nodes and base not in nets and not numbered:
            return base
        n = 1
        while f"{base}{n}" in self.nodes or f"{base}{n}" in nets:
            n += 1
        return f"{base}{n}"

    def add_node(self, type_name: str, node_id: str | None = None, params: dict | None = None,
                 pos: list[float] | None = None) -> str:
        if type_name not in NODE_TYPES:
            raise GraphError(f"unknown node type {type_name!r}; choose from {sorted(NODE_TYPES)}")
        t = NODE_TYPES[type_name]
        if node_id is None:
            node_id = self.unique_id(type_name, numbered=t.category not in ("solver", "output"))
        if not isinstance(node_id, str) or not node_id.strip():
            raise GraphError("a node id is a non-empty name")
        if node_id in self.nodes:
            raise GraphError(f"node {node_id!r} already exists")
        if node_id in (self.data.get("nets") or {}):
            raise GraphError(f"{node_id!r} is a subnet; give the node another name")
        if t.category == "output" and self.of_type(type_name):
            raise GraphError("the graph already has an Output node")
        values = dict(t.defaults)
        for k, v in (params or {}).items():
            values[k] = self._checked(t, k, v)
        self.nodes[node_id] = {"type": type_name, "version": t.version,
                               "params": {k: _plain(v) for k, v in values.items()},
                               "pos": [float(c) for c in (pos or self._free_spot(t))]}
        self._owned.add(node_id)
        return node_id

    def register_assets(self) -> None:
        """Make the assets stored in this graph (``data["assets"]``) node types, so the scene cooks on its own."""
        from . import assets as AS

        stored = self.data.get("assets", {})
        if not isinstance(stored, dict):
            raise GraphError("assets must be {type: {version: definition}}")
        for t, versions in stored.items():
            if not isinstance(versions, dict):
                raise GraphError(f"assets[{t!r}] must be {{version: definition}}")
            for v, defn in sorted(versions.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
                try:
                    if not isinstance(defn, dict) or defn.get("type") != t or str(defn.get("version")) != str(v):
                        raise AS.AssetError(f"stored asset {t} v{v} does not match its definition")
                    AS.register(defn)
                except AS.AssetError as e:
                    raise GraphError(str(e)) from None

    def store_asset(self, defn: dict) -> None:
        self.data.setdefault("assets", {}).setdefault(defn["type"], {})[str(defn["version"])] = copy.deepcopy(defn)

    def upgrade_node(self, node_id: str) -> tuple[int, int]:
        """Move a node to the newest version of its type, converting its parameters one version at a time.
        Keyframes and expressions on parameters that still exist are kept. Returns (old, new) versions."""
        n = self._mut(node_id)
        old = n.get("version", 1)
        newest = NODE_TYPES[n["type"]].version
        if old == newest:
            return old, old
        params = copy.deepcopy(n["params"])
        for v in sorted(x for x in NODE_VERSIONS[n["type"]] if x > old):  # assets may skip versions
            t = node_type(n["type"], v)
            try:
                params = dict(t.upgrade(copy.deepcopy(params)))
            except Exception as e:  # noqa: BLE001 - an upgrade bug must not lose the node
                raise GraphError(f"node {node_id!r}: upgrade to version {v} failed: {e}") from None
        t = NODE_TYPES[n["type"]]
        if set(params) != set(t.params):
            raise GraphError(f"node {node_id!r}: the upgrade gave parameters {sorted(params)}, "
                             f"version {newest} needs {sorted(t.params)}")
        n["params"] = {k: _plain(self._checked(t, k, v)) for k, v in params.items()}
        n["version"] = newest
        for key in ("anim", "expr", "curves"):
            chans = {c: x for c, x in n.get(key, {}).items() if c.split(".")[0] in t.params}
            if chans:
                n[key] = chans
            else:
                n.pop(key, None)
        return old, newest

    def remove_node(self, node_id: str) -> None:
        self._node(node_id)
        self._owned.add(node_id)
        del self.nodes[node_id]
        self.data["links"] = [e for e in self.links if node_id not in (e["from"], e["to"])]
        if self.data.get("display") == node_id:
            self.data.pop("display")
        from .network_edit import forget_node

        forget_node(self.data, node_id)  # it leaves the network boxes it was in

    def set_param(self, node_id: str, param: str, value: Any) -> None:
        n = self._mut(node_id)
        n["params"][param] = _plain(self._checked(self.type_of(node_id), param, value))

    def _checked(self, t: NodeType, param: str, value: Any) -> Any:
        if param not in t.params:
            raise GraphError(f"{t.label} has no parameter {param!r}; it has {sorted(t.params)}")
        try:
            t.params[param].check(param, value)
        except (ValueError, TypeError) as e:
            raise GraphError(str(e)) from None
        return value

    # -- flags (display, bypass, template) ---------------------------------------------------------------
    FLAGS = ("display", "bypass", "template")

    def set_flag(self, node_id: str, flag: str, on: bool = True) -> None:
        """display: the one node the viewport shows (its geometry or objects); bypass: the node passes its
        first matching input straight through, as if it were not there; template: shown in the viewport as a
        faint wireframe for reference (any number of nodes)."""
        if flag not in self.FLAGS:
            raise GraphError(f"unknown flag {flag!r}; flags are {', '.join(self.FLAGS)}")
        if not isinstance(on, bool):
            raise GraphError("a flag is true or false")
        n = self._mut(node_id)
        t = self.type_of(node_id)
        if flag == "display":
            if on and not any(s.type in SHOWN_TYPES for s in t.outputs):
                raise GraphError(f"{t.label} has no geometry or objects to display")
            if on:
                self.data["display"] = node_id
            elif self.data.get("display") == node_id:
                self.data.pop("display")
            return
        if flag == "bypass" and t.category == "paint":  # one truth: the layer's or mask's own Shown switch
            if "enabled" not in t.params:
                raise GraphError(f"a {t.label} cannot be bypassed; disconnect it instead")
            self.set_param(node_id, "enabled", not on)
            return
        if flag == "bypass" and on and t.category in ("solver", "output", "zone"):
            raise GraphError(f"a {t.label} cannot be bypassed; disconnect it instead")
        if flag == "template" and on and not any(s.type in SHOWN_TYPES for s in t.outputs):
            raise GraphError(f"{t.label} has no geometry or objects to show as a template")
        f = n.setdefault("flags", {})
        if on:
            f[flag] = True
        else:
            f.pop(flag, None)
            if not f:
                n.pop("flags")

    def flag(self, node_id: str, flag: str) -> bool:
        if flag == "display":
            return self.data.get("display") == node_id
        n = self._node(node_id)
        if flag == "bypass" and self.type_of(node_id).category == "paint":
            return n["params"].get("enabled") is False
        return bool(n.get("flags", {}).get(flag))

    def display_node(self) -> str | None:
        d = self.data.get("display")
        return d if d in self.nodes else None

    def templates(self) -> list[str]:
        return [k for k, n in self.nodes.items() if n.get("flags", {}).get("template")]

    # -- animation (keyframes and expressions) -----------------------------------------------------------
    def _channel(self, node_id: str, channel: str) -> tuple[ParamSpec, int | None]:
        """Check that a channel names an animatable number on the node: (its spec, component)."""
        t = self.type_of(node_id)
        try:
            param, comp = A.split_channel(channel)
        except A.AnimationError as e:
            raise GraphError(str(e)) from None
        if param not in t.params:
            raise GraphError(f"{t.label} has no parameter {param!r}; it has {sorted(t.params)}")
        spec = t.params[param]
        if spec.choices or spec.text or spec.toggle and (t.name, param) not in SWITCHES:
            raise GraphError(f"{node_id}.{param} is not a number, so it cannot be animated")
        if spec.vector and comp is None:
            raise GraphError(f"{node_id}.{param} is a vector: animate one component, {param}.x, {param}.y or {param}.z")
        if not spec.vector and comp is not None:
            raise GraphError(f"{node_id}.{param} is a single number: use the channel {param!r}")
        return spec, comp

    def _check_value(self, node_id: str, channel: str, spec: ParamSpec, value: float, frame=None) -> float:
        at = f" at frame {frame:g}" if frame is not None else ""
        if spec.toggle:
            if value not in (0, 1):
                raise GraphError(f"{node_id}.{channel}{at}: {value!r} is neither on (1) nor off (0)")
            return float(value)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise GraphError(f"{node_id}.{channel}{at}: {value!r} is not a finite number")
        if not spec.min <= value <= spec.max:
            raise GraphError(f"{node_id}.{channel} = {value:g}{at} is outside its limits "
                             f"[{P._fmt(spec.min)}, {P._fmt(spec.max)}] {spec.unit}".rstrip())
        return int(round(value)) if spec.integer else value

    def set_keyframe(self, node_id: str, channel: str, frame: float, value: float, interp: str = "smooth") -> list:
        spec, _ = self._channel(node_id, channel)
        self._check_value(node_id, channel, spec, value, frame)
        if spec.toggle:
            value, interp = float(value), "constant"
        n = self._mut(node_id)
        try:
            keys = A.set_key(n.get("anim", {}).get(channel, []), frame, value, interp)
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        n.setdefault("anim", {})[channel] = keys
        return keys

    def delete_keyframe(self, node_id: str, channel: str, frame: float) -> list:
        self._channel(node_id, channel)
        n = self._mut(node_id)
        keys = n.get("anim", {}).get(channel, [])
        if not any(_K.frame(k) == frame for k in keys):
            raise GraphError(f"{node_id}.{channel} has no keyframe at frame {frame:g}; keys are at "
                             f"{[_K.frame(k) for k in keys] or 'no frames'}")
        keys = [k for k in keys if _K.frame(k) != frame]
        self._store_keys(n, channel, keys)
        return keys

    def set_keys(self, node_id: str, channel: str, keys: list) -> list:
        """Replace a channel's keyframes (the curve editor's drag)."""
        spec, _ = self._channel(node_id, channel)
        try:
            keys = A.check_keys([k if isinstance(k, dict) else _K.copy(k) for k in keys])
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        for k in keys:
            self._check_value(node_id, channel, spec, _K.value(k), _K.frame(k))
        if spec.toggle:
            keys = [[_K.frame(k), float(_K.value(k)), "constant"] for k in keys]
        self._store_keys(self._mut(node_id), channel, keys)
        return keys

    @staticmethod
    def _store_keys(n: dict, channel: str, keys: list) -> None:
        if keys:
            n.setdefault("anim", {})[channel] = keys
        else:
            n.get("anim", {}).pop(channel, None)
            if not n.get("anim"):
                n.pop("anim", None)
            Graph._drop_curve(n, channel)

    @staticmethod
    def _drop_curve(n: dict, channel: str) -> None:
        """How a channel goes on and its modifiers leave with the last thing they worked on."""
        if channel in n.get("curves", {}) and channel not in n.get("anim", {}) and channel not in n.get("expr", {}):
            n["curves"].pop(channel)
            if not n["curves"]:
                n.pop("curves")

    def curve(self, node_id: str, channel: str) -> dict:
        """{"extrapolation", "modifiers"} of a channel, as far as it has any."""
        return self._node(node_id).get("curves", {}).get(channel) or {}

    def set_curve(self, node_id: str, channel: str, extrapolation: str | None = None, modifiers: list | None = None) -> dict:
        """How a keyed channel goes on past its keys, and what works on it after its keys and its expression."""
        spec, _ = self._channel(node_id, channel)
        n = self._mut(node_id)
        keys = n.get("anim", {}).get(channel)
        if not keys and channel not in n.get("expr", {}):
            raise GraphError(f"{node_id}.{channel} has no keys and no expression yet; key it first")
        if spec.toggle:
            raise GraphError(f"{node_id}.{channel} is on or off: it takes no modifiers")
        now = dict(n.get("curves", {}).get(channel) or {})
        for k, v in (("extrapolation", extrapolation), ("modifiers", modifiers)):
            if v is not None:
                now[k] = v
        now = self._checked_curve(node_id, channel, now)
        n.setdefault("curves", {}).pop(channel, None)
        if now:
            n["curves"][channel] = now
        if not n["curves"]:
            n.pop("curves")
        return now

    @staticmethod
    def _checked_curve(node_id: str, channel: str, c) -> dict:
        if not isinstance(c, dict) or set(c) - {"extrapolation", "modifiers"} or not isinstance(c.get("modifiers", []), (list, tuple)):
            raise GraphError(f"node {node_id!r}, channel {channel!r}: curves hold extrapolation and modifiers")
        try:
            got = _C.check_channel({**c, "keys": [[0.0, 0.0, "linear"]]})
        except (_C.CurveError, TypeError, ValueError) as e:
            raise GraphError(f"node {node_id!r}, channel {channel!r}: {e}") from None
        return {k: v for k, v in got.items() if k != "keys"} if isinstance(got, dict) else {}

    def set_expression(self, node_id: str, channel: str, text: str) -> None:
        """Give a channel an expression; empty text removes it. The expression is checked by evaluating it
        at frame 0, so a typo, an unknown name or a loop of ch() references is refused here."""
        self._channel(node_id, channel)
        n = self._mut(node_id)
        if not text or not text.strip():
            n.get("expr", {}).pop(channel, None)
            if not n.get("expr"):
                n.pop("expr", None)
            self._drop_curve(n, channel)
            return
        try:
            A.parse(text)
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        old = n.get("expr", {}).get(channel)
        n.setdefault("expr", {})[channel] = text.strip()
        try:
            self.params_at(node_id, 0.0)
        except GraphError:
            if old is None:
                n["expr"].pop(channel)
                if not n["expr"]:
                    n.pop("expr")
            else:
                n["expr"][channel] = old
            raise

    def clear_animation(self, node_id: str, channel: str | None = None) -> None:
        n = self._mut(node_id)
        if channel is None:
            n.pop("anim", None)
            n.pop("expr", None)
            n.pop("curves", None)
            return
        self._channel(node_id, channel)
        self._store_keys(n, channel, [])
        n.get("expr", {}).pop(channel, None)
        if not n.get("expr"):
            n.pop("expr", None)
        self._drop_curve(n, channel)

    def set_values_at(self, node_id: str, values: dict, frame: float = 0.0, fps: float = 24.0) -> list[str]:
        """Set parameters the way a drag in the viewport does: a component with keyframes gets a key at
        ``frame``, a plain one is set, and one driven by an expression is refused (edit the expression).
        Returns the channels that were keyed."""
        n = self._mut(node_id)
        t = self.type_of(node_id)
        keyed = []
        for param, value in values.items():
            spec = t.params.get(param)
            if spec is None:
                raise GraphError(f"{t.label} has no parameter {param!r}")
            comps = list(enumerate(value)) if spec.vector else [(None, value)]
            now = self.params_at(node_id, frame, fps)[param]
            plain = list(n["params"][param]) if spec.vector else n["params"][param]
            for i, v in comps:
                chan = A.channel_name(param, i)
                old = now[i] if spec.vector else now
                if isinstance(v, str):  # a choice or a text: nothing to key
                    plain = v
                    continue
                if math.isclose(float(v), float(old), rel_tol=0, abs_tol=1e-12):
                    continue
                if chan in n.get("expr", {}):
                    raise GraphError(f"{node_id}.{chan} follows the expression {n['expr'][chan]!r}; "
                                     "edit or clear the expression to move it")
                if chan in n.get("anim", {}):
                    self.set_keyframe(node_id, chan, frame, float(v))
                    keyed.append(chan)
                elif spec.vector:
                    plain[i] = v
                else:
                    plain = v
            self.set_param(node_id, param, plain)
        return keyed

    def animated(self, node_id: str) -> bool:
        n = self._node(node_id)
        return bool(n.get("anim") or n.get("expr"))

    def channel_value(self, node_id: str, channel: str, frame: float, fps: float = 24.0, _stack=(), it: int = 0) -> float:
        """One channel's value at a frame: keyframes (or the plain value), then the expression on top. ``it`` is
        the pass of the zone the node cooks in (``I`` in expressions, core/zones.py)."""
        curve = self._node(node_id).get("curves", {}).get(channel)
        if curve:
            return self._curved(node_id, channel, curve, frame, fps, _stack, it)
        return self._bare_value(node_id, channel, frame, fps, _stack, it)

    def _curved(self, node_id: str, channel: str, curve: dict, frame: float, fps: float, _stack, it: int) -> float:
        """A channel that goes on past its keys, or has modifiers: they come after the expression."""
        n = self._node(node_id)
        keys, text, mods = n.get("anim", {}).get(channel), n.get("expr", {}).get(channel), curve.get("modifiers") or []
        try:
            if keys and not text:
                value = _C.value_at({"keys": keys, **curve}, frame)
            else:
                def fn(t: float) -> tuple[float, float]:
                    at = lambda x: self._bare_value(node_id, channel, x, fps, _stack, it, curve)  # noqa: E731
                    return at(t), (at(t + 0.01) - at(t - 0.01)) / 0.02

                value = _C.modified(fn, mods, min(0.0, _K.frame(keys[0])) if keys else 0.0)(float(frame))[0]
        except _C.CurveError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        spec, _ = self._channel(node_id, channel)
        return self._check_value(node_id, channel, spec, float(value), frame)

    def _bare_value(self, node_id: str, channel: str, frame: float, fps: float, _stack, it: int, curve: dict | None = None) -> float:
        """A channel's keys (or plain value) and its expression, without modifiers."""
        spec, comp = self._channel(node_id, channel)
        n = self._node(node_id)
        here = f"{node_id}.{channel}"
        if here in _stack:
            raise GraphError(f"expressions refer to each other in a loop: {' -> '.join((*_stack, here))}")
        param = A.split_channel(channel)[0]
        keys = n.get("anim", {}).get(channel)
        if keys:
            whole: Any = {"keys": keys, "extrapolation": curve["extrapolation"]} if curve and "extrapolation" in curve else keys
            value = A.evaluate_keys(whole, frame)
        else:
            plain = n["params"][param]
            value = plain[comp] if comp is not None else plain
        text = n.get("expr", {}).get(channel)
        if text:
            def ch(ref: str) -> float:
                try:
                    node, chan = _split_ref(ref, self)
                    return self.channel_value(node, chan, frame, fps, (*_stack, here), it)
                except GraphError as e:
                    raise A.RefError(str(e)) from None

            try:
                value = A.parse(text).evaluate({"F": frame, "T": frame / fps, "FPS": fps, "value": value, "I": it}, ch)
            except A.AnimationError as e:
                raise GraphError(f"{here}: {e}") from None
            except A.RefError as e:
                if _stack:
                    raise
                raise GraphError(str(e)) from None
        return self._check_value(node_id, channel, spec, value, frame)

    def params_at(self, node_id: str, frame: float, fps: float = 24.0, it: int = 0) -> dict:
        """A node's parameters at a frame, with keyframes and expressions applied (plain JSON values). ``it``:
        the zone pass, ``I`` in expressions."""
        n = self._node(node_id)
        params = n["params"]
        chans = set(n.get("anim", {})) | set(n.get("expr", {}))
        if not chans:
            return params
        out = dict(params)
        for chan in sorted(chans):
            param, comp = A.split_channel(chan)
            v = self.channel_value(node_id, chan, frame, fps, it=it)
            if comp is None:
                out[param] = bool(v) if isinstance(out[param], bool) else v
            else:
                vec = list(out[param])
                vec[comp] = v
                out[param] = vec
        return out

    def time_dependent(self, node_id: str) -> bool:
        """Whether the node's parameters can change with the frame (keys that differ, or an expression)."""
        n = self._node(node_id)
        t = self.type_of(node_id)
        if n.get("expr") or any(c.get("modifiers") for c in n.get("curves", {}).values()) or t.time_dependent or (t.name in scene_view.READS and scene_view.moves(self.data)):
            return True
        if t.timed is not None and t.timed(n.get("params", {})):
            return True
        if any(len({repr(_K.value(k)) for k in keys}) > 1 for keys in n.get("anim", {}).values()):
            return True
        if t.name == "hanging_cable":
            from .placing_nodes import holder_moves

            if holder_moves(self, node_id):
                return True
        if not self.data.get("props"):
            return False
        from .attach import moves

        return moves(self, node_id)  # it is carried by something that moves

    def connect(self, source: str, output: str, target: str, input: str, mode: str | None = None) -> dict:
        out, inp = self.type_of(source).output(output), self.type_of(target).input(input)
        if out.type != inp.type:
            hint = ""
            if inp.type == "solver" and out.type != "solver":  # a common first try: the Output is not "show this"
                hint = (f". {self.type_of(target).label} takes only solvers (it runs simulations); nothing needs wiring "
                        f"to be seen: to show {source!r}, set its display flag with "
                        f"set_node_flag(node={source!r}, flag=\"display\")")
            raise GraphError(f"cannot wire {source}.{output} ({out.type}) into {target}.{input} ({inp.type}){hint}")
        if source == target:
            raise GraphError("a node cannot be wired to itself")
        link = {"from": source, "out": output, "to": target, "in": input}
        if out.type == "coupling":
            mode = mode or "lagged"
            if mode not in COUPLING_MODES:
                raise GraphError(f"unknown coupling mode {mode!r}; choose from {list(COUPLING_MODES)}")
            link["mode"] = mode
        elif mode is not None:
            raise GraphError("only coupling wires have a mode")
        same = [i for i, e in enumerate(self.links) if _same(e, link)]
        if same:  # rewiring the same sockets only changes the mode (a new dict: a fork shares the old one)
            new = self.links[same[0]] = {**self.links[same[0]], **link}
            return new
        if out.type not in RELATION_TYPES and self._reaches(target, source):
            raise GraphError(f"wiring {source} into {target} would make a loop")
        if not inp.multi:  # a single input takes one wire: the new one replaces the old
            self.data["links"] = [e for e in self.links if (e["to"], e["in"]) != (target, input)]
        self.links.append(link)
        return link

    def disconnect(self, source: str, output: str, target: str, input: str) -> None:
        link = {"from": source, "out": output, "to": target, "in": input}
        if not any(_same(e, link) for e in self.links):
            raise GraphError(f"no wire from {source}.{output} to {target}.{input}")
        self.data["links"] = [e for e in self.links if not _same(e, link)]

    def _data_links(self) -> list[dict]:
        return [e for e in self.links if self.type_of(e["from"]).output(e["out"]).type not in RELATION_TYPES]

    def _reaches(self, start: str, goal: str) -> bool:
        succ: dict[str, list[str]] = {}  # one pass over the wires, not one per node visited
        for e in self._data_links():
            succ.setdefault(e["from"], []).append(e["to"])
        seen, todo = set(), [start]
        while todo:
            n = todo.pop()
            if n == goal:
                return True
            if n not in seen:
                seen.add(n)
                todo += succ.get(n, ())
        return False

    def _free_spot(self, t: NodeType) -> list[float]:
        x = {"source": 0.0, "geometry": 0.0, "field": 0.0, "value": -130.0, "text": -130.0, "material": 0.0, "attribute": 130.0, "modify": 130.0, "solver": 260.0,
             "output": 520.0}.get(t.category, 130.0)
        if t.category == "field" and t.inputs:  # field operations after the shapes, meshing after them
            x = 260.0 if any(o.type == "geometry" for o in t.outputs) else 130.0
        ys = [n["pos"][1] for n in self.nodes.values() if abs(n["pos"][0] - x) < 100.0]
        return [x, max(ys) + (110.0 if t.category == "solver" else 62.0) if ys else 0.0]

    # -- checking --------------------------------------------------------------------------------
    def validate(self) -> None:
        """Check a graph that came from a file: unknown types, bad sockets, loops, parameter limits."""
        self.register_assets()
        notes = self.data.get("library")
        if notes is not None and not (isinstance(notes, dict) and all(isinstance(v, dict) for v in notes.values())):
            raise GraphError("graph library is {name: {id, name, version}}")
        for k in list(self.nodes):
            n = self._mut(k)  # missing parameters and keys are filled in place
            if n.get("type") not in NODE_TYPES:
                raise GraphError(f"node {k!r} has unknown type {n.get('type')!r}")
            if "version" in n and (not isinstance(n["version"], int) or isinstance(n["version"], bool)):
                raise GraphError(f"node {k!r}: version must be a whole number")
            try:
                t = type_for(n)
            except GraphError as e:
                raise GraphError(f"node {k!r}: {e}") from None
            for p in ADDED_PARAMS.get(n["type"], ()):
                if p in t.defaults:  # an older version of the node may not have it
                    n.setdefault("params", {}).setdefault(p, _plain(ADDED_OLD.get((n["type"], p), t.defaults[p])))
            if set(n.get("params", {})) != set(t.params):
                raise GraphError(f"node {k!r}: parameters {sorted(n.get('params', {}))} do not match {sorted(t.params)}")
            for p, v in n["params"].items():
                self._checked(t, p, v)
            fl = n.get("flags", {})
            if not isinstance(fl, dict) or any(f not in ("bypass", "template") or v is not True for f, v in fl.items()):
                raise GraphError(f"node {k!r}: flags must be {{\"bypass\": true, \"template\": true}}")
            anim, expr = n.get("anim", {}), n.get("expr", {})
            if not isinstance(anim, dict) or not isinstance(expr, dict):
                raise GraphError(f"node {k!r}: anim and expr must be {{channel: ...}}")
            for chan, keys in anim.items():
                spec, _ = self._channel(k, chan)
                try:
                    anim[chan] = A.check_keys(keys)
                except A.AnimationError as e:
                    raise GraphError(f"node {k!r}, channel {chan!r}: {e}") from None
                for key in anim[chan]:
                    self._check_value(k, chan, spec, _K.value(key), _K.frame(key))
            curves = n.get("curves", {})
            if not isinstance(curves, dict) or any(c not in anim and c not in expr for c in curves):
                raise GraphError(f"node {k!r}: curves must be {{keyed channel: ...}}")
            for chan, c in curves.items():
                self._channel(k, chan)
                curves[chan] = self._checked_curve(k, chan, c)
            for chan, text in expr.items():
                self._channel(k, chan)
                try:
                    A.parse(text)
                except A.AnimationError as e:
                    raise GraphError(f"node {k!r}, channel {chan!r}: {e}") from None
        if len(self.of_type("output")) > 1:
            raise GraphError("the graph has more than one Output node")
        if "display" in self.data and self.data["display"] not in self.nodes:
            self.data.pop("display")  # a display flag on a node that is gone: drop it, nothing else depends on it
        for e in self.links:
            out, inp = self.type_of(e["from"]).output(e["out"]), self.type_of(e["to"]).input(e["in"])
            if out.type != inp.type:
                raise GraphError(f"wire {e['from']}.{e['out']} → {e['to']}.{e['in']} joins {out.type} to {inp.type}")
        loop = self._find_loop()
        if loop is not None:
            raise GraphError(f"the graph has a loop through {loop!r}")
        from .network_edit import check

        from .scene_objects import check as check_objects

        check_objects(self.data)
        if self.data.get("props"):
            from .attach import check as check_attached

            check_attached(self.data)
        if "sets" in self.data:
            from .groups import check as check_groups

            check_groups(self.data)
        check(self.data)  # network boxes, sticky notes and wire dots (drawing aids: they never cook)
        if "nets" in self.data:
            from . import nets as N

            try:
                N.check(self.data, lambda k: self.type_of(k).params)
            except N.NetError as e:
                raise GraphError(str(e)) from None

    def _find_loop(self) -> str | None:
        """A node on a cycle of data wires, or None. One depth-first pass: linear in the graph size."""
        succ: dict[str, list[str]] = {}
        for e in self._data_links():
            succ.setdefault(e["from"], []).append(e["to"])
        state: dict[str, int] = {}  # 1 = on the current path, 2 = done
        for root in self.nodes:
            if root in state:
                continue
            stack = [(root, iter(succ.get(root, ())))]
            state[root] = 1
            while stack:
                node, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    state[node] = 2
                    stack.pop()
                elif state.get(nxt) == 1:
                    return nxt
                elif nxt not in state:
                    state[nxt] = 1
                    stack.append((nxt, iter(succ.get(nxt, ()))))
        return None

    # -- cooking ---------------------------------------------------------------------------------
    def cook(self, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0,
             workers: int | None = None, disk=None) -> Cooked:
        """Cook the Output node at ``frame`` and assemble the scene. ``cache`` (key -> outputs) is reused and
        pruned. Simulations start from the scene cooked at their start frame. Independent branches cook in
        parallel (``workers``, default ``ORRUNFX_GRAPH_WORKERS`` or up to 8; core/evaluator.py). ``disk``, a
        ``nodecache.NodeCache``, keeps slow geometry nodes' results across restarts (core/nodecache.py)."""
        from .evaluator import Evaluator

        cache = cache if cache is not None else {}
        res = Cooked()
        ev = Evaluator(self, cache, frame, fps, workers=workers, res=res, disk=disk)
        outputs = self.of_type("output")
        if outputs:
            self._assemble(ev.run(outputs[:1])[outputs[0]]["solvers"], res)
        res.times = {ev.keys[k]: ev.timings[k] for k in res.cooked if k in ev.timings and k in ev.keys}
        live = set(ev.keys.values())
        for k in list(cache):  # keep only what this cook used; everything else is stale
            if k not in live:
                del cache[k]
        ev.store()
        return res

    def evaluate(self, node_id: str, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0,
                 workers: int | None = None, disk=None) -> dict:
        """Cook one node (and what feeds it) whether or not it reaches the Output: ``{output name: value}``.
        For inspecting any node (the spreadsheet, the viewport's display flag). ``cache`` is added to, not pruned."""
        from .evaluator import Evaluator

        self._node(node_id)
        ev = Evaluator(self, cache, frame, fps, workers=workers, disk=disk)
        out = ev.run([node_id])[node_id]
        ev.store()
        return out

    def values_of(self, node_id: str, cache: dict, frame: float = 0.0, fps: float = 24.0, again: str = "",
                  known: str = "") -> dict:
        """``evaluate`` on this thread alone, with no result put in ``cache``. ``again``: nodes of this type cook even when
        ``cache`` has them (they are taken out of it). ``known``: GraphError when the field that goes into a node of
        this type isn't in ``cache``, before anything cooks."""
        self._node(node_id)
        run = _Run(self, cache, Cooked(), frame, fps)
        run.key(node_id)  # of all it hangs off too
        for k in list(run.keys):
            t = self.type_of(k)
            if t.name == known and run.keys[k] not in cache:
                ups = [e["from"] for s in t.inputs if s.type == "field" for e in run.incoming(k, s.name)]
                if any(run.key(u) not in cache and self.type_of(u).name != known for u in ups):
                    raise GraphError(f"node {k!r}: its field is not cooked yet")
        for k in run.keys:
            if self.type_of(k).name == again:
                cache.pop(run.keys[k], None)
        return run.value(node_id)

    def status(self, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0,
               limit: int = 2000, story: bool = False, times: dict | None = None) -> dict[str, dict]:
        """Per node: whether it cooks (error message, or an error upstream of it) and whether it changes over
        time. Every node is tried, wired to the Output or not, in input-first order, so a broken node is named
        and the nodes after it are marked as waiting on it. ``limit`` caps the work on huge graphs.

        ``story`` adds what the node editor shows: ``summary`` (and ``summary_parts``), ``counts`` per output
        and ``cook_ms`` (from ``times``, content key -> seconds of its last cook)."""
        cache = cache if cache is not None else {}
        run = _Run(self, cache, Cooked(), frame, fps)
        out: dict[str, dict] = {}
        ups: dict[str, list[str]] = {}
        for e in self._data_links():
            ups.setdefault(e["to"], []).append(e["from"])
        order = _topo(list(self.nodes), ups)
        for i, k in enumerate(order):
            st: dict[str, Any] = {"error": None, "upstream_error": None, "time_dependent": False}
            if i >= limit:
                out[k] = st
                continue
            bad = next((u for u in ups.get(k, []) if out.get(u, {}).get("error") or out.get(u, {}).get("upstream_error")), None)
            try:
                st["time_dependent"] = self.time_dependent(k) or any(out.get(u, {}).get("time_dependent") for u in ups.get(k, []))
            except GraphError:
                pass
            if bad is not None:
                st["upstream_error"] = bad
            else:
                try:
                    cache[run.key(k)] = run.value(k)  # (at once: a newer change may stop the next node's cook)
                except (GraphError, ValueError, TypeError, KeyError) as e:
                    st["error"] = str(e)
            out[k] = st
        for k, v in run.values.items():
            cache[run.keys[k]] = v
        if story:
            self._story(out, run, times)
        return out

    def _story(self, out: dict[str, dict], run: _Run, times: dict | None) -> None:
        """What each node says (display only, node networks N1): its sentence at this frame, the counts of what
        came out of each output, and how long its last cook took. ``times`` maps content keys to seconds and
        learns the cooks this status run did itself."""
        from . import node_story

        if times is not None:
            for k, sec in run.secs.items():
                times[run.keys[k]] = sec
        for k, st in out.items():
            if k not in run.keys and k not in self.nodes:
                continue
            try:
                st["summary_parts"] = self.summary_parts(k, run.params_of(k))
            except (GraphError, ValueError, TypeError, KeyError):
                st["summary_parts"] = self.summary_parts(k)
            st["summary"] = "".join(text for text, _ in st["summary_parts"])
            vals = run.values.get(k)
            if vals is not None and self.type_of(k).name in ("text_warning", "library_model") and (g := vals.get("geometry")) is not None and g.has_attrib("detail", "note"):
                st["note"] = str(g.read("detail", "note")[0])  # what a Warn node has to say
                st["summary_parts"], st["summary"] = [[st["note"], True]], st["note"]
            if vals is not None:
                st["counts"] = {o: c for o, v in vals.items() if (c := node_story.output_counts(v))}
            key = run.keys.get(k)
            if key is not None:
                st["key"] = key
                if self.type_of(k).name in zones.END and (z := zones.STATS.get(key)) is not None:
                    st["zone"] = {"passes": z["passes"], "ms": round(z["seconds"] * 1000.0, 3)}
            if times is not None and key is not None and (sec := times.get(key)) is not None:  # one read: may be trimmed
                st["cook_ms"] = round(sec * 1000.0, 3)

    def _assemble(self, solvers: list[dict], res: Cooked) -> None:
        by_kind: dict[str, dict] = {}
        together = [s for s in solvers if s["solver"] is None]
        if len(together) > 1:
            raise GraphError(f"two Sim Scene nodes reach the Output ({together[0]['node']!r} and {together[1]['node']!r}); "
                             "wire every solver into one")
        for s in together:
            direct = {x["node"] for x in solvers}  # a solver wired to both counts once
            solvers = [x for x in solvers if x is not s] + [x for x in s["solvers"] if x["node"] not in direct]
            if s["off"] or s["handovers"]:
                res.sim_scene = {"off": list(s["off"]), "handovers": s["handovers"]}
        for s in solvers:
            if s["solver"] in by_kind:
                raise GraphError(f"two {s['solver']} solvers reach the Output ({by_kind[s['solver']]['node']!r} and "
                                 f"{s['node']!r}); merge their objects into one for now")
            by_kind[s["solver"]] = s
        tanks: list[Tank] = []
        names: dict[str, Any] = {}
        for kind, s in by_kind.items():
            b: Bundle = s["bundle"]
            groups = {"rigid": (*b.rigid_boxes, *b.breakables), "fluid": b.fluids,
                      "gas": (*b.gas_domains, *b.gas_sources), "hair": b.hair,
                      "mpm": (*b.mpm_domains, *b.mpm_bodies), "liquid": b.liquid_bodies,
                      "weather": b.weathers, "force": b.forces}
            mine = groups[kind]
            other = [o for k, objs in groups.items() if k != kind for o in objs]
            if other:
                res.warnings.append(f"{s['node']}: ignores {len(other)} object(s) that are not {kind} "
                                    f"({', '.join(o.name for o in other)})")
            makers = dict(b.makers)
            for o in mine:
                if o.name in names:
                    if names[o.name] != o:
                        raise GraphError(f"two different objects are named {o.name!r} at {s['node']!r}; "
                                         "wire the object in along one path, or rename one of its source nodes")
                    res.warnings.append(f"{s['node']}: {o.name!r} arrives twice; it is used once")
                    continue
                names[o.name] = o
                res.makers[o.name] = makers.get(o.name, o.name)
                if isinstance(o, GasDomain):
                    res.gas_domains.append(o)
                elif isinstance(o, GasSource):
                    res.gas_sources.append(o)
                elif isinstance(o, Breakable):
                    res.breakables.append(o)
                elif isinstance(o, HairObject):
                    res.hair.append(o)
                elif isinstance(o, MpmDomain):
                    res.mpm_domains.append(o)
                elif isinstance(o, MpmBody):
                    res.mpm_bodies.append(self._play_keys(o, res) if o.flow == "inflow" else o)
                elif isinstance(o, LiquidBody):
                    res.liquid_bodies.append(self._play_keys(o, res) if o.flow in TAP_FLOWS else o)
                elif isinstance(o, Weather):
                    res.weathers.append(o)
                elif isinstance(o, ForceObject):
                    res.forces.append(self._play_keys(o, res))
                else:
                    (res.rigid_boxes if kind == "rigid" else res.fluids).append(o)
            for t in (b.tanks if kind not in ("gas", "hair", "weather", "force") else ()):  # the gas has no tank (its domain is its box)
                if t not in tanks:
                    tanks.append(t)
        if len(tanks) > 1:
            raise GraphError(f"{len(tanks)} different tanks reach the solvers; one tank is supported for now")
        res.tank = tanks[0] if tanks else None
        if len(res.gas_domains) > 1:
            raise GraphError(f"{len(res.gas_domains)} gas domains reach the gas solver; one is supported for now")
        if len(res.mpm_domains) > 1:
            raise GraphError(f"{len(res.mpm_domains)} MPM domains reach the MPM solver; one is supported for now")
        if len(res.weathers) > 1:
            raise GraphError(f"{len(res.weathers)} weathers reach the weather solver; a scene has one")
        if res.gas_sources and not res.gas_domains:
            res.warnings.append("gas sources reach the gas solver without a gas domain; nothing will be simulated")
        node_kind = {s["node"]: kind for kind, s in by_kind.items()}
        for e in self.links:
            if e["from"] in node_kind and e["to"] in node_kind and "mode" in e:
                rule = {"source": node_kind[e["from"]], "target": node_kind[e["to"]], "mode": e["mode"]}
                if (rule["source"], rule["target"]) not in [(r["source"], r["target"]) for r in res.coupling]:
                    res.coupling.append(rule)

    def _play_keys(self, f, res: Cooked):
        """A force, tap or drain with its node's keyframes on it, which it plays while the simulation runs."""
        kind, what, places, sizes = ("force", "a force", ("position",), lengths(f)) if isinstance(f, ForceObject) else (
            "liquid_body", "a tap or drain", ("lo", "hi", "velocity", "rotation"), ("speed", "push_out", "grow", "litres")) if isinstance(f, LiquidBody) else (
            "mpm_body", "a pour", ("lo", "hi", "velocity", "rotation"), ("speed", "litres"))
        maker = res.makers[f.name]
        n = self.nodes.get(maker, {})
        root = f.name
        while n.get("type") != kind and root.rpartition(".")[2].isdigit():  # an array's copy (wind.001) plays the first one's
            root = root.rpartition(".")[0]
            n = self.nodes.get(root, {})
        if n.get("type") != kind:
            return f
        if n.get("expr"):
            res.warnings.append(f"{maker}: expressions of {what} are read once, at the first frame; keyframe it to change it "
                                "during the shot")
        keys = {}
        starts = {name: float(self._start(n, name)[0]) for name in sizes}
        grown = {name: getattr(f, name) / at for name, at in starts.items() if at}  # by a later node that scaled the force
        for chan, k in n.get("anim", {}).items():
            name = A.split_channel(chan)[0]
            if chan in n.get("expr", {}):
                continue
            if kind == "mpm_body" and name in ("push_out", "spread", "inherit"):
                res.warnings.append(f"{maker}: the {name} of a pour can't change during the shot; its first value is used")
                continue
            if kind != "force" and name not in TAP_KEYS:
                continue
            if name in places and tuple(getattr(f, name)) != tuple(self._start(n, name)):
                res.warnings.append(f"{maker}: its {name} is keyframed and moved by a later node; the keyframes are left out")
                continue
            keys[chan] = copy.deepcopy(k) if chan not in n.get("curves", {}) else self._played_out(maker, chan, k, n["curves"][chan])
            if name in starts:  # one that starts at 0 says nothing of the scale: the others do
                by = grown.get(name, next(iter(grown.values()), 1.0))
                if kind == "liquid_body":  # its cell is never keyed, so it says how much bigger the tap was made
                    by = (f.cell / float(n["params"]["cell"])) ** (3 if name == "litres" else 1)
                if abs(by - 1.0) > 1e-9:
                    self._scale_keys(keys[chan], by)
        return replace(f, anim=keys) if keys else f

    @staticmethod
    def _played_out(maker: str, chan: str, keys: list, curve: dict) -> list:
        """A curve with modifiers as a key a frame, for a solver that reads keys: up to its end, and as long as it still swings."""
        from ..anim import modifiers as M

        a, b = _K.frame(keys[0]), _K.frame(keys[-1])
        mods = curve.get("modifiers") or []
        if curve.get("extrapolation", "hold") != "hold" or any(m["type"] not in ("lag", "spring", "smooth", "limits", "stepped") for m in mods):
            b = max(b, 1000.0)  # it goes on and on
        b += sum(M.memory(m) / 3.0 for m in mods if m["type"] in ("lag", "spring")) + sum(M.of(m, "width") for m in mods if m["type"] == "smooth")
        ch = {"keys": keys, **curve}
        try:
            return [[float(f), float(_C.value_at(ch, float(f))), "linear"] for f in range(math.floor(a), min(math.ceil(b), math.floor(a) + 20_000) + 1)]
        except _C.CurveError as e:
            raise GraphError(f"{maker}.{chan}: {e}") from None

    @staticmethod
    def _scale_keys(keys: list, by: float) -> None:
        from ..anim.keys import value

        for i, k in enumerate(keys):
            if isinstance(k, dict):
                k["v"] = value(k) * by
                for h in ("hl", "hr"):
                    if h in k:
                        k[h] = [k[h][0], k[h][1] * by]
            else:
                keys[i] = [k[0], k[1] * by, *k[2:]]

    @staticmethod
    def _start(n: dict, name: str):
        """A parameter's value at frame 0, by the node's own number and keyframes."""
        v = n["params"][name]
        out = list(v) if isinstance(v, (list, tuple)) else [v]
        for chan, k in n.get("anim", {}).items():
            base, comp = A.split_channel(chan)
            if base == name and k:
                out[comp or 0] = A.evaluate_keys(k, 0.0)
        return out

    # -- description -------------------------------------------------------------------------------
    def describe(self) -> dict:
        """The graph for a node editor or an agent: nodes with their sockets and parameters, and edges."""
        nodes = [self.describe_node(k) for k in self.nodes]
        edges = [{**e, "fixed": False} for e in self.links]
        out = {"nodes": nodes, "edges": edges}
        for key in ("boxes", "notes"):  # network boxes and sticky notes (core/network_edit.py)
            if self.data.get(key):
                out[key] = copy.deepcopy(self.data[key])
        if self.data.get("nets"):
            out["nets"] = copy.deepcopy(self.data["nets"])
        if self.display_node():
            out["display"] = self.display_node()
        return out

    def describe_node(self, k: str) -> dict:
        """One node as ``describe`` lists it, without walking the rest of the graph."""
        n = self._node(k)
        t = type_for(n)
        d = {"id": k, "type": t.name, "version": t.version, "latest_version": NODE_TYPES[t.name].version, "kind": "collider" if t.name == "tank" else
             {"source": "object"}.get(t.category, t.category),
             "title": SO.node_name(self.data, k) if t.category in ("source", "modify", "geometry", "attribute", "hair", "field", "paint", "asset", "terrain", "value", "text", "material") else t.label, "class": t.cls,
             "inputs": [s.name for s in t.inputs], "outputs": [s.name for s in t.outputs],
             "socket_types": {s.name: s.type for s in (*t.inputs, *t.outputs)},
             "multi": [s.name for s in t.inputs if s.multi],
             "params": copy.deepcopy(n["params"]), "pos": list(n["pos"]), "help": t.help,
             "type_label": t.label}  # fmt: skip
        for extra in ("anim", "expr", "curves"):
            if n.get(extra):
                d[extra] = copy.deepcopy(n[extra])
        d["flags"] = {"display": self.data.get("display") == k, **{f: self.flag(k, f)
                                                                 for f in ("bypass", "template")}}
        if n.get("net"):
            d["net"] = n["net"]  # the subnet it lives in (core/nets.py)
        if t.makes:
            d["object"] = k
        if t.solver:
            d["solver"] = t.solver
        d["summary_parts"] = self.summary_parts(k, n["params"])
        d["summary"] = "".join(text for text, _ in d["summary_parts"])
        return d

    def summary_parts(self, k: str, params: dict | None = None) -> list[list]:
        """The sentence a node shows (core/node_story.py), from ``params`` (default: its stored values): values
        marked ``[text, True]``. A bypassed node says its input passes through; a type with no sentence (an asset)
        uses the first sentence of its help."""
        from . import node_story

        n = self._node(k)
        t = type_for(n)
        if n.get("flags", {}).get("bypass"):
            return node_story.bypassed_parts([s.name for s in t.inputs if s.type not in RELATION_TYPES])
        if t.summary:
            return node_story.summary_parts(t.summary, n["params"] if params is None else params, t.params)
        first = (t.help or "").split(". ")[0].strip().rstrip(".")
        return [[first, False]] if first else []


class _Run:
    """One cook pass: content keys and values per node, answered from ``cache`` where possible."""

    def __init__(self, graph: Graph, cache: dict, res: Cooked, frame: float = 0.0, fps: float = 24.0,
                 given: dict | None = None):
        self.g, self.cache, self.res = graph, cache, res
        self.frame, self.fps = frame, fps
        self.given = given or {}  # (node, input) -> values fed in from outside (an asset's inputs)
        self.params: dict[str, dict] = {}
        self.keys: dict[str, str] = {}
        self.values: dict[str, dict] = {}
        self.secs: dict[str, float] = {}  # node -> seconds its cook took in this run (cache hits are not listed)
        self._inner = 0.0  # seconds of upstream cooks inside the cook being timed
        self.it = 0  # the zone pass this run cooks (I in expressions); a zone forks a run per pass
        self.dt: float | None = None  # a simulation zone's step, seconds
        self.memo: dict = {}  # per pass facts that only depend on the wiring (zone bodies, core/zones.py)
        self.by_input: dict[tuple[str, str], list[dict]] = {}
        for e in graph._data_links():  # index once: looking wires up per node was quadratic in big graphs
            self.by_input.setdefault((e["to"], e["in"]), []).append(e)

    def fork(self, frame: float | None = None, it: int = 0, dt: float | None = None, own=None) -> _Run:
        """A run for one pass of a zone: the same graph, wires and cache, at ``frame`` (default this run's) with
        pass ``it`` and step ``dt``. Nodes outside ``own`` (a set) keep this run's keys and parameters."""
        r = _Run.__new__(_Run)
        r.g, r.cache, r.res, r.given = self.g, self.cache, Cooked(), self.given
        r.frame = self.frame if frame is None else frame
        r.fps, r.it, r.dt = self.fps, it, dt
        r.params, r.keys, r.values, r.secs, r._inner = {}, {}, {}, {}, 0.0
        r.by_input, r.memo = self.by_input, self.memo
        if own is not None and r.frame == self.frame:
            r.params = _Shared(self.params, own, lambda k: self.params_of(k))
            r.keys = _Shared(self.keys, own, lambda k: self.key(k))
        return r

    def incoming(self, node_id: str, socket: str) -> list[dict]:
        return self.by_input.get((node_id, socket), [])

    def _above(self, node_id: str, socket: str, kind: str, stop: str) -> list[str]:
        """The nodes of type ``kind`` that feed an input, not looking past nodes of type ``stop``; muted ones left out."""
        out, seen, todo = [], set(), [e["from"] for e in self.incoming(node_id, socket)]
        while todo:
            k = todo.pop()
            n = self.g.nodes[k]
            if k in seen or n["type"] == stop:
                continue
            seen.add(k)
            if n["type"] == kind and not n.get("flags", {}).get("bypass"):
                out.append(k)
            todo += [e["from"] for s in self.g.type_of(k).inputs for e in self.incoming(k, s.name)]
        return out

    def key(self, node_id: str) -> str:
        keys = self.keys
        if node_id not in keys:
            n = self.g.nodes[node_id]
            ups = [[s.name, [[self.key(e["from"]), e["out"]] for e in self.incoming(node_id, s.name)]]
                   for s in self.g.type_of(node_id).inputs]
            bypass = bool(n.get("flags", {}).get("bypass"))
            t = self.g.type_of(node_id)
            # simulations, and nodes whose own data holds keys (Field Edit ops): one value per frame
            frame = self.frame if t.time_dependent or (t.timed is not None and t.timed(n["params"])) else None
            extra = KEY_EXTRA.get(t.name)
            blob = json.dumps([n["type"], n.get("version", 1), node_id, self.params_of(node_id), ups, bypass, frame,
                               *(() if extra is None else (extra(self, node_id),)),
                               *scene_view.key_part(t.name, t.category, self.g.data, self.g.nodes[node_id].get("params"))], sort_keys=True)
            keys[node_id] = hashlib.sha1(blob.encode()).hexdigest()
        return keys[node_id]

    def params_of(self, node_id: str) -> dict:
        """Parameters at this run's frame (keyframes and expressions applied); the key hashes these, so an
        animated node recooks only when its values actually change."""
        if node_id not in self.params:
            self.params[node_id] = self.g.params_at(node_id, self.frame, self.fps, self.it)
        return self.params[node_id]

    def value(self, node_id: str) -> dict:
        if node_id in self.values:
            return self.values[node_id]
        t, k = self.g.type_of(node_id), self.key(node_id)
        if k in self.cache:
            self.res.reused.append(node_id)
            out = self.cache[k]
            for s in t.inputs:  # keep upstream keys alive in the pruned cache
                for e in self.incoming(node_id, s.name):
                    self.key(e["from"])
        else:
            start, outer = time.perf_counter(), self._inner
            self._inner = 0.0
            try:
                out = self.cook_one(node_id, self.value)
            finally:  # its own time: the upstream cooks it pulled in are taken off
                took = time.perf_counter() - start
                self.secs[node_id] = max(0.0, took - self._inner)
                self._inner = outer + took
            self.res.cooked.append(node_id)
        self.values[node_id] = out
        return out

    def cook_one(self, node_id: str, value_of: Callable[[str], dict]) -> dict:
        """Run one node's cook on its inputs, read from upstream with ``value_of(node)``. Shared by this serial
        walk and the parallel evaluator (core/evaluator.py), so both cook a node the same way."""
        t = self.g.type_of(node_id)
        run_cook = RUN_COOKS.get(t.name)
        if run_cook is not None and not self.g.nodes[node_id].get("flags", {}).get("bypass"):
            try:  # a zone end runs its zone; a baked Bake reads its files (core/zones.py)
                return run_cook(self, node_id, value_of)
            except GeometryError as e:
                raise GraphError(f"node {node_id!r}: {e}") from None
        inputs: dict[str, Any] = {}
        for s in t.inputs:
            if s.type in RELATION_TYPES:
                continue
            got = [value_of(e["from"])[e["out"]] for e in self.incoming(node_id, s.name)]
            got += self.given.get((node_id, s.name), [])
            if s.type == "geometry" and t.name not in instances.TAKES:
                got = [instances.real(v) for v in got]
            inputs[s.name] = got if s.multi else (got[0] if got else None)
        p = {n: (tuple(v) if isinstance(v, list) else v) for n, v in self.params_of(node_id).items()}
        try:
            if self.g.nodes[node_id].get("flags", {}).get("bypass"):
                return _bypassed(t, inputs)
            data = self.g.data
            return t.cook(Ctx(node_id, self.frame, self.fps, self.dt, self.it, data.get("view"), bool(data.get("final")), self.g.nodes[node_id].get("anim") or {},
                              lambda inp, kind, stop: self._above(node_id, inp, kind, stop)), inputs, p)
        except GeometryError as e:  # an attribute or group a node needs is missing, etc.
            raise GraphError(f"node {node_id!r}: {e}") from None


class _Shared(dict):
    """Keys or parameters of a zone pass: a node outside the zone's own nodes answers from the parent run."""

    def __init__(self, parent: dict, own, ask: Callable[[str], Any]):
        super().__init__()
        self._own, self._ask = own, ask

    def __contains__(self, k) -> bool:
        return k not in self._own or dict.__contains__(self, k)

    def __getitem__(self, k):
        if k in self._own:
            return dict.__getitem__(self, k)
        return self._ask(k)

    def get(self, k, default=None):
        return self[k] if k in self else default


def deps(run: _Run, node_id: str) -> list[str]:
    """The nodes a cook of ``node_id`` reads in this run: its wired inputs, or what a zone end or a baked Bake
    reads instead (core/zones.py). A bypassed node reads its inputs."""
    t = run.g.type_of(node_id)
    hook = RUN_DEPS.get(t.name)
    if hook is not None and not run.g.nodes[node_id].get("flags", {}).get("bypass"):
        return hook(run, node_id)
    return [e["from"] for s in t.inputs if s.type not in RELATION_TYPES for e in run.incoming(node_id, s.name)]


def _bypassed(t: NodeType, inputs: dict) -> dict:
    """A bypassed node's outputs: each output takes the first input of the same type, or an empty value."""
    from .geometry import Geometry

    out = {}
    for o in t.outputs:
        val = None
        for s in t.inputs:
            if s.type == o.type and s.name in inputs:
                got = inputs[s.name]
                if s.multi:
                    got = (Bundle.merge(got) if o.type == "objects" else Geometry.merge(got)) if got else None
                if got is not None:
                    val = got
                    break
        if val is None:
            val = Bundle() if o.type == "objects" else Geometry() if o.type == "geometry" else None
        out[o.name] = val
    return out


def _topo(nodes: list[str], ups: dict[str, list[str]]) -> list[str]:
    """Nodes with every input before the node (data wires have no loops)."""
    order, state = [], {}
    for root in nodes:
        stack = [(root, False)]
        while stack:
            k, done = stack.pop()
            if done:
                state[k] = 2
                order.append(k)
                continue
            if state.get(k):
                continue
            state[k] = 1
            stack.append((k, True))
            stack += [(u, False) for u in ups.get(k, []) if not state.get(u)]
    return order


def _split_ref(ref: str, g: Graph) -> tuple[str, str]:
    """``"box1.position.z"`` -> ("box1", "position.z"); node ids may hold dots, so try the longest node first."""
    if not isinstance(ref, str) or "." not in ref:
        raise GraphError(f'ch("{ref}"): name a node and a parameter, like ch("box1.density")')
    parts = ref.split(".")
    for i in range(len(parts) - 1, 0, -1):
        node = ".".join(parts[:i])
        if node in g.nodes:
            own = node + "::own"  # an attached shape in the graph of a picture: its settings are on the step under it (core/attach.py)
            return own if own in g.nodes else node, ".".join(parts[i:])
    raise GraphError(f'ch("{ref}"): no node {parts[0]!r}; nodes are {sorted(g.nodes)}')


def _same(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in ("from", "out", "to", "in"))


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


# ---------------------------------------------------------------------------------------------
# scenes without a graph (presets, old files)
# ---------------------------------------------------------------------------------------------
def graph_from_scene(scene: Scene) -> dict:
    """The simplest graph that cooks to this scene: one source node per object, a solver per kind."""
    g = Graph(empty())
    taken = set(scene.object_names())

    def free(base: str) -> str:
        name, n = base, 1
        while name in taken or name in g.nodes:
            name, n = f"{base}{n}", n + 1
        return name

    for b in scene.rigid_boxes:
        g.add_node("rigid_box", b.name, {"position": b.position, "half_extents": b.half_extents,
                                         "density": b.density, "velocity": b.velocity,
                                         "sound_material": b.sound_material, "rotation": b.rotation, **_motion_params(b)}, [0.0, 0.0])
    graph_breakables = [b for b in scene.breakables if b.shape == "box"]
    for b in graph_breakables:
        g.add_node("breakable", b.name, breakable_params(b), [0.0, 0.0])
    for f in scene.fluids:
        g.add_node("fluid_block", f.name, {"lo": f.lo, "hi": f.hi, "spacing": f.spacing, "density": f.density,
                                           "viscosity": f.viscosity, "velocity": f.velocity}, [0.0, 0.0])
    for d in scene.gas_domains:
        sides = next((k for k, v in _SIDES.items() if set(v) == set(d.closed)), "ground")
        nid = g.add_node("gas_domain", d.name, {**{f: getattr(d, f) for f in P.SPECS["gas_domain"]}, "sides": sides},
                         [0.0, 0.0])
        if d.engine == "warp":  # a scene from before format 11 keeps its engine: the version 2 node (Warp)
            keep = node_type("gas_domain", 2).defaults
            n = g.nodes[nid]
            n["version"], n["params"] = 2, {k: v for k, v in n["params"].items() if k in keep}
    for src in scene.gas_sources:
        g.add_node("gas_source", src.name, {f: getattr(src, f) for f in P.SPECS["gas_source"]}, [0.0, 0.0])
    for d in getattr(scene, "mpm_domains", []):
        g.add_node("mpm_domain", d.name, {f: getattr(d, f) for f in P.SPECS["mpm_domain"]}, [0.0, 0.0])
    for b in getattr(scene, "mpm_bodies", []):
        vals = {f: getattr(b, f) for f in P.SPECS["mpm_body"]}
        if b.material == "snow":  # the first snow (Stomakhin 2013) lives on in MPM Body version 1
            nid = g.add_node("mpm_body", b.name, {**vals, "material": "sand"}, [0.0, 0.0])
            g.nodes[nid]["version"] = 1
            g.nodes[nid]["params"]["material"] = "snow"
        else:
            g.add_node("mpm_body", b.name, vals, [0.0, 0.0])
    for b in getattr(scene, "liquid_bodies", []):
        g.add_node("liquid_body", b.name, {f: getattr(b, f) for f in P.SPECS["liquid_body"]}, [0.0, 0.0])
        if b.anim:
            g.nodes[b.name]["anim"] = copy.deepcopy(b.anim)
    for w in getattr(scene, "weathers", []):
        g.add_node("weather", w.name, {f: getattr(w, f) for f in P.SPECS["weather"]}, [0.0, 0.0])
    for f in getattr(scene, "forces", []):
        g.add_node("force", f.name, {k: getattr(f, k) for k in P.SPECS["force"]}, [0.0, 0.0])
        if f.anim:
            g.nodes[f.name]["anim"] = copy.deepcopy(f.anim)
    tank = g.add_node("tank", free("tank"), {"lo": scene.tank.lo, "hi": scene.tank.hi}, [0.0, 0.0]) if scene.tank else None
    gas = (*scene.gas_domains, *scene.gas_sources)
    mpm = (*getattr(scene, "mpm_domains", []), *getattr(scene, "mpm_bodies", []))
    liquid = tuple(getattr(scene, "liquid_bodies", []))
    weather = tuple(getattr(scene, "weathers", []))
    forces = tuple(getattr(scene, "forces", []))
    kinds = [k for k, objs in (("rigid", [*scene.rigid_boxes, *graph_breakables]), ("fluid", scene.fluids), ("gas", gas),
                               ("mpm", mpm), ("liquid", liquid), ("weather", weather), ("force", forces))
             if objs or any(k in (r["source"], r["target"]) for r in scene.coupling)]
    solver = {k: g.add_node(f"{k}_solver", free(f"{k}_solver"), pos=[0.0, 0.0]) for k in kinds}
    # fresh source nodes into their solver: valid by construction, so skip connect()'s checks,
    # which scan every wire and made building a 10k-object graph quadratic
    for objs, k in (([*scene.rigid_boxes, *graph_breakables], "rigid"), (scene.fluids, "fluid"), (gas, "gas"),
                    (mpm, "mpm"), (liquid, "liquid"), (weather, "weather"), (forces, "force")):
        g.links.extend({"from": o.name, "out": "objects", "to": solver[k], "in": "objects"} for o in objs)
    if kinds:
        out = g.add_node("output", free("output"), pos=[0.0, 0.0])
        for k in kinds:
            if tank and k not in ("gas", "weather", "force"):
                g.connect(tank, "objects", solver[k], "objects")
            g.connect(solver[k], "state", out, "solvers")
    for r in scene.coupling:
        if r["source"] in solver and r["target"] in solver:
            g.connect(solver[r["source"]], "coupled out", solver[r["target"]], "coupled in", r["mode"])
    auto_layout(g)
    old = {"collider:tank": tank, "output": "output", **{f"solver:{k}": v for k, v in solver.items()}}
    for k, v in scene.node_layout.items():  # layouts saved before the graph existed
        k = old.get(k) or (k[4:] if k.startswith("obj:") else k)
        if k in g.nodes:
            g.nodes[k]["pos"] = [float(v[0]), float(v[1])]
    return g.data


def auto_layout(g: Graph) -> None:
    """Columns by depth: sources on the left, each node level with what feeds it, the Output on the right."""
    links = g._data_links()
    depth: dict[str, int] = {}
    into: dict[str, list[dict]] = {}
    for e in links:  # index once (scanning every wire per node was quadratic)
        into.setdefault(e["to"], []).append(e)

    def d(k: str) -> int:
        if k not in depth:
            depth[k] = 1 + max((d(e["from"]) for e in into.get(k, ())), default=-1)
        return depth[k]

    cols: dict[int, list[str]] = {}
    for k in g.nodes:
        cols.setdefault(d(k), []).append(k)
    y_of: dict[str, float] = {}
    for c in sorted(cols):
        last, last_solver = None, False
        for k in cols[c]:
            # the gap below a node fits the taller of the two (solvers have more sockets)
            gap = 110.0 if g.type_of(k).category == "solver" or last_solver else 62.0
            last_solver = g.type_of(k).category == "solver"
            ups = [y_of[e["from"]] for e in into.get(k, ()) if g.type_of(e["from"]).name != "tank"]
            y = sum(ups) / len(ups) if ups else (0.0 if last is None else last + gap)
            if last is not None and y - last < gap:
                y = last + gap
            y_of[k] = last = y
            g.nodes[k]["pos"] = [c * 260.0, y]


from . import geo_nodes  # noqa: E402,F401  (registers the geometry node types)

from ..hair import nodes as _hair_nodes  # noqa: E402,F401  (registers the hair node types)
from ..hair import feather_nodes as _feather_nodes  # noqa: E402,F401  (registers the feather node types)
from . import field_nodes  # noqa: E402,F401  (registers the field modeling node types)
from . import zones  # noqa: E402,F401  (registers the zone node types and Bake: node networks N4)
from . import gas_nodes  # noqa: E402,F401  (gas microsolver nodes: node networks N5)
from . import particle_nodes  # noqa: E402,F401  (forces and particle operators: node networks N5)
from . import brick_nodes  # noqa: E402,F401  (registers Field Views and Field Quad Remesh: from brick stores)
from . import sculpt_nodes  # noqa: E402,F401  (registers Character Body and Sculpt Layer)
from . import deform_nodes  # noqa: E402,F401  (registers the deform nodes)
from . import placing_nodes  # noqa: E402,F401  (registers reference pictures and hanging cables: docs/PLACING.md)
from . import nurbs_nodes  # noqa: E402,F401  (registers Field NURBS Surface)
from . import curve_nodes  # noqa: E402,F401  (registers Field Spline and Field Curve Deform)
from . import weld_nodes  # noqa: E402,F401  (registers Field Weld Bead and Field Spot Weld)
from . import retopo_nodes  # noqa: E402,F401  (registers Field Retopo)
from . import import_nodes  # noqa: E402,F401  (registers Field Import: textured props as fields)
from . import file_nodes  # noqa: E402,F401  (registers File Geometry: moving meshes and caches from other tools)
from . import paint_nodes  # noqa: E402,F401  (registers Field Paint: layer stacks on surface tiles)
from . import paint_layer_nodes  # noqa: E402,F401  (registers paint layers, masks and textures as nodes)
from . import scan_skin_nodes  # noqa: E402,F401  (registers Scan Skin Import + Skin Adjust: scanned skin as editable maps)
from . import terrain_nodes  # noqa: E402,F401  (registers the terrain generator nodes: docs/TERRAIN.md)
from . import follow_nodes  # noqa: E402,F401  (registers Follow Camera)
from . import rock_nodes  # noqa: E402,F401  (registers the rock nodes: docs/ROCKS.md)
from . import scatter_nodes  # noqa: E402,F401  (registers scatter, your own maps and trails: docs/PLANTS.md)
from . import plant_nodes  # noqa: E402,F401  (registers plants, climate and signs of life: docs/PLANTS.md)
from . import village_nodes  # noqa: E402,F401  (registers villages, buildings, their parts and ruins: docs/VILLAGES.md)
from . import point_nodes  # noqa: E402,F401  (registers the point code nodes and v2 of the particle nodes: docs/EFFECTS.md)
from . import value_nodes  # noqa: E402,F401  (registers the value nodes: docs/VALUES.md)
from . import value_geo_nodes  # noqa: E402,F401  (registers the nodes that put values on geometry)
from . import code_node  # noqa: E402,F401  (registers code as a value: docs/VALUES.md)
from . import look_nodes  # noqa: E402,F401  (registers the material nodes)
from . import room_nodes  # noqa: E402,F401  (registers Window Room)
from . import anime_nodes  # noqa: E402,F401  (registers the drawn-film nodes: docs/CAMERAS.md)
from . import copy_nodes  # noqa: E402,F401  (registers copies on points: docs/VALUES.md)
from . import copy_more_nodes  # noqa: E402,F401  (registers arrays, copies on faces and edges, varied copies: docs/PLANTS.md)
from . import lookup_nodes  # noqa: E402,F401  (registers the nodes that look at other geometry)
from . import volume_nodes  # noqa: E402,F401  (registers the volume nodes: docs/VALUES.md)
from . import scene_nodes  # noqa: E402,F401  (registers the camera, bone, sound and file nodes: docs/VALUES.md)
from ..camera import nodes as _camera_nodes  # noqa: E402,F401  (registers the camera nodes: docs/CAMERAS.md)
from ..character import skin_nodes as _skin_nodes  # noqa: E402,F401  (registers the skin nodes: docs/characters/SKIN.md)
from . import text_nodes  # noqa: E402,F401  (registers the text nodes: docs/VALUES.md)
from . import function_nodes  # noqa: E402,F401  (registers functions, lists and bundles: docs/VALUES.md)
from . import path_nodes  # noqa: E402,F401  (registers the curve nodes: docs/EFFECTS.md)
from . import flock_nodes  # noqa: E402,F401  (registers Flock (Boids) and Boids Fight: docs/EFFECTS.md)
from . import strand_nodes  # noqa: E402,F401  (registers the nodes that shape hair, grass and vines: docs/PLANTS.md)
from . import shape_nodes  # noqa: E402,F401  (registers the nodes for shapes, curves and edges: docs/VALUES.md)
from . import effect_nodes  # noqa: E402,F401  (registers the energy effect nodes: docs/EFFECTS.md)
from . import hit_nodes  # noqa: E402,F401  (registers Hits and Burst from Hits: docs/DESTRUCTION.md)
from . import move_nodes  # noqa: E402,F401  (registers Move, from here to there: docs/MOVE.md)
from . import model_nodes  # noqa: E402,F401  (registers the Library's ready-made models: docs/LIBRARY.md)
from . import window_nodes  # noqa: E402,F401  (registers the windows: docs/WINDOWS.md)
from ..rig import nodes as _rig_nodes  # noqa: E402,F401  (registers the Rig and Pose node types)
from ..vehicle import nodes as _vehicle_nodes  # noqa: E402,F401  (registers Vehicle and Drive: docs/VEHICLES.md)
