# SPDX-License-Identifier: GPL-3.0-or-later
"""Effect nodes (docs/EFFECTS.md): Black Hole, Star Sky, Portal, Energy Surface, Glow, Gas Glow and Effect Output. Their
results are ordinary geometry that ``core/effects.py`` reads, so any geometry node works on them."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from . import effects as E
from .geometry import Geometry, GeometryError
from .nodegraph import OBJ_IN, OBJ_OUT, GraphError, Socket, node
from .params import ParamSpec

GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")


def _place(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


def _dir(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "", -1.0e6, 1.0e6, -1.0, 1.0, 0.01, 3, vector=True, help=help)


def _colour(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, vector=True, help=help)


_SEED = ParamSpec("Seed", "", 0, 4095, 0, 100, 1, 0, integer=True, help="Another pattern")


def need(inputs, ctx, name: str = "geometry") -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return g


def ring_geometry(settings: dict, *rings) -> Geometry:
    """One effect made of closed rings, a prim each."""
    P = np.concatenate(rings)
    n = len(rings[0])
    g = Geometry.from_polys(P, np.arange(len(P)).reshape(-1, n))
    E.tag(g, settings)
    return g


@node("black_hole", "Black Hole", "effects", "geometry", outputs=[GEO_OUT],
      params={"position": _place("Position", "Its centre"),
              "radius": ParamSpec("Size", "m", 1e-6, 1e9, 0.1, 5.0, 0.01, 3,
                                  help="Radius of the horizon. The dark shadow you see is 2.6 times as large"),
              "axis": _dir("Disk Axis", "The direction the disk turns about"),
              "disk": ParamSpec("Disk", toggle=True, help="The ring of glowing gas round it"),
              "inner": ParamSpec("Disk Inner Edge", "", 1.5, 100.0, 1.5, 10.0, 0.1, 2,
                                 help="In horizon radii (3: the closest gas can circle)"),
              "outer": ParamSpec("Disk Outer Edge", "", 2.0, 1000.0, 4.0, 30.0, 0.1, 2, help="In horizon radii"),
              "thickness": ParamSpec("Disk Thickness", "", 0.001, 1.0, 0.005, 0.2, 0.005, 3,
                                     help="Half its height over the distance from the hole"),
              "brightness": ParamSpec("Brightness", "", 0.0, 1e6, 0.0, 30.0, 0.1, 2, help="Light of the disk at its inner edge"),
              "opacity": ParamSpec("Opacity", "", 0.0, 100.0, 0.0, 5.0, 0.05, 2,
                                   help="How much the disk hides of what is behind it"),
              "temperature": ParamSpec("Temperature", "K", 500.0, 50_000.0, 1500.0, 12_000.0, 50.0, 0,
                                       help="At the inner edge: red below 2000, orange at 3500, white at 6500, blue above"),
              "tint": _colour("Tint", "Colours the disk's light (white: as hot gas glows)"),
              "streaks": ParamSpec("Streaks", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="0: an even disk, 1: broken up by dark lanes"),
              "detail": ParamSpec("Streak Detail", "", 0.1, 10.0, 0.3, 3.0, 0.05, 2, help="How fine the streaks are"),
              "speed": ParamSpec("Spin Speed", "turns/s", -100.0, 100.0, -1.0, 1.0, 0.01, 3,
                                 help="How fast the inner edge goes round; further out it is slower, as orbits are"),
              "shift": ParamSpec("Doppler Shift", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                                 help="The side that comes towards you is brighter and bluer, as in nature (films often "
                                      "leave it out: 0)"),
              "reach": ParamSpec("Lensing Radius", "", 8.0, 1000.0, 20.0, 200.0, 1.0, 0,
                                 help="In horizon radii: beyond it light goes straight"),
              "seed": _SEED},
      defaults={"position": (0.0, 0.0, 2.0), "radius": 0.5, "axis": (0.25, 0.0, 1.0), "disk": True, "inner": 3.0,
                "outer": 13.0, "thickness": 0.03, "brightness": 8.0, "opacity": 1.0, "temperature": 4500.0,
                "tint": (1.0, 1.0, 1.0), "streaks": 0.75, "detail": 1.0, "speed": 0.05, "shift": 0.0, "reach": 100.0, "seed": 0},
      time_dependent=True, summary="A black hole {radius} wide[ with a glowing disk|disk]")  # fmt: skip
def _black_hole(ctx, inputs, p):
    """A black hole that bends the light of everything round and behind it, with a disk of glowing gas. Rendered and
    final renders draw it; other views show its horizon and disk as rings. One a scene."""
    if p["disk"] and not p["inner"] < p["outer"]:
        raise GraphError(f"node {ctx.node_id!r}: the disk's outer edge must be past its inner edge")
    d = {"kind": "black_hole", "turn": round(float(p["speed"]) * ctx.time, 6), "tint": [float(c) for c in p["tint"]],
         "disk": bool(p["disk"]), "seed": int(p["seed"])}
    d.update({k: float(p[k]) for k in ("inner", "outer", "thickness", "brightness", "opacity", "temperature", "streaks",
                                       "detail", "shift", "reach")})
    return {"geometry": ring_geometry(d, E.ring(p["position"], _some(p["axis"], ctx), float(p["radius"])))}


def _some(v, ctx):
    if not float(np.linalg.norm(v)) > 1e-9:
        raise GraphError(f"node {ctx.node_id!r}: the direction can't be zero")
    return v


@node("star_sky", "Star Sky", "effects", "geometry", outputs=[GEO_OUT],
      params={"density": ParamSpec("Density", "", 0.0, 100.0, 0.0, 5.0, 0.05, 2, help="1: about as many as a dark night shows"),
              "brightness": ParamSpec("Brightness", "", 0.0, 1e4, 0.0, 10.0, 0.05, 2, help="Light of the stars"),
              "size": ParamSpec("Size", "°", 0.001, 5.0, 0.01, 0.3, 0.005, 3, help="A star's radius in the sky"),
              "band": ParamSpec("Milky Way", "", 0.0, 10.0, 0.0, 2.0, 0.05, 2, help="The bright band across the sky"),
              "colour": ParamSpec("Star Colors", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="0: all white, 1: blue to orange"),
              "seed": _SEED},
      defaults={"density": 1.0, "brightness": 1.0, "size": 0.05, "band": 0.5, "colour": 0.6, "seed": 0},
      summary="Stars behind everything")  # fmt: skip
def _star_sky(ctx, inputs, p):
    """Stars behind the whole scene, added to the Look's sky. The camera, mirrors and glass see them, and a black hole
    bends them. They give no light."""
    d = {"kind": "stars", "seed": int(p["seed"])}
    d.update({k: float(p[k]) for k in ("density", "brightness", "size", "band", "colour")})
    return {"geometry": ring_geometry(d, E.ring((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, n=3))}


@node("portal", "Portal", "effects", "geometry",
      outputs=[GEO_OUT, Socket("edge", "geometry"), Socket("surface", "geometry")],
      params={"position": _place("Position", "The centre of the opening"),
              "direction": _dir("Facing Direction", "Which way the opening looks"),
              "size": ParamSpec("Radius", "m", 1e-6, 1e6, 0.1, 3.0, 0.01, 3, help="Radius of the opening"),
              "to_position": _place("Target Position", "The centre of the opening at the other place"),
              "to_direction": _dir("Target Direction", "Which way the opening looks there: you see what is in front of it"),
              "to_size": ParamSpec("Target Radius", "m", 0.0, 1e6, 0.0, 3.0, 0.01, 3,
                                   help="Another radius there makes that place look smaller or larger (0: the same)"),
              "turn": ParamSpec("Rotation", "°", -3600.0, 3600.0, -180.0, 180.0, 1.0, 1, help="Turns the view inside the opening"),
              "both_ways": ParamSpec("Two-Sided", toggle=True, help="The other place has an opening back to this one")},
      defaults={"position": (0.0, 0.0, 1.0), "direction": (0.0, -1.0, 0.0), "size": 0.9, "to_position": (10.0, 0.0, 1.0),
                "to_direction": (0.0, -1.0, 0.0), "to_size": 0.0, "turn": 0.0, "both_ways": False},
      summary="An opening {size} wide at {position:pos} that shows {to_position:pos}")  # fmt: skip
def _portal(ctx, inputs, p):
    """A round opening that shows another place in the scene, with real depth: look or move past it and the view in it
    shifts as through a window. Light passes too. It has no look of its own: wire Edge (a closed curve round it) or Surface
    (a disc just in front of it) into Glow, Energy Surface or any other nodes to put something on it, or leave it bare."""
    r = float(p["size"])
    a, b = _some(p["direction"], ctx), _some(p["to_direction"], ctx)
    here = E.ring(p["position"], a, r)
    # (the two openings are one doorway: a turn to the right here is one to the left there)
    there = E.ring(p["to_position"], b, float(p["to_size"]) or r, turn=float(p["turn"]))
    d = {"kind": "portal", "id": ctx.node_id, "both_ways": bool(p["both_ways"])}
    g = ring_geometry({**d, "end": 0}, here)
    out = Geometry.merge([g, ring_geometry({**d, "end": 1}, there)])
    edge = Geometry.from_polys(np.concatenate([here, here[:1]]), [list(range(len(here) + 1))], closed=False)
    n = np.asarray(a, float) / np.linalg.norm(a)
    front = 0.002 * r * n
    return {"geometry": out, "edge": edge, "surface": disc(here + front)}


def disc(rim: np.ndarray, rings: int = 16) -> Geometry:
    """A disc of quads inside a ring, fine enough for a pattern's brightness to vary across it."""
    c, n = rim.mean(0), len(rim)
    t = np.linspace(1.0, 0.0, rings, endpoint=False)
    P = np.concatenate([(c + (rim - c) * t[:, None, None]).reshape(-1, 3), c[None]])
    i = np.arange(n)
    j = (i + 1) % n
    quads = [np.stack([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i], 1) for k in range(rings - 1)]
    g = Geometry.from_polys(P, np.concatenate(quads))
    g.add_prims(np.stack([(rings - 1) * n + i, (rings - 1) * n + j, np.full(n, rings * n)], 1))
    return g


_PATTERNS = ("even", "plasma", "cells", "hexagons")


@node("energy_surface", "Energy Surface", "effects", "geometry", inputs=[GEO_IN, Socket("hits", "geometry")], outputs=[GEO_OUT],
      params={"colour": _colour("Color", "The colour of its light"),
              "colour2": _colour("Second Color", "Where the pattern is brightest"),
              "brightness": ParamSpec("Brightness", "", 0.0, 1e6, 0.0, 10.0, 0.05, 2, help="How much light it gives"),
              "opacity": ParamSpec("Opacity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                                   help="How much it hides what is behind it, where it is brightest"),
              "pattern": ParamSpec("Pattern", choices=_PATTERNS, help="plasma: threads, cells: a cracked net, hexagons: panels"),
              "scale": ParamSpec("Pattern Size", "m", 1e-6, 1e6, 0.01, 2.0, 0.01, 3, help="Size of the pattern"),
              "amount": ParamSpec("Pattern Amount", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="0: an even glow, 1: only the pattern"),
              "sharpness": ParamSpec("Sharpness", "", 0.1, 100.0, 0.5, 12.0, 0.1, 1, help="Higher: thinner threads and edges"),
              "flow": ParamSpec("Flow", "m/s", -1e5, 1e5, -2.0, 2.0, 0.01, 3, vector=True, help="How fast the pattern moves"),
              "change": ParamSpec("Animation Speed", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="How fast the pattern turns into another"),
              "rim": ParamSpec("Rim", "", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="How much brighter it is seen edge on"),
              "rim_width": ParamSpec("Rim Sharpness", "", 0.1, 100.0, 0.5, 8.0, 0.1, 1, help="Higher: a thinner rim"),
              "contact": ParamSpec("Contact Glow", "m", 0.0, 1e6, 0.0, 0.5, 0.005, 3,
                                   help="Glows where something is this close behind it (0: off)"),
              "distortion": ParamSpec("Distortion", "°", 0.0, 60.0, 0.0, 10.0, 0.1, 2, help="Shimmers what is seen through it, as hot air does"),
              "lens": ParamSpec("Lens", "°", -60.0, 60.0, -20.0, 20.0, 0.1, 2,
                                help="Bends light smoothly towards the middle of a tube or ball, as gravity does (below 0: away from it)"),
              "tinted": ParamSpec("Use Point Colors", toggle=True,
                                  help="Multiplies both colours by the points' own (Cd), read as light: one sheet of many colours"),
              "seed": _SEED,
              "ring_speed": ParamSpec("Hit Ring Speed", "m/s", 0.0, 1e5, 0.0, 5.0, 0.05, 2,
                                      help="How fast rings spread from the points wired into Hits"),
              "ring_width": ParamSpec("Hit Ring Width", "m", 1e-6, 1e5, 0.005, 0.5, 0.005, 3, help="How wide a ring is"),
              "ring_life": ParamSpec("Hit Ring Life", "s", 1e-3, 1e4, 0.05, 5.0, 0.05, 2, help="A ring fades over this time"),
              "ring_strength": ParamSpec("Hit Ring Brightness", "", 0.0, 1e4, 0.0, 20.0, 0.1, 2, help="Beside the pattern's 1")},
      defaults={"colour": (0.15, 0.45, 1.0), "colour2": (0.7, 0.9, 1.0), "brightness": 0.5, "opacity": 0.0,
                "pattern": "plasma", "scale": 0.5, "amount": 0.9, "sharpness": 4.0, "flow": (0.0, 0.0, 0.1), "change": 0.3,
                "rim": 3.0, "rim_width": 3.0, "contact": 0.0, "distortion": 0.0, "lens": 0.0, "tinted": False, "seed": 0, "ring_speed": 1.5,
                "ring_width": 0.05, "ring_life": 1.0, "ring_strength": 4.0},
      time_dependent=True, summary="A see-through {pattern} glow")  # fmt: skip
def _energy_surface(ctx, inputs, p):
    """Turns faces into a see-through sheet of energy: shields, portals' surfaces, shock waves. Points wired into Hits
    send out rings (their ``age`` in seconds says how far each has come, 0 without one). A point attribute ``energy``
    scales the glow, ``rest`` holds the pattern to a moving surface."""
    g = need(inputs, ctx).copy()
    if not g.count("point"):
        return {"geometry": g}  # nothing yet, such as a window that is still closed
    if not g.prim_closed.any():
        raise GraphError(f"node {ctx.node_id!r}: it needs faces (wire a sphere, a disc or any mesh in)")
    s = max(float(p["scale"]), 1e-9)
    d: dict = {"kind": "energy", "pattern": str(p["pattern"]), "scale": s, "seed": int(p["seed"]),
               "offset": [round(-float(v) * ctx.time, 9) for v in p["flow"]], "change": round(float(p["change"]) * ctx.time, 6),
               "distortion": math.radians(float(p["distortion"])), "lens": math.radians(float(p["lens"]))}
    d.update({k: [float(c) for c in p[k]] for k in ("colour", "colour2")})
    d.update({k: float(p[k]) for k in ("brightness", "opacity", "amount", "sharpness", "rim", "rim_width", "contact")})
    if p["tinted"]:
        d["tinted"] = True
    h = inputs.get("hits")
    if h is not None and h.count("point"):
        age = np.asarray(h.read("point", "age"), float) if h.has_attrib("point", "age") else np.zeros(h.count("point"))
        k = np.flatnonzero((age >= 0.0) & (age < float(p["ring_life"])))
        k = k[np.argsort(age[k], kind="stable")][:MAX_HITS]  # the newest
        fade = (1.0 - age[k] / float(p["ring_life"])) ** 2 * float(p["ring_strength"])
        d["hits"] = [[*(round(float(v), 6) for v in h.P[i]), round(float(age[i]) * float(p["ring_speed"]), 6),
                      float(p["ring_width"]), round(float(f), 6)] for i, f in zip(k, fade, strict=True)]
    E.tag(g, d, g.prim_closed)
    return {"geometry": g}


MAX_HITS = 32


@node("glow_look", "Glow", "effects", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"colour": _colour("Color", "The colour of its light"),
              "strength": ParamSpec("Strength", "", 0.0, 1e7, 0.0, 100.0, 0.5, 2, help="How bright it is (a white wall in daylight: about 1)"),
              "radius": ParamSpec("Thickness", "m", 0.0, 1e6, 0.0, 0.05, 0.001, 4,
                                  help="Radius of each point or curve (0: keep the one it has)"),
              "end_colour": _colour("End Color", "What it turns into as it ages"),
              "life": ParamSpec("Fade Duration", "s", 0.0, 1e5, 0.0, 10.0, 0.05, 2,
                                help="With an age: dims and shrinks to nothing over this time, or over each point's life "
                                     "when it has one (0: never)"),
              "shrink": ParamSpec("Shrink", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="How much of its thickness goes with the fade"),
              "body": _colour("Body Color", "The colour of the thing itself under other lights (black: pure light)"),
              "group": ParamSpec("Group", text=True, max_len=256, help="Which points (empty: all)")},
      defaults={"colour": (1.0, 0.45, 0.12), "strength": 20.0, "radius": 0.005, "end_colour": (1.0, 0.1, 0.02), "life": 0.0,
                "shrink": 0.5, "body": (0.0, 0.0, 0.0), "group": ""},
      summary="Glows {strength}")  # fmt: skip
def _glow_look(ctx, inputs, p):
    """Makes points and curves glow: sparks, embers, beams, wires, a portal's edge. The light falls on what is near. With an
    ``age`` attribute (Particle Source gives one) they turn from Colour to End colour and fade out."""
    g = need(inputs, ctx).copy()
    n = g.count("point")
    try:
        m = g.select("point", str(p["group"]))
    except (KeyError, GeometryError):
        raise GraphError(f"node {ctx.node_id!r}: no point group {p['group']!r}") from None
    u = np.zeros(n)
    if g.has_attrib("point", "age"):
        age = np.asarray(g.read("point", "age"), float)
        if g.has_attrib("point", "life"):
            u = age / np.maximum(np.asarray(g.read("point", "life"), float), 1e-9)
        elif float(p["life"]) > 0.0:
            u = age / float(p["life"])
        u = np.clip(u, 0.0, 1.0)
    c = np.asarray(p["colour"], float) * (1 - u[:, None]) + np.asarray(p["end_colour"], float) * u[:, None]
    fade = (1.0 - u) ** 2
    size = np.array(g.read("point", "pscale"), float) if g.has_attrib("point", "pscale") else np.zeros(n)
    if float(p["radius"]) > 0.0:
        size[m] = float(p["radius"])
    if n and not (size > 0.0).any():
        raise GraphError(f"node {ctx.node_id!r}: the points have no pscale; set a Thickness")
    size[m] *= (1.0 - float(p["shrink"]) * u)[m]
    glow = np.array(g.read("point", "glow"), float) if g.has_attrib("point", "glow") else np.zeros((n, 3))
    glow[m] = (c * (float(p["strength"]) * fade)[:, None])[m]
    cd = np.array(g.read("point", "Cd"), float) if g.has_attrib("point", "Cd") else np.full((n, 3), 0.8)
    cd[m] = np.asarray(p["body"], float)
    for name, a in (("pscale", size), ("glow", glow), ("Cd", cd)):
        g.set_attrib("point", name, a)
    return {"geometry": g}


_GAS_GLOW = {"colour": _colour("Color", "Where there is little of it"),
             "colour2": _colour("Second Color", "Where there is much of it"),
             "strength": ParamSpec("Strength", "", 0.0, 1e7, 0.0, 50.0, 0.1, 2, help="Light given per metre of gas (0: none)")}
_GAS_GLOW_DEFAULTS = {"colour": (0.1, 0.4, 1.0), "colour2": (0.6, 0.85, 1.0), "strength": 5.0}


@node("gas_glow", "Gas Glow", "effects", "geometry", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={**_GAS_GLOW, "source": ParamSpec("Source", choices=("density", "temperature", "flame"),
                                               help="What makes it glow: the smoke, its heat, or its fire")},
      defaults={**_GAS_GLOW_DEFAULTS, "source": "density"},
      summary="Makes the smoke glow by its {source}")  # fmt: skip
def _gas_glow(ctx, inputs, p):
    """Gives simulated smoke and fire a light of any colour, besides the fire's own: magic, energy, a coloured mist. Wire
    a Gas Domain through it. Rendered and final renders show it."""
    b = inputs.get("objects")
    if b is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'objects'")
    if not b.gas_domains:
        raise GraphError(f"node {ctx.node_id!r}: no gas in what is wired in (put it after a Gas Domain)")
    s = glow_settings(p)
    return {"objects": b.map(domain=lambda d: replace(d, glow=s))}


def glow_settings(p) -> dict:
    return {"strength": float(p["strength"]), "source": str(p["source"]), "colour": [float(c) for c in p["colour"]],
            "colour2": [float(c) for c in p["colour2"]]}


@node("gas_node_glow", "Gas Glow (Nodes)", "effects", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={**_GAS_GLOW, "source": ParamSpec("Source", choices=("density", "temperature", "flame", "glow"),
                                               help="Which of the gas's channels makes it glow")},
      defaults={**_GAS_GLOW_DEFAULTS, "source": "density"},
      summary="Makes the gas glow by its {source}")  # fmt: skip
def _gas_node_glow(ctx, inputs, p):
    """Gas Glow for gas built with nodes (Gas Volume): light of any colour that follows one of its channels."""
    from .gas_nodes import has_gas

    g = need(inputs, ctx)
    if not has_gas(g):
        raise GraphError(f"node {ctx.node_id!r}: no gas in the geometry wired in; start one with a Gas Volume node")
    g = g.copy()
    g.set_attrib("detail", "gas_glow", [json.dumps(glow_settings(p), sort_keys=True)], type="string")
    return {"geometry": g}


@node("effect_timing", "Effect Timing", "effects", "geometry", outputs=[GEO_OUT],
      params={"size": ParamSpec("Size", "m", 0.0, 1e6, 0.0, 20.0, 0.05, 2, help="How far it gets"),
              "start": ParamSpec("Start Frame", "", -1e6, 1e6, 0.0, 240.0, 1.0, 1, help="When it goes off"),
              "duration": ParamSpec("Duration", "s", 0.01, 1e5, 0.1, 5.0, 0.05, 2, help="How long it lasts"),
              "strength": ParamSpec("Strength", "", 0.0, 1e4, 0.0, 5.0, 0.05, 2, help="How bright and strong")},
      defaults={"size": 3.0, "start": 10.0, "duration": 0.8, "strength": 1.0},
      summary="{size} from frame {start}, over {duration}")  # fmt: skip
def _effect_timing(ctx, inputs, p):
    """Holds the settings of an effect that happens once. Other nodes read them with expressions: ch("timing.size"). It
    makes nothing itself."""
    return {"geometry": Geometry()}


@node("effect_output", "Effect Output", "effects", "output", inputs=[GEO_IN], outputs=[GEO_OUT],
      summary="Drawn in the view and in renders")  # fmt: skip
def _effect_output(ctx, inputs, p):
    """What is wired in is always drawn, in the viewport and in renders, whatever node is displayed. Use one for each effect
    that belongs in the shot."""
    return {"geometry": need(inputs, ctx)}
