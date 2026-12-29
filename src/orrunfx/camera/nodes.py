# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera nodes (docs/CAMERAS.md). A ``camera`` wire carries a :class:`Chain`: the settings of every node so far at one
frame. ``solve`` turns the chains of a whole shot into a path; cooking a camera node moves nothing by itself, and no
camera node ever changes a simulation."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..core import nodegraph as _G  # noqa: F401  (first: loading it loads the node modules in their right order)
from ..core import value_nodes as VN
from ..core import values as V
from ..core.nodegraph import GraphError, Socket, node
from ..core.params import ParamSpec
from . import optics as O
from .optics import n, pick, words, yes
from .rigs import SHAKES

CAM_IN, CAM_OUT = Socket("camera", "camera"), Socket("camera", "camera")
EASES = ("smooth", "linear", "ease in", "ease out")
RIGS = ("tripod", "dolly", "crane", "steadicam", "car mount", "drone")
MOVES = ("push in", "truck", "pedestal", "pan", "tilt", "roll", "orbit", "rise and look down", "dolly zoom", "zoom", "rack focus", "whip pan")


@dataclass(frozen=True)
class Stage:
    kind: str
    node: str
    p: dict
    track: np.ndarray | None = None  # the curve a dolly runs on


@dataclass(frozen=True)
class Chain:
    stages: tuple[Stage, ...] = ()


def _spot(label, help="") -> ParamSpec:
    return ParamSpec(label, "m", -O.BIG, O.BIG, -10.0, 10.0, 0.05, 3, vector=True, help=help)


def _count(label, lo, hi, soft, help="", zero="") -> ParamSpec:
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help, zero=zero)


def camera_node(name: str, label: str, settings: dict, wired=(), first=False, track=False, summary="", stage: str | None = None):
    """Register a camera node. ``settings``: name -> (spec, default). ``wired``: the numbers a value wire may give."""
    sockets = [] if first else [CAM_IN]
    sockets += [Socket("track", "geometry")] if track else []
    sockets += [Socket(k, "value") for k in wired]

    def register(fn):
        def cook(ctx, inputs, p):
            p = dict(p)
            for k in wired:
                if inputs.get(k) is not None:
                    p[k] = _number(ctx, k, inputs[k], settings[k][0])
            if not first and inputs.get("camera") is None:
                raise GraphError(f"node {ctx.node_id!r}: wire a camera into it (start with Camera Body)")
            line = None
            if track and inputs.get("track") is not None:
                line = _line(ctx, inputs["track"])
            fn(ctx, p)
            return {"camera": Chain((*(() if first else inputs["camera"].stages), Stage(stage or name.removeprefix("camera_"), ctx.node_id, p, line)))}

        cook.__doc__ = fn.__doc__
        node(name, label, "camera", "geometry", inputs=sockets, outputs=[CAM_OUT], params={k: s for k, (s, _d) in settings.items()},
             defaults={k: d for k, (_s, d) in settings.items()}, summary=summary)(cook)
        return fn

    return register


def _number(ctx, name: str, v, spec: ParamSpec):
    try:
        got = V.constant(VN.as_kind(v, "vector" if spec.vector else "number"))
    except V.ValueError_ as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if got is None:
        raise GraphError(f"node {ctx.node_id!r}: {name} takes one value for the whole camera, not one a point")
    out = got if spec.vector else (int(round(got[0])) if spec.integer else float(np.clip(got[0], spec.min, spec.max)))
    try:
        spec.check(name, out)
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return out


def _line(ctx, g) -> np.ndarray:
    """The first curve of a geometry, as its points in order."""
    if not g.count("prim"):
        pts = np.asarray(g.P, float)
    else:
        pts = np.asarray(g.P, float)[g.vertex_point[g.prim_start[0] : g.prim_start[1]]]
        if g.prim_closed[0]:
            pts = np.vstack([pts, pts[:1]])
    if len(pts) < 2:
        raise GraphError(f"node {ctx.node_id!r}: the track needs a curve with two points or more")
    return pts


def _lens_check(ctx, p: dict) -> None:
    try:
        O.check({k: v for k, v in p.items() if k in O.SPECS})
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@camera_node("camera_body", "Camera Body", {
    "position": (_spot("Location", "Where it stands"), (0.0, -6.0, 1.6)),
    "aim": (pick("Aim", ("at a point", "by angles")), "at a point"),
    "target": (_spot("Target"), (0.0, 0.0, 1.0)),
    "angles": (ParamSpec("Rotation", "°", -O.BIG, O.BIG, -180.0, 180.0, 1.0, 2, vector=True, help="Pan, tilt up, roll; pan 0 looks along +Y"), (0.0, 0.0, 0.0)),
    "roll": (n("Roll", "°", soft=(-45.0, 45.0), step=0.5, dec=2, help="Leans the horizon"), 0.0),
    **O.BODY}, wired=("position", "target", "roll", "exposure"), first=True, summary="At {position}, {sensor}")  # fmt: skip
def _body(ctx, p):
    """A camera: where it stands, what it looks at, its sensor and its shutter. Wire it into Lens, Focus, Rig, Operator and
    Shake in any order, and end in a Camera node. With every setting as it starts it renders like a plain camera."""
    _lens_check(ctx, p)


@camera_node("camera_lens", "Camera Lens", O.LENS, wired=("focal", "angle", "k1", "squeeze"), summary="{focal} mm[, squeezed {squeeze}|squeeze]")
def _lens(ctx, p):
    """The lens: its length and its character. Distortion, dark corners, coloured edges and focus breathing are what make a
    picture look shot and not computed; a little of each goes far."""
    _lens_check(ctx, p)
    if p["kind"] == "custom" and not p["code"].strip():
        raise GraphError(f"node {ctx.node_id!r}: Projection Custom needs its Camera code")


@camera_node("camera_focus", "Depth of Field", {
    **O.FOCUS, "fstop": (O.FOCUS["fstop"][0], 2.8),
    "on": (pick("Focus Mode", ("distance", "object", "point")), "distance"),
    "object": (words("Focus Object", "Stays sharp on it as it moves; name/joint picks a joint, e.g. hero/head"), ""),
    "point": (_spot("Focus Point", "Ctrl+Alt+click in the view through the camera sets it"), (0.0, 0.0, 1.0)),
    "nearer": (n("Focus Offset", "m", soft=(-1.0, 1.0), step=0.01, help="Focuses this much in front of it: the eye, not the ear"), 0.0),
    "pull": (yes("Rack Focus", "Goes over to a second focus during the shot"), False),
    "to_on": (pick("Rack Focus Mode", ("distance", "object", "point")), "object"),
    "to_distance": (n("To Distance", "m", 0.0, O.BIG, (0.1, 100.0), 0.05), 5.0),
    "to_object": (words("To Object"), ""),
    "to_point": (_spot("To Point"), (0.0, 0.0, 1.0)),
    "start": (n("Rack Start", "frame", soft=(0.0, 240.0), step=1.0, dec=1), 24.0),
    "length": (n("Rack Duration", "frames", 0.0, O.BIG, (0.0, 96.0), 1.0, 1), 18.0),
    "ease": (pick("Rack Interpolation", EASES), "smooth"),
    "delay": (n("Focus Delay", "s", 0.0, 10.0, (0.0, 0.5), 0.01, 2, "A person needs a moment to catch up with something that moves"), 0.0),
}, wired=("fstop", "focus", "point", "to_point", "nearer"), summary="f/{fstop} on {on}[ {object}|object]")  # fmt: skip
def _focus(ctx, p):
    """What is sharp, how fast the rest blurs and what the blur looks like. Locks onto an object or a joint of a character,
    or pulls from one to another."""
    _lens_check(ctx, p)
    for on, name in (("on", "object"), ("to_on", "to_object")):
        if p[on] == "object" and not p[name].strip() and (on == "on" or p["pull"]):
            raise GraphError(f"node {ctx.node_id!r}: name the object to focus on")


@camera_node("camera_rig", "Camera Rig", {
    "rig": (pick("Rig", RIGS), "steadicam"),
    "follow": (words("Follow", "Moves along with this object; name/joint picks a joint"), ""),
    "turn": (yes("Follow Rotation", "Goes round as the object's path turns, as a car mount does"), False),
    "offset": (_spot("Offset", "Added to where the camera stands; key it to move the camera by hand"), (0.0, 0.0, 0.0)),
    "along": (n("Track Position", "", 0.0, 1.0, (0.0, 1.0), 0.01, 4, "0 is the track's start, 1 its end; key it to roll the dolly"), 0.0),
    "look_ahead": (yes("Look Ahead", "Faces where the dolly goes in place of the point it looks at"), False),
    "arm": (n("Arm Length", "m", 0.0, 1000.0, (0.0, 10.0), 0.1, 2, "Crane"), 4.0),
    "swing": (n("Arm Swing", "°", soft=(-180.0, 180.0), step=1.0, dec=1, help="Crane"), 0.0),
    "lift": (n("Arm Lift", "°", -90.0, 90.0, (-45.0, 80.0), 1.0, 1, "Crane"), 20.0),
    "weight": (n("Weight", "s", 0.0, 30.0, (0.0, 3.0), 0.05, 2, "How long it takes to catch up: a heavy rig starts late and stops late. Used when Rig's own weight is off"), 0.0),
    "damping": (n("Damping", "", 0.05, 1.0, (0.2, 1.0), 0.05, 2, "1 stops dead, less swings past and back"), 1.0),
    "own_weight": (yes("Use Rig Weight", "Tripod and car 0, dolly 0.4, crane 0.9, Steadicam 0.7, drone 1.2 seconds"), True),
    "bank": (n("Banking", "", 0.0, 2.0, (0.0, 1.0), 0.05, 2, "How far a drone leans into its turns"), 0.5),
    "limit": (yes("Limit to Box"), False),
    "low": (_spot("Box Min"), (-100.0, -100.0, 0.1)),
    "high": (_spot("Box Max"), (100.0, 100.0, 100.0)),
}, wired=("offset", "along", "swing", "lift"), track=True, summary="{rig}[ after {follow}|follow]")  # fmt: skip
def _rig(ctx, p):
    """What carries the camera, with its weight and lag. A dolly runs on the curve wired into track, a crane swings on its arm,
    a car mount rides with what it follows and a drone leans into its turns."""


WEIGHTS = {"tripod": 0.0, "dolly": 0.4, "crane": 0.9, "steadicam": 0.7, "car mount": 0.0, "drone": 1.2}


@camera_node("camera_operator", "Camera Operator", {
    "follow": (words("Target", "An object, or name/joint for a joint of a character"), ""),
    "point": (_spot("Target Point", "When no object is named"), (0.0, 0.0, 1.0)),
    "height": (n("Height Offset", "m", soft=(-1.0, 1.0), step=0.05), 0.0),
    "at_x": (n("Frame X", "", -2.0, 2.0, (-1.0, 1.0), 0.05, 2, "-1 left edge, 0 center, 0.33 right third"), 0.0),
    "at_y": (n("Frame Y", "", -2.0, 2.0, (-1.0, 1.0), 0.05, 2, "-1 bottom edge, 0.33 upper third"), 0.0),
    "delay": (n("Delay", "s", 0.0, 10.0, (0.0, 0.6), 0.01, 2, "People see a move about 0.2 s late"), 0.2),
    "speed": (n("Follow Time", "s", 0.0, 20.0, (0.0, 2.0), 0.05, 2), 0.5),
    "overshoot": (n("Overshoot", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "Pans past it, then corrects"), 0.35),
    "dead": (n("Dead Zone", "", 0.0, 1.0, (0.0, 0.5), 0.01, 2, "How far it may wander before the operator moves, as a share of half the picture"), 0.05),
    "lead": (n("Lead", "s", 0.0, 10.0, (0.0, 1.0), 0.05, 2, "Leaves room in front of something that moves"), 0.0),
    "amount": (n("Amount", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "0 leaves the aim as it was; key it to hand over"), 1.0),
}, wired=("point", "at_x", "at_y", "amount"), summary="Held by hand[, keeps {follow} in frame|follow]")  # fmt: skip
def _operator(ctx, p):
    """A person behind the camera: follows a pick a moment late, pans a little past it and corrects."""


@camera_node("camera_shake", "Camera Shake", {
    "shake": (pick("Shake", SHAKES, "Recorded on real cameras (Camera Shakify, CC0)"), "handheld_gentle"),
    "strength": (n("Strength", "", 0.0, 100.0, (0.0, 3.0), 0.05, 2), 1.0),
    "speed": (n("Speed", "×", 0.0, 100.0, (0.1, 3.0), 0.05, 2), 1.0),
    "move": (n("Location Strength", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2, "Sways the camera's place"), 1.0),
    "turn": (n("Rotation Strength", "", 0.0, 100.0, (0.0, 2.0), 0.05, 2, "Turns the camera"), 1.0),
    "lens_aware": (yes("Scale with Lens", "Same shake on screen with any lens: turns less when zoomed in"), True),
    "scale": (n("World Scale", "", 1e-4, 1e4, (0.1, 10.0), 0.1, 2, "Moves more in a big world"), 1.0),
    "seed": (_count("Seed", 0, 1_000_000, (0, 100), "Starts somewhere else in the recording"), 0),
}, wired=("strength", "speed"), summary="{shake}, {strength}")  # fmt: skip
def _shake(ctx, p):
    """The shake of a real hand, walk or car, played on top. Shots longer than the recording go on without repeating."""


@camera_node("camera_impact", "Camera Impact Shake", {
    "strength": (n("Strength", "", 0.0, 1000.0, (0.0, 5.0), 0.05, 2), 1.0),
    "hits": (yes("Collisions", "Every hard blow between simulated bodies, sized by its weight and speed"), True),
    "steps": (yes("Footsteps", "Characters' feet coming down"), True),
    "blasts": (yes("Explosions", "Sources of burning gas that go off during the shot"), True),
    "frames": (words("Extra Frames", "e.g. 40 72:2.5 for one at frame 40 and a 2.5 times larger one at 72"), ""),
    "place": (_spot("Source Position"), (0.0, 0.0, 0.0)),
    "smallest": (n("Threshold", "", 0.0, 1000.0, (0.0, 1.0), 0.01, 3, "1 is 100 kg stopped from 10 m/s"), 0.02),
    "reach": (n("Falloff Distance", "m", 0.01, O.BIG, (1.0, 100.0), 1.0, 1, "How fast it fades with distance"), 12.0),
    "sound_speed": (n("Sound Speed", "m/s", 0.0, 1e5, (100.0, 1000.0), 10.0, 0, "343 is sound in air: a far blast is seen, then felt. 0 is at once"), 343.0),
    "hold": (n("Duration", "×", 0.05, 20.0, (0.3, 3.0), 0.05, 2), 1.0),
    "most": (n("Max Strength", "", 0.0, 1000.0, (0.0, 20.0), 0.5, 1, "However big the blow"), 8.0),
    "seed": (_count("Seed", 0, 1_000_000, (0, 100)), 0),
}, wired=("strength", "place"), summary="Shakes with crashes, steps and blasts")  # fmt: skip
def _impact(ctx, p):
    """The camera feels the scene: crashes, footsteps and explosions jolt it when their sound would arrive, by their size and
    distance. Cook the simulation once and it follows what really happened."""
    blows(p["frames"])


def blows(text: str) -> list[tuple[float, float]]:
    out = []
    for part in text.replace(",", " ").split():
        f, _, size = part.partition(":")
        try:
            out.append((float(f), float(size or 1.0)))
        except ValueError:
            raise GraphError(f"blows are written frame or frame:size, not {part!r}") from None
    return out


@camera_node("camera_move", "Camera Move", {
    "move": (pick("Move", MOVES), "push in"),
    "amount": (n("Amount", "", soft=(-10.0, 10.0), step=0.1, dec=2, help="Meters for push in, truck, pedestal and rise; degrees for pan, tilt, roll, orbit and whip pan; "
                 "the lens's change (2 = twice as long) for zoom and dolly zoom; meters to focus on for rack focus"), 2.0),
    "start": (n("Start", "frame", soft=(0.0, 240.0), step=1.0, dec=1), 0.0),
    "length": (n("Duration", "frames", 0.0, O.BIG, (1.0, 240.0), 1.0, 1), 72.0),
    "ease": (pick("Interpolation", EASES), "smooth"),
}, wired=("amount",), summary="{move} by {amount}")  # fmt: skip
def _move(ctx, p):
    """One classic camera move, eased in and out. Chain several for a longer one. The ready shots of the camera menu are made
    of these."""
    if p["move"] in ("zoom", "dolly zoom", "rack focus") and p["amount"] <= 0.0:
        raise GraphError(f"node {ctx.node_id!r}: {p['move']} needs an amount above 0")


@camera_node("camera_stereo", "Stereoscopy", {**O.STEREO, "stereo": (O.STEREO["stereo"][0], "off_axis")}, wired=("eye_distance", "converge"),
             summary="{eye_distance} mm apart, screen at {converge} m")
def _stereo(ctx, p):
    """Two cameras for 3D cinema and headsets. Renders write a left and a right picture; the notes warn when the depth would
    hurt the eyes on a cinema screen."""
    if p["pole_merge"] and p["pole_to"] < p["pole_from"]:
        raise GraphError(f"node {ctx.node_id!r}: Merged at must not be under Merge from")


@node("camera_output", "Camera", "camera", "output", inputs=[CAM_IN], outputs=[CAM_OUT],
      params={"name": words("Name", "What the camera list, markers and renders call it", 100), "width": _count("Resolution X", 0, 16384, (0, 8192), "0 uses the render settings'", "As Render"),
              "height": _count("Resolution Y", 0, 16384, (0, 8192), "0 uses the render settings'", "As Render"),
              "take": yes("Include in Render All Cameras", "Render All Cameras renders the shot once through each camera with this on")},
      defaults={"name": "Camera", "width": 0, "height": 0, "take": True}, summary="{name}")  # fmt: skip
def _output(ctx, inputs, p):
    """The end of a camera's chain: a camera the scene can look through and render. A scene may have many; the camera list
    picks the one in use, and markers named after a camera cut to it."""
    if inputs.get("camera") is None:
        raise GraphError(f"node {ctx.node_id!r}: wire a camera into it (start with Camera Body)")
    return {"camera": inputs["camera"]}


@node("photo_match", "Camera Match", "camera", "geometry", inputs=[CAM_IN], outputs=[CAM_OUT],
      params={"picture": words("Photo", "The picture file this camera is matched to", 4096),
              "data": words("Match Data", "Points, lines and outlines on the photo, as JSON (the Photo window and the photo commands write it)", 40_000_000)},
      defaults={"picture": "", "data": ""}, summary="Matched to a photo[: {picture}|picture]")  # fmt: skip
def _photo(ctx, inputs, p):
    """A photo and what is known about it: places paired with the scene, lines along its axes, outlines traced on it (docs/PHOTO.md).
    The Photo window matches the camera wired in here to it and lays the outlines on the land. The camera passes through unchanged."""
    if inputs.get("camera") is None:
        raise GraphError(f"node {ctx.node_id!r}: wire the camera to match into it")
    try:
        ok = isinstance(json.loads(p["data"] or "{}"), dict)
    except json.JSONDecodeError:
        ok = False
    if not ok:
        raise GraphError(f"node {ctx.node_id!r}: what is kept about the photo can't be read")
    return {"camera": inputs["camera"]}


KINDS = ("camera_body", "camera_lens", "camera_focus", "camera_rig", "camera_operator", "camera_shake", "camera_impact", "camera_move",
         "camera_stereo", "camera_output", "photo_match")  # fmt: skip
LOOKS: set[str] = set()  # other nodes no simulation sees (the skin nodes add theirs)


def without(graph: dict | None) -> dict | None:
    """The graph as a simulation sees it: no camera or skin nodes and none of their wires, and no small settings of objects.
    A skin node that something else reads (a groom's colour) stays."""
    if graph and graph.get("props"):
        graph = {k: v for k, v in graph.items() if k != "props"}
    if not graph:
        return graph
    gone = {k for k, v in graph.get("nodes", {}).items() if v.get("type") in KINDS or v.get("type") in LOOKS}
    if not gone:
        return graph
    links = [e for e in graph.get("links", ()) if e["from"] in gone and graph["nodes"][e["from"]]["type"] not in KINDS]
    while read := {e["from"] for e in links if e["to"] not in gone} & gone:
        gone -= read
    skins = {k for k in gone if graph["nodes"][k]["type"] in LOOKS}
    if skins:  # what only feeds them (a mask's noise) is looks as well, unless an expression reads it
        said = " ".join(str(x) for k, v in graph["nodes"].items() if k not in gone for x in (v.get("expr") or {}).values())
        while more := {k for k, v in graph["nodes"].items() if k not in gone and graph.get("display") != k and k not in said
                       and (to := {e["to"] for e in graph.get("links", ()) if e["from"] == k}) and to <= skins}:  # fmt: skip
            gone, skins = gone | more, skins | more
    nets = graph.get("nets") or {}
    held = {i: {v.get("net") for k, v in graph["nodes"].items() if (k in gone) == lost} for i, lost in ((0, False), (1, True))}
    empty = {i for i in nets if i in held[1] and i not in held[0] and not any(r.get("net") == i for r in nets.values())}
    if empty:
        graph = {k: v for k, v in graph.items() if k != "nets"} | ({"nets": left} if (left := {i: r for i, r in nets.items() if i not in empty}) else {})
    return {**graph, "nodes": {k: v for k, v in graph["nodes"].items() if k not in gone},
            "links": [e for e in graph.get("links", ()) if e["from"] not in gone and e["to"] not in gone]}


def key(stage: Stage) -> str:
    return json.dumps([stage.kind, stage.p], sort_keys=True, default=list)
