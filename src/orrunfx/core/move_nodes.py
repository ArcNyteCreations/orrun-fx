# SPDX-License-Identifier: GPL-3.0-or-later
"""Move: from here to there in so many seconds, without keys (docs/plans/night-sky-and-move.md, docs/MOVE.md).

One path for geometry (``geometry_move``) and for fields (``field_move``): the thing's own point ``pivot`` goes from
``start`` to ``end``, bowed by ``bend`` in the middle, at a speed the easing gives. ``at`` is the whole of it; the app's
handles drag ``start``, ``end`` and ``bend``, and ``path`` is what it draws."""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from ..anim.curve import ease
from ..anim.keys import EASINGS
from . import native
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

EASES = ("steady", *EASINGS)
EASE_ENDS = ("both", "start", "end")
REPEATS = ("once", "there and back", "again and again")
FACES = ("no", "turn", "turn and tilt")
FRONTS = {"-Y": 0.0, "+X": 90.0, "+Y": 180.0, "-X": -90.0}  # the turn about Z that points this side to -Y
STEPS = 256
_V: dict[str, Any] = dict(unit="m", soft_min=-10.0, soft_max=10.0, step=0.01, vector=True)

PARAMS = {
    "start": ParamSpec("Start", **_V, help="Where it is at the start. Drag it in the view"),
    "end": ParamSpec("End", **_V, help="Where it goes. Drag it in the view"),
    "bend": ParamSpec("Bend", **_V, help="How far the middle of the way is pulled aside: an arc. Zero is a straight line"),
    "start_frame": ParamSpec("Start Frame", "", -1e6, 1e6, 0.0, 240.0, 1.0, 1),
    "seconds": ParamSpec("Duration", "s", 0.001, 1e5, 0.1, 20.0, 0.1, 2, help="How long the way takes"),
    "ease": ParamSpec("Interpolation", choices=EASES, help="How it speeds up and slows down; steady keeps one speed"),
    "ease_at": ParamSpec("Easing", choices=EASE_ENDS, help="Whether it eases as it sets off, as it arrives, or both"),
    "repeat": ParamSpec("Repeat", choices=REPEATS),
    "turn": ParamSpec("Rotation", "°", -36000.0, 36000.0, -360.0, 360.0, 1.0, 1, vector=True,
                      help="How far it turns on the way, about X, then Y, then Z"),
    "face": ParamSpec("Orient to Path", choices=FACES, help="Point its front the way it goes (level, or tilting up and down too)"),
    "front": ParamSpec("Forward Axis", choices=tuple(FRONTS), help="Which side of it is the front"),
    "bob": ParamSpec("Vertical Amplitude", "m", 0.0, 1e3, 0.0, 1.0, 0.01, 3, help="How far it floats up and down on the way and after"),
    "bob_seconds": ParamSpec("Vertical Period", "s", 0.01, 1e4, 0.2, 10.0, 0.1, 2),
    "pivot": ParamSpec("Pivot", **_V, help="The point of the thing (as it was made) that travels from start to end"),
}  # fmt: skip
DEFAULTS: dict[str, Any] = {"start": (0.0, 0.0, 0.0), "end": (0.0, 0.0, 0.0), "bend": (0.0, 0.0, 0.0), "start_frame": 0.0, "seconds": 2.0,
            "ease": "sine", "ease_at": "both", "repeat": "once", "turn": (0.0, 0.0, 0.0), "face": "no", "front": "-Y",
            "bob": 0.0, "bob_seconds": 3.0, "pivot": (0.0, 0.0, 0.0)}  # fmt: skip
TYPES = {"geometry": "geometry_move", "field": "field_move"}
_SUMMARY = "Goes from {start:pos} to {end:pos} in {seconds} s"


@functools.lru_cache(maxsize=64)
def _lengths(a: tuple, b: tuple, bend: tuple) -> np.ndarray:
    """The share of the way done at each of STEPS + 1 even steps of the curve's own number."""
    s = np.linspace(0.0, 1.0, STEPS + 1)
    d = np.linalg.norm(np.diff(_curve(a, b, bend, s), axis=0), axis=1)
    c = np.concatenate([[0.0], np.cumsum(d)])
    return c / c[-1] if c[-1] > 0 else s


def _curve(a, b, bend, s) -> np.ndarray:
    a, b, bend = (np.asarray(x, np.float64) for x in (a, b, bend))
    s = np.asarray(s, np.float64)[..., None]
    return a + s * (b - a) + 4.0 * s * (1.0 - s) * bend


def _way(p: dict) -> tuple:
    return tuple(tuple(float(x) for x in p[k]) for k in ("start", "end", "bend"))


def path(p: dict, n: int = 48) -> np.ndarray:
    """Points along the way (n + 1, 3), evenly far apart, for the view to draw."""
    way = _way(p)
    return _curve(*way, np.interp(np.linspace(0.0, 1.0, n + 1), _lengths(*way), np.linspace(0.0, 1.0, STEPS + 1)))


def progress(p: dict, frame: float, fps: float) -> tuple[float, bool]:
    """(how far along, 0..1 and past it where the easing overshoots; whether it is on its way back)."""
    t = (float(frame) - float(p["start_frame"])) / max(float(fps) * float(p["seconds"]), 1e-9)
    back = False
    if t <= 0.0:
        t = 0.0
    elif p["repeat"] == "once":
        t = min(t, 1.0)
    else:
        k = math.floor(t)
        t -= k
        if p["repeat"] == "there and back" and k % 2:
            t, back = 1.0 - t, True
    mode = {"both": "inout", "start": "in", "end": "out"}[p["ease_at"]]
    return (t if p["ease"] == "steady" or t in (0.0, 1.0) else float(ease(p["ease"], mode, t))), back


def at(p: dict, frame: float, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(rotation (3, 3), move (3,)) of the thing at ``frame``: a point x of it as made goes to R x + move."""
    way = _way(p)
    u, back = progress(p, frame, fps)
    lengths = _lengths(*way)
    s = float(np.interp(u, lengths, np.linspace(0.0, 1.0, STEPS + 1))) if 0.0 < u < 1.0 else u
    place = _curve(*way, s)
    if p["bob"] > 0.0:
        t = (float(frame) - float(p["start_frame"])) / float(fps)
        place = place + [0.0, 0.0, float(p["bob"]) * math.sin(2.0 * math.pi * t / float(p["bob_seconds"]))]
    R = _euler(np.asarray(p["turn"], np.float64) * u)
    if p["face"] != "no":
        a, b, bend = (np.asarray(x) for x in way)
        d = (b - a) + 4.0 * (1.0 - 2.0 * min(max(s, 0.0), 1.0)) * bend
        if back:
            d = -d
        flat = math.hypot(d[0], d[1])
        yaw = math.degrees(math.atan2(d[0], -d[1])) if flat > 1e-9 else 0.0  # -Y turned by yaw points along d
        tilt = math.degrees(math.atan2(d[2], flat)) if p["face"] == "turn and tilt" and (flat > 1e-9 or abs(d[2]) > 1e-9) else 0.0
        # its front to -Y, nose up or down about X, then round to the way it goes
        R = _euler((0.0, 0.0, yaw)) @ _euler((-tilt, 0.0, 0.0)) @ _euler((0.0, 0.0, -FRONTS[p["front"]])) @ R
    return R, place - R @ np.asarray(p["pivot"], np.float64)


def ends_at(n: dict, fps: float) -> float | None:
    """The frame at which a Move node with no keys has arrived for good; None for any other node, and for one that goes on."""
    if n["type"] not in TYPES.values():
        return None
    p = {**DEFAULTS, **n["params"]}
    return float(p["start_frame"]) + float(p["seconds"]) * fps if p["repeat"] == "once" and not p["bob"] else None


def _euler(deg) -> np.ndarray:
    from .geo_nodes import _rotation

    return _rotation(deg)


@node("geometry_move", "Animate to Point", "attribute", "attribute", inputs=[Socket("geometry", "geometry")],
      outputs=[Socket("geometry", "geometry")], params=PARAMS, defaults=DEFAULTS, time_dependent=True, summary=_SUMMARY)  # fmt: skip
def _geometry_move(ctx, inputs, p):
    """Carries geometry from Start to End in so many Seconds. No keys: drag the ends in the view."""
    g = inputs.get("geometry")
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'geometry'")
    g = g.copy()
    R, move = at(p, ctx.frame, ctx.fps)
    # how fast each point goes, for motion blur: across half a frame on either side
    (Ra, a), (Rb, b) = (at(p, ctx.frame + d, ctx.fps) for d in (-0.5, 0.5))
    speed = (g.P @ (Rb - Ra).T + (b - a)) * ctx.fps
    own = g.read("point", "velocity") if g.has_attrib("point", "velocity") else None
    if own is not None or np.abs(speed).max(initial=0.0) > 1e-9:
        g.set_attrib("point", "velocity", speed if own is None else native.transform_points(own, R, mask=None) + speed, type="float")
    g.attribs["point"]["P"] = native.transform_points(g.P, R, (0.0, 0.0, 0.0), move, None)
    for vec in ("v", "N"):
        if g.has_attrib("point", vec) and g.read("point", vec).shape[1:] == (3,):
            g.attribs["point"][vec] = native.transform_points(g.read("point", vec), R, mask=None) + (speed if vec == "v" else 0.0)
    if g.refs:
        from . import instances

        M = instances.matrices(g)
        M[:, :3, :3] = R @ M[:, :3, :3]
        g = instances.place(g, M, np.ones(g.count("point"), bool))
    return {"geometry": g}


@node("field_move", "Animate Field to Point", "field", "field", inputs=[Socket("field", "field")],
      outputs=[Socket("field", "field")], params=PARAMS, defaults=DEFAULTS, time_dependent=True, summary=_SUMMARY)  # fmt: skip
def _field_move(ctx, inputs, p):
    """Carries a whole field from Start to End in so many Seconds. No keys: drag the ends in the view."""
    from .field_nodes import _build, _need
    from .field_nodes import _euler as angles

    f = _need(ctx, inputs)
    R, move = at(p, ctx.frame, ctx.fps)
    t = {"translate": [float(x) for x in move], "rotate": angles(R), "scale": 1.0}
    out = _build(ctx, {"kind": "union", "children": [f.root], "transform": t}, [f])
    out["field"].cached(("moved",), lambda: (f, np.block([[R, move[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])))  # what it is, and where
    return out


def unmoved(f) -> tuple:
    """(field, 4x4 matrix or None): a field that Move carries as the field it was made as and where it is now, so its
    bricks are made once for the whole shot and motion blur can follow it."""
    M = None
    while True:
        got = f.cached(("moved",), lambda: None)
        if got is None:
            return f, M
        f, m = got
        M = m if M is None else M @ m
