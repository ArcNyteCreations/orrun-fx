# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve nodes: Field Spline (a Bezier, poly or NURBS curve swept by a profile into a field) and Field Curve Deform
(a part laid along a curve). docs/CURVES.md. (Field Curve, the older node, puts a round tube on geometry lines.)"""

from __future__ import annotations

import json

import numpy as np

from ..fields import curves as CV
from .field_nodes import FIELD_IN, FIELD_OUT, _build, _len, _need
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

DEFAULT_POINTS = json.dumps(CV.recalc([CV.point([-0.15, 0.0, 0.0]), CV.point([0.0, 0.0, 0.08]),
                                       CV.point([0.15, 0.0, 0.0])]), separators=(",", ":"))  # fmt: skip


def curve_points(ctx_id: str, text: str) -> list:
    try:
        pts = json.loads(text) if text.strip() else []
    except ValueError as e:
        raise GraphError(f"node {ctx_id!r}: points are not JSON ({e})") from None
    if not isinstance(pts, list):
        raise GraphError(f"node {ctx_id!r}: points must be a list")
    try:
        pts = [CV.point(p) if isinstance(p, (list, tuple)) else p for p in pts]  # [x, y, z] alone: an auto point
        for i, p in enumerate(pts):
            if not isinstance(p, dict):
                raise ValueError(f"point {i}: not a point")
            p.setdefault("left", list(p["co"]))
            p.setdefault("right", list(p["co"]))
            p.setdefault("handle", "auto")
            p.setdefault("radius", 1.0)
            p.setdefault("tilt", 0.0)
        CV.check(pts)
    except (ValueError, TypeError, KeyError) as e:
        raise GraphError(f"node {ctx_id!r}: {e}") from None
    return pts


def curve_form(ctx_id: str, p: dict) -> tuple[int, str | list[float]]:
    """A NURBS curve's (order, knots) from its node's parameters."""
    kn = p.get("knots", "endpoint")
    if kn == "custom":
        try:
            kn = [float(v) for v in json.loads(p.get("knot_vector", "") or "[]")]
        except (ValueError, TypeError) as e:
            raise GraphError(f"node {ctx_id!r}: the knot vector is not a list of numbers ({e})") from None
    return int(p.get("order", 4)), kn


@node("field_spline", "Field Spline", "field", "field", inputs=[], outputs=[FIELD_OUT],
      params={"points": ParamSpec("Points", text=True, max_len=400_000,
                                  help="The control points (Curve mode edits them): JSON [{co, left, right, handle, "
                                       "radius, tilt, weight}, ...]"),
              "type": ParamSpec("Type", choices=CV.KINDS, help="bezier: smooth through handles; poly: straight "
                                                               "segments; nurbs: pulled toward its points by weight"),
              "order": ParamSpec("Order", "", 2, 6, 2, 6, 1, 0, integer=True,
                                 help="NURBS: how many points shape each stretch (2 straight, 4 smooth)"),
              "knots": ParamSpec("Knots", choices=CV.KNOTS,
                                 help="NURBS: endpoint starts and ends on the end points; uniform stops short of them; "
                                      "custom reads Knot Vector"),
              "knot_vector": ParamSpec("Knot Vector", text=True, max_len=100_000,
                                       help="NURBS custom knots: points + order rising numbers [0, 0, ...]"),
              "cyclic": ParamSpec("Cyclic", toggle=True, help="Close the curve into a loop"),
              "resolution": ParamSpec("Resolution", "", 1, 64, 2, 32, 1, 0, integer=True,
                                      help="Samples per segment (finer follows tight bends)"),
              "profile": ParamSpec("Profile", choices=("circle", "rect", "custom"),
                                   help="The cross-section swept along the curve"),
              "radius": _len("Radius", "Circle profile radius (each point's radius scales it)", 1e-5, (0.001, 0.1)),
              "width": _len("Width", "Rectangle profile width", 1e-5, (0.001, 0.2)),
              "height": _len("Height", "Rectangle profile height", 1e-5, (0.001, 0.2)),
              "round": _len("Corner", "Rounds the rectangle's corners", 0.0, (0.0, 0.02)),
              "shape": ParamSpec("Shape", text=True, max_len=40_000,
                                 help="Custom profile: a closed 2D outline [[u, v], ...] in metres"),
              "taper": ParamSpec("Taper", "", 0.0, 10.0, 0.0, 2.0, 0.01, 3,
                                 help="Profile scale at the end (1: none, 0: to a point)"),
              "twist": ParamSpec("Twist", "°", -36_000.0, 36_000.0, -720.0, 720.0, 1.0, 1,
                                 help="Turns the profile about the curve over its length"),
              "caps": ParamSpec("Caps", choices=("round", "flat"), help="How an open curve's ends close")},
      defaults={"points": DEFAULT_POINTS, "type": "bezier", "order": 4, "knots": "endpoint", "knot_vector": "",
                "cyclic": False, "resolution": 12, "profile": "circle",
                "radius": 0.01, "width": 0.02, "height": 0.01, "round": 0.0, "shape": "", "taper": 1.0,
                "twist": 0.0, "caps": "round"},
      summary="A {type} curve, {profile} profile")  # fmt: skip
def _curve(ctx, inputs, p):
    """A Bezier, poly or NURBS curve with a profile swept along it: pipes, cables, rails, trims, piping and wire. Each
    point has its own radius and tilt; Taper and Twist run over the whole length. Edit the points in Curve mode
    (Pen, Draw, move, extrude, subdivide, delete, snap to a surface)."""
    pts = curve_points(ctx.node_id, p["points"])
    if len(pts) < 2:
        raise GraphError(f"node {ctx.node_id!r}: a curve needs at least two points (Pen: click to add)")
    cyc = bool(p["cyclic"]) and len(pts) > 2
    try:
        P, R, T, _ = CV.sample(CV.recalc(pts, cyc) if p["type"] == "bezier" else pts, cyc, p["type"],
                               int(p["resolution"]), *curve_form(ctx.node_id, p))  # fmt: skip
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = s / max(float(s[-1]), 1e-12)
    R = R * (1.0 + (float(p["taper"]) - 1.0) * u)
    T = T + float(p["twist"]) * u
    rn = {"kind": "sweep", "points": P.tolist(), "radii": R.tolist(), "tilts": T.tolist(), "profile": p["profile"],
          "caps": p["caps"], "cyclic": cyc}  # fmt: skip
    if p["profile"] == "circle":
        rn["radius"] = float(p["radius"])
    elif p["profile"] == "rect":
        rn.update(width=float(p["width"]), height=float(p["height"]), round=float(p["round"]))
    else:
        try:
            shape = json.loads(p["shape"]) if p["shape"].strip() else []
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: shape is not JSON ({e})") from None
        if len(shape) < 3:
            raise GraphError(f"node {ctx.node_id!r}: a custom profile needs 3+ points [u, v]")
        rn["shape"] = [[float(a), float(b)] for a, b in shape]
    return _build(ctx, rn)


@node("field_curve_deform", "Field Curve Deform", "field", "field",
      inputs=[FIELD_IN, Socket("curve", "field")], outputs=[FIELD_OUT],
      params={"axis": ParamSpec("Axis", choices=("x", "y", "z"),
                                help="The part's axis that follows the curve (from the part's origin)")},
      defaults={"axis": "x"},
      summary="Lays the part along a curve ({axis})")  # fmt: skip
def _curve_deform(ctx, inputs, p):
    """Bend a part along a curve, like Blender's Curve modifier: the part's axis runs along the curve from its
    start, keeping its cross-section. Wire a Field Spline into Curve."""
    f, c = _need(ctx, inputs), _need(ctx, inputs, "curve")
    sw = c.nodes[c.root]
    if sw.get("kind") not in ("sweep", "polyline"):
        raise GraphError(f"node {ctx.node_id!r}: wire a Field Spline (or a one-line Field Curve) straight into Curve")
    ax = {"x": 0, "y": 1, "z": 2}[p["axis"]]
    return _build(ctx, {"kind": "deform", "child": f.root, "op": "curve", "points": sw["points"], "axis": ax}, [f])
