# SPDX-License-Identifier: GPL-3.0-or-later
"""Field nodes: hard-surface modeling with signed distance fields (docs/FIELD_MODELING.md).

A ``field`` wire carries a :class:`~orrunfx.fields.model.FieldModel`, an exact formula tree. Shape nodes start
one, operation nodes (booleans with fillet and chamfer seams, grooves, shells, mirrors, arrays) grow it, and
Field to Mesh turns it into polygons at the resolution asked for. Every node adds one recipe node named after
itself, so each face of the mesh can say which node made it (the ``shape`` attribute).

The maths is the character core's field modeler (``orrunfx.fields.core``); these nodes only build its recipes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..fields.mesh import mesh_field, split_quads
from ..fields.model import FieldError, FieldModel
from .geometry import Geometry, GeometryError
from .nodegraph import APPLIED, GraphError, Socket, node
from .params import ParamSpec

FIELD_IN = Socket("field", "field")
FIELD_OUT = Socket("field", "field")
GEO_OUT = Socket("geometry", "geometry")
PREVIEW_RESOLUTION = 96  # cells across a field's quick brick store (the viewport's first bake, node previews)
PREVIEW_BRICKS = 1024  # a terrain tile's preview reads the finest level with at most this many bricks
MAX_EXTENT = 500.0  # metres; past this the bounds are endless (a half space) and must be set by hand

_V: dict[str, Any] = dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)


def _vec(help: str) -> dict[str, Any]:
    return {**_V, "help": help}


_CENTER = ParamSpec("Center", **_V, help="Where the shape sits")
_ROT = ParamSpec("Rotation", "°", -3600.0, 3600.0, -180.0, 180.0, 1.0, 1, vector=True,
                 help="Turns the shape, in degrees about X, then Y, then Z")


def _len(label, default_help, lo=1e-5, soft=(0.001, 2.0)):
    return ParamSpec(label, "m", lo, 10_000.0, soft[0], soft[1], 0.001, 4, help=default_help)


def _xf(p) -> dict:
    t = {}
    if any(p["center"]):
        t["translate"] = [float(v) for v in p["center"]]
    if any(p["rotation"]):
        t["rotate"] = [float(v) for v in p["rotation"]]
    return t


def _build(ctx, rnode: dict, inputs: list[FieldModel] = (), parts: dict | None = None) -> dict:
    try:
        return {"field": FieldModel.build(ctx.node_id, rnode, list(inputs), parts)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def _need(ctx, inputs, name="field") -> FieldModel:
    f = inputs.get(name)
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return f


def _shape(name, label, params, defaults, make, doc, summary=""):
    """Register a shape node: its own sizes plus a centre and rotation."""
    params = {**params, "center": _CENTER, "rotation": _ROT}
    defaults = {**defaults, "center": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0)}

    def cook(ctx, inputs, p):
        rn = make(p)
        t = _xf(p)
        if t:
            rn["transform"] = t
        return _build(ctx, rn)

    cook.__doc__ = doc
    node(name, label, "field", "field", outputs=[FIELD_OUT], params=params, defaults=defaults, summary=summary)(cook)


# -- shapes ---------------------------------------------------------------------------------------
_shape("field_sphere", "Field Sphere", {"radius": _len("Radius", "Radius of the ball")}, {"radius": 0.5},
       lambda p: {"kind": "sphere", "radius": float(p["radius"])}, "A ball.",
       summary="A ball of radius {radius}")
_shape("field_cone", "Field Cone",
       {"bottom_radius": _len("Bottom Radius", "Radius at the bottom (local -Z)", 0.0),
        "top_radius": _len("Top Radius", "Radius at the top (0 for a point)", 0.0),
        "height": _len("Height", "Length along local Z")},
       {"bottom_radius": 0.4, "top_radius": 0.1, "height": 1.0},
       lambda p: {"kind": "cone", "radius1": float(p["bottom_radius"]), "radius2": float(p["top_radius"]),
                  "height": float(p["height"])},
       "A capped cone or frustum along local Z.",
       summary="A cone from radius {bottom_radius} to {top_radius}, {height} tall")  # fmt: skip
_shape("field_torus", "Field Torus",
       {"major_radius": _len("Ring Radius", "From the center to the middle of the tube"),
        "minor_radius": _len("Tube Radius", "Radius of the tube")},
       {"major_radius": 0.4, "minor_radius": 0.1},
       lambda p: {"kind": "torus", "major": float(p["major_radius"]), "minor": float(p["minor_radius"])},
       "A ring in the local XY plane.",
       summary="A ring of radius {major_radius}, tube {minor_radius}")  # fmt: skip
_shape("field_capsule", "Field Capsule",
       {"length": _len("Length", "Between the centers of the two round ends (local Z)", 0.0),
        "radius": _len("Radius", "Radius of the body and ends")},
       {"length": 0.6, "radius": 0.15},
       lambda p: {"kind": "capsule", "a": [0.0, 0.0, -0.5 * float(p["length"])],
                  "b": [0.0, 0.0, 0.5 * float(p["length"])], "radius": float(p["radius"])},
       "A rod with round ends along local Z.",
       summary="A rod {length} long with round ends, radius {radius}")  # fmt: skip
_shape("field_half_space", "Field Half Space",
       {"offset": ParamSpec("Offset", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, 4,
                            help="Moves the cutting plane along its normal")},
       {"offset": 0.0},
       lambda p: {"kind": "halfspace", "normal": [0.0, 0.0, 1.0], "offset": float(p["offset"])},
       "Everything below a plane (local Z up). Use it to slice: intersect, or subtract it. It is endless, so "
       "Field to Mesh needs set bounds if it is not cut by a bounded shape.",
       summary="Everything below a plane[, moved {offset}]")  # fmt: skip


_EDGES = ParamSpec("Edge Shape", choices=("round", "flat"), help="round: a fillet of the radius; flat: a sharp-edged bevel, the "
                                                                  "radius wide along each face")
_shape("field_box", "Field Box",
       {"size": ParamSpec("Size", "m", 1e-5, 10_000.0, 0.01, 4.0, 0.01, 4, vector=True, help="Full width, depth, height"),
        "corner_radius": _len("Corner Radius", "Rounds or bevels every edge and corner (0 keeps them sharp)", 0.0, (0.0, 0.2)),
        "corner_style": _EDGES},
       {"size": (1.0, 1.0, 1.0), "corner_radius": 0.0, "corner_style": "round"},
       lambda p: {"kind": "box", "size": [float(v) for v in p["size"]], "round": float(p["corner_radius"]),
                  **({"flat": True} if p["corner_style"] == "flat" else {})},
       "A box with exact sharp, rounded or flat-bevelled edges.",
       summary="A {size} box[, edges {corner_style} {corner_radius}]")  # fmt: skip
_shape("field_cylinder", "Field Cylinder",
       {"radius": _len("Radius", "Radius of the round side"), "height": _len("Height", "Length along its axis (local Z)"),
        "edge_radius": _len("Edge Radius", "Rounds or bevels the two rims (0 keeps them sharp)", 0.0, (0.0, 0.2)),
        "edge_style": _EDGES},
       {"radius": 0.25, "height": 1.0, "edge_radius": 0.0, "edge_style": "round"},
       lambda p: {"kind": "cylinder", "radius": float(p["radius"]), "height": float(p["height"]),
                  "round": float(p["edge_radius"]), **({"flat": True} if p["edge_style"] == "flat" else {})},
       "A capped cylinder along local Z with sharp, rounded or flat-bevelled rims; rotate it to bore along another axis.",
       summary="A cylinder of radius {radius}, {height} long")  # fmt: skip


# -- operations -----------------------------------------------------------------------------------
_BLEND = ParamSpec("Blend Type", choices=("sharp", "round", "chamfer", "smooth", "columns", "stairs", "pipe", "engrave",
                                     "groove", "tongue"),
                   help="sharp: a hard edge; round: a fillet of the radius; chamfer: a 45° bevel of the radius; "
                        "smooth: a soft organic blend; columns: round flutes along the seam; stairs: flat steps; "
                        "pipe: a tube along the seam; engrave/groove/tongue: a V cut, a channel or a raised rib "
                        "where B meets A")
_STEPS = ParamSpec("Steps", "", 1, 64, 1, 12, 1, 0, integer=True,
                   help="How many flutes (columns) or steps (stairs) the seam gets")
_RADIUS = _len("Radius", "Size of the fillet, chamfer or blend at the seam", 0.0, (0.0, 0.1))


@node("field_boolean", "Field Boolean", "field", "field",
      inputs=[Socket("a", "field"), Socket("b", "field", multi=True)], outputs=[FIELD_OUT],
      params={"mode": ParamSpec("Mode", choices=("union", "subtract", "intersect"),
                                help="union: join; subtract: cut every B out of A; intersect: keep the overlap"),
              "seam": _BLEND, "radius": _RADIUS, "steps": _STEPS},
      defaults={"mode": "union", "seam": "sharp", "radius": 0.0, "steps": 4},
      summary="{mode} of the inputs, {seam} seam[ {radius}]")
def _boolean(ctx, inputs, p):
    """Join, cut or overlap fields, with a sharp, filleted, chamfered or smooth seam. Each field in B is
    combined with the result in turn, so every cutter gets its own seam. A face cut by B belongs to B."""
    a = _need(ctx, inputs, "a")
    bs = [b for b in (inputs.get("b") or []) if b is not None]
    if not bs:
        return {"field": a}  # nothing to combine with yet: pass A through
    rn = {"kind": p["mode"], "children": [a.root, *[b.root for b in bs]], "blend": p["seam"]}
    if p["seam"] != "sharp" and p["radius"] > 0:  # a seam of radius 0 is a sharp edge
        rn["radius"] = float(p["radius"])
        if p["seam"] in ("columns", "stairs"):
            rn["steps"] = int(p.get("steps", 4))
    else:
        rn["blend"] = "sharp"
    return _build(ctx, rn, [a, *bs])


@node("field_groove", "Field Groove", "field", "field",
      inputs=[Socket("field", "field"), Socket("guide", "field")], outputs=[FIELD_OUT],
      params={"depth": _len("Depth", "How deep the channel cuts in", 1e-5, (0.0005, 0.05)),
              "width": _len("Half Width", "Half the channel's width", 1e-5, (0.0005, 0.02))},
      defaults={"depth": 0.005, "width": 0.002},
      summary="Cuts grooves {depth} deep and {width} wide")
def _groove(ctx, inputs, p):
    """Panel lines: cut a channel into the field wherever the guide's surface crosses it. A thin box, a
    plane (half space) or a ring as the guide gives a straight, flat or round panel line."""
    f, g = _need(ctx, inputs), _need(ctx, inputs, "guide")
    return _build(ctx, {"kind": "groove", "children": [f.root, g.root], "depth": float(p["depth"]),
                        "width": float(p["width"])}, [f, g])


def _unary(name, label, params, defaults, make, doc, summary=""):
    def cook(ctx, inputs, p):
        f = _need(ctx, inputs)
        return _build(ctx, {**make(p), "child": f.root}, [f])

    cook.__doc__ = doc
    node(name, label, "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT], params=params, defaults=defaults,
         summary=summary)(cook)


_unary("field_shell", "Field Shell",
       {"thickness": _len("Thickness", "Wall thickness, centered on the surface", 1e-5, (0.0005, 0.05))},
       {"thickness": 0.01}, lambda p: {"kind": "shell", "thickness": float(p["thickness"])},
       "Hollows the solid into a wall of this thickness around its surface. Cut it open with a Field Boolean to "
       "see inside.",
       summary="Hollows the shape to a {thickness} wall")  # fmt: skip
_unary("field_offset", "Field Offset",
       {"amount": ParamSpec("Amount", "m", -10.0, 10.0, -0.05, 0.05, 0.001, 4,
                            help="Grows the solid (positive, rounding outer edges) or shrinks it (negative)")},
       {"amount": 0.005}, lambda p: {"kind": "offset", "amount": float(p["amount"])},
       "Grows or shrinks the solid by a distance everywhere.",
       summary="Grows the surface by {amount}")  # fmt: skip
_AXES = {"x": 0, "y": 1, "z": 2}

def _framed(ctx, f: FieldModel, make, R: np.ndarray, c: np.ndarray, inputs=()) -> dict:
    """``make(child)``, an operation about the origin, done about the point ``c`` in axes turned by ``R``."""
    if np.allclose(R, np.eye(3)) and not np.any(c):
        return _build(ctx, make(f.root), [f, *inputs])
    a, b = f"{ctx.node_id}:in", f"{ctx.node_id}:op"
    parts = {a: {"kind": "union", "children": [f.root], "transform": {"translate": (-(R.T @ c)).tolist(), "rotate": _euler(R.T)}},
             b: make(a)}
    return _build(ctx, {"kind": "union", "children": [b], "transform": {"translate": c.tolist(), "rotate": _euler(R)}}, [f, *inputs], parts)


@node("field_mirror", "Field Mirror", "field", "field", inputs=[FIELD_IN, Socket("across", "field")], outputs=[FIELD_OUT],
      params={"axis": ParamSpec("Axis", choices=tuple(_AXES), help="Mirror across the plane square to this axis: the positive side is "
                                                                  "copied to the negative"),
              "flip": ParamSpec("Flip side", toggle=True, help="Keeps the negative side, and copies that"),
              "center": ParamSpec("Center", **_vec("A point the mirror plane goes through")),
              "rotation": _ROT},
      defaults={"axis": "x", "flip": False, "center": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0)},
      summary="Mirrors the shape across {axis}")  # fmt: skip
def _mirror(ctx, inputs, p):
    """Makes the part symmetric: what is on the positive side of the plane appears mirrored on the negative side. The plane goes
    through the center, turned by the rotation; with a field wired into 'across' it goes through the middle of that object."""
    f, other = _need(ctx, inputs), inputs.get("across")
    c = np.array([float(v) for v in p["center"]])
    if other is not None:
        lo, hi = other.bounds()
        if not np.all(np.isfinite(hi - lo)):
            raise GraphError(f"node {ctx.node_id!r}: the object to mirror across is endless, so it has no middle")
        c = c + 0.5 * (lo + hi)
    ax = _AXES[p["axis"]]
    R = _rot([float(v) for v in p["rotation"]])
    if p["flip"]:
        half = np.full(3, -1.0)
        half[(ax + 1) % 3] = 1.0  # half a turn about an axis in the plane
        R = R @ np.diag(half)
    return _framed(ctx, f, lambda child: {"kind": "mirror", "axis": ax, "child": child}, R, c)


@node("field_array", "Field Array", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"fit": ParamSpec("Fit", choices=("count", "length"), help="count: so many copies; length: as many as fit in the length"),
              "count": ParamSpec("Count", "", 1, 256, 1, 32, 1, 0, integer=True, help="How many copies (fit: count)"),
              "length": _len("Length", "From the first copy to the last, at most (fit: length)", 0.0, (0.0, 10.0)),
              "step": ParamSpec("Step", **_vec("Offset from one copy to the next"))},
      defaults={"fit": "count", "count": 4, "length": 1.0, "step": (0.3, 0.0, 0.0)},
      summary="Copies in a row, {step:pos} apart")  # fmt: skip
def _array(ctx, inputs, p):
    """Copies in a row (vents, ribs), a set number or as many as fit in a length. Copies may overlap; they join."""
    step = [float(v) for v in p["step"]]
    n = int(round(p["count"]))
    if p["fit"] == "length":
        by = float(np.linalg.norm(step))
        if by <= 0:
            raise GraphError(f"node {ctx.node_id!r}: a step of 0 fits any number of copies in a length")
        n = int(np.floor(float(p["length"]) / by + 1e-6)) + 1
        if n > 256:
            raise GraphError(f"node {ctx.node_id!r}: {n} copies fit in that length; 256 is the most")
    f = _need(ctx, inputs)
    return _build(ctx, {"kind": "array", "count": n, "step": step, "child": f.root}, [f])


@node("field_radial", "Field Radial Array", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"count": ParamSpec("Count", "", 1, 256, 1, 32, 1, 0, integer=True, help="Copies around the circle"),
              "axis": ParamSpec("Axis", choices=tuple(_AXES), help="The axis they turn around"),
              "angle": ParamSpec("Angle", "°", -360.0, 360.0, -360.0, 360.0, 1.0, 1,
                                 help="How far round they go: 360 is the whole ring, less is a part of it with a copy at each end"),
              "spacing": ParamSpec("Spacing", "°", 0.0, 360.0, 0.0, 90.0, 1.0, 2,
                                   help="Degrees from one copy to the next; as many as fit in the angle (0: Count, spread evenly)"),
              "center": ParamSpec("Center", **_vec("A point on the axis"))},
      defaults={"count": 6, "axis": "z", "angle": 360.0, "spacing": 0.0, "center": (0.0, 0.0, 0.0)},
      summary="Copies around {axis}")  # fmt: skip
def _radial(ctx, inputs, p):
    """Copies around an axis (turbine blades, spokes), round the whole ring or a part of it, a set number or a set angle apart."""
    f = _need(ctx, inputs)
    n, ax, all_ = int(round(p["count"])), _AXES[p["axis"]], float(p["angle"])
    c = np.array([float(v) for v in p["center"]])
    ring = abs(all_) >= 360.0
    by = float(p["spacing"])
    if by > 0:
        n = int(np.floor(abs(all_) / by + 1e-6)) + (0 if ring and abs(all_) % by < 1e-6 else 1)
        if n > 256:
            raise GraphError(f"node {ctx.node_id!r}: {n} copies fit in that angle; 256 is the most")
        by = np.copysign(by, all_)
    else:
        by = all_ / n if ring else all_ / max(n - 1, 1)
    if ring and abs(n * by - all_) < 1e-9:
        return _framed(ctx, f, lambda child: {"kind": "radial", "count": n, "axis": ax, "child": child}, np.eye(3), c)
    parts = {}
    for i in range(n):
        turn = [0.0, 0.0, 0.0]
        turn[ax] = i * by
        parts[f"{ctx.node_id}:{i}"] = {"kind": "union", "children": [f.root], "transform": {"translate": (c - _rot(turn) @ c).tolist(), "rotate": turn}}
    return _build(ctx, {"kind": "union", "children": list(parts)}, [f], parts)


_unary("field_displace", "Field Surface Pattern",
       {"pattern": ParamSpec("Pattern", choices=("knurl", "ripples", "bumps"), help="The relief pattern"),
        "amplitude": ParamSpec("Depth", "m", -0.1, 0.1, -0.005, 0.005, 0.0001, 5, help="How far the relief goes"),
        "scale": _len("Spacing", "Size of one repeat of the pattern", 1e-5, (0.001, 0.1))},
       {"pattern": "knurl", "amplitude": 0.0005, "scale": 0.004},
       lambda p: {"kind": "displace", "pattern": p["pattern"], "amplitude": float(p["amplitude"]),
                  "scale": float(p["scale"])},
       "A relief on the surface: knurled grips, ripples, bumps.",
       summary="A {pattern} surface, {amplitude} deep")  # fmt: skip


@node("field_transform", "Field Transform", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"translate": ParamSpec("Translation", **_V), "rotate": _ROT,
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.1, 4.0, 0.01, 3, help="Uniform scale (fields keep exact "
                                                                                  "distances only with one scale)"),
              "pivot": ParamSpec("Pivot", **_vec("The point it turns and scales about")), **APPLIED},
      defaults={"translate": (0.0, 0.0, 0.0), "rotate": (0.0, 0.0, 0.0), "scale": 1.0, "pivot": (0.0, 0.0, 0.0), "applied": False,
                "origin": (0.0, 0.0, 0.0)},
      summary="Moves by {translate:pos}, turns {rotate:pos}, scales {scale}×")  # fmt: skip
def _transform(ctx, inputs, p):
    """Moves, turns and scales a whole field about its pivot (scale first, then rotation, then move)."""
    f = _need(ctx, inputs)
    move = [float(v) for v in p["translate"]]
    if any(p["pivot"]):
        c = np.array([float(v) for v in p["pivot"]])
        move = [float(v) for v in np.array(move) + c - float(p["scale"]) * _rot([float(v) for v in p["rotate"]]) @ c]
    t = {"translate": move, "rotate": [float(v) for v in p["rotate"]],
         "scale": float(p["scale"])}
    return _build(ctx, {"kind": "union", "children": [f.root], "transform": t}, [f])


# -- curves, points and lattices (F2) -------------------------------------------------------------
GEO_IN = Socket("geometry", "geometry")
_PLANES = ("XY", "XZ", "YZ")
# local frame (columns: where local x, y, z point in the world) for a profile drawn in each plane
_EXTRUDE_FRAME = {"XY": np.eye(3), "XZ": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
                  "YZ": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)}
_PLANE_AXES = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}


def _euler(M: np.ndarray) -> list[float]:
    """Euler angles in degrees (X, then Y, then Z, about fixed axes) of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    return [float(a) for a in Rotation.from_matrix(M).as_euler("xyz", degrees=True)]


def _rot(deg) -> np.ndarray:
    from ..fields.core import sdf

    return sdf.rotation_matrix(deg)


def _curves(ctx, g: Geometry | None, closed_only=False) -> list[np.ndarray]:
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'geometry'")
    out = [g.P[g.prim_points(i)] for i in range(g.count("prim"))]
    out = [c for c in out if len(c) >= 2]
    if not out:
        raise GraphError(f"node {ctx.node_id!r}: the geometry has no lines or faces to follow (wire in a Line, or "
                         "polygons)")
    return out


@node("field_profile", "Field Profile", "field", "field", inputs=[GEO_IN], outputs=[FIELD_OUT],
      params={"mode": ParamSpec("Mode", choices=("extrude", "revolve"),
                                help="extrude: push the outline into a slab; revolve: spin it round an axis (lathe)"),
              "plane": ParamSpec("Plane", choices=_PLANES,
                                 help="The plane the outline is drawn in. Extrude pushes along the third axis; revolve "
                                      "spins round the plane's second axis, with the first as the radius"),
              "depth": _len("Depth", "Thickness of the extruded slab, centered on the plane"),
              "corner_radius": _len("Corner Radius", "Rounds the slab's edges (extrude only)", 0.0, (0.0, 0.05)),
              "center": _CENTER, "rotation": _ROT},
      defaults={"mode": "extrude", "plane": "XY", "depth": 0.1, "corner_radius": 0.0, "center": (0.0, 0.0, 0.0),
                "rotation": (0.0, 0.0, 0.0)},
      summary="Turns the outline into a solid ({mode}), {depth} deep")  # fmt: skip
def _profile(ctx, inputs, p):
    """A solid from a drawn outline: the first line or face of the geometry wire, read in a plane, extruded into
    a slab or revolved like a lathe. Concave outlines work; the outline is closed for you."""
    c = _curves(ctx, inputs.get("geometry"))[0]
    a, b = _PLANE_AXES[p["plane"]]
    pts = c[:, [a, b]]
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise GraphError(f"node {ctx.node_id!r}: an outline needs at least three points")
    if p["mode"] == "extrude":
        F = _EXTRUDE_FRAME[p["plane"]]
        rn = {"kind": "profile", "mode": "extrude", "points": pts.tolist(), "depth": float(p["depth"]),
              "round": float(p["corner_radius"])}
    else:
        # revolve spins round local z with local x as the radius: put local z on the plane's second axis
        F = np.zeros((3, 3))
        F[a, 0] = 1.0
        F[b, 2] = 1.0
        F[:, 1] = np.cross(F[:, 2], F[:, 0])
        pts = np.stack([np.abs(pts[:, 0]), pts[:, 1]], 1)
        rn = {"kind": "profile", "mode": "revolve", "points": pts.tolist()}
    R = _rot(p["rotation"]) @ F
    t = {"rotate": _euler(R)}
    if any(p["center"]):
        t["translate"] = [float(v) for v in p["center"]]
    rn["transform"] = t
    return _build(ctx, rn)


OUTLINE_MAX_POINTS = 4096


def outline_points(text: str) -> np.ndarray:
    """A lasso outline's [[u, v], ...] points (JSON) as an (N, 2) array; raises ValueError when malformed."""
    import json

    pts = np.asarray(json.loads(text or "[]"), np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not 3 <= len(pts) <= OUTLINE_MAX_POINTS or not np.isfinite(pts).all():
        raise ValueError(f"a lasso outline is 3 to {OUTLINE_MAX_POINTS} points [[u, v], ...] in meters")
    return pts


def _slab(ctx, p):
    """A plain slab from the outline: no corners, floor bevel, wall, copies or mirror."""
    w, h, t = (float(v) for v in p["size"])
    rr = float(p["corner_radius"])
    shape = p["shape"]
    if shape == "box":
        rn = {"kind": "box", "size": [w, h, t], "round": rr}
    elif shape == "circle":
        rn = {"kind": "cylinder", "radius": 0.5 * w, "height": t, "round": rr}
    else:
        if shape == "ngon":
            n = int(round(p["sides"]))
            a = 2 * np.pi * np.arange(n) / n + np.pi / 2
            pts = 0.5 * w * np.stack([np.cos(a), np.sin(a)], 1)
        else:
            try:
                pts = outline_points(p["points"])
            except (ValueError, TypeError) as e:
                raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        rn = {"kind": "profile", "mode": "extrude", "points": pts.tolist(), "depth": t, "round": rr}
    t_ = _xf(p)
    if t_:
        rn["transform"] = t_
    return _build(ctx, rn)


@node("field_outline", "Field Outline", "field", "field", outputs=[FIELD_OUT],
      params={"shape": ParamSpec("Shape", choices=("box", "circle", "ngon", "lasso"),
                                 help="box: a rectangle; circle; ngon: a regular polygon; lasso: any drawn outline"),
              "size": ParamSpec("Size", "m", 1e-5, 10_000.0, 0.005, 2.0, 0.001, 4, vector=True,
                                help="Width (local X) and height (local Y) of the box; the circle's and n-gon's "
                                     "diameter is the width. Z is the thickness, centered on the drawing plane"),
              "sides": ParamSpec("Sides", "", 3, 256, 3, 16, 1, 0, integer=True, help="Corners of the n-gon"),
              "points": ParamSpec("Outline", text=True, max_len=200_000,
                                  help="Lasso only: the drawn outline as [[u, v], ...] in meters, in local X and Y"),
              "corner_radius": _len("Slab Rounding", "Rounds every edge of a plain slab (no corners, floor bevel, "
                                                     "wall, copies or mirror set)", 0.0, (0.0, 0.05)),
              "corner": _len("Corners", "Size of the outline's corners: a radius, or how far a flat cut goes back "
                                        "along each side", 0.0, (0.0, 0.05)),
              "corner_style": ParamSpec("Corner Shape", choices=("round", "flat"), help="round: an arc; flat: a bevel"),
              "cap": _len("Floor Bevel", "Bevels the far end: a pocket's floor or a boss's top", 0.0, (0.0, 0.05)),
              "cap_style": ParamSpec("Floor Shape", choices=("round", "flat"), help="round: a fillet; flat: a bevel"),
              "cap_end": ParamSpec("Floor Side", choices=("bottom", "top"),
                                   help="Which end the floor bevel is on: bottom for a cut, top for a boss"),
              "wall": _len("Wall", "Keeps only a wall this thick inside the outline (0: solid)", 0.0, (0.0, 0.05)),
              "turn": ParamSpec("Rotation", "deg", -3600.0, 3600.0, -180.0, 180.0, 1.0, 2,
                                help="Turns the outline in the drawing plane; copies and mirror keep the plane's axes"),
              "copies": ParamSpec("Copies", choices=("none", "line", "ring"),
                                  help="line: a row, one step apart; ring: round a center"),
              "count": ParamSpec("Count", "", 1, 64, 1, 16, 1, 0, integer=True, help="How many, with the first one"),
              "step": ParamSpec("Step", **_V, help="Line: from one copy to the next, in the drawing plane"),
              "ring_at": ParamSpec("Ring Center", **_V, help="Ring: its center, from the outline's own"),
              "mirror": ParamSpec("Mirror", choices=("none", "x", "y", "xy"),
                                  help="Adds the mirrored cutter across the mirror point, along these axes"),
              "mirror_at": ParamSpec("Mirror Point", **_V, help="Where the mirror planes cross, from the outline's center"),
              "proud": _len("Extend Past Face", "How much of the thickness is on the outer side of the face it was "
                                                    "drawn on (kept so the cutter can be opened again)", 0.0, (0.0, 0.1)),
              "center": _CENTER, "rotation": _ROT},
      defaults={"shape": "box", "size": (0.1, 0.1, 0.02), "sides": 6, "points": "", "corner_radius": 0.0, "corner": 0.0,
                "corner_style": "round", "cap": 0.0, "cap_style": "flat", "cap_end": "bottom", "wall": 0.0, "turn": 0.0,
                "copies": "none", "count": 3, "step": (0.05, 0.0, 0.0), "ring_at": (0.0, 0.0, 0.0), "mirror": "none",
                "mirror_at": (0.0, 0.0, 0.0), "proud": 0.0, "center": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0)},
      summary="A {shape} cutter, {size}[, corners {corner}][, floor bevel {cap}][, wall {wall}]")  # fmt: skip
def _outline(ctx, inputs, p):
    """A whole cutter drawn on a plane (the live cutter's node): a box, circle, n-gon or any lasso as thick as Z, with
    round or flat corners, a floor bevel, a wall, copies in a row or a ring, and a mirror. Cut, join or inset it with
    the usual field nodes."""
    from ..fields import cutter as CT

    if CT.plain(p):
        return _slab(ctx, p)
    try:
        rn, parts = CT.recipe(p, ctx.node_id, outline_points)
    except (ValueError, TypeError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    t = _xf(p)
    if t:
        rn["transform"] = t
    return _build(ctx, rn, parts=parts)


@node("field_edge_bevel", "Field Edge Bevel", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"edits": ParamSpec("Bevels", text=True, max_len=2_000_000,
                                 help="The single-edge bevels as data (the Bevel Edge tool and field_bevel_edge "
                                      "write it): each rounds or chamfers one edge only")},
      defaults={"edits": "[]"},
      summary="Bevels the picked edges")
def _edge_bevel(ctx, inputs, p):
    """Rounds or chamfers single edges of the field, each on its own, every other edge kept sharp (F4b). An edge
    between box faces or cylinder caps follows them when the shapes change."""
    import json

    f = _need(ctx, inputs)
    try:
        edits = json.loads(p["edits"] or "[]")
        assert isinstance(edits, list)
    except (ValueError, AssertionError):
        raise GraphError(f"node {ctx.node_id!r}: edits must be a JSON list") from None
    if not edits:
        return {"field": f}
    parts, cuts, adds = {}, [], []
    for i, ed in enumerate(edits):
        try:
            names = {k: f"{ctx.node_id}:{i}.{j}" for j, k in enumerate(sorted(ed["nodes"]))}
            for k, n in ed["nodes"].items():
                n = dict(n)
                if "children" in n:
                    n["children"] = [names.get(c, c) for c in n["children"]]
                if "child" in n:
                    n["child"] = names.get(n["child"], n["child"])
                parts[names[k]] = n
            (cuts if ed["convex"] else adds).append(names[ed["part"]])
        except (KeyError, TypeError, AttributeError):
            raise GraphError(f"node {ctx.node_id!r}: bevel {i} is malformed") from None
    order: list[str] = []  # children before the nodes that use them (each part is checked as it is added)

    def visit(k):
        if k in order or k not in parts:
            return
        n = parts[k]
        for c in [*(n.get("children") or ()), *([n["child"]] if "child" in n else [])]:
            visit(c)
        order.append(k)

    for k in list(parts):
        visit(k)
    parts = {k: parts[k] for k in order}
    # fillets (inside corners) join first, then the bevel slivers are cut away
    root = f.root
    if adds:
        parts[f"{ctx.node_id}:fillets"] = {"kind": "union", "children": [root, *adds]}
        root = f"{ctx.node_id}:fillets"
    if cuts:
        return _build(ctx, {"kind": "subtract", "children": [root, *cuts]}, [f], parts)
    return _build(ctx, {"kind": "union", "children": [root]}, [f], parts)


def _keyed_ops(text) -> bool:
    from ..fields.edit import keyed

    return keyed(text)


@node("field_edit", "Field Edit", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"ops": ParamSpec("Edits", text=True, max_len=2_000_000,
                               help="Edit mode's ops as data, in order: each aims at a named face, edge, corner or "
                                    "part (hull.+z, hull.+z|hull.-y) and re-applies whenever anything upstream "
                                    "changes (docs/FIELD_MODELING.md, Edit mode)"),
              "rollback": ParamSpec("Rollback", "", -1, 2000, -1, 50, 1, 0, integer=True,
                                    help="Apply only the ops before this one (-1: all of them)")},
      defaults={"ops": "[]", "rollback": -1}, timed=lambda p: _keyed_ops(p.get("ops")),
      summary="Hand edits on named features (bevels, extrudes, cuts), redone when the shape upstream changes")
def _field_edit(ctx, inputs, p):
    """Hand edits from Edit mode (M1): an ordered list of ops on named features, re-applied on whatever comes
    in. An op whose feature is gone or no longer fits turns red with the reason; the rest keep working."""
    from ..fields import edit as ED

    f = _need(ctx, inputs)
    try:
        ops = ED.parse(p["ops"])
        out, _ = ED.apply(f, ops, ctx.node_id, ctx.frame, int(p["rollback"]))
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"field": out}


CAGE_MAX_FACES = 20_000  # past this a mesh is dense: it goes in as a mesh field (F7), not a cage


def _cage_from_geometry(ctx, g: Geometry, crease_angle: float):
    """A cage from closed polygons: faces named after the prim's ``shape`` (``hull#12``, so a remeshed field
    keeps its parts as groups) or ``f#k``; creases on edges with both ends in the ``crease`` point group (F6's sharp
    edges) that bend by more than ``crease_angle``. Other edges stay smooth, as a subdivision cage's do."""
    from ..fields.core import cage_edit as CE

    n = g.count("prim")
    if n == 0:
        raise GraphError(f"node {ctx.node_id!r}: the mesh has no faces")
    if n > CAGE_MAX_FACES:
        raise GraphError(f"node {ctx.node_id!r}: {n} faces is a dense mesh, not a cage (at most "
                         f"{CAGE_MAX_FACES:,}); remesh it lower with Field Quad Remesh first")  # fmt: skip
    polys = [[int(x) for x in g.prim_points(i)] for i in range(n)]
    names = None
    if g.has_attrib("prim", "shape"):
        sh = g.attrib("prim", "shape")
        names = [str(sh[i]).replace(".", "_").replace("|", "_").replace("#", "_") + f"#{i}" for i in range(n)]
    pin = g.group("point", "crease") if "crease" in g.groups["point"] else None
    # crease candidates in the mesh's own point numbers: welding split points renumbers them, and carries these
    sharp = set()
    if pin is not None:
        for f in polys:
            for a, b in zip(f, f[1:] + f[:1], strict=True):
                if max(a, b) < len(pin) and pin[a] and pin[b]:
                    sharp.add((min(a, b), max(a, b)))
    try:
        c = CE.from_polygons(g.P, polys, names, sharp)
    except CE.CageError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    cos_a = np.cos(np.radians(crease_angle))
    emap = c.edges()
    c.creases = {e for e in c.creases if len(emap.get(e, ())) == 2
                 and float(c.face_normal(emap[e][0]) @ c.face_normal(emap[e][1])) < cos_a}  # fmt: skip
    return c


@node("field_cage", "Field Cage", "field", "field", inputs=[Socket("mesh", "geometry"), FIELD_IN], outputs=[FIELD_OUT],
      params={"cage": ParamSpec("Cage", text=True, max_len=20_000_000,
                                help="The cage as data: verts, faces, creases, crease weights and face names (Edit "
                                     "mode writes it; empty: a 1 m box)"),
              "levels": ParamSpec("Levels", "", 1, 5, 1, 4, 1, 0, integer=True,
                                  help="Catmull-Clark steps: more is smoother and slower"),
              "round": _len("Round", "Grows the whole surface this much (rounds every sharp edge by it)", 0.0,
                            (0.0, 0.05)),
              "crease_angle": ParamSpec("Crease Angle", "°", 0.0, 180.0, 10.0, 90.0, 1.0, 1,
                                        help="With a mesh wired in: edges in its crease point group (F6's sharp "
                                             "edges) that bend more than this stay sharp; the rest are smooth"),
              "fit": ParamSpec("Fit to Field", toggle=True,
                               help="With a field wired in: move the cage's points so its smooth surface lies on "
                                    "the field (a remeshed part stays the same shape)")},
      defaults={"cage": "", "levels": 3, "round": 0.0, "crease_angle": 30.0, "fit": True},
      summary="A poly cage with creases, smoothed {levels} times")  # fmt: skip
def _field_cage(ctx, inputs, p):
    """A poly cage: low-poly n-gons with creased edges whose Catmull-Clark surface is the field (Edit mode M2).
    Box-model it in Edit mode (Tab): extrude, inset, knife, bridge, loop cut, slide, merge, dissolve, spin, crease.
    Wire a low-poly mesh into ``mesh`` (an import, or Field Quad Remesh's quads) to start from it, and a field into
    ``field`` to fit the cage to that field's surface."""
    import json

    from ..fields.core import cage_edit as CE
    from ..fields.core.cage import Cage

    g = inputs.get("mesh")
    f = inputs.get("field")
    if g is not None:
        c = _cage_from_geometry(ctx, g, float(p["crease_angle"]))
    elif p["cage"].strip():
        try:
            c = Cage.from_dict(json.loads(p["cage"])).oriented()
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise GraphError(f"node {ctx.node_id!r}: the cage data doesn't read ({e})") from None
    else:
        c = CE.box((1.0, 1.0, 1.0))
    levels = int(round(p["levels"]))
    if f is not None and p["fit"]:
        lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
        if not np.isfinite(hi - lo).all() or float(np.max(hi - lo)) > MAX_EXTENT:
            raise GraphError(f"node {ctx.node_id!r}: the field is endless (a half space?): nothing to fit to")
        CE.fit(c, f.distance, levels=levels, iters=6)
    node_ = {"kind": "cage", "cage": c.to_dict(), "levels": levels}
    if float(p["round"]) > 0:
        node_["round"] = float(p["round"])
    return _build(ctx, node_)


@node("field_curve", "Field Curve", "field", "field", inputs=[GEO_IN], outputs=[FIELD_OUT],
      params={"radius": _len("Radius", "Radius of the tube along each line", 1e-5, (0.0005, 0.1)),
              "closed": ParamSpec("Cyclic", toggle=True, help="Join each line's last point back to its first")},
      defaults={"radius": 0.005, "closed": False},
      summary="A tube of radius {radius} along the curve")
def _curve(ctx, inputs, p):
    """A round tube along every line of the geometry wire: pipes, cables, rods, and panel lines (use it as the
    guide of a Field Groove, or subtract it for a rounded channel)."""
    cs = _curves(ctx, inputs.get("geometry"))
    r = float(p["radius"])
    if len(cs) == 1:
        return _build(ctx, {"kind": "polyline", "points": cs[0].tolist(), "radius": r, "closed": p["closed"]})
    parts = {f"{ctx.node_id}:{i}": {"kind": "polyline", "points": c.tolist(), "radius": r, "closed": p["closed"]}
             for i, c in enumerate(cs)}
    return _build(ctx, {"kind": "union", "children": list(parts)}, parts=parts)


@node("field_copy_to_points", "Field Copy to Points", "field", "field",
      inputs=[FIELD_IN, Socket("points", "geometry")], outputs=[FIELD_OUT],
      params={"scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.1, 4.0, 0.01, 3,
                                 help="Size of every copy (times the point's pscale, if it has one)"),
              "align": ParamSpec("Align to Normal", toggle=True,
                                 help="Turn each copy so its local +Z follows the point's N (greebles on a surface)"),
              "spin": ParamSpec("Random Spin", "°", 0.0, 360.0, 0.0, 360.0, 1.0, 1,
                                help="Turns each copy about its own Z by a random angle up to this"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                                help="Same seed, same spins, on every machine")},
      defaults={"scale": 1.0, "align": True, "spin": 0.0, "seed": 0},
      summary="A copy of the shape on each point[, {scale}× size]")  # fmt: skip
def _copy_to_points(ctx, inputs, p):
    """A copy of the field on every point: greebles, rivets, bolt rows, vents. Reads pscale (size) and N
    (direction, with Align to normal) or rot (Euler degrees, x y z) from the points. Union the result with a
    hull for greebles, or subtract it to drill a hole at every point. Copies are evaluated only near
    themselves, so thousands stay fast."""
    f = _need(ctx, inputs)
    g = inputs.get("points")
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'points'")
    P_ = g.P
    n = len(P_)
    if n == 0:
        raise GraphError(f"node {ctx.node_id!r}: the points input has no points")
    from ..fields.core.recipe import MAX_INSTANCES

    if n > MAX_INSTANCES:
        raise GraphError(f"node {ctx.node_id!r}: {n} points is more than {MAX_INSTANCES} copies")
    s = np.full(n, float(p["scale"]))
    try:
        if g.has_attrib("point", "pscale"):
            s = s * np.asarray(g.attrib("point", "pscale"), float).reshape(n, -1)[:, 0]
    except GeometryError:
        pass
    if np.any(s <= 0) or not np.all(np.isfinite(s)):
        raise GraphError(f"node {ctx.node_id!r}: every copy needs a size above 0 (check pscale)")
    Rs = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    if g.has_attrib("point", "rot"):
        rot = np.asarray(g.attrib("point", "rot"), float).reshape(n, -1)
        if rot.shape[1] != 3:
            raise GraphError(f"node {ctx.node_id!r}: rot must have 3 values (degrees about X, Y, Z)")
        Rs = np.stack([_rot(r) for r in rot])
    elif p["align"] and g.has_attrib("point", "N"):
        N = np.asarray(g.attrib("point", "N"), float).reshape(n, 3)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        up = np.where(np.abs(N[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        X = np.cross(up, N)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y = np.cross(N, X)
        Rs = np.stack([X, Y, N], axis=2)
    if p["spin"] > 0:
        from .geo_nodes import _hash_uniform

        ang = np.radians(_hash_uniform(np.arange(n), int(p["seed"]), 1)[:, 0] * float(p["spin"]))
        c, sn = np.cos(ang), np.sin(ang)
        Rz = np.zeros((n, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -sn, sn, c, 1.0
        Rs = Rs @ Rz
    from scipy.spatial.transform import Rotation

    eul = Rotation.from_matrix(Rs).as_euler("xyz", degrees=True)
    inst = np.concatenate([P_, s[:, None], eul], axis=1)
    return _build(ctx, {"kind": "scatter", "child": f.root, "instances": inst.tolist()}, [f])


_shape("field_lattice", "Field Lattice Fill",
       {"pattern": ParamSpec("Pattern", choices=("gyroid", "schwarz_p", "cubic"),
                             help="gyroid and schwarz_p: smooth curved walls (light, stiff infill); cubic: straight "
                                  "struts"),
        "cell": _len("Cell Size", "Size of one repeat of the lattice", 1e-4, (0.005, 0.2)),
        "thickness": _len("Thickness", "Wall or strut thickness", 1e-5, (0.0005, 0.02))},
       {"pattern": "gyroid", "cell": 0.05, "thickness": 0.004},
       lambda p: {"kind": "lattice", "pattern": p["pattern"], "cell": float(p["cell"]),
                  "thickness": float(p["thickness"])},
       "An endless lattice. Intersect it with a part for infill (keep a Field Shell of the part for its skin), or "
       "subtract it for a perforated look. Endless, so mesh it inside a part or with set bounds.",
       summary="A {pattern} lattice, {cell} cells, {thickness} walls")  # fmt: skip


# -- physical parts (F3) ----------------------------------------------------------------------------
FORMS = ("solid", "shell")


def _material_choices() -> tuple[str, ...]:
    from .params import STRUCTURAL_MATERIALS

    return STRUCTURAL_MATERIALS


@node("field_material", "Field Material", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"material": ParamSpec("Material", choices=_material_choices(),
                                    help="The real material this part is made of: weight, strength, how it bends, "
                                         "breaks and sounds"),
              "form": ParamSpec("Form", choices=FORMS,
                                help="solid: breaks into chunks or splinters; shell: a thin wall that bends and dents"),
              "thickness": _len("Thickness", "Wall thickness of a shell part (solid parts ignore it)", 0.0,
                                (0.0005, 0.02)),
              "grain": ParamSpec("Grain", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, vector=True,
                                 help="Wood: the direction the fibres run, in the part's own frame (it turns with the "
                                      "part); stone: across the bedding. 0 0 0 = along the part's longest side")},
      defaults={"material": "steel", "form": "solid", "thickness": 0.002, "grain": (0.0, 0.0, 0.0)},
      summary="Made of {material}, {form}")  # fmt: skip
def _material(ctx, inputs, p):
    """Makes the wired field one physical part: a real material (steel, oak, glass, ...), solid or shell, and the
    grain direction for wood. Every shape inside it carries the tag through booleans to its mesh faces
    (``material`` and ``part`` on each face) and into simulation (Field to Physical). A Field Material further
    upstream keeps its own tag: the innermost wins."""
    f = _need(ctx, inputs)
    grain = [float(v) for v in p["grain"]]
    if any(not np.isfinite(v) for v in grain):
        raise GraphError(f"node {ctx.node_id!r}: grain must be three numbers")
    tag = {"material": p["material"], "form": p["form"], "thickness": float(p["thickness"]), "grain": grain}
    if p["form"] == "shell" and tag["thickness"] <= 0:
        raise GraphError(f"node {ctx.node_id!r}: a shell part needs a thickness above 0")
    try:
        return {"field": f.tagged(ctx.node_id, tag)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


# -- inner structure (FS5) --------------------------------------------------------------------------
@node("field_inside", "Field Inside", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"kind": ParamSpec("Inside", choices=("rings", "layers", "ribs", "rebar", "core"),
                                help="rings: wood growth rings round the pith; layers: stone bedding; ribs: a "
                                     "hollow hull with ribs across it; rebar: steel bars cast in; core: a core "
                                     "along the middle (a cable)"),
              "axis": ParamSpec("Axis", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, vector=True,
                                help="Rings: along the pith; layers: across the bedding; ribs, bars, core: along "
                                     "them. 0 0 0 = along the part's longest side"),
              "spacing": _len("Spacing", "Ring width, layer thickness, from one rib or bar to the next (ribs: "
                                         "0 = a hollow chamber with no ribs)", 0.0, (0.001, 0.5)),
              "size": _len("Size", "Rib thickness, bar or core diameter", 0.0, (0.002, 0.1)),
              "wall": _len("Wall", "Ribs: the hull's wall thickness; rebar: concrete cover over the bars", 0.0,
                           (0.002, 0.1)),
              "origin": ParamSpec("Offset", **_V, help="Moves the pith, the first layer or the core off the "
                                                       "part's middle"),
              "material": ParamSpec("Material", choices=_material_choices(),
                                    help="What rebar and cores are made of (rings, layers and ribs are the part's "
                                         "own material)")},
      defaults={"kind": "rings", "axis": (0.0, 0.0, 0.0), "spacing": 0.004, "size": 0.012, "wall": 0.03,
                "origin": (0.0, 0.0, 0.0), "material": "steel"},
      summary="Fills the inside with {kind} of {material}")  # fmt: skip
def _inside(ctx, inputs, p):
    """What a part is like inside (FS5): wood growth rings, stone layers, a hollow hull with ribs, steel bars
    cast in concrete, a core in a cable. Breaks, cuts and melting show it on their new faces (rings and layers
    are the ``inside`` point value: a ring or layer boundary at every whole number), and it acts physically:
    rings guide wood cracks, and Field to Physical joins rebar to the broken concrete with the bond strength
    of ribbed bars, so the pieces hang on it. Rings and layers need a Field Material node upstream."""
    from ..fields import inside as I

    f = _need(ctx, inputs)
    try:
        return {"field": I.apply(f, ctx.node_id, p["kind"], axis=[float(v) for v in p["axis"]],
                                 spacing=float(p["spacing"]), size=float(p["size"]), wall=float(p["wall"]),
                                 origin=[float(v) for v in p["origin"]], material=p["material"])}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


# -- lasting damage (FS1) ---------------------------------------------------------------------------
_DAMAGE_MEMO: dict = {}  # (input field, edits, active set) -> damaged field: playback reuses it, and its meshes


@node("field_damage", "Field Damage", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"edits": ParamSpec("Damage", text=True, max_len=16_000_000,
                                 help="The damage so far (JSON): bullet holes, cuts, dents and scorch marks, each "
                                      "from its frame on. The damage tools and simulations add to it")},
      defaults={"edits": "[]"}, time_dependent=True,
      summary="Dents and cuts from the damage edits")
def _damage(ctx, inputs, p):
    """Lasting damage on a part: bullet holes, gouges and blade or chisel cuts taken away, dents pushed in with
    a raised lip, scorch and soot marks (the ``scorch`` face attribute). Each edit appears from its frame on,
    so a shot plays it back; every later mesh, splat and collider made from the field sees it. Thousands of
    holes stay cheap: each is a few numbers, exact at any resolution."""
    from ..fields import damage as D

    f = _need(ctx, inputs)
    try:
        edits = D.parse(p["edits"])
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    on = D.active(edits, ctx.frame)
    if not on:
        return {"field": f}
    key = (f.key(), ctx.node_id, p["edits"], tuple(on))
    hit = _DAMAGE_MEMO.get(key)
    if hit is None:
        hit = _build(ctx, D.recipe_node(f.root, [edits[i] for i in on]), [f])["field"]
        if len(_DAMAGE_MEMO) >= 8:
            _DAMAGE_MEMO.pop(next(iter(_DAMAGE_MEMO)))
        _DAMAGE_MEMO[key] = hit
    return {"field": hit}


@node("field_melt", "Field Melt", "field", "field", inputs=[FIELD_IN],
      outputs=[FIELD_OUT, Socket("drops", "geometry")],
      params={"heat": ParamSpec("Heat", text=True, max_len=1_000_000,
                                help="Heat sources (JSON list): torches with at, direction, power (W reaching the "
                                     "surface), radius (m) and start / end (s)"),
              "cell": _len("Band Cell", "Size of the thin band's cells: the smallest melted detail", 1e-4,
                           (0.0005, 0.02)),
              "material": ParamSpec("Material", text=True, max_len=64,
                                    help="What melts (a structural material name); empty = the part's own "
                                         "material from its Field Material node, else steel"),
              "start_temperature": ParamSpec("Start Temperature", "K", 1.0, 5000.0, 200.0, 1500.0, 1.0, 1,
                                             help="The part's temperature before the heat"),
              "liquid_until": ParamSpec("Liquid Above", "s", 0.0, 600.0, 0.0, 20.0, 0.1, 2,
                                        help="0: the drops output holds the drops melted so far. Above 0: it holds "
                                             "every drop up to this time on every frame, each with its birth time, "
                                             "so a Liquid From Points node can pour them into the liquid solver")},
      defaults={"heat": "[]", "cell": 0.002, "material": "", "start_temperature": 293.15, "liquid_until": 0.0},
      time_dependent=True,
      summary="Melts where heat is applied, {cell} cells")  # fmt: skip
def _melt(ctx, inputs, p):
    """Melting (FS2): heat takes material off the part through a thin band of correction tiles over the exact
    shape (memory follows the melted surface only), at the speed the heat can melt the part's material. The
    metal taken away leaves as liquid drops of the same mass (the drops output: points with mass, time and
    temperature) for the liquid solver."""
    from ..destruction.materials import structural
    from ..fields import melt as M

    f = _need(ctx, inputs)
    try:
        heat = M.parse_heat(p["heat"])
        name = p["material"].strip() or next((t["material"] for t in f.tags.values()), "steel")
        mat = structural(name)
        store, drops, masses, times = M.melt_at(f, heat, mat, ctx.frame, ctx.fps, float(p["cell"]),
                                                float(p["start_temperature"]))
        until = float(p.get("liquid_until", 0.0))
        if until > 0.0:  # every drop of the shot (its own run, so playing the field is not reset)
            _, drops, masses, times = M.melt_at(f, heat, mat, until * ctx.fps, ctx.fps, float(p["cell"]),
                                                float(p["start_temperature"]), tag="liquid", gather=True)
    except (FieldError, KeyError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    g = Geometry.from_points(drops)
    g.set_attrib("point", "mass", masses)
    g.set_attrib("point", "birth", times)
    g.set_attrib("point", "temperature", np.full(len(drops), mat.melting_point))
    if not store.tiles:
        return {"field": f, "drops": g}
    sid = store.register()
    reach = float(max(np.abs(t).max() for t in store.tiles.values()))
    return {"field": f.cached(("melt", sid), lambda: M.banded(f, sid, reach, ctx.node_id)), "drops": g}


@node("field_erode", "Field Erode", "field", "field", inputs=[FIELD_IN],
      outputs=[FIELD_OUT, Socket("grains", "geometry")],
      params={"jets": ParamSpec("Jets", text=True, max_len=1_000_000,
                                help="Water jets (JSON list): at, direction, speed (m/s), radius (m), start / end "
                                     "(s) and at_end to sweep the nozzle in a line"),
              "cell": _len("Band Cell", "Size of the thin band's cells: the smallest worn detail", 1e-4,
                           (0.0005, 0.02)),
              "material": ParamSpec("Material", text=True, max_len=64,
                                    help="What wears (a structural material name); empty = the part's own "
                                         "material from its Field Material node, else sandstone")},
      defaults={"jets": "[]", "cell": 0.002, "material": ""}, time_dependent=True,
      summary="Wears away under the jets, {cell} cells")  # fmt: skip
def _erode(ctx, inputs, p):
    """Erosion (FS2): a water jet wears the part where it hits, through the same thin band of tiles as melting,
    at a rate set by the jet's pressure and the material (sandstone wears, granite barely does); a moving
    nozzle cuts a groove that follows it. The worn stone leaves as sediment grains of the same mass (the grains
    output: points with mass and time)."""
    from ..destruction.materials import structural
    from ..fields import melt as M

    f = _need(ctx, inputs)
    try:
        jets = M.parse_jets(p["jets"])
        name = p["material"].strip() or next((t["material"] for t in f.tags.values()), "sandstone")
        store, grains, masses, times = M.erode_at(f, jets, structural(name), ctx.frame, ctx.fps, float(p["cell"]))
    except (FieldError, KeyError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    g = Geometry.from_points(grains)
    g.set_attrib("point", "mass", masses)
    g.set_attrib("point", "birth", times)
    if not store.tiles:
        return {"field": f, "grains": g}
    sid = store.register()
    reach = float(max(np.abs(t).max() for t in store.tiles.values()))
    return {"field": f.cached(("erode", sid), lambda: M.banded(f, sid, reach, ctx.node_id)), "grains": g}


# -- morphing and fusing (FS3) -----------------------------------------------------------------------
_METALS = ("aluminium", "steel", "cast_iron", "titanium", "sheet_steel", "spring_steel")


def _part_material(f: FieldModel, name: str, fallback: str):
    from ..destruction.materials import structural

    return structural(name.strip() or next((t["material"] for t in f.tags.values()), fallback))


def _temp(label, default_help, soft=(250.0, 2000.0)):
    return ParamSpec(label, "K", 1.0, 5000.0, soft[0], soft[1], 1.0, 1, help=default_help)


@node("field_weld", "Field Weld", "field", "field", inputs=[Socket("a", "field"), Socket("b", "field")],
      outputs=[FIELD_OUT],
      params={"temperature_a": _temp("Temperature A", "How hot part A is while they touch"),
              "temperature_b": _temp("Temperature B", "How hot part B is while they touch"),
              "start": ParamSpec("Touch At", "s", 0.0, 3600.0, 0.0, 10.0, 0.04, 2,
                                 help="When the parts start touching; the seam grows from then"),
              "material_a": ParamSpec("Material A", text=True, max_len=64,
                                      help="Empty = A's own material from its Field Material node, else steel"),
              "material_b": ParamSpec("Material B", text=True, max_len=64,
                                      help="Empty = B's own material from its Field Material node, else steel"),
              "max_radius": _len("Max Seam Radius", "Largest seam radius; 0 = half the thinner part's thickness", 0.0,
                                 (0.0, 0.05))},
      defaults={"temperature_a": 1500.0, "temperature_b": 1500.0, "start": 0.0, "material_a": "",
                "material_b": "", "max_radius": 0.0}, time_dependent=True,
      summary="Welds the two shapes at {temperature_a}")  # fmt: skip
def _weld(ctx, inputs, p):
    """Two hot parts that touch fuse into one part (FS3): a round seam joins them, growing with time as far as
    the heat soaks from the contact into the metal (2 sqrt(diffusivity x time)), scaled by how close the
    contact is to melting (nothing below 0.6 of the melting point). Small gaps the seam spans close."""
    from ..fields import fuse as U

    a, b = _need(ctx, inputs, "a"), _need(ctx, inputs, "b")
    try:
        ma = _part_material(a, p["material_a"], "steel")
        mb = _part_material(b, p["material_b"], "steel")
        cap = float(p["max_radius"]) or min(a.cached(("half",), lambda: U.half_thickness(a)),
                                            b.cached(("half",), lambda: U.half_thickness(b)))
        t = ctx.frame / ctx.fps - float(p["start"])
        r = U.weld_radius(float(p["temperature_a"]), ma, float(p["temperature_b"]), mb, t, cap)
    except (FieldError, KeyError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    rn = {"kind": "union", "children": [a.root, b.root], "blend": "sharp"}
    if r > 0:
        rn.update(blend="round", radius=float(np.float32(r)))  # rounded so playback reuses the same field
    return _build(ctx, rn, [a, b])


@node("field_morph", "Field Morph", "field", "field", inputs=[Socket("a", "field"), Socket("b", "field")],
      outputs=[FIELD_OUT],
      params={"amount": ParamSpec("Amount", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3,
                                  help="0 = A, 1 = B, in between = the shape between them (key it to animate)"),
              "keep_volume": ParamSpec("Keep Volume", toggle=True,
                                       help="On: the in-between holds the volume between A's and B's (the same as "
                                            "both when they match), so mass is kept"),
              "detail": ParamSpec("Volume Detail", "", 24, 160, 32, 128, 1, 0, integer=True,
                                  help="Grid cells across used to measure the volume")},
      defaults={"amount": 0.5, "keep_volume": True, "detail": 72},
      summary="Blends one shape {amount} of the way into the other")  # fmt: skip
def _morph(ctx, inputs, p):
    """Any two fields morph over time (FS3): the shape in between is (1 - amount) A + amount B, smooth all the
    way, moved out or in so its volume stays as A's and B's say (within 1%)."""
    from ..fields import fuse as U

    a, b = _need(ctx, inputs, "a"), _need(ctx, inputs, "b")
    try:
        return {"field": U.morph(a, b, float(p["amount"]), ctx.node_id, bool(p["keep_volume"]), int(p["detail"]))}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


_ICE_MEMO: dict = {}


@node("field_ice", "Field Ice", "field", "field", inputs=[FIELD_IN, Socket("water", "geometry")],
      outputs=[FIELD_OUT],
      params={"surface_temperature": _temp("Part Temperature", "How cold the part is (below 273 K ice grows)",
                                           (200.0, 273.0)),
              "start": ParamSpec("Wet At", "s", 0.0, 3600.0, 0.0, 60.0, 0.04, 2,
                                 help="When water starts freezing on it; the ice grows from then"),
              "thickness": _len("Thickness", "0 = grows with time from the part's coldness; above 0 = this much "
                                "ice from the start", 0.0, (0.0, 0.05)),
              "cell": _len("Band Cell", "Size of the ice band's cells: the smallest detail the ice follows", 1e-4,
                           (0.0005, 0.02)),
              "spread": _len("Water Spread", "How far each bit of water (the water input) wets around where it "
                             "landed", 1e-4, (0.001, 0.05))},
      defaults={"surface_temperature": 253.15, "start": 0.0, "thickness": 0.0, "cell": 0.002, "spread": 0.004},
      time_dependent=True,
      summary="Ice grows on a {surface_temperature} surface")  # fmt: skip
def _ice(ctx, inputs, p):
    """Freezing water coats a cold part in ice (FS3) that follows its surface into every hollow: as thick as
    water at 0 C freezes on a part that cold in the time since it got wet (Stefan's solution), or less where
    only a little water landed (wire points with mass, such as liquid particles, into water). The ice is a part
    of its own, tagged ice, for Field to Physical and the look."""
    from ..fields import fuse as U

    f = _need(ctx, inputs)
    try:
        h = float(p["thickness"]) or U.ice_thickness(float(p["surface_temperature"]),
                                                     ctx.frame / ctx.fps - float(p["start"]))
        cell = float(p["cell"])
        h = round(h / (0.05 * cell)) * 0.05 * cell  # a twentieth of a cell: playback reuses coats
        water, wkey = None, None
        g = inputs.get("water")
        if g is not None and g.count("point"):
            if "mass" not in g.attribs["point"]:
                raise FieldError("the water points need a mass attribute (kg)")
            pts = np.asarray(g.P, np.float64).reshape(-1, 3)
            ms = np.asarray(g.attribs["point"]["mass"], np.float64).reshape(-1)
            water, wkey = (pts, ms), hash((pts.tobytes(), ms.tobytes()))
        key = (f.key(), h, cell, float(p["spread"]), wkey, ctx.node_id)
        hit = _ICE_MEMO.get(key)
        if hit is None:
            hit = U.ice_coat(f, ctx.node_id, h, cell, water, float(p["spread"]))[0]
            if len(_ICE_MEMO) >= 8:
                _ICE_MEMO.pop(next(iter(_ICE_MEMO)))
            _ICE_MEMO[key] = hit
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"field": hit}


# -- growth (FS6) --------------------------------------------------------------------------------------------
_GROW_MEMO: dict = {}


@node("field_grow", "Field Grow", "field", "field", inputs=[FIELD_IN, Socket("seeds", "geometry")],
      outputs=[FIELD_OUT],
      params={"growth": ParamSpec("Growth", text=True, max_len=1_000_000,
                                  help="What grows (JSON list): kind rust / ice / frost / moss / crystals, start and "
                                       "end (s), time_scale (world seconds per shot second), rate (m/s by hand); "
                                       "ice: wind (m/s) and water (kg/m^3); crystals: material salt or quartz, "
                                       "seeds or count + seed"),
              "air_temperature": _temp("Air Temperature", "The air around the part", (230.0, 320.0)),
              "humidity": ParamSpec("Humidity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                                    help="Relative humidity of the air (frost, moss)"),
              "surface_temperature": ParamSpec("Part Temperature", "K", 0.0, 5000.0, 0.0, 320.0, 1.0, 1,
                                               help="How cold the part is (frost); 0 = the air's temperature"),
              "corrosivity": ParamSpec("Corrosivity", choices=("C1", "C2", "C3", "C4", "C5", "CX"),
                                       help="How hard the air rusts steel (ISO 9223): C1 dry indoors, C3 a town, "
                                            "C5 the coast or industry, CX offshore"),
              "cell": _len("Band Cell", "Size of the band's cells: the thinnest layer it shows well", 1e-4,
                           (0.0005, 0.02))},
      defaults={"growth": "[]", "air_temperature": 283.15, "humidity": 0.6, "surface_temperature": 0.0,
                "corrosivity": "C3", "cell": 0.002},
      time_dependent=True,
      summary="Growth at {humidity} humidity, {corrosivity} corrosion")  # fmt: skip
def _grow(ctx, inputs, p):
    """Growth (FS6): rust, ice, frost, moss and crystals grow out of the part over the shot, each a layer of its
    own material (only steel and iron rust; ice grows where it is below freezing and spray or rain hits; frost
    on a part colder than the air's frost point; moss on damp wood and stone; salt and quartz crystals from seed
    points, wired in or scattered). The layers live in thin band tiles over the exact shape, add their mass and
    change what the part collides with. Each frame is worked out from the time alone, so jumping to a frame
    gives what playing does."""
    from ..fields import grow as G

    f = _need(ctx, inputs)
    g = inputs.get("seeds")
    seeds = np.asarray(g.P, np.float64).reshape(-1, 3) if g is not None and g.count("point") else None
    t = ctx.frame / ctx.fps
    climate = G.Climate(float(p["air_temperature"]), float(p["humidity"]), float(p["surface_temperature"]),
                        str(p["corrosivity"]))
    key = (f.key(), p["growth"], repr(climate), round(t, 6), float(p["cell"]),
           None if seeds is None else seeds.tobytes(), ctx.node_id)
    hit = _GROW_MEMO.get(key)
    if hit is None:
        try:
            hit = G.grow(f, G.parse_growth(p["growth"], seeds), climate, t, float(p["cell"]), ctx.node_id).field
        except (FieldError, TypeError, ValueError) as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        if len(_GROW_MEMO) >= 8:
            _GROW_MEMO.pop(next(iter(_GROW_MEMO)))
        _GROW_MEMO[key] = hit
    return {"field": hit}


_HARD_MEMO: dict = {}


@node("field_harden", "Field From Liquid", "field", "field", inputs=[Socket("geometry", "geometry")],
      outputs=[FIELD_OUT],
      params={"points": ParamSpec("Frozen Liquid", text=True, max_len=5_000_000,
                                  help="Frozen particles (JSON rows x, y, z, mass kg, time s), written by "
                                       "field_harden_from_sim; used when no points are wired in"),
              "material": ParamSpec("Material", choices=(*_METALS, "ice"),
                                    help="What the liquid hardens into: its solid density sets the volume"),
              "cell": _len("Band Cell", "Size of the solid's cells: the smallest detail it keeps", 1e-4,
                           (0.0005, 0.02))},
      defaults={"points": "[]", "material": "aluminium", "cell": 0.002}, time_dependent=True,
      summary="{material} set solid from the liquid")  # fmt: skip
def _harden(ctx, inputs, p):
    """Liquid that cooled and set becomes a solid part (FS3): poured metal that froze in the liquid solver (a
    liquid with Hardens as set) keeps the shape it set in, with its mass at the solid's density (metal shrinks
    as it sets). Points come from the wire (mass, and frozen = the time each set) or from the Frozen liquid
    rows; only those frozen by this frame count. Tagged with the material for Field to Physical."""
    import json

    from ..destruction.materials import structural
    from ..fields import fuse as U

    g = inputs.get("geometry")
    try:
        if g is not None and g.count("point"):
            have = g.attribs["point"]
            if "mass" not in have:
                raise FieldError("the points need a mass attribute (kg)")
            pts = np.asarray(g.P, np.float64).reshape(-1, 3)
            rows = np.column_stack([pts, np.asarray(have["mass"], np.float64).reshape(-1),
                                    np.asarray(have["frozen"], np.float64).reshape(-1) if "frozen" in have
                                    else np.zeros(len(pts))])
        else:
            try:
                rows = np.asarray(json.loads(p["points"] or "[]"), np.float64).reshape(-1, 5)
            except ValueError:
                raise FieldError("Frozen liquid must be a JSON list of [x, y, z, mass, time] rows") from None
        if not np.all(np.isfinite(rows[:, :4])) or np.any(rows[:, 3] < 0):
            raise FieldError("frozen liquid rows need finite positions and a mass of 0 or more")
        now = rows[rows[:, 4] <= ctx.frame / ctx.fps + 1e-9]
        if not len(now) or now[:, 3].sum() <= 0:  # nothing set yet: a speck too small to mesh, not an error
            at = rows[:, :3].mean(0) if len(rows) else np.zeros(3)
            return _build(ctx, {"kind": "sphere", "radius": 1e-9, "transform": {"translate": [float(v) for v in at]}})
        mat = structural(p["material"])
        key = (now.tobytes(), p["material"], float(p["cell"]), ctx.node_id)
        hit = _HARD_MEMO.get(key)
        if hit is None:
            f, _ = U.solid_from_points(now[:, :3], now[:, 3], mat.density, ctx.node_id, float(p["cell"]))
            hit = f.tagged(ctx.node_id, {"material": p["material"], "form": "solid", "thickness": 0.0,
                                         "grain": [0.0, 0.0, 0.0]})
            if len(_HARD_MEMO) >= 8:
                _HARD_MEMO.pop(next(iter(_HARD_MEMO)))
            _HARD_MEMO[key] = hit
    except (FieldError, KeyError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"field": hit}


# -- output ---------------------------------------------------------------------------------------
@node("field_to_mesh", "Field to Mesh", "field", "field", inputs=[FIELD_IN], outputs=[GEO_OUT],
      params={"resolution": ParamSpec("Resolution", "", 8, 600, 16, 400, 1, 0, integer=True,
                                      help="Cells along the longest side of the bounds; more keeps finer detail"),
              "sharp": ParamSpec("Sharp Edges", toggle=True, help="On: edges and corners stay sharp (vertices go "
                                 "where the surfaces meet). Off: everything is softly rounded"),
              "faces": ParamSpec("Faces", choices=("triangles", "quads"),
                                 help="Triangles follow sharp edges best; quads are half as many faces"),
              "bounds": ParamSpec("Bounds", choices=("auto", "box"),
                                  help="auto: the field's own size; box: mesh only inside Min to Max (the cut stays "
                                       "closed)"),
              "bounds_min": ParamSpec("Min", **_V), "bounds_max": ParamSpec("Max", **_V)},
      defaults={"resolution": 128, "sharp": True, "faces": "triangles", "bounds": "auto",
                "bounds_min": (-1.0, -1.0, -1.0), "bounds_max": (1.0, 1.0, 1.0)},
      summary="Meshes the shape at {resolution} cells across, {faces}")  # fmt: skip
def _to_mesh(ctx, inputs, p):
    """Turns a field into a closed polygon mesh. Points get N (the exact normal); faces get shape (the name
    of the field node that made them) and shape_id. Group faces by shape with Group Create or Blast."""
    f = _need(ctx, inputs)
    lo = hi = None
    if p["bounds"] == "box":
        lo, hi = np.asarray(p["bounds_min"], np.float64), np.asarray(p["bounds_max"], np.float64)
        if np.any(hi <= lo):
            raise GraphError(f"node {ctx.node_id!r}: Max must be above Min on every axis")
        try:
            box = FieldModel.build(f"{ctx.node_id}:bounds", {"kind": "box", "size": list(hi - lo),
                                                             "transform": {"translate": list(0.5 * (lo + hi))}})
            f = FieldModel.build(f"{ctx.node_id}:clip", {"kind": "intersect", "children": [f.root, box.root]},
                                 [f, box])
        except FieldError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    res = int(round(p["resolution"]))
    # made once per field: a damaged part playing back meshes only when its damage changes
    key = ("mesh", res, p["sharp"], p["faces"], None if lo is None else (tuple(lo), tuple(hi)), ctx.node_id)
    return {"geometry": f.cached(key, lambda: field_geometry(f, res, sharp=p["sharp"], quads=p["faces"] == "quads",
                                                             lo=lo, hi=hi, who=ctx.node_id))}


def field_geometry(f: FieldModel, resolution: int, *, sharp: bool = True, quads: bool = False, lo=None, hi=None,
                   who: str = "field") -> Geometry:
    """Mesh a field into Geometry with point N and prim shape / shape_id."""
    if lo is None:
        lo, hi = f.bounds()
        if float(np.max(hi - lo)) > MAX_EXTENT:
            raise GraphError(f"node {who!r}: the field is endless (a half space?); set Bounds to box and give "
                             "Min and Max")
        pad = 2.0 * float(np.max(hi - lo)) / resolution
        lo, hi = lo - pad, hi + pad
    try:
        V, Q, _cell, N = mesh_field(f.distance, f.gradient, lo, hi, resolution, sharp=sharp,
                                    lipschitz=f.lipschitz(), normals=True)
    except FieldError as e:
        raise GraphError(f"node {who!r}: {e}") from None
    prims = Q if quads else split_quads(Q, V, normals=N)
    g = Geometry.from_polys(V, prims)
    if len(V):
        g.set_attrib("point", "N", N)
    if len(prims):
        # the shape that owns each quad's centre owns the quad (and both its triangles)
        _, owner = f.evaluate(V[Q].mean(axis=1))
        if not quads:
            owner = np.repeat(owner, 2)
        names = np.array(f.shape_names(), dtype=object)
        g.set_attrib("prim", "shape_id", owner.astype(np.int64)[:, None], type="int")
        g.set_attrib("prim", "shape", names[owner], type="string")
        if f.tags:
            tags = f.tags
            parts = np.array(f.shape_parts(), dtype=object)
            mats = np.array([tags[q]["material"] if q else "" for q in parts], dtype=object)
            g.set_attrib("prim", "part", parts[owner], type="string")
            g.set_attrib("prim", "material", mats[owner], type="string")
        from ..fields.inside import point_values

        ins = point_values(f, V)
        if ins is not None:  # ring or layer number per point (0 on parts without one): shows on cut faces
            g.set_attrib("point", "inside", ins[:, None])
        marks = f.marks(V[Q].mean(axis=1))
        if marks is not None:
            g.set_attrib("prim", "scorch", (marks if quads else np.repeat(marks, 2))[:, None])
    return g


def unpainted(f: FieldModel) -> FieldModel:
    """The field under ``f``'s paint when ``f`` is Field Paint's result (the same surface, and it outlives every brush
    stroke), else ``f``: what a view of the surface alone is made from and kept with."""
    from ..fields.core.recipe import EXTERNALS

    while True:
        root = f.nodes[f.root]
        if root.get("kind") != "external" or root.get("transform"):
            return f
        plain = getattr(EXTERNALS.get(root["ref"]), "unpainted", None)
        if plain is None:
            return f
        f = plain


def view_bricks(f: FieldModel, cells: int, edges: bool):
    """The field as a U1 brick store for viewing (``cells`` level-0 cells along its longest side; sharp-edge planes
    with ``edges``), made once per field and size. The viewport traces it (app/field_store.py) and the Spreadsheet and
    node previews read its surface: a field is never meshed for viewing; the mesher is for export (Field to Mesh)."""
    from ..unified.bricks import EDGE_ANGLE, BrickStore

    plain = unpainted(f)
    if plain is not f:  # Field Paint: the same surface, whose bricks outlive every brush stroke
        return view_bricks(plain, cells, edges)

    def make():
        from .import_nodes import store_of

        st = store_of(f)
        if st is not None and getattr(st, "terrain_tile", None) is not None:
            # a terrain tile (Terrain to Field Model) is already view bricks: drawn directly, any size (one with fine
            # ground round the camera: its whole tile at the far cell)
            view = getattr(st, "view_store", None)  # made when the Solid view asks: a final render never does
            return st if view is None else view()
        lo, hi = f.bounds()
        ext = float(np.max(np.asarray(hi, np.float64) - np.asarray(lo, np.float64)))
        if not np.isfinite(ext) or ext <= 0:
            raise FieldError("the field has no size (empty, or endless like a half space)")
        if ext > MAX_EXTENT:
            raise FieldError("the field is endless (a half space?); intersect it with a box to see it")
        return BrickStore.from_field(f, ext / cells, edges=EDGE_ANGLE if edges else None)

    return f.cached(("bricks", int(cells), bool(edges)), make)


def preview_geometry(f: FieldModel) -> Geometry:
    """What the Spreadsheet, node previews and ``geometry`` show for a field node: one point per surface cell of
    its quick brick store (U2 surface view), with N and the shape that made it (made once per field). Points, not
    a mesh: meshing is an export step (Field to Mesh)."""

    def make():
        from ..unified.views import surface

        try:
            st = view_bricks(f, PREVIEW_RESOLUTION, False)
            lv = 0
            if getattr(st, "terrain_tile", None) is not None:  # a terrain tile is its full store: preview a coarse level
                while lv + 1 < len(st.levels) and len(st.levels[lv].coord) > PREVIEW_BRICKS:
                    lv += 1
            sv = surface(st, lv)
        except FieldError as e:
            raise GraphError(f"node {f.root!r}: {e}") from None
        g = Geometry.from_points(sv.P)
        if len(sv.P):
            g.set_attrib("point", "N", np.asarray(sv.N, np.float64))
            _, owner = f.evaluate(sv.P)
            names = np.array(f.shape_names(), dtype=object)
            g.set_attrib("point", "shape_id", owner.astype(np.int64)[:, None], type="int")
            g.set_attrib("point", "shape", names[owner], type="string")
            if f.tags:  # the physical parts and their materials (Field Material), as the export mesh carries them
                tags = f.tags
                parts = np.array(f.shape_parts(), dtype=object)
                mats = np.array([tags[q]["material"] if q else "" for q in parts], dtype=object)
                g.set_attrib("point", "part", parts[owner], type="string")
                g.set_attrib("point", "material", mats[owner], type="string")
            from ..fields.inside import point_values

            ins = point_values(f, sv.P)
            if ins is not None:  # ring or layer number (Field Inside)
                g.set_attrib("point", "inside", ins[:, None])
            marks = f.marks(sv.P)
            if marks is not None:  # scorch from damage and melting
                g.set_attrib("point", "scorch", np.asarray(marks)[:, None])
        return g

    return f.cached(("preview", PREVIEW_RESOLUTION), make)
