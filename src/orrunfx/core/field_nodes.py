# SPDX-License-Identifier: GPL-3.0-or-later
"""Field nodes: hard-surface modeling with signed distance fields (docs/FIELD_MODELING.md).

A ``field`` wire carries a :class:`~orrunfx.fields.model.FieldModel`, an exact formula tree. Shape nodes start
one, operation nodes (booleans with fillet and chamfer seams, grooves, shells, mirrors, arrays) grow it, and
Field to Mesh turns it into polygons at the resolution asked for. Every node adds one recipe node named after
itself, so each face of the mesh can say which node made it (the ``shape`` attribute).

The maths is the character core's field modeler (``splatchar.model``); these nodes only build its recipes.
"""

from __future__ import annotations

import numpy as np

from ..fields.mesh import mesh_field, split_quads
from ..fields.model import FieldError, FieldModel
from .geometry import Geometry
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

FIELD_IN = Socket("field", "field")
FIELD_OUT = Socket("field", "field")
GEO_OUT = Socket("geometry", "geometry")
PREVIEW_RESOLUTION = 64  # cells across for the display flag's quick mesh
MAX_EXTENT = 500.0  # metres; past this the bounds are endless (a half space) and must be set by hand

_V = dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)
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


def _build(ctx, rnode: dict, inputs: list[FieldModel] = ()) -> dict:
    try:
        return {"field": FieldModel.build(ctx.node_id, rnode, list(inputs))}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def _need(ctx, inputs, name="field") -> FieldModel:
    f = inputs.get(name)
    if f is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return f


def _shape(name, label, params, defaults, make, doc):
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
    node(name, label, "field", "field", outputs=[FIELD_OUT], params=params, defaults=defaults)(cook)


# -- shapes ---------------------------------------------------------------------------------------
_shape("field_box", "Field Box",
       {"size": ParamSpec("Size", "m", 1e-5, 10_000.0, 0.01, 4.0, 0.01, 4, vector=True, help="Full width, depth, height"),
        "corner_radius": _len("Corner radius", "Rounds every edge and corner (0 keeps them sharp)", 0.0, (0.0, 0.2))},
       {"size": (1.0, 1.0, 1.0), "corner_radius": 0.0},
       lambda p: {"kind": "box", "size": [float(v) for v in p["size"]], "round": float(p["corner_radius"])},
       "A box with exact sharp or rounded edges.")  # fmt: skip
_shape("field_sphere", "Field Sphere", {"radius": _len("Radius", "Radius of the ball")}, {"radius": 0.5},
       lambda p: {"kind": "sphere", "radius": float(p["radius"])}, "A ball.")
_shape("field_cylinder", "Field Cylinder",
       {"radius": _len("Radius", "Radius of the round side"), "height": _len("Height", "Length along its axis (local Z)"),
        "edge_radius": _len("Edge radius", "Rounds the two rims (0 keeps them sharp)", 0.0, (0.0, 0.2))},
       {"radius": 0.25, "height": 1.0, "edge_radius": 0.0},
       lambda p: {"kind": "cylinder", "radius": float(p["radius"]), "height": float(p["height"]),
                  "round": float(p["edge_radius"])},
       "A capped cylinder along local Z; rotate it to bore along another axis.")  # fmt: skip
_shape("field_cone", "Field Cone",
       {"bottom_radius": _len("Bottom radius", "Radius at the bottom (local -Z)", 0.0),
        "top_radius": _len("Top radius", "Radius at the top (0 for a point)", 0.0),
        "height": _len("Height", "Length along local Z")},
       {"bottom_radius": 0.4, "top_radius": 0.1, "height": 1.0},
       lambda p: {"kind": "cone", "radius1": float(p["bottom_radius"]), "radius2": float(p["top_radius"]),
                  "height": float(p["height"])},
       "A capped cone or frustum along local Z.")  # fmt: skip
_shape("field_torus", "Field Torus",
       {"major_radius": _len("Ring radius", "From the centre to the middle of the tube"),
        "minor_radius": _len("Tube radius", "Radius of the tube")},
       {"major_radius": 0.4, "minor_radius": 0.1},
       lambda p: {"kind": "torus", "major": float(p["major_radius"]), "minor": float(p["minor_radius"])},
       "A ring in the local XY plane.")  # fmt: skip
_shape("field_capsule", "Field Capsule",
       {"length": _len("Length", "Between the centres of the two round ends (local Z)", 0.0),
        "radius": _len("Radius", "Radius of the body and ends")},
       {"length": 0.6, "radius": 0.15},
       lambda p: {"kind": "capsule", "a": [0.0, 0.0, -0.5 * float(p["length"])],
                  "b": [0.0, 0.0, 0.5 * float(p["length"])], "radius": float(p["radius"])},
       "A rod with round ends along local Z.")  # fmt: skip
_shape("field_half_space", "Field Half Space",
       {"offset": ParamSpec("Offset", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, 4,
                            help="Moves the cutting plane along its normal")},
       {"offset": 0.0},
       lambda p: {"kind": "halfspace", "normal": [0.0, 0.0, 1.0], "offset": float(p["offset"])},
       "Everything below a plane (local Z up). Use it to slice: intersect, or subtract it. It is endless, so "
       "Field to Mesh needs set bounds if it is not cut by a bounded shape.")  # fmt: skip


# -- operations -----------------------------------------------------------------------------------
_BLEND = ParamSpec("Seam", choices=("sharp", "round", "chamfer", "smooth"),
                   help="sharp: a hard edge; round: a fillet of the radius; chamfer: a 45° bevel of the radius; "
                        "smooth: a soft organic blend")
_RADIUS = _len("Radius", "Size of the fillet, chamfer or blend at the seam", 0.0, (0.0, 0.1))


@node("field_boolean", "Field Boolean", "field", "field",
      inputs=[Socket("a", "field"), Socket("b", "field", multi=True)], outputs=[FIELD_OUT],
      params={"mode": ParamSpec("Mode", choices=("union", "subtract", "intersect"),
                                help="union: join; subtract: cut every B out of A; intersect: keep the overlap"),
              "seam": _BLEND, "radius": _RADIUS},
      defaults={"mode": "union", "seam": "sharp", "radius": 0.0})
def _boolean(ctx, inputs, p):
    """Join, cut or overlap fields, with a sharp, filleted, chamfered or smooth seam. Each field in B is
    combined with the result in turn, so every cutter gets its own seam. A face cut by B belongs to B."""
    a = _need(ctx, inputs, "a")
    bs = [b for b in (inputs.get("b") or []) if b is not None]
    if not bs:
        return {"field": a}  # nothing to combine with yet: pass A through
    rn = {"kind": p["mode"], "children": [a.root, *[b.root for b in bs]], "blend": p["seam"],
          "radius": float(p["radius"])}
    return _build(ctx, rn, [a, *bs])


@node("field_groove", "Field Groove", "field", "field",
      inputs=[Socket("field", "field"), Socket("guide", "field")], outputs=[FIELD_OUT],
      params={"depth": _len("Depth", "How deep the channel cuts in", 1e-5, (0.0005, 0.05)),
              "width": _len("Half width", "Half the channel's width", 1e-5, (0.0005, 0.02))},
      defaults={"depth": 0.005, "width": 0.002})
def _groove(ctx, inputs, p):
    """Panel lines: cut a channel into the field wherever the guide's surface crosses it. A thin box, a
    plane (half space) or a ring as the guide gives a straight, flat or round panel line."""
    f, g = _need(ctx, inputs), _need(ctx, inputs, "guide")
    return _build(ctx, {"kind": "groove", "children": [f.root, g.root], "depth": float(p["depth"]),
                        "width": float(p["width"])}, [f, g])


def _unary(name, label, params, defaults, make, doc):
    def cook(ctx, inputs, p):
        f = _need(ctx, inputs)
        return _build(ctx, {**make(p), "child": f.root}, [f])

    cook.__doc__ = doc
    node(name, label, "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT], params=params, defaults=defaults)(cook)


_unary("field_shell", "Field Shell",
       {"thickness": _len("Thickness", "Wall thickness, centred on the surface", 1e-5, (0.0005, 0.05))},
       {"thickness": 0.01}, lambda p: {"kind": "shell", "thickness": float(p["thickness"])},
       "Hollows the solid into a wall of this thickness around its surface. Cut it open with a Field Boolean to "
       "see inside.")  # fmt: skip
_unary("field_offset", "Field Offset",
       {"amount": ParamSpec("Amount", "m", -10.0, 10.0, -0.05, 0.05, 0.001, 4,
                            help="Grows the solid (positive, rounding outer edges) or shrinks it (negative)")},
       {"amount": 0.005}, lambda p: {"kind": "offset", "amount": float(p["amount"])},
       "Grows or shrinks the solid by a distance everywhere.")  # fmt: skip
_AXES = {"x": 0, "y": 1, "z": 2}
_unary("field_mirror", "Field Mirror",
       {"axis": ParamSpec("Axis", choices=tuple(_AXES), help="Mirror across the plane through the origin square "
                                                             "to this axis: the positive side is copied to the negative")},
       {"axis": "x"}, lambda p: {"kind": "mirror", "axis": _AXES[p["axis"]]},
       "Makes the part symmetric: what is on the positive side of the axis appears mirrored on the negative "
       "side.")  # fmt: skip
_unary("field_array", "Field Array",
       {"count": ParamSpec("Count", "", 1, 256, 1, 32, 1, 0, integer=True, help="How many copies"),
        "step": ParamSpec("Step", **_V, help="Offset from one copy to the next")},
       {"count": 4, "step": (0.3, 0.0, 0.0)},
       lambda p: {"kind": "array", "count": int(round(p["count"])), "step": [float(v) for v in p["step"]]},
       "Copies in a row (vents, bolts, ribs). Copies may overlap; they join.")  # fmt: skip
_unary("field_radial", "Field Radial Array",
       {"count": ParamSpec("Count", "", 1, 256, 1, 32, 1, 0, integer=True, help="Copies around the circle"),
        "axis": ParamSpec("Axis", choices=tuple(_AXES), help="The axis they turn around (through the origin)")},
       {"count": 6, "axis": "z"},
       lambda p: {"kind": "radial", "count": int(round(p["count"])), "axis": _AXES[p["axis"]]},
       "Copies around an axis (bolt circles, turbine blades, spokes).")  # fmt: skip
_unary("field_displace", "Field Surface Pattern",
       {"pattern": ParamSpec("Pattern", choices=("knurl", "ripples", "bumps"), help="The relief pattern"),
        "amplitude": ParamSpec("Depth", "m", -0.1, 0.1, -0.005, 0.005, 0.0001, 5, help="How far the relief goes"),
        "scale": _len("Spacing", "Size of one repeat of the pattern", 1e-5, (0.001, 0.1))},
       {"pattern": "knurl", "amplitude": 0.0005, "scale": 0.004},
       lambda p: {"kind": "displace", "pattern": p["pattern"], "amplitude": float(p["amplitude"]),
                  "scale": float(p["scale"])},
       "A relief on the surface: knurled grips, ripples, bumps.")  # fmt: skip


@node("field_transform", "Field Transform", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"translate": ParamSpec("Move", **_V), "rotate": _ROT,
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.1, 4.0, 0.01, 3, help="Uniform scale (fields keep exact "
                                                                                  "distances only with one scale)")},
      defaults={"translate": (0.0, 0.0, 0.0), "rotate": (0.0, 0.0, 0.0), "scale": 1.0})  # fmt: skip
def _transform(ctx, inputs, p):
    """Moves, turns and scales a whole field (scale first, then rotation, then move)."""
    f = _need(ctx, inputs)
    t = {"translate": [float(v) for v in p["translate"]], "rotate": [float(v) for v in p["rotate"]],
         "scale": float(p["scale"])}
    return _build(ctx, {"kind": "union", "children": [f.root], "transform": t}, [f])


# -- output ---------------------------------------------------------------------------------------
@node("field_to_mesh", "Field to Mesh", "field", "field", inputs=[FIELD_IN], outputs=[GEO_OUT],
      params={"resolution": ParamSpec("Resolution", "", 8, 600, 16, 400, 1, 0, integer=True,
                                      help="Cells along the longest side of the bounds; more keeps finer detail"),
              "sharp": ParamSpec("Sharp edges", toggle=True, help="On: edges and corners stay sharp (vertices go "
                                 "where the surfaces meet). Off: everything is softly rounded"),
              "faces": ParamSpec("Faces", choices=("triangles", "quads"),
                                 help="Triangles follow sharp edges best; quads are half as many faces"),
              "bounds": ParamSpec("Bounds", choices=("auto", "box"),
                                  help="auto: the field's own size; box: mesh only inside Min to Max (the cut stays "
                                       "closed)"),
              "bounds_min": ParamSpec("Min", **_V), "bounds_max": ParamSpec("Max", **_V)},
      defaults={"resolution": 128, "sharp": True, "faces": "triangles", "bounds": "auto",
                "bounds_min": (-1.0, -1.0, -1.0), "bounds_max": (1.0, 1.0, 1.0)})  # fmt: skip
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
    return {"geometry": field_geometry(f, int(round(p["resolution"])), sharp=p["sharp"],
                                       quads=p["faces"] == "quads", lo=lo, hi=hi, who=ctx.node_id)}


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
        V, Q, _cell = mesh_field(f.distance, f.gradient, lo, hi, resolution, sharp=sharp, lipschitz=f.lipschitz())
    except FieldError as e:
        raise GraphError(f"node {who!r}: {e}") from None
    prims = Q if quads else split_quads(Q, V, f.distance)
    g = Geometry.from_polys(V, prims)
    if len(V):
        g.set_attrib("point", "N", f.gradient(V))
    if len(prims):
        centre = V[prims].mean(axis=1)
        _, owner = f.evaluate(centre)
        names = np.array([s.split(":")[-1] if ":" in s else s for s in f.shapes()], dtype=object)
        g.set_attrib("prim", "shape_id", owner.astype(np.int64)[:, None], type="int")
        g.set_attrib("prim", "shape", names[owner], type="string")
    return g


def preview_geometry(f: FieldModel) -> Geometry:
    """The quick mesh the display flag and Spreadsheet show for a field node (made once per field)."""
    return f.cached(("preview", PREVIEW_RESOLUTION), lambda: field_geometry(f, PREVIEW_RESOLUTION, who=f.root))
