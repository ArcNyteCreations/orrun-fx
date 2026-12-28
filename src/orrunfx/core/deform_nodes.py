# SPDX-License-Identifier: GPL-3.0-or-later
"""Deform nodes: Simple Deform (bend, twist, taper, stretch), Wave, Lattice, Texture Displace and Shrinkwrap.

Each is a domain warp on the field (the field core's ``deform`` kind), so the result stays a distance bound and the
whole chain stays editable. Bend and twist angles cover the input's length along the axis, as in Blender's
Simple Deform; the lattice box fits the input's bounds. docs/FIELD_MODELING.md "Deforms".
"""

from __future__ import annotations

import json

import numpy as np

from .field_nodes import FIELD_IN, FIELD_OUT, _build, _len, _need
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

_AXES = {"x": 0, "y": 1, "z": 2}
_AXIS = ParamSpec("Axis", choices=tuple(_AXES), help="The axis the deform runs along")


def _bounds(f) -> tuple[np.ndarray, np.ndarray]:
    return f.recipe().bounds()


@node("field_simple_deform", "Field Simple Deform", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"mode": ParamSpec("Mode", choices=("bend", "twist", "taper", "stretch"),
                                help="bend: curl along the axis; twist: turn about it; taper: grow or shrink along "
                                     "it; stretch: lengthen it (keeping the volume)"),
              "angle": ParamSpec("Angle", "°", -3600.0, 3600.0, -360.0, 360.0, 1.0, 1,
                                 help="Bend or twist over the part's whole length"),
              "factor": ParamSpec("Factor", "", -0.95, 20.0, -0.9, 3.0, 0.01, 3,
                                  help="Taper: size change from one end to the other; stretch: length change"),
              "axis": _AXIS,
              "toward": ParamSpec("Bend Direction", choices=tuple(_AXES), help="The axis a bend curls toward")},
      defaults={"mode": "bend", "angle": 45.0, "factor": 0.5, "axis": "x", "toward": "z"},
      summary="{mode} along {axis}")  # fmt: skip
def _simple(ctx, inputs, p):
    """Bend, twist, taper or stretch a part along an axis, like Blender's Simple Deform. Angles cover the part's
    whole length; amount 0 leaves it as it is. The surface stays a true distance bound."""
    f = _need(ctx, inputs)
    lo, hi = _bounds(f)
    ax = _AXES[p["axis"]]
    length = max(float(hi[ax] - lo[ax]), 1e-6)
    mode = p["mode"]
    if mode == "bend":
        to = _AXES[p["toward"]]
        if to == ax:
            raise GraphError(f"node {ctx.node_id!r}: bend toward must differ from the axis")
        rn = {"op": "bend", "angle": float(p["angle"]), "length": length, "axis": ax, "toward": to}
    elif mode == "twist":
        rn = {"op": "twist", "angle": float(p["angle"]) / length, "axis": ax}
    elif mode == "taper":
        rn = {"op": "taper", "amount": float(p["factor"]) / length, "axis": ax}
    else:
        rn = {"op": "stretch", "factor": max(1.0 + float(p["factor"]), 0.05), "axis": ax, "volume": True}
    return _build(ctx, {"kind": "deform", "child": f.root, **rn}, [f])


@node("field_wave", "Field Wave", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"amplitude": ParamSpec("Height", "m", -1.0, 1.0, -0.1, 0.1, 0.001, 4, help="How far the wave moves it"),
              "wavelength": _len("Wavelength", "Length of one wave", 1e-4, (0.01, 1.0)),
              "phase": ParamSpec("Phase", "°", -3600.0, 3600.0, -180.0, 180.0, 1.0, 1, help="Slides the wave along"),
              "axis": _AXIS,
              "toward": ParamSpec("Direction", choices=tuple(_AXES), help="The direction the wave pushes")},
      defaults={"amplitude": 0.02, "wavelength": 0.2, "phase": 0.0, "axis": "x", "toward": "z"},
      summary="Waves {amplitude} high, {wavelength} long")  # fmt: skip
def _wave(ctx, inputs, p):
    """Ripple a part with a sine wave running along one axis and pushing along another (corrugation, a flag)."""
    f = _need(ctx, inputs)
    ax, to = _AXES[p["axis"]], _AXES[p["toward"]]
    if to == ax:
        raise GraphError(f"node {ctx.node_id!r}: the wave must push along another axis than it runs")
    return _build(ctx, {"kind": "deform", "child": f.root, "op": "wave", "amplitude": float(p["amplitude"]),
                        "wavelength": float(p["wavelength"]), "phase": float(p["phase"]), "axis": ax,
                        "toward": to}, [f])  # fmt: skip


def _points(ctx, text: str, count: int) -> list:
    try:
        pts = json.loads(text) if text.strip() else []
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: points are not JSON ({e})") from None
    if not pts:
        return [[0.0, 0.0, 0.0]] * count
    if len(pts) != count or any(len(q) != 3 for q in pts):
        raise GraphError(f"node {ctx.node_id!r}: needs {count} points of [x, y, z], got {len(pts)}")
    return [[float(v) for v in q] for q in pts]


@node("field_lattice_deform", "Field Lattice", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"counts": ParamSpec("Points", "", 2, 4, 2, 4, 1, 0, vector=True,
                                  help="Lattice points along x, y and z (2 to 4)"),
              "offsets": ParamSpec("Offsets", text=True, max_len=20_000,
                                   help="How far each lattice point moved, as JSON [[x, y, z], ...], x fastest. "
                                        "Empty: the lattice at rest"),
              "margin": _len("Margin", "Room around the part inside the lattice box", 0.0, (0.0, 0.1))},
      defaults={"counts": (3, 3, 3), "offsets": "", "margin": 0.01},
      summary="A lattice around the part")  # fmt: skip
def _lattice(ctx, inputs, p):
    """Shape a part by moving the points of a lattice around it (a Bezier volume). The lattice box fits the part
    plus the margin; the lattice at rest leaves it as it is. Edit mode drags the points."""
    f = _need(ctx, inputs)
    lo, hi = _bounds(f)
    c = [int(round(v)) for v in p["counts"]]
    if not all(2 <= v <= 4 for v in c):
        raise GraphError(f"node {ctx.node_id!r}: lattice points must be 2 to 4 per axis")
    m = float(p["margin"])
    off = _points(ctx, p["offsets"], c[0] * c[1] * c[2])
    return _build(ctx, {"kind": "deform", "child": f.root, "op": "lattice", "counts": c, "offsets": off,
                        "lo": [float(v) - m for v in lo], "hi": [float(v) + m for v in hi]}, [f])  # fmt: skip


@node("field_texture_displace", "Field Texture Displace", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"source": ParamSpec("Source", choices=("noise", "image"), help="noise: fractal noise; image: a height "
                                                                            "map projected along the axis"),
              "amplitude": ParamSpec("Depth", "m", -0.2, 0.2, -0.01, 0.01, 0.0001, 5, help="How far it pushes out"),
              "scale": _len("Size", "Noise feature size, or the width the image covers", 1e-4, (0.005, 1.0)),
              "octaves": ParamSpec("Detail", "", 1, 6, 1, 6, 1, 0, integer=True, help="Noise layers (finer each)"),
              "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another noise"),
              "image": ParamSpec("Image", text=True, help="Height map file (gray: white is high)"),
              "axis": ParamSpec("Projection Axis", choices=tuple(_AXES), help="The image is projected along this")},
      defaults={"source": "noise", "amplitude": 0.002, "scale": 0.05, "octaves": 3, "seed": 0, "image": "",
                "axis": "z"},
      summary="{source} relief {amplitude} deep")  # fmt: skip
def _texture(ctx, inputs, p):
    """Push the surface out by a texture: fractal noise or a grey height map. The slope of the relief is
    accounted for, so the field stays a distance bound."""
    f = _need(ctx, inputs)
    rn = {"kind": "deform", "child": f.root, "op": p["source"], "amplitude": float(p["amplitude"])}
    if p["source"] == "noise":
        rn.update(scale=float(p["scale"]), octaves=int(p["octaves"]), seed=int(p["seed"]))
    else:
        if not p["image"]:
            return {"field": f}  # no image picked yet: pass through
        rn.update(path=str(p["image"]), extent=float(p["scale"]), axis=_AXES[p["axis"]])
    return _build(ctx, rn, [f])


@node("field_shrinkwrap", "Field Shrinkwrap", "field", "field",
      inputs=[FIELD_IN, Socket("target", "field")], outputs=[FIELD_OUT],
      params={"offset": ParamSpec("Offset", "m", -1.0, 1.0, -0.02, 0.02, 0.0005, 4,
                                  help="Gap between the target's surface and the wrapped layer"),
              "thickness": _len("Thickness", "How thick the wrapped layer is", 1e-5, (0.0005, 0.02))},
      defaults={"offset": 0.0, "thickness": 0.002},
      summary="Wraps onto the target {thickness} thick")  # fmt: skip
def _shrinkwrap(ctx, inputs, p):
    """Lay the part onto the target's surface as a skin of the given thickness (straps, decals, armour plates
    that hug a body). Where the part covers the target, it takes the target's shape."""
    f, t = _need(ctx, inputs), _need(ctx, inputs, "target")
    th = float(p["thickness"])
    nodes = {
        f"{ctx.node_id}:out": {"kind": "offset", "child": t.root, "amount": float(p["offset"]) + 0.5 * th},
        f"{ctx.node_id}:skin": {"kind": "shell", "child": f"{ctx.node_id}:out", "thickness": th},
    }
    return _build(ctx, {"kind": "intersect", "children": [f"{ctx.node_id}:skin", f.root], "blend": "sharp"},
                  [f, t], parts=nodes)


# -- Field Filter -----------------------------------------------------------------------------------------------
_FILTER_CACHE: dict = {}  # (input key, params) -> (field node, band store): a filter is a grid pass, cook it once


_FILTER_PARAMS = {
    "filter": ParamSpec("Filter", choices=("fillet", "round", "chamfer", "chamfer_inside", "chamfer_corners", "smooth", "laplacian", "gaussian",
                                           "median", "redistance"),
                        help="fillet: round inside corners only; round: outside corners only; chamfer: a flat bevel "
                             "with sharp edges on every outside edge; chamfer_inside: the same across every inside "
                             "corner; chamfer_corners: only the points where edges meet, the edges stay sharp; smooth: mean-curvature flow; laplacian / gaussian: blurs; median: removes "
                             "specks; redistance: re-measure the distance (field health)"),
    "radius": _len("Radius", "Fillet or round radius, the bevel's width along each face, or the blur size", 0.0,
                   (0.001, 0.05)),
    "angle": ParamSpec("Angle", "°", 0.0, 180.0, 0.0, 180.0, 1.0, 1,
                       help="Flat bevels only: edges that turn by less than this stay as they are (0: every edge; a box's turn by 90)"),
    "steps": ParamSpec("Steps", "", 1, 200, 1, 40, 1, 0, integer=True, help="Smooth / laplacian passes"),
    "cell": _len("Cell Size", "Grid spacing (0: the part's size / 128)", 0.0, (0.0, 0.01))}  # fmt: skip
_FILTER_DEFAULTS = {"filter": "fillet", "radius": 0.01, "angle": 0.0, "steps": 8, "cell": 0.0}


def _corrected(ctx, inputs, p):
    """The field with a grid filter's change kept as a thin correction near the surface."""
    from ..fields import filters as FL
    from ..fields.model import FieldError, FieldModel

    f = _need(ctx, inputs)
    lo, hi = _bounds(f)
    cell = float(p["cell"]) or float(np.max(hi - lo)) / 128
    key = (f.key(), p["filter"], float(p["radius"]), int(p["steps"]), cell)
    made = _FILTER_CACHE.get(key)
    if made is None:
        try:
            i0, base, out = FL.apply(f, p["filter"], cell, float(p["radius"]), int(p["steps"]))
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        reach = 2 * float(p["radius"]) + 6 * cell
        store = FL.to_band(i0, base, out, cell, reach)
        made = (store.register(), reach, store)
        if len(_FILTER_CACHE) > 16:
            _FILTER_CACHE.pop(next(iter(_FILTER_CACHE)))
        _FILTER_CACHE[key] = made
    sid, reach, _store = made
    if not _store.tiles:
        return {"field": f}
    try:
        return {"field": FieldModel.build(ctx.node_id, {"kind": "band", "child": f.root, "band": sid,
                                                        "reach": reach}, [f])}  # fmt: skip
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@node("field_filter", "Field Filter", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params=_FILTER_PARAMS, defaults=_FILTER_DEFAULTS, summary="{filter}[ {radius}]")  # fmt: skip
def _filter(ctx, inputs, p):
    """Fillet every inside corner at once (the OpenVDB rule), round outside corners, cut a flat bevel on every outside
    edge (chamfer), across every inside corner (chamfer_inside) or only where edges meet (chamfer_corners), smooth, blur, de-speck or re-measure the field.
    Fillets and bevels are measured to the surface itself: a bevel's own edges are sharp, and every other corner stays
    exactly as sharp as it was. Cell sets the grid (finer is slower: the grid is at most 768 cells on a side)."""
    from ..fields import bevels as BV
    from ..fields import filters as FL
    from ..fields.model import FieldError, FieldModel

    kind, radius = p["filter"], float(p["radius"])
    if kind in ("median", "redistance"):
        return _corrected(ctx, inputs, p)  # these keep the corners there are, as corrections do
    f = _need(ctx, inputs)
    lo, hi = _bounds(f)
    cell = float(p["cell"]) or float(np.max(hi - lo)) / 128
    if kind == "chamfer_corners":
        try:
            cuts = BV.corner_cuts(FL.Fast(f), cell, radius, float(p["angle"])) if radius > 0 else []
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        if not cuts:
            return {"field": f}
        if len(cuts) > 500:
            raise GraphError(f"node {ctx.node_id!r}: {len(cuts)} corners; 500 is the most")
        parts, name = {}, ctx.node_id
        for i, (x, plane) in enumerate(cuts):  # what is past the plane, near this corner only
            parts[f"{name}:p{i}"] = {"kind": "halfspace", "normal": (-plane[:3]).tolist(), "offset": -float(plane[3])}
            parts[f"{name}:s{i}"] = {"kind": "sphere", "radius": 1.05 * radius, "transform": {"translate": x.tolist()}}
            parts[f"{name}:c{i}"] = {"kind": "intersect", "children": [f"{name}:p{i}", f"{name}:s{i}"]}
        cutters = [f"{name}:c{i}" for i in range(len(cuts))]
        return _build(ctx, {"kind": "subtract", "children": [f.root, *cutters]}, [f], parts)
    key = (3, f.key(), kind, radius, float(p["angle"]), int(p["steps"]), cell)
    made = _FILTER_CACHE.get(key)
    if made is None:
        reach = 0.0  # neither a fillet nor a bevel leaves the shape's own box
        try:
            if kind in ("fillet", "round"):
                store, op = FL.rounded(FL.Fast(f), kind, cell, radius)
                stores = [store]
            elif kind in ("chamfer", "chamfer_inside"):
                stores, op = BV.chamfered(FL.Fast(f), kind == "chamfer_inside", cell, radius, float(p["angle"]))
            else:
                i0, base, out = FL.apply(f, kind, cell, radius, int(p["steps"]))
                reach = 2 * radius + 6 * cell
                stores, op = [FL.whole(i0, base, out, cell, reach)], "set"
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        made = ([(st.register(), st) for st in stores if st.tiles], reach, op)
        if len(_FILTER_CACHE) > 16:
            _FILTER_CACHE.pop(next(iter(_FILTER_CACHE)))
        _FILTER_CACHE[key] = made
    stores, reach, op = made
    if not stores:
        return {"field": f}
    parts, child = {}, f.root
    for i, (sid, _) in enumerate(stores):
        node_ = {"kind": "band", "child": child, "band": sid, "reach": reach, "op": op}
        child = f"{ctx.node_id}:{i}"
        parts[child] = node_
    del parts[child]
    try:
        return {"field": FieldModel.build(ctx.node_id, node_, [f], parts)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
