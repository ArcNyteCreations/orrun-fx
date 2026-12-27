# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles: which node parameters can be dragged in the viewport, and what a drag does to them.

Pure maths, no Qt: the viewport draws and picks the handles (app/handles_view.py), the Engine applies a
drag as one undoable edit (``move_handle``), and agents use the same two calls over MCP. A drag is always
"move this part of the handle to that world point" (``to``) or "by this much" (``by``); this module turns
it into new parameter values.

Kinds:

- ``move``: arrows along X, Y and Z, squares for the XY, XZ and YZ planes, and a centre that moves freely.
  Drives one position-like vector (``translate``, ``center``, ``position``, ``origin``).
- ``box``: a box with a dot on each face (``-x`` ... ``+z``) and a centre. Either two corners (``lo``/``hi``)
  or a centre and a size (full or half size). Dragging a face moves that face only; a centre-and-size box
  grows on both sides, like Houdini's box handle.
- ``radius``: dots on a sphere around a centre; drag one to set the radius.
- ``scale``: axis lines ending in cubes; the tip of each sits at ``origin + axis * scale`` in handle units.
- ``rotate``: three rings, one per Euler angle (degrees, X then Y then Z), each drawn in the frame where its
  angle acts, so dragging a ring changes exactly that angle.
- ``vector``: an arrow from an origin parameter to ``origin + direction * length``.
- ``length``: one dot on a line from the origin along an axis of the node's own frame, at ``value * factor``
  (cylinder and capsule lengths, radii in a turned shape, a torus's tube). ``extra``: ``axis`` (0, 1, 2),
  ``factor``, ``frame`` (the Euler rotation parameter that turns the axis, if any) and ``shift`` (a list of
  (parameter, axis, factor): the line starts that far along those axes, e.g. a cone's top radius sits at
  half its height).

A box can also turn with the node (``extra["frame"]``, the rotation parameter): its faces then sit on the
node's own axes, and a face drag reads the distance along that axis. A box from two corners that turns does so
about its middle, and a face drag leaves the opposite face where it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

AXES = ("x", "y", "z")
PLANES = ("xy", "xz", "yz")
FACES = ("-x", "+x", "-y", "+y", "-z", "+z")
EPS = 1e-4  # thinnest a box may get from a face drag


class HandleError(ValueError):
    pass


@dataclass(frozen=True)
class HandleSpec:
    name: str
    kind: str  # move, box, radius, scale, rotate, vector
    params: tuple[str, ...]  # the parameters it drives, in the order the kind needs
    help: str = ""
    origin: tuple[str, ...] = ()  # parameters whose sum places the handle (scale, rotate, radius, vector)
    half: bool = False  # box from centre and size: the size is a half size (half_extents)
    extra: dict = field(default_factory=dict)


def _move(param, help=""):
    return HandleSpec(param, "move", (param,), help or f"Drag to move {param}")


def _box_corners(lo="lo", hi="hi", help="Drag a face to move it; drag the centre to move the whole box", frame=None):
    return HandleSpec("box", "box", (lo, hi), help, extra={"frame": frame} if frame else {})


def _box_centre(centre, size, half=False, help="Drag a face to grow or shrink the box on both sides", frame=None):
    extra = {"centred": True, **({"frame": frame} if frame else {})}
    return HandleSpec("size", "box", (centre, size), help, half=half, extra=extra)


def _length(param, axis, help, factor=1.0, origin=("center",), frame="rotation", shift=(), signed=False):
    return HandleSpec(param, "length", (param,), help, origin=origin,
                      extra={"axis": axis, "factor": factor, "frame": frame, "shift": tuple(shift), "signed": signed})


def _turn(param="rotation", origin=("center",), mean=False):
    return HandleSpec(param, "rotate", (param,), "Drag a ring to turn the shape about that axis", origin=origin,
                      extra={"mean": True} if mean else {})


def _field_shape(*more):
    """A field shape node: move its centre, turn it, and its own sizes."""
    return (_move("center", "Drag to move the shape"), _turn(), *more)


_MOVE = (  # from here to there (core/move_nodes.py)
    _move("start", "Drag to where it sets off"), _move("end", "Drag to where it goes"),
    HandleSpec("bend", "move", ("bend",), "Drag to bend the way into an arc", origin=("start", "end"), extra={"mean": True}),
)

# node type -> its handles. Add an entry when a node gets a position, size or direction worth dragging.
HANDLES: dict[str, tuple[HandleSpec, ...]] = {
    "rigid_box": (_move("position"), _turn("rotation", ("position",)), _box_centre("position", "half_extents", half=True, frame="rotation")),
    "tank": (_box_corners(),),
    "liquid_body": (_box_corners(frame="rotation"), _turn("rotation", ("lo", "hi"), mean=True)),
    "mpm_body": (_box_corners(frame="rotation"), _turn("rotation", ("lo", "hi"), mean=True)),
    "force": (_move("position"), _turn("rotation", ("position",)),
              _length("radius", 0, "Drag to set the radius", origin=("position",))),
    "transform": (_move("translate", "Drag to move every object"),),
    "hanging_cable": (_move("start", "Drag to where it is held"), _move("end", "Drag to where its other end is held")),  # docs/PLACING.md
    "reference_image": (_move("center", "Drag to move the picture"),),
    "grid": (_move("center"), _box_centre("center", "size")),
    "box_mesh": (_move("center"), _box_centre("center", "size")),
    "sphere_mesh": (_move("center"), HandleSpec("radius", "radius", ("radius",), "Drag a dot to set the radius",
                                                origin=("center",))),
    # cameras (docs/CAMERAS.md)
    "camera_body": (_move("position", "Drag to move the camera"), _move("target", "Drag to move the point it looks at")),
    "camera_focus": (_move("point", "Drag to move the focus point"),),
    "camera_rig": (_move("offset", "Drag to move the rig from where the camera stands"),),
    "camera_operator": (_move("point", "Drag to move the point the operator keeps in frame"),),
    "camera_impact": (_move("place", "Drag to where the ground shakes"),),
    "line": (_move("origin"), HandleSpec("direction", "vector", ("direction", "length"),
                                         "Drag the tip to aim the line and set its length", origin=("origin",))),
    "group_create": (_box_corners(help="The bounding box of the group (bounding box mode)"),),
    # field modeling (docs/FIELD_MODELING.md, F4): sizes in the shape's own turned frame
    "field_box": _field_shape(_box_centre("center", "size", frame="rotation",
                                          help="Drag a face to make the box longer or shorter on both sides"),
                              _length("corner_radius", 2, "Drag down the side to round every edge and corner",
                                      -1.0, shift=(("size", 1, 0.5), ("size", 2, 0.5)))),
    "field_sphere": (_move("center", "Drag to move the ball"),
                     HandleSpec("radius", "radius", ("radius",), "Drag a dot to set the radius", origin=("center",))),
    "field_cylinder": _field_shape(_length("radius", 0, "Drag to set the radius"),
                                   _length("height", 2, "Drag to set the length (both ends move)", 0.5),
                                   _length("edge_radius", 2, "Drag down the side to round the rims", -1.0,
                                           shift=(("radius", 0, 1.0), ("height", 2, 0.5)))),
    "field_capsule": _field_shape(_length("radius", 0, "Drag to set the radius"),
                                  _length("length", 2, "Drag to set the length between the round ends", 0.5)),
    "field_cone": _field_shape(_length("height", 2, "Drag to set the height (both ends move)", 0.5),
                               _length("bottom_radius", 0, "Drag to set the bottom radius",
                                       shift=(("height", 2, -0.5),)),
                               _length("top_radius", 0, "Drag to set the top radius", shift=(("height", 2, 0.5),))),
    "field_torus": _field_shape(_length("major_radius", 0, "Drag to set the ring's radius"),
                                _length("minor_radius", 1, "Drag to set the tube's radius",
                                        shift=(("major_radius", 0, 1.0),))),
    "field_half_space": _field_shape(_length("offset", 2, "Drag to slide the cutting plane", signed=True)),
    "field_profile": _field_shape(),
    "field_lattice": _field_shape(),
    "field_transform": (HandleSpec("translate", "move", ("translate",), "Drag to move the whole field", origin=("pivot",)),
                        _turn("rotate", ("pivot", "translate"))),
    "geometry_move": _MOVE,
    "field_move": _MOVE,
    "library_model": (_move("position", "Drag to move the model"), _turn("rotation", ("position",))),
    "sword": (_move("position", "Drag to move the sword"), _turn("rotation", ("position",))),
    "shield": (_move("position", "Drag to move the shield"), _turn("rotation", ("position",))),
    "transform_geometry": (
        HandleSpec("translate", "move", ("translate",), "Drag to move the geometry", origin=("pivot",)),
        HandleSpec("rotate", "rotate", ("rotate",), "Drag a ring to turn about that axis",
                   origin=("pivot", "translate")),
        HandleSpec("scale", "scale", ("scale",), "Drag a cube to scale along that axis; the centre scales evenly",
                   origin=("pivot", "translate")),
        _move("pivot", "Drag to move the point the geometry turns and scales about"),
    ),
}


def specs(node_type: str, params: dict | None = None) -> tuple[HandleSpec, ...]:
    """The handles of a node type; with a node's ``params``, those that mean something for it."""
    if params is not None and node_type in ("force", "liquid_body"):
        if params["attach_to"]:  # one that rides on a box is placed in its frame
            return ()
        if node_type == "liquid_body" and (params["flow"] not in ("body", "inflow", "outflow") or params["ocean_wind"] > 0):
            return HANDLES[node_type][:1]  # a river's box and the sea's are never turned
    all_ = HANDLES.get(node_type, ())
    if params is not None and node_type == "mpm_body" and "rotation" not in params:  # its first version can't be turned
        return tuple(replace(s, extra={k: v for k, v in s.extra.items() if k != "frame"}) for s in all_ if s.name != "rotation")
    return all_


def spec(node_type: str, name: str) -> HandleSpec:
    for s in specs(node_type):
        if s.name == name:
            return s
    names = [s.name for s in specs(node_type)]
    raise HandleError(f"{node_type} has no handle {name!r}; " + (f"it has {names}" if names else "it has no handles"))


def _v(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(3)


def _origin(s: HandleSpec, p: dict) -> np.ndarray:
    o = np.zeros(3)
    for name in s.origin:
        o = o + _v(p[name])
    return o / len(s.origin) if s.extra.get("mean") else o  # (mean: a box's middle, from its corners)


def euler_axes(deg) -> list[np.ndarray]:
    """World axis each Euler angle turns about, for R = Rz @ Ry @ Rx: z is world Z, y is Rz Y, x is Rz Ry X."""
    x, y, z = (math.radians(d) for d in _v(deg))
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return [rz @ ry @ np.array([1.0, 0, 0]), rz @ np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]


def ring_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane of a ring about ``axis``; angle 0 lies along the first."""
    a = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, a)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def describe(s: HandleSpec, p: dict) -> dict:
    """Where a handle and each of its parts sit, from the node's parameters at the frame (plain JSON)."""
    d: dict = {"name": s.name, "kind": s.kind, "params": list(s.params), "help": s.help}
    if s.kind == "move":
        c = _origin(s, p) + _v(p[s.params[0]])
        d.update(origin=c.tolist(), parts=["x", "y", "z", "xy", "xz", "yz", "center"])
    elif s.kind == "box" and s.extra.get("frame"):
        c, half, R = _framed_box(s, p)
        d.update(origin=c.tolist(), lo=(c - half).tolist(), hi=(c + half).tolist(), half=half.tolist(),
                 axes=[R[:, i].tolist() for i in range(3)], parts=[*FACES, "center"],
                 faces={f: (c + R[:, AXES.index(f[1])] * (half[AXES.index(f[1])] * (1 if f[0] == "+" else -1))).tolist()
                        for f in FACES})
    elif s.kind == "box":
        lo, hi = box_bounds(s, p)
        d.update(origin=((lo + hi) / 2).tolist(), lo=lo.tolist(), hi=hi.tolist(), parts=[*FACES, "center"],
                 faces={f: face_centre(lo, hi, f).tolist() for f in FACES})
    elif s.kind == "length":
        base, axis = _length_line(s, p)
        tip = base + axis * float(p[s.params[0]]) * s.extra["factor"]
        d.update(origin=base.tolist(), axis=axis.tolist(), tip=tip.tolist(), parts=["tip"])
    elif s.kind == "radius":
        d.update(origin=_origin(s, p).tolist(), radius=float(p[s.params[0]]), parts=["radius"])
    elif s.kind == "scale":
        d.update(origin=_origin(s, p).tolist(), scale=_v(p[s.params[0]]).tolist(), parts=["x", "y", "z", "uniform"])
    elif s.kind == "rotate":
        d.update(origin=_origin(s, p).tolist(), angles=_v(p[s.params[0]]).tolist(), parts=["x", "y", "z"],
                 axes={a: ax.tolist() for a, ax in zip(AXES, euler_axes(p[s.params[0]]), strict=True)})
    elif s.kind == "vector":
        o = _origin(s, p)
        dirn = _v(p[s.params[0]])
        n = np.linalg.norm(dirn)
        tip = o + (dirn / n if n > 0 else np.array([0, 0, 1.0])) * float(p[s.params[1]])
        d.update(origin=o.tolist(), tip=tip.tolist(), parts=["tip"])
    return d


def _frame(s: HandleSpec, p: dict) -> np.ndarray:
    name = s.extra.get("frame")
    if not name or name not in p:
        return np.eye(3)
    deg = _v(p[name])  # R = Rz Ry Rx, as the field shapes and Transform Geometry turn
    a, b, c = (math.radians(t) for t in deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _framed_box(s: HandleSpec, p: dict):
    """Centre, half size and frame (columns: the box's own axes in the world) of a turned centred box."""
    if not s.extra.get("centred"):
        lo, hi = box_bounds(s, p)
        return (lo + hi) / 2, (hi - lo) / 2, _frame(s, p)
    c, size = _v(p[s.params[0]]), np.abs(_v(p[s.params[1]]))
    return c, (size if s.half else size / 2), _frame(s, p)


def _length_line(s: HandleSpec, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where a length handle's line starts and the world direction it runs."""
    R = _frame(s, p)
    base = _origin(s, p)
    for name, ax, fac in s.extra.get("shift", ()):
        v = p[name]
        v = v[ax] if isinstance(v, (list, tuple, np.ndarray)) else v  # a size vector: its component on that axis
        base = base + R[:, ax] * float(v) * fac
    return base, R[:, s.extra["axis"]]


def box_bounds(s: HandleSpec, p: dict) -> tuple[np.ndarray, np.ndarray]:
    a, b = _v(p[s.params[0]]), _v(p[s.params[1]])
    if s.extra.get("centred"):
        half = np.abs(b) if s.half else np.abs(b) / 2
        return a - half, a + half
    return np.minimum(a, b), np.maximum(a, b)


def face_centre(lo, hi, face: str) -> np.ndarray:
    c = (lo + hi) / 2
    i = AXES.index(face[1])
    c[i] = lo[i] if face[0] == "-" else hi[i]
    return c


def part_position(s: HandleSpec, p: dict, part: str) -> np.ndarray:
    """The world point a part stands for, so a drag ``by`` an offset can become a drag ``to`` a point."""
    d = describe(s, p)
    if s.kind == "box" and part in FACES:
        return np.asarray(d["faces"][part])
    if s.kind in ("vector", "length"):
        return np.asarray(d["tip"])
    if s.kind == "radius":
        return np.asarray(d["origin"]) + np.array([d["radius"], 0, 0])
    if s.kind == "scale" and part in AXES:
        i = AXES.index(part)
        return np.asarray(d["origin"]) + np.eye(3)[i] * d["scale"][i]
    return np.asarray(d["origin"])


def drag(s: HandleSpec, p: dict, part: str, to=None, by=None) -> dict:
    """New values for the handle's parameters after moving ``part`` to the world point ``to`` (or ``by`` an
    offset; for a rotate ring, ``by`` is degrees and ``to`` a world point whose angle on the ring is used)."""
    parts = describe(s, p)["parts"]
    if part not in parts:
        raise HandleError(f"handle {s.name!r} has no part {part!r}; parts are {parts}")
    if (to is None) == (by is None):
        raise HandleError("give exactly one of to (a world point) or by (an offset)")
    if s.kind == "rotate":
        return _drag_rotate(s, p, part, to, by)
    if by is not None:
        by = _num_vec(by, "by")
        to = part_position(s, p, part) + by
    to = _num_vec(to, "to")
    if s.kind == "move":
        param = s.params[0]
        cur = _v(p[param])
        new = to - _origin(s, p)
        keep = {"x": "x", "y": "y", "z": "z", "xy": "xy", "xz": "xz", "yz": "yz", "center": "xyz"}[part]
        out = cur.copy()
        for i, a in enumerate(AXES):
            if a in keep:
                out[i] = new[i]
        return {param: out.tolist()}
    if s.kind == "box" and s.extra.get("frame"):
        c, half, R = _framed_box(s, p)
        if part == "center":
            c = to
        else:
            i = AXES.index(part[1])
            half = half.copy()
            if s.extra.get("centred"):
                half[i] = max(abs(float((to - c) @ R[:, i])), EPS / 2)
            else:
                side = 1.0 if part[0] == "+" else -1.0
                size = max(side * float((to - c) @ R[:, i]) + half[i], EPS)
                c = c + R[:, i] * side * (size / 2 - half[i])
                half[i] = size / 2
        if not s.extra.get("centred"):
            return {s.params[0]: (c - half).tolist(), s.params[1]: (c + half).tolist()}
        return {s.params[0]: c.tolist(), s.params[1]: (half if s.half else 2 * half).tolist()}
    if s.kind == "length":
        base, axis = _length_line(s, p)
        v = float((to - base) @ axis) / s.extra["factor"]
        return {s.params[0]: v if s.extra.get("signed") else float(max(v, EPS))}
    if s.kind == "box":
        lo, hi = box_bounds(s, p)
        if part == "center":
            shift = to - (lo + hi) / 2
            lo, hi = lo + shift, hi + shift
        else:
            i = AXES.index(part[1])
            if s.extra.get("centred"):
                c = (lo[i] + hi[i]) / 2
                h = max(abs(to[i] - c), EPS / 2)
                lo[i], hi[i] = c - h, c + h
            elif part[0] == "-":
                lo[i] = min(to[i], hi[i] - EPS)
            else:
                hi[i] = max(to[i], lo[i] + EPS)
        if s.extra.get("centred"):
            size = (hi - lo) / 2 if s.half else hi - lo
            return {s.params[0]: ((lo + hi) / 2).tolist(), s.params[1]: size.tolist()}
        return {s.params[0]: lo.tolist(), s.params[1]: hi.tolist()}
    if s.kind == "radius":
        return {s.params[0]: float(max(np.linalg.norm(to - _origin(s, p)), EPS))}
    if s.kind == "scale":
        o, cur = _origin(s, p), _v(p[s.params[0]])
        if part == "uniform":  # the distance from the origin, as a factor on every axis (start: 1 unit)
            f = float(np.linalg.norm(to - o))
            return {s.params[0]: (cur * f).tolist()}
        i = AXES.index(part)
        out = cur.copy()
        out[i] = float(to[i] - o[i])
        return {s.params[0]: out.tolist()}
    if s.kind == "vector":
        o = _origin(s, p)
        d = to - o
        n = float(np.linalg.norm(d))
        if n < EPS:
            raise HandleError("the tip cannot sit on the origin")
        return {s.params[0]: (d / n).tolist(), s.params[1]: n}
    raise HandleError(f"unknown handle kind {s.kind!r}")


def _drag_rotate(s, p, part, to, by) -> dict:
    i = AXES.index(part)
    cur = _v(p[s.params[0]])
    out = cur.copy()
    if by is not None:
        if isinstance(by, (list, tuple)):
            raise HandleError("for a rotate ring, by is a number of degrees")
        out[i] = cur[i] + _num(by, "by")
    else:
        to = _num_vec(to, "to")
        out[i] = ring_angle(euler_axes(cur)[i], _origin(s, p), to)
    return {s.params[0]: out.tolist()}


def ring_angle(axis, origin, point) -> float:
    """Angle (degrees) of a point around a ring, 0 along ring_basis's first vector."""
    u, w = ring_basis(np.asarray(axis, float))
    d = np.asarray(point, float) - np.asarray(origin, float)
    return math.degrees(math.atan2(float(d @ w), float(d @ u)))


def _num(x, what) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise HandleError(f"{what} must be a finite number, got {x!r}")
    return float(x)


def _num_vec(x, what) -> np.ndarray:
    if not isinstance(x, (list, tuple, np.ndarray)) or len(x) != 3:
        raise HandleError(f"{what} must be three numbers [x, y, z], got {x!r}")
    return np.array([_num(v, what) for v in x])
