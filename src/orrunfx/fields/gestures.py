# SPDX-License-Identifier: GPL-3.0-or-later
"""Modeling gestures on a field in the viewport (F4): pull a face, bevel an edge, cut a slot, loop cut a box.

A gesture starts from what the person sees: a ray from the camera through the cursor meets the field, and the
field says which shape node made that surface. The gesture then changes ordinary graph nodes, never a hidden
copy: pull resizes that shape node (its opposite face stays put), bevel sets the seam of the Field Boolean that
joins the two shapes (or the shape's own corner radius), a slot adds a capsule cutter and a subtract, a loop
cut splits a box node into two that can be pulled on their own. Everything stays editable in the parameters,
the handles and by agents, and each gesture is one undo step (the Engine commands in fields/commands.py).

This is the graph-side twin of ``splatchar.model.gesture`` (which edits a bare recipe by pixel); the edge
analysis (``edge_at``) and the polarity walk are shared with it.
"""

from __future__ import annotations

import numpy as np

from .model import FieldError, FieldModel

# graph parameter names of each field shape node's sizes (the recipe's names differ)
SHAPES = ("field_box", "field_sphere", "field_cylinder", "field_capsule", "field_cone", "field_torus")


def _gesture():
    try:
        from splatchar.model import gesture

        return gesture
    except ImportError as e:  # pragma: no cover - splatchar ships with orrun-fx
        raise FieldError("field gestures need the splatchar package") from e


def hit(f: FieldModel, origin, direction) -> tuple[np.ndarray, str]:
    """Where the ray meets the field first, and the shape node that made the surface there."""
    from .damage import ray_through

    entry, _ = ray_through(f, origin, direction)
    if entry is None:
        raise FieldError("the ray misses the part: aim at its surface")
    r = f.recipe()
    owner = int(r.evaluate(np.asarray(entry, np.float64)[None])[1][0])
    ids = r.shape_ids()
    if not 0 <= owner < len(ids):
        raise FieldError("no shape owns the surface there")
    return np.asarray(entry, np.float64), ids[owner]


def _frame(p: dict) -> np.ndarray:
    from splatchar.model import sdf

    return sdf.rotation_matrix(p.get("rotation", (0.0, 0.0, 0.0)))


def _polarity(f: FieldModel, shape: str) -> tuple[int, np.ndarray]:
    G = _gesture()
    r = f.recipe()
    try:
        return G._polarity_and_offset(r, G._path(r, shape))
    except Exception as e:  # noqa: BLE001 - RecipeError: through a mirror, array, rotated transform...
        raise FieldError(str(e)) from None


def pull(f: FieldModel, graph: dict, origin, direction, distance: float) -> tuple[str, dict, str]:
    """Move the face under the ray by ``distance`` metres along its outward normal (negative pushes it in):
    returns the shape node, its changed parameters and which face moved. On a cutter, pulling its face out
    of the part makes the cut smaller (the polarity flips the sign)."""
    G = _gesture()
    p_hit, shape = hit(f, origin, direction)
    node = graph["nodes"].get(shape)
    if node is None or node["type"] not in SHAPES:
        raise FieldError(f"{shape!r} is not a shape node that pull can resize (it is made by "
                         f"{node['type'] if node else 'nothing in the graph'})")
    t, p = node["type"], node["params"]
    pol, off = _polarity(f, shape)
    R = _frame(p)
    ns = G._shape_normal(f.recipe(), shape, p_hit, off)  # the shape's own outward normal there
    loc = R.T @ ns
    delta = pol * float(distance)
    ax = int(np.argmax(np.abs(loc)))
    sgn = float(np.sign(loc[ax])) or 1.0
    shift = np.zeros(3)
    out: dict = {}

    def grow(name, by):
        v = float(p[name]) + by
        if v <= 0:
            raise FieldError(f"that would shrink {shape}'s {name.replace('_', ' ')} to nothing")
        out[name] = v

    if t == "field_box":
        size = [float(v) for v in p["size"]]
        if size[ax] + delta <= 0:
            raise FieldError(f"that would close {shape} completely")
        size[ax] += delta
        out["size"] = size
        shift[ax] = 0.5 * delta * sgn
        face = "+-"[sgn < 0] + "xyz"[ax]
    elif t in ("field_cylinder", "field_cone") and abs(loc[2]) > 0.7:
        grow("height", delta)
        shift[2] = 0.5 * delta * np.sign(loc[2])
        face = "+z cap" if loc[2] > 0 else "-z cap"
    elif t == "field_cylinder":
        grow("radius", delta)
        face = "wall"
    elif t == "field_cone":
        raise FieldError("pulling a cone's side is not supported; drag its radius handles")
    elif t in ("field_sphere", "field_capsule"):
        grow("radius", delta)
        face = "surface"
    else:  # torus
        grow("minor_radius", delta)
        face = "tube"
    if np.any(shift):
        out["center"] = [float(v) for v in np.asarray(p.get("center", (0, 0, 0)), np.float64) + R @ shift]
    return shape, out, face


def _boolean_joining(graph: dict, f: FieldModel, a: str, b: str) -> str | None:
    """The deepest Field Boolean whose subtree holds both shapes (the one whose seam is that edge)."""
    G = _gesture()
    r = f.recipe()
    try:
        pa, pb = G._path(r, a), G._path(r, b)
    except Exception:  # noqa: BLE001
        return None
    common = [x for x, y in zip(pa, pb, strict=False) if x == y]
    for nid in reversed(common):
        n = graph["nodes"].get(nid)
        if n is not None and n["type"] == "field_boolean":
            return nid
    return None


def bevel(f: FieldModel, graph: dict, origin, direction, radius: float, mode: str = "round") -> tuple[str, dict, str]:
    """Round or chamfer the edge under the ray: returns the node, its changed parameters and what was bevelled.
    A seam where two shapes meet sets that Field Boolean's seam (every cutter of it gets the same one); an
    edge of a single box or cylinder sets its own corner or rim radius (all of its edges)."""
    if mode not in ("round", "chamfer", "smooth"):
        raise FieldError("mode must be round, chamfer or smooth")
    if not radius > 0:
        raise FieldError("radius must be positive")
    G = _gesture()
    p_hit, shape = hit(f, origin, direction)
    lo, hi = f.bounds()
    reach = max(3.0 * radius, 0.01 * float(np.max(np.asarray(hi) - np.asarray(lo))))
    try:
        e = G.edge_at(f.recipe(), p_hit, reach)
    except Exception as ex:  # noqa: BLE001 - RecipeError: no edge there
        raise FieldError(str(ex)) from None
    owners = [o for o in e.get("owners", []) if o in graph["nodes"]]
    if len(owners) >= 2:
        b = _boolean_joining(graph, f, owners[0], owners[1])
        if b is not None:
            return b, {"seam": mode, "radius": float(radius)}, f"seam {owners[0]} / {owners[1]}"
    own = owners[0] if owners else shape
    t = graph["nodes"][own]["type"] if own in graph["nodes"] else None
    if mode == "smooth":
        raise FieldError("smooth blends only seams between two shapes; use round or chamfer on a shape's edge")
    if t == "field_box":
        return own, {"corner_radius": float(radius)}, "every edge of the box"
    if t == "field_cylinder":
        return own, {"edge_radius": float(radius)}, "both rims of the cylinder"
    raise FieldError(f"no edge to bevel there ({own} is a {t or 'shape outside the graph'}); click next to a seam")


def slot(f: FieldModel, a_ray: tuple, b_ray: tuple, width: float, depth: float) -> dict:
    """A slot from where the first ray meets the part to where the second does, ``width`` wide and ``depth``
    deep into the surface: the Field Capsule parameters of the cutter (centre, rotation, length, radius)."""
    _gesture()  # fail early without splatchar
    if not (width > 0 and depth > 0):
        raise FieldError("width and depth must be positive")
    pa, _ = hit(f, *a_ray)
    pb, _ = hit(f, *b_ray)
    na, nb = f.gradient(pa[None])[0], f.gradient(pb[None])[0]
    rad = 0.5 * float(width)
    sink = float(depth) - rad  # the capsule's axis lies this far under the surface: the slot is depth deep
    a = pa - na * sink
    b = pb - nb * sink
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        raise FieldError("the stroke is too short: drag across the surface")
    z = axis / length
    return {"center": [float(v) for v in 0.5 * (a + b)], "rotation": _euler_for_z(z), "length": length,
            "radius": rad}


def _euler_for_z(z: np.ndarray) -> list[float]:
    """Euler angles (degrees, the shapes' X-Y-Z convention) that turn local +Z onto ``z``."""
    G = _gesture()
    x = np.cross([0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    return G._euler_xyz(R)


def loopcut(f: FieldModel, graph: dict, origin, direction, stroke_dir) -> tuple[str, dict, dict]:
    """Split the box under the ray in two across the stroke, where the ray meets it: returns the box node, its
    new parameters (the first half) and the second half's parameters (a new box beside it)."""
    p_hit, shape = hit(f, origin, direction)
    node = graph["nodes"].get(shape)
    if node is None or node["type"] != "field_box":
        raise FieldError(f"loop cut works on Field Box nodes; {shape} is "
                         f"{node['type'] if node else 'not a graph node'}")
    p = node["params"]
    if float(p.get("corner_radius", 0.0)) > 0:
        raise FieldError("loop cut needs a sharp box (corner radius 0): a rounded box would show a seam")
    R = _frame(p)
    c = np.asarray(p.get("center", (0, 0, 0)), np.float64)
    size = np.asarray(p["size"], np.float64)
    _, off = _polarity(f, shape)
    local_hit = R.T @ (p_hit - off - c)
    sd = R.T @ np.asarray(stroke_dir, np.float64)
    nrm = np.argmax(np.abs(local_hit) / np.maximum(size / 2, 1e-12))  # the face the ray met
    sd[nrm] = 0.0
    if np.linalg.norm(sd) < 1e-9:
        raise FieldError("draw the stroke along the face")
    ax = int(np.argmax(np.abs(sd)))  # the cut is square to the box, across the stroke's main direction
    at = float(np.clip(local_hit[ax], -size[ax] / 2 + 1e-6, size[ax] / 2 - 1e-6))
    lo, hi = -size[ax] / 2, size[ax] / 2
    first, second = size.copy(), size.copy()
    first[ax], second[ax] = at - lo, hi - at
    c1, c2 = np.zeros(3), np.zeros(3)
    c1[ax], c2[ax] = 0.5 * (lo + at), 0.5 * (at + hi)
    one = {"size": first.tolist(), "center": (c + R @ c1).tolist()}
    two = {**{k: v for k, v in p.items()}, "size": second.tolist(), "center": (c + R @ c2).tolist()}
    return shape, one, two
