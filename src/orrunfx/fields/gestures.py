# SPDX-License-Identifier: GPL-3.0-or-later
"""Modeling gestures on a field in the viewport (F4): pull a face, bevel an edge, cut a slot, loop cut a box.

A gesture starts from what the person sees: a ray from the camera through the cursor meets the field, and the
field says which shape node made that surface. The gesture then changes ordinary graph nodes, never a hidden
copy: pull resizes that shape node (its opposite face stays put), bevel sets the seam of the Field Boolean that
joins the two shapes (or the shape's own corner radius), a slot adds a capsule cutter and a subtract, a loop
cut splits a box node into two that can be pulled on their own. Everything stays editable in the parameters,
the handles and by agents, and each gesture is one undo step (the Engine commands in fields/commands.py).

This is the graph-side twin of ``orrunfx.fields.core.gesture`` (which edits a bare recipe by pixel); the edge
analysis (``edge_at``) and the polarity walk are shared with it.
"""

from __future__ import annotations

import json

import numpy as np

from .model import FieldError, FieldModel

# graph parameter names of each field shape node's sizes (the recipe's names differ)
SHAPES = ("field_box", "field_sphere", "field_cylinder", "field_capsule", "field_cone", "field_torus")


def _gesture():
    from .core import gesture

    return gesture


def node_of(graph: dict, shape: str) -> str:
    """The graph node a recipe shape belongs to: itself, or the node whose helper piece it is (``cut:3`` of ``cut``)."""
    return shape if shape in graph["nodes"] else shape.split(":", 1)[0]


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
    from .core import sdf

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
    if node is None and graph["nodes"].get(node_of(graph, shape), {}).get("type") == "field_outline":
        raise FieldError(f"{node_of(graph, shape)} is a drawn cutter: open it again (L) to change its size")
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


class EdgeOnly(FieldError):
    """A chamfer aimed at the edge of a box or cylinder from before version 2: those only round their corners, so the
    caller chamfers just that one edge instead (a Field Edge Bevel, as the Bevel Edge tool makes)."""


def _style(graph: dict, own: str, style: str, mode: str) -> dict:
    return {style: "flat" if mode == "chamfer" else "round"} if style in graph["nodes"][own]["params"] else {}


def bevel(f: FieldModel, graph: dict, origin, direction, radius: float, mode: str = "round") -> tuple[str, dict, str]:
    """Round or chamfer the edge under the ray: returns the node, its changed parameters and what was bevelled.
    A seam where two shapes meet sets that Field Boolean's seam (every cutter of it gets the same one); an
    edge of a single box or cylinder sets its own corner or rim, round or flat (all of its edges; EdgeOnly when
    chamfering one from before version 2, whose own corners are only ever round)."""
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
    owners: dict[str, str] = {}  # each graph node there, by the piece of it that is nearest
    for o in e.get("owners", []):
        if node_of(graph, o) in graph["nodes"]:
            owners.setdefault(node_of(graph, o), o)
    if len(owners) >= 2:
        (na, a), (nb, b_), *_ = owners.items()
        b = _boolean_joining(graph, f, a, b_)
        if b is not None:
            return b, {"seam": mode, "radius": float(radius)}, f"seam {na} / {nb}"
    own = next(iter(owners), node_of(graph, shape))
    t = graph["nodes"][own]["type"] if own in graph["nodes"] else None
    if mode == "smooth":
        raise FieldError("smooth blends only seams between two shapes; use round or chamfer on a shape's edge")
    style = {"field_box": "corner_style", "field_cylinder": "edge_style"}.get(t or "", "")
    if mode == "chamfer" and t and style and style not in graph["nodes"][own]["params"]:
        raise EdgeOnly(f"a {t[6:]}'s own edges only round; chamfering just this edge")
    if t == "field_box":
        return own, {"corner_radius": float(radius), **_style(graph, own, style, mode)}, "every edge of the box"
    if t == "field_cylinder":
        return own, {"edge_radius": float(radius), **_style(graph, own, style, mode)}, "both rims of the cylinder"
    if t == "field_outline" and "cap" in graph["nodes"][own]["params"]:  # an edge inside a pocket, or on top of a boss
        p = graph["nodes"][own]["params"]
        up = "n0" in e and abs(np.cross(e["n0"], e["n1"]) @ _frame(p)[:, 2]) > 0.7 * np.linalg.norm(
            np.cross(e["n0"], e["n1"]))  # fmt: skip
        name, word = ("corner", "the cutter's corners") if up and p["shape"] != "circle" else ("cap", "the cutter's floor")
        return own, {name: float(radius), f"{name}_style": "flat" if mode == "chamfer" else "round"}, word
    raise FieldError(f"no edge to bevel there ({own} is a {t or 'shape outside the graph'}); click next to a seam")


def slot(f: FieldModel, a_ray: tuple, b_ray: tuple, width: float, depth: float) -> dict:
    """A slot from where the first ray meets the part to where the second does, ``width`` wide and ``depth``
    deep into the surface, round-ended and round-bottomed like a ball end mill cuts it: the Field Box
    parameters of the cutter (centre on the surface, rotation, size, corner radius = half the width). The box
    reaches as far above the surface as below, so it always opens the slot to the outside."""
    if not (width > 0 and depth > 0):
        raise FieldError("width and depth must be positive")
    pa, _ = hit(f, *a_ray)
    pb, _ = hit(f, *b_ray)
    n = f.gradient(pa[None])[0] + f.gradient(pb[None])[0]
    if np.linalg.norm(n) < 1e-9:
        raise FieldError("the stroke crosses faces facing opposite ways")
    n /= np.linalg.norm(n)
    run = pb - pa
    run -= (run @ n) * n  # along the surface
    length = float(np.linalg.norm(run))
    if length < 1e-9:
        raise FieldError("the stroke is too short: drag across the surface")
    x = run / length
    R = np.stack([x, np.cross(n, x), n], 1)
    w = float(width)
    deep = max(float(depth), 0.5 * w)
    return {"center": [float(v) for v in 0.5 * (pa + pb)], "rotation": _gesture()._euler_xyz(R),
            "size": [length + w, w, 2.0 * deep], "corner_radius": 0.5 * w}


def slot_outline(cut: dict) -> np.ndarray:
    """The rim of a ``slot`` on the surface: its rounded box seen square on, a closed loop of world points."""
    L, w = cut["size"][:2]
    a = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 13)
    end = 0.5 * w * np.stack([np.cos(a), np.sin(a), 0 * a], 1) + [0.5 * (L - w), 0, 0]
    return np.asarray(cut["center"]) + np.concatenate([end, end * [-1, -1, 1]]) @ _frame(cut).T


def loopcut_outline(f: FieldModel, graph: dict, origin, direction, stroke_dir) -> np.ndarray:
    """The ring round the box where ``loopcut`` would split it: its four corners in the world."""
    node, first, second = loopcut(f, graph, origin, direction, stroke_dir)
    p = graph["nodes"][node]["params"]
    R, size = _frame(p), np.asarray(first["size"], np.float64)
    c = np.asarray(first["center"], np.float64)
    ax = int(np.argmax(np.abs(R.T @ (np.asarray(second["center"], np.float64) - c))))
    u, v = (i for i in range(3) if i != ax)
    ring = np.zeros((4, 3))
    ring[:, ax] = 0.5 * size[ax]
    ring[:, u] = np.array([1, -1, -1, 1]) * 0.5 * size[u]
    ring[:, v] = np.array([1, 1, -1, -1]) * 0.5 * size[v]
    return c + _polarity(f, hit(f, origin, direction)[1])[1] + ring @ R.T


def loopcut(f: FieldModel, graph: dict, origin, direction, stroke_dir) -> tuple[str, dict, dict]:
    """Split the box under the ray in two along the line the stroke draws, where the ray meets it: returns the box node, its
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
    # the cut runs along the stroke, square to the box: it splits the in-face axis most across the stroke
    ax = min((i for i in range(3) if i != nrm), key=lambda i: abs(sd[i]))
    at = float(np.clip(local_hit[ax], -size[ax] / 2 + 1e-6, size[ax] / 2 - 1e-6))
    lo, hi = -size[ax] / 2, size[ax] / 2
    first, second = size.copy(), size.copy()
    first[ax], second[ax] = at - lo, hi - at
    c1, c2 = np.zeros(3), np.zeros(3)
    c1[ax], c2[ax] = 0.5 * (lo + at), 0.5 * (at + hi)
    one = {"size": first.tolist(), "center": (c + R @ c1).tolist()}
    two = {**{k: v for k, v in p.items()}, "size": second.tolist(), "center": (c + R @ c2).tolist()}
    return shape, one, two


# ---------------------------------------------------------------- F4b: draw-cut

DRAW_SHAPES = ("box", "circle", "ngon", "lasso")
DRAW_MODES = ("cut", "join", "slice", "inset", "make")


def face_frame(f: FieldModel, graph: dict, origin, direction) -> dict:
    """The drawing plane where the ray meets the part: the hit point, the face normal, and in-plane axes
    lined up with the shape that made the face (its own axes, as BoxCutter lines up with face edges)."""
    p0, shape = hit(f, origin, direction)
    n = f.gradient(p0[None])[0]
    n /= np.linalg.norm(n)
    node = graph["nodes"].get(node_of(graph, shape))
    R = _frame(node["params"]) if node is not None and "rotation" in node["params"] else np.eye(3)
    ax = min(range(3), key=lambda i: abs(R[:, i] @ n))  # the shape axis lying most in the face
    x = R[:, ax] - (R[:, ax] @ n) * n
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    centre = np.asarray(node["params"].get("center", p0), np.float64) if node is not None else p0
    origin_ = centre - ((centre - p0) @ n) * n  # grid origin: the shape's centre, on the face
    return {"point": p0, "normal": n, "x": x, "y": np.cross(n, x), "shape": shape, "grid_origin": origin_}


def _uv(fr: dict, pts, grid: float) -> np.ndarray:
    P = np.asarray(pts, np.float64).reshape(-1, 3) - fr["grid_origin"]
    uv = np.stack([P @ fr["x"], P @ fr["y"]], 1)
    if grid > 0:
        uv = np.round(uv / grid) * grid
    return uv


def draw_cut(f: FieldModel, graph: dict, origin, direction, shape: str, points, depth: float, mode: str = "cut",
             sides: int = 6, grid: float = 0.0, corner_radius: float = 0.0, custom: list | None = None,
             frame: dict | None = None) -> dict:
    """The Field Outline that a draw-cut makes: the drawing plane from the ray, the outline from ``points``
    (world points on that face: box = two corners, circle and n-gon = centre and a point on the rim, lasso =
    the drawn path), snapped to ``grid`` metres on the face, as thick as the mode needs. Returns the outline's
    parameters, its size on the face and the mode's placement. ``custom``: an outline to stretch into the drawn box, as
    points in a box one wide and one high (shape custom). ``frame``: the drawing plane, when it is known already."""
    if shape not in (*DRAW_SHAPES, "custom"):
        raise FieldError(f"shape must be one of {', '.join(DRAW_SHAPES)}, custom")
    if shape == "custom" and not custom:
        raise FieldError("no custom shape yet: take one from a cutter first")
    if mode not in DRAW_MODES:
        raise FieldError(f"mode must be one of {', '.join(DRAW_MODES)}")
    if not 0 < depth <= 100:
        raise FieldError("depth must be from 0 to 100 m")
    fr = frame or face_frame(f, graph, origin, direction)
    uv = _uv(fr, points, grid)
    spin = 0.0
    if shape in ("box", "custom"):
        if len(uv) != 2:
            raise FieldError("a box is drawn from one corner to the other: two points")
        w, h = np.abs(uv[1] - uv[0])
        mid = uv.mean(0)
        extra = {}
        if shape == "custom":
            shape = "lasso"
            extra = {"points": json.dumps([[round(float(a * w), 9), round(float(b * h), 9)] for a, b in custom or []])}
    elif shape in ("circle", "ngon"):
        if len(uv) != 2:
            raise FieldError(f"a {shape} is drawn from its centre to its rim: two points")
        r = float(np.linalg.norm(uv[1] - uv[0]))
        w = h = 2 * r
        mid = uv[0]
        d = uv[1] - uv[0]
        spin = float(np.degrees(np.arctan2(d[1], d[0]))) - 90.0 if shape == "ngon" else 0.0
        extra = {"sides": int(sides)} if shape == "ngon" else {}
    else:
        if len(uv) < 3:
            raise FieldError("a lasso needs at least three points")
        mid = uv.mean(0)
        loop = uv - mid
        keep = np.r_[True, np.linalg.norm(np.diff(loop, axis=0), axis=1) > 1e-9]  # snapping can stack points
        loop = loop[keep]
        while len(loop) > 1 and np.linalg.norm(loop[-1] - loop[0]) <= 1e-9:  # drawn back to where it began
            loop = loop[:-1]
        if len(loop) < 3:
            raise FieldError("the lasso is too small for the grid")
        w, h = np.ptp(loop, axis=0)
        extra = {"points": json.dumps([[round(float(a), 9), round(float(b), 9)] for a, b in loop])}
    if min(w, h) < 1e-6:
        raise FieldError("the outline is too thin: drag further")
    lo, hi = f.bounds()
    lift = 0.01 * float(np.max(np.asarray(hi) - np.asarray(lo)))  # how far past the surface a cutter reaches
    z0, z1 = {"cut": (-depth, lift), "slice": (-depth, lift), "join": (-lift, depth), "make": (0.0, depth),
              "inset": (-2.0 * depth, lift)}[mode]
    n, x, y = fr["normal"], fr["x"], fr["y"]
    c = fr["grid_origin"] + mid[0] * x + mid[1] * y + 0.5 * (z0 + z1) * n
    R = np.stack([x, y, n], 1)
    params = {"shape": shape, "size": [float(w), float(h), float(z1 - z0)], "corner_radius": float(corner_radius),
              "center": [float(v) for v in c], "rotation": _gesture()._euler_xyz(R), "turn": spin,
              "proud": 0.0 if mode == "make" else lift, "cap_end": "top" if mode in ("join", "make") else "bottom", **extra}
    # the outline on the face, in world space, for the viewport to draw while the shape is dragged out
    if shape == "box":
        loop = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) * 0.5
    elif shape == "circle":
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        loop = 0.5 * w * np.stack([np.cos(a), np.sin(a)], 1)
    elif shape == "ngon":
        a = 2 * np.pi * np.arange(int(sides)) / int(sides) + np.pi / 2
        loop = 0.5 * w * np.stack([np.cos(a), np.sin(a)], 1)
    else:
        loop = np.asarray(json.loads(extra["points"]))
    at = fr["grid_origin"] + mid[0] * x + mid[1] * y
    c_, s_ = np.cos(np.radians(spin)), np.sin(np.radians(spin))
    loop = loop @ np.array([[c_, s_], [-s_, c_]])
    world = at + loop[:, :1] * R[:, 0] + loop[:, 1:] * R[:, 1]
    return {"params": params, "face": fr["shape"], "width": float(w), "height": float(h), "depth": float(depth),
            "outline": world, "at": at, "frame": fr, "lift": lift, "mode": mode}


# ---------------------------------------------------------------- F4b: plugs

# A plug is a small detail part dropped onto a face: parts laid out in the face's frame, in units of the plug's
# size (x, y across the face, z out of it), each adding material or cutting it. Names come from the library.
PLUGS: dict[str, dict] = {
    "vent": {"help": "A grille: a shallow recessed panel (4% of its size deep) with five slots in its floor",
             "parts": [("field_box", "cut", {"size": [1.0, 0.7, 0.08], "corner_radius": 0.02}, [0, 0, 0]),
                       *[("field_box", "cut", {"size": [0.8, 0.07, 0.16], "corner_radius": 0.035},
                          [0, y, -0.06]) for y in (-0.24, -0.12, 0.0, 0.12, 0.24)]]},
    "bolt": {"help": "A hex bolt head on a round washer",
             "parts": [("field_cylinder", "add", {"radius": 0.5, "height": 0.12}, [0, 0, 0.06]),
                       ("field_outline", "add", {"shape": "ngon", "sides": 6, "size": [0.7, 0.7, 0.3]},
                        [0, 0, 0.27])]},
    "rivet": {"help": "A round-headed rivet", "parts": [("field_sphere", "add", {"radius": 0.5}, [0, 0, -0.25])]},
    "hole": {"help": "A drilled hole with a chamfered rim (counter-sunk)",
             "parts": [("field_cylinder", "cut", {"radius": 0.3, "height": 4.0}, [0, 0, -1.9]),
                       ("field_cone", "cut", {"bottom_radius": 0.3, "top_radius": 0.5, "height": 0.2},
                        [0, 0, -0.1])]},
    "panel": {"help": "A raised access panel with rounded corners and four screws",
              "parts": [("field_box", "add", {"size": [1.0, 0.7, 0.06], "corner_radius": 0.02}, [0, 0, 0.03]),
                        *[("field_cylinder", "cut", {"radius": 0.03, "height": 0.1}, [x, y, 0.06])
                          for x in (-0.42, 0.42) for y in (-0.27, 0.27)]]},
    "handle": {"help": "A grab handle: a bar on two posts",
               "parts": [("field_capsule", "add", {"length": 0.8, "radius": 0.06}, [0, 0, 0.3]),
                         *[("field_cylinder", "add", {"radius": 0.06, "height": 0.3}, [x, 0, 0.15])
                           for x in (-0.4, 0.4)]]},
}
_SCALED = {"size": "all", "radius": 1, "height": 1, "length": 1, "corner_radius": 1, "bottom_radius": 1,
           "top_radius": 1}


def plug_parts(f: FieldModel, graph: dict, origin, direction, plug: str, size: float, spin: float = 0.0,
               grid: float = 0.0) -> dict:
    """Where a plug lands and its parts as node parameters: the face under the ray (lined up as for a draw-cut,
    turned ``spin`` degrees about its normal, the spot snapped to ``grid``), scaled to ``size`` metres."""
    if plug not in PLUGS:
        raise FieldError(f"no plug {plug!r}; plugs are {', '.join(PLUGS)}")
    if not 0 < size <= 100:
        raise FieldError("size must be from 0 to 100 m")
    fr = face_frame(f, graph, origin, direction)
    uv = _uv(fr, [fr["point"]], grid)[0]
    at = fr["grid_origin"] + uv[0] * fr["x"] + uv[1] * fr["y"]
    a = np.radians(spin)
    x = np.cos(a) * fr["x"] + np.sin(a) * fr["y"]
    F = np.stack([x, np.cross(fr["normal"], x), fr["normal"]], 1)  # the plug's own frame on the face
    G = _gesture()
    out = []
    for t, op, params, pos in PLUGS[plug]["parts"]:
        p = {}
        for k, v in params.items():
            if _SCALED.get(k) == "all":
                p[k] = [float(c) * size for c in v]
            elif k in _SCALED:
                p[k] = float(v) * size
            else:
                p[k] = v
        # every shape node's own axis is local Z (cylinders, cones, outlines): turn it onto the face normal;
        # a capsule lies along the face (its Z onto the plug's X)
        R = F @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float) if t == "field_capsule" else F
        p["center"] = [float(c) for c in at + F @ (np.asarray(pos, float) * size)]
        p["rotation"] = G._euler_xyz(R)
        out.append((t, op, p))
    return {"face": fr["shape"], "at": at, "normal": fr["normal"], "parts": out}


def plug_outlines(plug: dict) -> list[np.ndarray]:
    """The parts of a ``plug_parts`` answer, each outlined where it meets the face: closed loops of world points."""
    at, n = np.asarray(plug["at"], np.float64), np.asarray(plug["normal"], np.float64)
    a = 2 * np.pi * np.arange(32) / 32
    circle = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    out = []
    for t, _op, p in plug["parts"]:
        c, R = np.asarray(p["center"], np.float64), _frame(p)
        if t == "field_capsule":  # lies along its own Z
            half = 0.5 * float(p["length"])
            r = float(p["radius"])
            end = np.stack([0 * a[:17], r * np.cos(a[:17]), half + r * np.sin(a[:17])], 1)
            loop = np.concatenate([end, end * [1, -1, -1]])
        elif t == "field_box":
            loop = np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]]) * 0.5 * np.asarray(p["size"], float)
        elif t == "field_outline":
            b = 2 * np.pi * np.arange(int(p["sides"])) / int(p["sides"]) + np.pi / 2
            loop = 0.5 * float(p["size"][0]) * np.stack([np.cos(b), np.sin(b), 0 * b], 1)
        elif t == "field_sphere":  # the ring where the ball passes through the face
            loop = circle * float(np.sqrt(max(float(p["radius"]) ** 2 - float((c - at) @ n) ** 2, 0.0)))
        else:
            loop = circle * float(p.get("radius", max(p.get("top_radius", 0.0), p.get("bottom_radius", 0.0))))
        flat = c + loop @ R.T
        out.append(flat - np.outer((flat - at) @ n, n))
    return out


# ---------------------------------------------------------------- F4b: single-edge bevels


def edge_bevel(f: FieldModel, origin, direction, radius: float, mode: str = "round") -> dict:
    """Round or chamfer only the straight edge under the ray, every other edge kept sharp: the recipe nodes of
    the bevel (an edge cutter that follows the two faces it joins when they are box faces or cylinder caps,
    otherwise a frozen sliver in a box along the edge), ready for a Field Edge Bevel node's ``edits``."""
    import copy as _copy

    G = _gesture()
    if mode not in ("round", "chamfer"):
        raise FieldError("mode must be round or chamfer")
    if not 0 < radius <= 1.0:
        raise FieldError("radius must be from 0 to 1 m")
    p, _ = hit(f, origin, direction)
    r = _copy.deepcopy(f.recipe())
    lo, hi = r.bounds()
    reach = max(3.0 * radius, 0.01 * float(np.max(hi - lo)))
    try:
        e = G.edge_at(r, p, reach)
        if not e.get("planar"):
            raise FieldError("no straight edge between two flat faces there: click right next to one")
        before = set(r.nodes)
        got = G._bevel_edge(r, e, float(radius), mode)
    except FieldError:
        raise
    except Exception as ex:  # noqa: BLE001 - RecipeError: too short, no edge
        raise FieldError(str(ex)) from None
    part = got["node"]
    keep = {k for k in _subtree(r.nodes, part) if k not in before}
    return {"part": part, "convex": bool(got["convex"]), "nodes": {k: r.nodes[k] for k in keep},
            "length": float(got["length_m"]), "follows": bool(got["follows_edits"])}


def _subtree(nodes: dict, nid: str) -> set:
    out, todo = set(), [nid]
    while todo:
        k = todo.pop()
        if k in out or k not in nodes:
            continue
        out.add(k)
        n = nodes[k]
        todo += list(n.get("children") or ()) + ([n["child"]] if "child" in n else [])
    return out


# ---------------------------------------------------------------- F4b: panel lines


def panel_outline(f: FieldModel, rays: list, loop: bool = False, n: int = 128, hits: list | None = None) -> np.ndarray:
    """Where a panel line would run, a closed loop of world points: a stroke there and back again, or for a
    ``loop`` the part's outermost outline in the plane that cuts it. ``hits`` keeps a stroke's points between calls
    (one per ray, None off the part), so a growing stroke only traces its new rays."""
    if not loop:
        hits = [] if hits is None else hits
        for o, d in rays[len(hits):]:
            try:
                hits.append(hit(f, o, d)[0])
            except FieldError:
                hits.append(None)
        pts = [p for p in hits if p is not None]
        return np.asarray(pts + pts[-2:0:-1], np.float64).reshape(-1, 3)
    p = panel_guides(f, [rays[0], rays[-1]], True)[0][1]
    R, at = _frame(p), np.asarray(p["center"], np.float64)
    lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
    mid = 0.5 * (lo + hi)
    mid = mid - ((mid - at) @ R[:, 2]) * R[:, 2]
    a = 2 * np.pi * np.arange(n) / n
    out = np.outer(np.cos(a), R[:, 0]) + np.outer(np.sin(a), R[:, 1])
    far = float(np.linalg.norm(hi - lo))
    t, L = np.full(n, far), max(f.lipschitz(), 1.0)
    for _ in range(200):  # walk in from outside, each point as far as its distance allows
        d = f.distance(mid + t[:, None] * out)
        if not (np.abs(d) > 1e-4 * far)[t > 0].any():
            break
        t = np.maximum(t - d / L, 0.0)
    return (mid + t[:, None] * out)[t > 0]


def panel_guides(f: FieldModel, rays: list, loop: bool = False) -> list[tuple[str, dict]]:
    """The guide shapes of a panel line drawn on the part: for a stroke, one thin wall per segment between the
    points where the rays meet the surface, standing square to it; for a ``loop``, a plane through the first
    point square to the stroke, so the line runs right round the part. Returns (node type, params) pairs."""
    pts = []
    for o, d in rays:  # points of the stroke that run off the part are skipped
        try:
            pts.append(hit(f, o, d)[0])
        except FieldError:
            continue
    if len(pts) < 2:
        raise FieldError("a panel line needs a stroke: at least two points on the part")
    G = _gesture()
    out = []
    if loop:
        n = f.gradient(pts[0][None])[0]
        run = pts[-1] - pts[0]
        run -= (run @ n) * n
        if np.linalg.norm(run) < 1e-9:
            raise FieldError("the stroke is too short: drag across the surface")
        z = run / np.linalg.norm(run)  # the plane's normal: along the stroke, so the line runs across it
        x = np.cross(n, z)
        R = np.stack([x, np.cross(z, x), z], 1)
        return [("field_half_space", {"center": [float(v) for v in pts[0]], "rotation": G._euler_xyz(R)})]
    lo, hi = f.bounds()
    tall = float(np.max(np.asarray(hi) - np.asarray(lo)))
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        n = f.gradient(np.stack([a, b])).sum(0)
        n /= np.linalg.norm(n)
        run = b - a
        run -= (run @ n) * n
        length = float(np.linalg.norm(run))
        if length < 1e-9:
            continue
        x = run / length
        R = np.stack([x, np.cross(n, x), n], 1)
        out.append(("field_box", {"size": [length, 1e-4, tall], "center": [float(v) for v in 0.5 * (a + b)],
                                  "rotation": G._euler_xyz(R)}))
    if not out:
        raise FieldError("the stroke is too short: drag across the surface")
    return out
