# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve nodes (docs/EFFECTS.md): Curve Shape, Curve Resample, Curve Trim, Curve to Points, Curve Tube, Shell, Lightning and Follow
Curve. A curve is an open polyline of a geometry, so every point node works on it too; renders draw it round."""

from __future__ import annotations

import math

import numpy as np

from . import particle_nodes as PN
from .geometry import Geometry, GeometryError
from .nodegraph import NODE_TYPES, GraphError, Socket, node
from .params import ParamSpec

GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")
MAX_POINTS = 20_000_000
MAX_SHELL = 2_000_000  # corners of the balls round points
_SEED = ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another random set")


def _place(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


def _curves(ctx, inputs, name: str = "geometry") -> tuple[Geometry, np.ndarray, np.ndarray]:
    """(geometry, the points of each curve one after another, where each curve starts in them). A closed shape counts as a
    curve that ends where it starts."""
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    if not g.count("prim"):
        raise GraphError(f"node {ctx.node_id!r}: it needs curves (Curve Shape, Line, Lightning, or a shape's edges)")
    size = np.diff(g.prim_start)
    start = g.prim_start[:-1]
    n = size + g.prim_closed
    at = np.concatenate([[0], np.cumsum(n)])
    k = np.arange(at[-1]) - np.repeat(at[:-1], n)
    idx = g.vertex_point[np.repeat(start, n) + k % np.repeat(size, n)]
    return g, idx, at


def _none(inputs, name: str = "geometry") -> bool:
    """Nothing there (a trimmed curve that has not begun to grow): the curve nodes hand that on."""
    g = inputs.get(name)
    return g is not None and not g.count("point")


def _along(P: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance along its curve of every point, each curve's length)."""
    d = np.zeros(len(P))
    d[1:] = np.linalg.norm(np.diff(P, axis=0), axis=1)
    d[at[:-1]] = 0.0
    s = np.cumsum(d)
    s = s - np.repeat(s[at[:-1]], np.diff(at))
    return s, s[at[1:] - 1]


def _sample(g: Geometry, idx, at, curve: np.ndarray, dist: np.ndarray) -> dict:
    """Every point attribute ``dist`` metres along curve number ``curve``."""
    P = np.asarray(g.P)[idx]
    s, length = _along(P, at)
    k, j, f = _between(s, length, at, curve, dist)
    out = {}
    for name in g.attribs["point"]:
        a = np.asarray(g.read("point", name))[idx]
        if a.dtype.kind == "f":
            w = f if a.ndim == 1 else f[:, None]
            out[name] = a[k] * (1.0 - w) + a[j] * w
        else:
            out[name] = a[np.where(f < 0.5, k, j)]
    d = P[j] - P[k]
    out["tangent"] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    out["u"] = np.where(length[curve] > 0, dist / np.where(length[curve] > 0, length[curve], 1.0), 0.0)
    return out


def _between(s, length, at, curve: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two points ``dist`` metres along each ``curve`` lies between, and how far from the first to the second."""
    # one search over all curves: each curve's distances are shifted past the one before
    shift = np.concatenate([[0.0], np.cumsum(length + 1.0)])[:-1]
    k = np.searchsorted(s + np.repeat(shift, np.diff(at)), dist + shift[curve], side="right") - 1
    k = np.clip(k, at[curve], np.maximum(at[curve + 1] - 2, at[curve]))
    j = np.minimum(k + 1, at[curve + 1] - 1)
    span = s[j] - s[k]
    f = np.clip(np.where(span > 0, (dist - s[k]) / np.where(span > 0, span, 1.0), 0.0), 0.0, 1.0)
    return k, j, f


def _polylines(points: dict, n: np.ndarray) -> Geometry:
    """Curves of ``n`` points each from attributes laid one curve after another."""
    out = Geometry.from_points(points["P"])
    for k, a in points.items():
        if k != "P":
            out.attribs["point"][k] = a
    out.vertex_point = np.arange(int(n.sum()), dtype=np.int64)
    out.prim_start = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    out.prim_closed = np.zeros(len(n), bool)
    return out


def _copy_prims(src: Geometry, out: Geometry, which=None) -> Geometry:
    for k in src.attribs["prim"]:
        if k != "effect":
            a = np.asarray(src.read("prim", k))
            out.attribs["prim"][k] = a.copy() if which is None else a[which]
    return out


def _frame(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(axis, float)
    if np.linalg.norm(a) < 1e-9:
        raise GeometryError("the axis can't be zero")
    a = a / np.linalg.norm(a)
    x = np.cross([0.0, 0.0, 1.0] if abs(a[2]) < 0.999 else [0.0, 1.0, 0.0], a)
    x /= np.linalg.norm(x)
    return x, np.cross(a, x), a


@node("curve_shape", "Curve Shape", "geometry", "geometry", outputs=[GEO_OUT],
      params={"shape": ParamSpec("Shape", choices=("circle", "spiral", "helix", "star"), help="spiral: flat, helix: a coil, "
                                                                                              "star: points in and out"),
              "position": _place("Position", "Its centre (a helix: the bottom)"),
              "axis": ParamSpec("Axis", "", -1e6, 1e6, -1.0, 1.0, 0.01, 3, vector=True, help="What it goes round"),
              "radius": ParamSpec("Radius", "m", 0.0, 1e6, 0.0, 5.0, 0.01, 3, help="Its outer radius"),
              "inner": ParamSpec("Inner radius", "m", 0.0, 1e6, 0.0, 5.0, 0.01, 3, help="Where a spiral, a coil's top or a star's "
                                                                                       "dents are"),
              "height": ParamSpec("Height", "m", -1e6, 1e6, -5.0, 5.0, 0.01, 3, help="How far a helix climbs"),
              "turns": ParamSpec("Turns", "", 0.01, 1e4, 0.5, 10.0, 0.1, 2, help="Of a spiral or helix; a star: its tips"),
              "start": ParamSpec("Start angle", "°", -1e6, 1e6, -180.0, 180.0, 1.0, 1, help="Turns the whole shape"),
              "points": ParamSpec("Points", "", 3, 1_000_000, 8, 500, 1, 0, integer=True, help="Along the curve")},
      defaults={"shape": "circle", "position": (0.0, 0.0, 1.0), "axis": (0.0, 0.0, 1.0), "radius": 1.0, "inner": 0.5, "height": 1.0,
                "turns": 5.0, "start": 0.0, "points": 97},
      summary="A {shape} {radius} wide")  # fmt: skip
def _curve_shape(ctx, inputs, p):
    """A circle, spiral, coil or star as a curve: halos, spell rings, springs of energy."""
    n, shape = int(p["points"]), p["shape"]
    s = np.linspace(0.0, 1.0, n)
    R, r = float(p["radius"]), float(p["inner"])
    turns = 1.0 if shape in ("circle", "star") else float(p["turns"])
    a = 2 * np.pi * turns * s + math.radians(float(p["start"]))
    rad = np.full(n, R)
    if shape in ("spiral", "helix"):
        rad = R + (r - R) * s
    elif shape == "star":
        k = max(2, round(float(p["turns"])))
        rad = r + (R - r) * np.abs(1.0 - 2.0 * np.mod(s * k, 1.0))
    x, y, z = _frame(p["axis"])
    h = float(p["height"]) * s if shape == "helix" else np.zeros(n)
    P = np.asarray(p["position"], float) + (rad * np.cos(a))[:, None] * x + (rad * np.sin(a))[:, None] * y + h[:, None] * z
    out = Geometry.from_polys(P, np.arange(n)[None], closed=False)
    out.set_attrib("point", "u", s)
    return {"geometry": out}


@node("curve_resample", "Curve Resample", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"by": ParamSpec("By", choices=("count", "spacing"), help="A number of points a curve, or a distance between them"),
              "count": ParamSpec("Count", "", 2, 1_000_000, 2, 500, 1, 0, integer=True, help="Points on each curve"),
              "spacing": ParamSpec("Spacing", "m", 1e-6, 1e6, 0.001, 1.0, 0.001, 4, help="Distance between points")},
      defaults={"by": "count", "count": 50, "spacing": 0.05},
      summary="Evenly spaced points by {by}")  # fmt: skip
def _curve_resample(ctx, inputs, p):
    """Puts evenly spaced points along each curve, and gives them u (0 at the start, 1 at the end) and tangent."""
    if _none(inputs):
        return {"geometry": inputs["geometry"]}
    g, idx, at = _curves(ctx, inputs)
    _s, length = _along(np.asarray(g.P)[idx], at)
    n = np.full(len(length), int(p["count"])) if p["by"] == "count" else np.maximum(2, np.ceil(length / float(p["spacing"])).astype(np.int64) + 1)
    if n.sum() > MAX_POINTS:
        raise GeometryError(f"{int(n.sum()):,} points are too many; use a larger spacing or a smaller count")
    curve = np.repeat(np.arange(len(n)), n)
    k = np.arange(len(curve)) - np.repeat(np.concatenate([[0], np.cumsum(n)])[:-1], n)
    return {"geometry": _copy_prims(g, _polylines(_sample(g, idx, at, curve, length[curve] * k / (n[curve] - 1)), n))}


@node("curve_trim", "Curve Trim", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"start": ParamSpec("From", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, help="0: the curve's start, 1: its end"),
              "end": ParamSpec("To", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, help="Animate this from 0 to 1 to make curves grow")},
      defaults={"start": 0.0, "end": 1.0},
      summary="Keeps {start} to {end}")  # fmt: skip
def _curve_trim(ctx, inputs, p):
    """Keeps a part of each curve. Animate To and it draws itself."""
    if _none(inputs):
        return {"geometry": inputs["geometry"]}
    g, idx, at = _curves(ctx, inputs)
    a, b = sorted((float(p["start"]), float(p["end"])))
    if b - a < 1e-9:
        return {"geometry": Geometry()}
    n = np.diff(at)
    s, length = _along(np.asarray(g.P)[idx], at)
    curve = np.repeat(np.arange(len(n)), n)
    L = np.where(length > 0, length, 1.0)[curve]
    inside = (s / L > a + 1e-9) & (s / L < b - 1e-9)
    # the two cut ends of each curve and the points between them, in order
    c = np.concatenate([np.arange(len(n)), curve[inside], np.arange(len(n))])
    d = np.concatenate([a * length, s[inside], b * length])
    order = np.lexsort((np.repeat([0, 1, 2], [len(n), int(inside.sum()), len(n)]), c))
    c, d = c[order], d[order]
    pts = _sample(g, idx, at, c, d)
    return {"geometry": _copy_prims(g, _polylines(pts, np.bincount(c, minlength=len(n))))}


@node("curve_to_points", "Curve to Points", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      summary="Points where the curves were")  # fmt: skip
def _curve_to_points(ctx, inputs, p):
    """Drops the curves and keeps their points, with u and tangent: beads, a trail of sparks, places to copy things to."""
    if _none(inputs):
        return {"geometry": inputs["geometry"]}
    g, idx, at = _curves(ctx, inputs)
    s, _length = _along(np.asarray(g.P)[idx], at)
    pts = _sample(g, idx, at, np.repeat(np.arange(len(at) - 1), np.diff(at)), s)
    return {"geometry": _polylines(pts, np.zeros(0, np.int64)) if not len(s) else _loose(pts)}


def _loose(pts: dict) -> Geometry:
    out = Geometry.from_points(pts["P"])
    for k, a in pts.items():
        if k != "P":
            out.attribs["point"][k] = a
    return out


@node("curve_tube", "Curve Tube", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"radius": ParamSpec("Radius", "m", 0.0, 1e6, 0.0, 0.5, 0.001, 4, help="Of the tube (times pscale where the points have one)"),
              "sides": ParamSpec("Sides", "", 3, 256, 3, 32, 1, 0, integer=True, help="Round it"),
              "twist": ParamSpec("Twist", "°", -1e6, 1e6, -360.0, 360.0, 1.0, 1, help="From one end to the other")},
      defaults={"radius": 0.02, "sides": 12, "twist": 0.0},
      summary="Tubes {radius} thick")  # fmt: skip
def _curve_tube(ctx, inputs, p):
    """A surface round each curve: cables, vines, or a beam's outer shell for Energy Surface."""
    return _tube(ctx, inputs, p)


def _tube(ctx, inputs, p, shape: np.ndarray | None = None, ring_closed: bool = True, sides: bool = False):
    """``shape``: the outline to carry along instead of a circle, (m, 2) across and up. ``sides``: follow the curves' N."""
    if _none(inputs):
        return {"geometry": inputs["geometry"]}
    g, idx, at = _curves(ctx, inputs)
    P = np.asarray(g.P)[idx]
    n, m = np.diff(at), int(p["sides"]) if shape is None else len(shape)
    if len(P) * m > MAX_POINTS:
        raise GeometryError("the tubes have too many points; use fewer sides or resample the curves")
    curve = np.repeat(np.arange(len(n)), n)
    first, last = np.zeros(len(P), bool), np.zeros(len(P), bool)
    first[at[:-1]], last[at[1:] - 1] = True, True
    fwd = np.roll(P, -1, 0) - P
    fwd[last] = 0.0
    t = fwd + np.where(first[:, None], 0.0, np.roll(fwd, 1, 0))
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    # a frame carried along each curve without turning: point k of every curve at once
    X = np.zeros_like(P)
    e = np.where(np.abs(t[at[:-1], 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
    x = np.cross(e, t[at[:-1]])
    X[at[:-1]] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    order = np.argsort(-n, kind="stable")
    for k in range(1, int(n.max())):
        i = at[:-1][order[n[order] > k]] + k
        x = X[i - 1] - (X[i - 1] * t[i]).sum(1, keepdims=True) * t[i]
        w = np.linalg.norm(x, axis=1, keepdims=True)
        lost = w[:, 0] < 1e-4  # the curve turned right along the old side: any other side will do
        if lost.any():
            q = t[i[lost]]
            x[lost] = np.cross(np.where(np.abs(q[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]])), q)
            w = np.linalg.norm(x, axis=1, keepdims=True)
        X[i] = x / np.maximum(w, 1e-12)
    if sides and g.has_attrib("point", "N"):
        x = np.asarray(g.read("point", "N"), float)[idx]
        x = x - (x * t).sum(1, keepdims=True) * t
        w = np.linalg.norm(x, axis=1, keepdims=True)
        X = np.where(w > 1e-6, x / np.maximum(w, 1e-12), X)
    Y = np.cross(t, X)
    s, length = _along(P, at)
    u = s / np.where(length > 0, length, 1.0)[curve]
    a = 2 * np.pi * np.arange(m)[None] / m + np.radians(float(p["twist"])) * u[:, None]
    r = np.full(len(P), float(p["radius"]))
    if g.has_attrib("point", "pscale"):
        r = r * np.asarray(g.read("point", "pscale"))[idx]
    if shape is None:
        ring = np.cos(a)[..., None] * X[:, None] + np.sin(a)[..., None] * Y[:, None]
    else:
        w = np.radians(float(p["twist"])) * u[:, None]
        x = shape[:, 0] * np.cos(w) - shape[:, 1] * np.sin(w)
        y = shape[:, 0] * np.sin(w) + shape[:, 1] * np.cos(w)
        ring = x[..., None] * X[:, None] + y[..., None] * Y[:, None]
    Q = P[:, None] + r[:, None, None] * ring
    k = np.flatnonzero(~last)
    j = np.arange(m if ring_closed else m - 1)
    j2 = (j + 1) % m
    quads = np.stack([k[:, None] * m + j, k[:, None] * m + j2, (k[:, None] + 1) * m + j2, (k[:, None] + 1) * m + j], -1).reshape(-1, 4)
    out = Geometry.from_polys(Q.reshape(-1, 3), quads)
    if shape is None:
        out.set_attrib("point", "N", ring.reshape(-1, 3))
    out.set_attrib("point", "u", np.repeat(u, m))
    for name in g.attribs["point"]:
        if name not in ("P", "N", "u", "pscale"):
            out.attribs["point"][name] = np.repeat(np.asarray(g.read("point", name))[idx], m, axis=0)
    return {"geometry": out}


@node("curve_tube", "Curve Tube", "attribute", "attribute", inputs=[GEO_IN, Socket("outline", "geometry")], outputs=[GEO_OUT],
      params=NODE_TYPES["curve_tube"].params, defaults=NODE_TYPES["curve_tube"].defaults, version=2, upgrade=dict)  # fmt: skip
def _curve_tube_v2(ctx, inputs, p):
    """A surface round each curve: cables, vines, or a beam's outer shell for Energy Surface. Wire a flat curve into outline to carry
    that shape along instead of a circle (rails, gutters, ribbons); Curve Sides says which way it lies."""
    shape, ring = None, True
    o = inputs.get("outline")
    if o is not None and o.count("prim"):
        q = np.asarray(o.P)[o.prim_points(0)]
        ring = bool(o.prim_closed[0]) or np.allclose(q[0], q[-1])
        q = q[:-1] if ring and not o.prim_closed[0] else q
        if len(q) < 2:
            raise GeometryError("the outline needs two points or more")
        shape = q[:, :2] * float(p["radius"])
        p = {**p, "radius": 1.0}
    return _tube(ctx, inputs, p, shape, ring, True)


@node("lightning", "Lightning", "effects", "geometry", inputs=[Socket("path", "geometry")], outputs=[GEO_OUT],
      params={"start": _place("From", "Where the bolt starts (with nothing wired into Path)"),
              "end": _place("To", "Where it ends"),
              "jagged": ParamSpec("Jagged", "", 0.0, 2.0, 0.0, 0.5, 0.01, 3, help="How far it strays, as a share of its length"),
              "detail": ParamSpec("Detail", "", 1, 12, 3, 9, 1, 0, integer=True, help="Each step doubles the corners"),
              "branches": ParamSpec("Branches", "", 0, 1000, 0, 30, 1, 0, integer=True, help="Side bolts"),
              "branch_length": ParamSpec("Branch length", "", 0.0, 2.0, 0.0, 1.0, 0.01, 2, help="As a share of the bolt's length"),
              "strikes": ParamSpec("Strikes", "/s", 0.0, 1000.0, 0.0, 24.0, 0.5, 1, help="New bolts a second (0: it only crawls)"),
              "crawl": ParamSpec("Crawl", "", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="How fast a bolt squirms while it stands"),
              "radius": ParamSpec("Thickness", "m", 0.0, 1e5, 0.001, 0.05, 0.001, 4, help="Radius of the main bolt"),
              "seed": _SEED},
      defaults={"start": (0.0, 0.0, 3.0), "end": (0.0, 0.0, 0.0), "jagged": 0.12, "detail": 7, "branches": 8, "branch_length": 0.35,
                "strikes": 8.0, "crawl": 1.0, "radius": 0.012, "seed": 0},
      time_dependent=True, summary="A bolt to {end:pos}[ with {branches} branches]")  # fmt: skip
def _lightning(ctx, inputs, p):
    """Jagged bolts with side branches, that strike again and again: between two places, or along every curve wired into
    Path. Points carry pscale (thinner to the branches' tips), u, and level (0 main bolt, 1 branch). Wire it into Glow."""
    rng = PN._seed("lightning", int(p["seed"]), math.floor(float(ctx.time) * float(p["strikes"]) + 1e-6))
    m = (1 << int(p["detail"])) + 1
    if _none(inputs, "path"):
        return {"geometry": Geometry()}
    if inputs.get("path") is None:
        line = np.array([p["start"], p["end"]], float)
        paths = (line[0] + (line[1] - line[0]) * np.linspace(0, 1, m)[:, None])[None]
    else:
        g, idx, at = _curves(ctx, inputs, "path")
        _s, length = _along(np.asarray(g.P)[idx], at)
        c = np.repeat(np.arange(len(length)), m)
        if len(c) > MAX_POINTS:
            raise GeometryError("too many bolts for this much detail")
        paths = _sample(g, idx, at, c, length[c] * np.tile(np.linspace(0, 1, m), len(length)))["P"].reshape(-1, m, 3)
    t = float(ctx.time) * float(p["crawl"])
    main = _jag(paths, float(p["jagged"]), rng, t)
    P, R = [main], [np.full(main.shape[:2], float(p["radius"]))]
    U, level = [np.broadcast_to(np.linspace(0, 1, m), main.shape[:2])], [np.zeros(main.shape[:2], np.int64)]
    b = int(p["branches"])
    if len(main) * (m + b * max(3, (m - 1) // 4 + 1)) > MAX_POINTS:
        raise GeometryError("too many side bolts for this many bolts and this much detail")
    if b and float(p["branch_length"]) > 0.0:
        which = np.repeat(np.arange(len(main)), b)
        at_ = (rng.random(len(which)) * 0.85 * (m - 1)).astype(int)
        o = main[which, at_]
        whole = main[which, -1] - main[which, 0]
        L = np.linalg.norm(np.diff(paths[which], axis=1), axis=2).sum(1)
        way = main[which, np.minimum(at_ + max(1, m // 8), m - 1)] - o
        way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) + 0.9 * _dirs(rng, len(which))
        way = np.where((np.linalg.norm(whole, axis=1) < 1e-9)[:, None], _dirs(rng, len(which)), way)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        q = max(3, (m - 1) // 4 + 1)
        ln = L * float(p["branch_length"]) * rng.uniform(0.3, 1.0, len(which)) * (1.0 - at_ / m)
        s = np.linspace(0, 1, q)
        br = _jag(o[:, None] + way[:, None] * (ln[:, None] * s)[..., None], float(p["jagged"]) * 1.3, rng, t, free=True)
        P.append(br)
        R.append(np.broadcast_to(float(p["radius"]) * 0.55 * (1.0 - 0.9 * s), br.shape[:2]))
        U.append(np.broadcast_to(s, br.shape[:2]))
        level.append(np.ones(br.shape[:2], np.int64))
    pts = {"P": np.concatenate([x.reshape(-1, 3) for x in P]), "pscale": np.concatenate([x.ravel() for x in R]),
           "u": np.concatenate([x.ravel() for x in U]), "level": np.concatenate([x.ravel() for x in level])}
    return {"geometry": _polylines(pts, np.concatenate([np.full(len(x), x.shape[1]) for x in P]))}


def _dirs(rng, n: int) -> np.ndarray:
    d = rng.normal(size=(n, 3))
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def _jag(paths: np.ndarray, amount: float, rng, t: float, free: bool = False) -> np.ndarray:
    """Midpoint displacement of (bolts, 2^k + 1, 3) paths: every halving strays half as far. Ends stay, or the last one
    strays too with ``free``. Offsets turn slowly with ``t``."""
    n, m, _ = paths.shape
    L = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1)
    off = np.zeros_like(paths)
    step, amp = m - 1, amount * L

    def kick(k):
        a, b = _dirs(rng, n * k).reshape(n, k, 3), _dirs(rng, n * k).reshape(n, k, 3)
        w = t * (1.0 + rng.random((n, k, 1)))
        return (a * np.cos(w) + b * np.sin(w)) * np.abs(rng.normal(size=(n, k, 1)))

    if free:
        off[:, -1] = kick(1)[:, 0] * amp[:, None]
    while step > 1:
        half = step // 2
        mid = np.arange(half, m - 1, step)
        off[:, mid] = 0.5 * (off[:, mid - half] + off[:, np.minimum(mid + half, m - 1)]) + kick(len(mid)) * amp[:, None, None]
        step, amp = half, amp * 0.5
    return paths + off


@node("force_curve", "Follow Curve", "particles", "geometry", inputs=[GEO_IN, Socket("curve", "geometry")], outputs=[GEO_OUT],
      params={"speed": ParamSpec("Speed", "m/s", -1e5, 1e5, -20.0, 20.0, 0.1, 2, help="Along the curve"),
              "swirl": ParamSpec("Swirl", "m/s", -1e5, 1e5, -20.0, 20.0, 0.1, 2, help="Round it"),
              "distance": ParamSpec("Distance", "m", 0.0, 1e6, 0.0, 2.0, 0.01, 3, help="How far from the curve they settle"),
              "pull": ParamSpec("Pull", "1/s", 0.0, 1e4, 0.0, 20.0, 0.1, 2, help="How fast they come to that distance"),
              "grip": ParamSpec("Grip", "1/s", 0.0, 1e4, 0.0, 50.0, 0.1, 2, help="How closely they keep to it all"),
              "radius": ParamSpec("Reach", "m", 0.0, 1e6, 0.0, 20.0, 0.1, 2, help="Only particles this close (0: all)"),
              "group": PN._GROUP},
      defaults={"speed": 2.0, "swirl": 1.5, "distance": 0.1, "pull": 4.0, "grip": 8.0, "radius": 0.0, "group": ""},
      time_dependent=True, summary="Along the curve at {speed}, round it at {swirl}")  # fmt: skip
def _force_curve(ctx, inputs, p):
    """Makes particles stream along a curve and swirl round it: magic winding round an arm, sparks racing round a portal."""
    from scipy.spatial import KDTree

    g = PN._in(inputs, ctx).copy()
    if _none(inputs, "curve"):
        return {"geometry": g}
    c, idx, at = _curves(ctx, inputs, "curve")
    m = PN.targets(g, p["group"])
    if not m.any():
        return {"geometry": g}
    _s, length = _along(np.asarray(c.P)[idx], at)
    k = np.full(len(length), max(16, min(2000, 200_000 // len(length))))
    which = np.repeat(np.arange(len(k)), k)
    pts = _sample(c, idx, at, which, length[which] * np.tile(np.linspace(0, 1, k[0]), len(length)))
    P = np.asarray(g.P)[m]
    _d, i = KDTree(pts["P"]).query(P, workers=-1)
    tan = pts["tangent"][i]
    r = P - pts["P"][i]
    r = r - (r * tan).sum(1, keepdims=True) * tan
    d = np.linalg.norm(r, axis=1, keepdims=True)
    out = np.where(d > 1e-9, r / np.maximum(d, 1e-9), 0.0)
    want = float(p["speed"]) * tan + float(p["swirl"]) * np.cross(tan, out) + float(p["pull"]) * (float(p["distance"]) - d) * out
    v = PN._velocity(g)
    k_ = 1.0 - math.exp(-float(p["grip"]) * float(ctx.step))
    w = 1.0 if float(p["radius"]) <= 0 else (np.linalg.norm(P - pts["P"][i], axis=1, keepdims=True) <= float(p["radius"]))
    v[m] += w * k_ * (want - v[m])
    g.set_attrib("point", "v", v)
    return {"geometry": g}


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in ("curve_shape", "curve_resample", "curve_trim", "curve_to_points", "curve_tube", "lightning", "force_curve"):
        parallel_safe(k)


_register_parallel()


@node("shell", "Shell", "effects", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"distance": ParamSpec("Distance", "m", 0.0, 1e6, 0.0, 1.0, 0.005, 4, help="How far outside it the skin lies"),
              "detail": ParamSpec("Detail", "", 3, 128, 4, 32, 1, 0, integer=True, help="Segments round each ball and tube"),
              "fade": ParamSpec("Fade with age", toggle=True, help="Particles with a life: what the shell does fades out with them")},
      defaults={"distance": 0.1, "detail": 12, "fade": True},
      summary="A skin {distance} around it")  # fmt: skip
def _shell(ctx, inputs, p):
    """A closed skin round anything: a surface pushed out from an object's faces, a tube round each curve, a ball round each
    loose point (as thick as its pscale and the distance). Wire it into Energy Surface to bend light round the thing, or to
    make it glow. A field goes through Field to Mesh first."""
    g = PN._in(inputs, ctx)
    far, m = float(p["distance"]), int(p["detail"])
    n = g.count("point")
    if not n:
        return {"geometry": g}
    size = np.asarray(g.read("point", "pscale"), float) if g.has_attrib("point", "pscale") else np.zeros(n)
    level = np.asarray(g.read("point", "energy"), float) if g.has_attrib("point", "energy") else np.ones(n)
    if p["fade"] and g.has_attrib("point", "age") and g.has_attrib("point", "life"):
        life = np.asarray(g.read("point", "life"), float)
        level = level * np.where(life > 0.0, np.clip(1.0 - np.asarray(g.read("point", "age"), float) / np.maximum(life, 1e-9), 0.0, 1.0), 1.0)
    parts = []
    used = np.zeros(n, bool)
    used[g.vertex_point] = True
    loose = np.flatnonzero(~used)
    if len(loose):
        parts.append(_balls(np.asarray(g.P)[loose], size[loose] + far, level[loose], m))
    if g.count("prim") and g.prim_closed.any():
        parts.append(_skin(g, far, level))
    if g.count("prim") and not g.prim_closed.all():
        c = g.copy()
        c.set_attrib("point", "pscale", size + far)
        c.set_attrib("point", "energy", level)
        c = c.delete("prim", np.asarray(g.prim_closed))
        parts.append(_curve_tube(ctx, {"geometry": c}, {"radius": 1.0, "sides": max(m, 3), "twist": 0.0})["geometry"])
    return {"geometry": parts[0] if len(parts) == 1 else Geometry.merge(parts)}


def _balls(P: np.ndarray, r: np.ndarray, level: np.ndarray, m: int) -> Geometry:
    """A ball round each point."""
    keep = (r > 0.0) & (level > 0.0)
    P, r, level = P[keep], r[keep], level[keep]
    ball = NODE_TYPES["sphere_mesh"].cook(None, {}, {"rows": max(3, m // 2), "columns": m, "radius": 1.0, "center": (0.0, 0.0, 0.0)})["geometry"]
    N, tris = np.asarray(ball.P), ball.triangles()[0]
    k = len(N)
    if len(P) * k > MAX_SHELL:
        raise GeometryError(f"a shell round {len(P):,} points is too much; use a lower Detail, or fewer points (Blast, a lower rate)")
    if not len(P):
        return Geometry()
    out = Geometry.from_polys((P[:, None] + r[:, None, None] * N).reshape(-1, 3), (tris[None] + k * np.arange(len(P))[:, None, None]).reshape(-1, 3))
    out.set_attrib("point", "N", np.tile(N, (len(P), 1)))
    out.set_attrib("point", "energy", np.repeat(level, k))
    return out


def _skin(g: Geometry, far: float, level: np.ndarray) -> Geometry:
    """The closed faces pushed out along their normals. Corners in one place move together, so hard edges don't open."""
    tris, _ = g.triangles()
    idx, inv = np.unique(tris, return_inverse=True)
    P = np.asarray(g.P, float)[idx]
    fine = max(float(np.ptp(P, axis=0).max()), 1e-9) * 1e-6
    _, first, same = np.unique(np.round(P / fine).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    t = same.reshape(-1)[inv.reshape(-1)].reshape(-1, 3)
    C = P[first]
    fn = np.cross(C[t[:, 1]] - C[t[:, 0]], C[t[:, 2]] - C[t[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    # (each face counts by its angle at the corner, however it is cut into triangles)
    N = np.zeros_like(C)
    for k in range(3):
        a, b = C[t[:, (k + 1) % 3]] - C[t[:, k]], C[t[:, (k + 2) % 3]] - C[t[:, k]]
        np.add.at(N, t[:, k], fn * np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))[:, None])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    lean = np.ones(len(C))  # at an edge the point goes further, so that the faces beside it lie at the distance (2 x at most)
    np.minimum.at(lean, t.ravel(), (N[t] * fn[:, None]).sum(2).ravel())
    out = Geometry.from_polys(C + (far / np.maximum(lean, 0.5))[:, None] * N, t)
    out.set_attrib("point", "N", N)
    out.set_attrib("point", "energy", level[idx][first])
    return out
