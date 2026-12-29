# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that change the build of a geometry, and values along curves and edges (docs/VALUES.md "Shapes and curves", core/reshape.py)."""

from __future__ import annotations

import json

import numpy as np

from . import instances as I
from . import lookup as L
from . import path_nodes as PN
from . import reshape as R
from . import value_nodes as VN
from . import value_use as U
from . import values as V
from .geometry import Geometry, GeometryError
from .lookup_nodes import TARGET, across, outs, tidy

from .params import ParamSpec
from .value_geo_nodes import GEO, _WHERE, geo_node
from .value_nodes import choice, free, num, value_node, vec3, whole


_ON = choice("Domain", ("point", "prim"), help="point, or prim (a face or curve)")


def _ints(a) -> np.ndarray:
    return np.asarray(a).astype(np.int64)


# -- whole shapes ------------------------------------------------------------------------------------------------------
@geo_node("shape_bounds", "Bounding Box", options={"radius": (ParamSpec("Use Radius", toggle=True, help="Points with a pscale count as balls"), False)},
          outs=(GEO, *outs("low", "high")), copies=True, category="geometry", summary="A box that just holds everything")  # fmt: skip
def _bounds(G, S, p, ctx):
    """The box that just holds a geometry, with its low and high corner as values: place things on top, scale to fit."""
    g = G["geometry"]
    if not g.count("point"):
        z = V.const((0.0, 0.0, 0.0), "vector")
        return Geometry(), z, z
    lo, hi = I.box_of(g)
    if p["radius"] and g.has_attrib("point", "pscale"):
        r = np.asarray(g.read("point", "pscale"))[:, None]
        lo, hi = np.minimum(lo, (g.P - r).min(0)), np.maximum(hi, (g.P + r).max(0))
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return Geometry.from_polys(lo + c * (hi - lo), np.array(faces)), V.const(lo, "vector"), V.const(hi, "vector")


@geo_node("shape_hull", "Convex Hull", category="geometry", summary="The tightest shape without dents")
def _hull(G, S, p, ctx):
    """The smallest shape without dents that holds every point: a quick stand-in for collisions, or a cut stone from random points."""
    return R.hull(G["geometry"].P)


@geo_node("shape_repeat", "Duplicate Elements", {"where": _WHERE, "times": whole("Amount", 1, 0, 1_000_000, help="How many of each one there are after")},
          {"on": (_ON, "point")}, outs=(GEO, *outs("copy")), summary="Each {on} {times} times")  # fmt: skip
def _repeat(G, S, p, ctx):
    """Makes each point or face as many times as a value says, in the same place. Copy counts them from 0, to move them apart."""
    g = G["geometry"]
    h = U.Here(g, p["on"], ctx)
    times, m = _ints(h.read(S["times"])[0]), h.mask(S["where"])
    out, copy = R.repeat(g, p["on"], times if m is None else np.where(m, times, 0))
    out.set_attrib(p["on"], "copy", copy, type="int")
    return out, V.attr("copy", 1, "integer")


@geo_node("shape_join", "Merge by Distance", {"where": _WHERE, "group": whole("Group ID", 0, help="For by ID: points with the same number become one")},
          {"by": (choice("Mode", ("distance", "along edges", "number"), help="along edges: only points that share an edge"), "distance"),
           "distance": (num("Distance", 0.001, 0.0, soft=(0.0, 0.1), step=0.001, dec=4, unit="m").spec, 0.001)},
          summary="Points joined by {by}")  # fmt: skip
def _join(G, S, p, ctx):
    """Makes one point of points that are close together, or that share a number. Faces that shrink to nothing go."""
    g = G["geometry"]
    n = g.count("point")
    h = U.Here(g, "point", ctx)
    m = h.mask(S["where"])
    m = np.ones(n, bool) if m is None else m
    to, rows = np.arange(n), np.flatnonzero(m)
    if p["by"] == "number":
        ids = _ints(h.read(S["group"])[0])
        u, at = np.unique(ids[rows], return_inverse=True)
        first = np.full(len(u), n)
        np.minimum.at(first, at.reshape(-1), rows)
        to[rows] = first[at.reshape(-1)]
    elif p["by"] == "distance" and len(rows):
        to[rows] = rows[L.cluster(np.asarray(g.P)[rows], np.zeros(len(rows), np.int64), float(p["distance"]))]
    elif len(rows):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        e, _ = L.edges(g)
        e = e[(np.linalg.norm(g.P[e[:, 0]] - g.P[e[:, 1]], axis=1) <= p["distance"]) & m[e].all(1)]
        _k, to = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return R.join(g, to)


@geo_node("shape_sort", "Sort Elements", {"where": _WHERE, "group": whole("Group", 0), "by": free("number", lambda: V.attr("index", 1, "integer", V.glob("index")))},
          {"on": (_ON, "point"), "down": (ParamSpec("Descending", toggle=True), False)}, copies=True, summary="{on}s in a new order[, largest first{?down}]")  # fmt: skip
def _sort(G, S, p, ctx):
    """Gives points or faces new numbers in the order of a value: by height, by distance, at random. What looks at numbers follows."""
    g = G["geometry"]
    h = U.Here(g, p["on"], ctx)
    ids, w = h.read(S["group"], S["by"])
    return R.sort(g, p["on"], R.order_by(-w if p["down"] else w, _ints(ids), h.mask(S["where"])))


@geo_node("shape_name", "Set Geometry Name", options={"name": (ParamSpec("Name", text=True, max_len=120, help="Shown in the spreadsheet, and read by Names"), "part")},
          copies=True, texts=("name",), summary="Called {name}")  # fmt: skip
def _name(G, S, p, ctx):
    """Gives a geometry a name, to tell copies and parts apart further down the line."""
    g = G["geometry"].copy()
    g.set_attrib("detail", "name", [p["name"]], type="string")
    return g


# -- curves --------------------------------------------------------------------------------------------------------------
@geo_node("curve_make", "Points to Curves", {"where": _WHERE, "group": whole("Curve Group ID", 0, help="Points with the same number are on one curve"),
                                            "by": free("number", lambda: V.attr("index", 1, "integer", V.glob("index")))},
          {"loop": (ParamSpec("Cyclic", toggle=True, help="The end joins the start"), False)}, summary="Curves through points[, closed{?loop}]")  # fmt: skip
def _curve_make(G, S, p, ctx):
    """Runs curves through points: through all of them in order, or one curve for each group number, in the order of a value."""
    g = G["geometry"]
    h = U.Here(g, "point", ctx)
    ids, w = h.read(S["group"], S["by"])
    m = h.mask(S["where"])
    rows = np.arange(h.n) if m is None else np.flatnonzero(m)
    rows = rows[np.lexsort((w[rows], _ints(ids)[rows]))]
    _u, n = np.unique(_ints(ids)[rows], return_counts=True)
    none = np.zeros(0, np.int64)
    out = R.pick(g, rows, none, none, none, none)
    at = np.arange(len(rows))
    if p["loop"] and len(n):
        first = np.cumsum(n) - n
        at = np.insert(at, np.cumsum(n), first)
        n = n + 1
    out.vertex_point, out.prim_start = at, np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    out.prim_closed = np.zeros(len(n), bool)
    return out


@geo_node("curve_quad", "Quadrilateral", options={
    "shape": (choice("Shape", ("rectangle", "parallelogram", "trapezoid", "kite")), "rectangle"),
    "width": (num("Width", 2.0, 0.0, soft=(0.0, 5.0), unit="m").spec, 2.0), "height": (num("Height", 2.0, 0.0, soft=(0.0, 5.0), unit="m").spec, 2.0),
    "top": (num("Top", 1.0, 0.0, soft=(0.0, 5.0), unit="m", help="A trapezoid's top width; a kite's upper height").spec, 1.0),
    "offset": (num("Offset", 0.5, soft=(-2.0, 2.0), unit="m", help="How far the top is moved along").spec, 0.5),
    "filled": (ParamSpec("Fill", toggle=True, help="A flat face instead of a curve"), False)},
          geos=(), category="geometry", summary="A {shape} {width} by {height}")  # fmt: skip
def _quad(G, S, p, ctx):
    """A rectangle, parallelogram, trapezoid or kite, flat on the ground, as a closed curve or a face."""
    w, h, t, o = p["width"] / 2, p["height"] / 2, p["top"] / 2, p["offset"]
    xy = {"rectangle": [(w, h), (-w, h), (-w, -h), (w, -h)], "parallelogram": [(w + o / 2, h), (-w + o / 2, h), (-w - o / 2, -h), (w - o / 2, -h)],
          "trapezoid": [(t + o, h), (-t + o, h), (-w, -h), (w, -h)], "kite": [(0, 2 * t), (-w, 0), (0, -2 * h), (w, 0)]}[p["shape"]]  # fmt: skip
    P = np.column_stack([np.array(xy, float), np.zeros(4)])
    return Geometry.from_polys(P, [[0, 1, 2, 3]]) if p["filled"] else Geometry.from_polys(P, [[0, 1, 2, 3, 0]], closed=False)


@geo_node("curve_from_edges", "Mesh to Curve", {"where": _WHERE},
          {"edges": (choice("Edges", ("all", "borders", "sharp", "around faces"), help="borders: edges with one face; sharp: where faces meet at more than the angle; around faces: a loop for each face"), "all"),
           "angle": (num("Angle", 30.0, 0.0, 180.0, (0.0, 180.0), 1.0, 1, "°").spec, 30.0)},
          summary="{edges} edges as curves")  # fmt: skip
def _from_edges(G, S, p, ctx):
    """Turns a mesh's edges into curves: glowing seams, cracks, wire cages, rims. Where chooses by points: both ends must be in it."""
    g = G["geometry"]
    n = g.count("point")
    if p["edges"] == "around faces":
        m = U.Here(g, "prim", ctx).mask(S["where"])
        f = np.flatnonzero(g.prim_closed if m is None else g.prim_closed & m)
        v, k = R.corners_of(g, f)
        ends = np.cumsum(k)
        v = np.insert(v, ends, g.prim_start[f])
        line, sizes = g.vertex_point[v], k + 1
    else:
        e, many, angle = R.border_edges(g)
        ok = np.ones(len(e), bool) if p["edges"] == "all" else many == 1 if p["edges"] == "borders" else np.degrees(angle) > p["angle"]
        m = U.Here(g, "point", ctx).mask(S["where"])
        ok = ok if m is None else ok & m[e].all(1)
        line, sizes = R.chains(e[ok], n)
    none = np.zeros(0, np.int64)
    used = np.zeros(n, bool)
    used[line] = True
    out = R.pick(g, np.flatnonzero(used), none, none, none, none)
    out.vertex_point, out.prim_start = (np.cumsum(used) - 1)[line], np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    out.prim_closed = np.zeros(len(sizes), bool)
    return out


def _loops(g: Geometry) -> np.ndarray:
    """Curves that end on the point they start from."""
    n = np.diff(g.prim_start)
    ok = ~g.prim_closed & (n > 2)
    a = np.zeros(len(n), bool)
    a[ok] = g.vertex_point[g.prim_start[:-1][ok]] == g.vertex_point[g.prim_start[1:][ok] - 1]
    return a


@geo_node("curve_fillet", "Fillet Curve", {"radius": num("Radius", 0.25, 0.0, unit="m")},
          {"count": (whole("Count", 8, 1, 1000, (1, 32), help="Straight pieces in each round corner").spec, 8),
           "limit": (ParamSpec("Limit Radius", toggle=True, help="A corner never takes more of a side than there is"), True)},
          summary="Corners {radius} round")  # fmt: skip
def _fillet(G, S, p, ctx):
    """Rounds the corners of curves and flat faces: pipes that bend, plates with soft corners."""
    g = G["geometry"]
    loops = _loops(g)
    if loops.any():  # as closed shapes, then open again with the end on the start
        ends = g.prim_start[1:][loops] - 1
        keep = np.ones(g.count("vertex"), bool)
        keep[ends] = False
        sizes = np.diff(g.prim_start) - loops
        g = R.pick(g, np.arange(g.count("point")), np.flatnonzero(keep), np.arange(g.count("prim")), g.vertex_point[keep], sizes)
        g.prim_closed = g.prim_closed | loops
    out = R.fillet(g, U.Here(g, "vertex", ctx).read(S["radius"])[0].astype(float), int(p["count"]), p["limit"])
    if loops.any():
        ends = out.prim_start[1:][loops]
        v = np.insert(np.arange(out.count("vertex")), ends, out.prim_start[:-1][loops])
        out = R.pick(out, np.arange(out.count("point")), v, np.arange(out.count("prim")), out.vertex_point[v], np.diff(out.prim_start) + loops)
        out.prim_closed = out.prim_closed & ~loops
    return out


@geo_node("curve_reverse", "Reverse Curve", {"where": _WHERE}, summary="The end becomes the start")
def _reverse(G, S, p, ctx):
    """Turns curves round so they run the other way. A face turned round faces the other way."""
    g = G["geometry"]
    m = U.Here(g, "prim", ctx).mask(S["where"])
    every = np.arange(g.count("prim"))
    v, n = R.corners_of(g, every, np.ones(len(every), bool) if m is None else m)
    return R.pick(g, np.arange(g.count("point")), v, every, g.vertex_point[v], n)


def _curves(g: Geometry):
    """(points of each curve in a row, where each curve starts in them, which are loops)."""
    size = np.diff(g.prim_start)
    n = size + g.prim_closed
    at = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    k = np.arange(at[-1]) - np.repeat(at[:-1], n)
    own = np.repeat(np.arange(len(n)), n)
    return g.vertex_point[g.prim_start[:-1][own] + k % np.maximum(size[own], 1)], at, g.prim_closed | _loops(g)


@geo_node("curve_normal", "Set Curve Normal", {"where": _WHERE, "side": vec3("Normal", (0.0, 0.0, 1.0)), "tilt": VN.angle("Tilt", help="Turns it round the curve")},
          {"how": (choice("Mode", ("least twist", "level", "free"), help="level: lies flat; free: as near to Side as it can"), "least twist")},
          summary="Which way curves lie: {how}")  # fmt: skip
def _curve_normal(G, S, p, ctx):
    """Says which way is sideways along a curve, as its N: ribbons, rails and tubes with a shape of their own follow it."""
    g = G["geometry"].copy()
    if not g.count("prim"):
        raise GeometryError("it needs curves (Curve Shape, Line, Mesh to Curve)")
    h = U.Here(g, "point", ctx)
    want, tilt = h.read(S["side"], S["tilt"])
    m = h.mask(S["where"])
    idx, at, loop = _curves(g)
    t = R.tangents(np.asarray(g.P, float)[idx], at, loop)
    if p["how"] == "free":
        s = want[idx].astype(float)
        s = s - (s * t).sum(1, keepdims=True) * t
        size = np.linalg.norm(s, axis=1, keepdims=True)
        s = np.where(size > 1e-6, s / np.maximum(size, 1e-30), R.sides(t, at, loop))
    else:
        s = R.sides(t, at, loop, p["how"])
    a = tilt[idx].astype(float)[:, None]
    s = s * np.cos(a) + np.cross(t, s) * np.sin(a)
    N = np.asarray(g.read("point", "N"), float).copy() if g.has_attrib("point", "N") else np.zeros((h.n, 3))
    ok = np.ones(len(idx), bool) if m is None else m[idx]
    N[idx[ok]] = s[ok]
    g.set_attrib("point", "N", N)
    return g


@geo_node("curve_sample", "Sample Curve", {"value": free("any"), "at": num("Factor", 0.0, help="0 to 1 along it, or meters"), "curve": whole("Curve Index", 0, help="Which curve, from 0")},
          {"measure": (choice("Mode", ("share", "metres"), help="share: 0 at the start, 1 at the end"), "share"),
           "all": (ParamSpec("Whole Geometry", toggle=True, help="The curves one after another count as one long one"), False)},
          geos=(TARGET,), outs=outs("value", "position", "tangent", "side"), category="value", summary="A place along a curve, by {measure}")  # fmt: skip
def _curve_sample(G, S, p, ctx):
    """The place, direction and any value a part of the way along a curve: send things down a path, line things up on a rail."""
    g = G["target"]
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    if not g.count("prim"):
        raise GeometryError("the target has no curves")
    idx, at, loop = _curves(g)
    P = np.asarray(g.P, float)[idx]
    s, length = PN._along(P, at)
    base = np.cumsum(length) - length
    there = U.Here(g, "point", ctx)
    one = object()

    def ask(h):
        x, c = h.read(S["at"], S["curve"])
        x, c = x.astype(float), _ints(c)
        if p["all"]:
            x = np.clip(x * (length.sum() if p["measure"] == "share" else 1.0), 0, length.sum())
            c = np.clip(np.searchsorted(base, x, side="right") - 1, 0, len(length) - 1)
            x = x - base[c]
            ok = np.ones(h.n, bool)
        else:
            ok = (c >= 0) & (c < len(length))
            c = np.where(ok, c, 0)
            x = x * length[c] if p["measure"] == "share" else x
        k, j, f = PN._between(s, length, at, c, np.clip(x, 0.0, length[c]))
        return k, j, f, ok

    def got(h):
        return h.once(one, lambda: ask(h))

    def mixed(a, r, h):
        k, j, f, ok = got(h)
        f = f if a.ndim == 1 else f[:, None]
        return tidy(r, a[k] * (1 - f) + a[j] * f) * (ok if a.ndim == 1 else ok[:, None])

    def frame():
        def make():
            t = R.tangents(P, at, loop)
            if g.has_attrib("point", "N"):
                return t, np.asarray(g.read("point", "N"), float)[idx]
            return t, R.sides(t, at, loop)

        return there.once("frame", make)

    def way(which):
        def fn(h):
            a = mixed(frame()[which], V.lit(0.0), h)
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)

        return V.host(3, fn, "vector")

    return (across(v, lambda r: V.host(r.size, lambda h: mixed(there.read(r)[0].astype(float)[idx], r, h), r.kind)),
            V.host(3, lambda h: mixed(P, V.lit(0.0), h), "vector"), way(0), way(1))  # fmt: skip


def _on_curves(h) -> tuple[np.ndarray, np.ndarray]:
    """The curve and the place in it of every element (points: of their first corner), -1 for none."""

    def make():
        g = h.g
        own = g.vertex_prim()
        place = np.arange(len(own)) - g.prim_start[own]
        if h.cls == "vertex":
            return own, place
        if h.cls == "point":
            first = np.full(h.n, len(own))
            np.minimum.at(first, g.vertex_point, np.arange(len(own)))
            ok = first < len(own)
            c, k = np.full(h.n, -1), np.full(h.n, -1)
            c[ok], k[ok] = own[first[ok]], place[first[ok]]
            return c, k
        return np.arange(h.n), np.zeros(h.n, np.int64)

    return h.once("on curves", make)


@value_node("curve_info", "Spline Parameter", {"step": whole("Step", 0, soft=(-5, 5), help="Also look this many points further along")},
            outs=("curve", "place", "count", "share", "length", "next", "found"), summary="Which curve, and how far along")  # fmt: skip
def _curve_info(S, p, ctx):
    """For each point: the curve it is on, its place in it, how many points that has, how far along it is (0 to 1), the curve's length,
    and the number of the point some steps further on."""

    def lengths(h):
        idx, at, _loop = _curves(h.g)
        return PN._along(np.asarray(h.g.P, float)[idx], at), at

    def of(make, kind="integer"):
        def fn(h):
            c, k = _on_curves(h)
            return np.where(c >= 0, make(h, np.maximum(c, 0), np.maximum(k, 0)), -1.0 if kind == "integer" else 0.0) if h.g.count("prim") else np.zeros(h.n)

        return V.host(1, fn, kind)

    def share(h, c, k):
        (s, length), at = h.once("lengths", lambda: lengths(h))
        return s[at[c] + k] / np.maximum(length[c], 1e-30)

    def onward(h, c, k):
        n = np.diff(h.g.prim_start)[c]
        j = k + _ints(h.read(S["step"])[0])
        ring = (h.g.prim_closed | _loops(h.g))[c]
        m = np.maximum(n - _loops(h.g)[c], 1)
        j = np.where(ring, np.mod(j, m), j)
        ok = (j >= 0) & (j < n)
        return ok, h.g.vertex_point[h.g.prim_start[c] + np.where(ok, j, 0)]

    return (of(lambda h, c, k: c), of(lambda h, c, k: k), of(lambda h, c, k: np.diff(h.g.prim_start)[c]), of(share, "number"),
            of(lambda h, c, k: h.once("lengths", lambda: lengths(h))[0][1][c], "number"),
            of(lambda h, c, k: np.where(onward(h, c, k)[0], onward(h, c, k)[1], -1)), of(lambda h, c, k: onward(h, c, k)[0], "yes/no"))  # fmt: skip


@value_node("curve_point", "Points of Curve", {"curve": whole("Curve Index", 0), "place": whole("Point Index", 0, soft=(-5, 20), help="From 0; -1 is the last one"),
                                              "by": free("number")}, outs=("index", "count"), summary="The number of one point of a curve")  # fmt: skip
def _curve_point(S, p, ctx):
    """The number of the point at a place in a curve, first to last, or in the order of a value (by): the highest point of each curve."""

    def ask(h):
        g = h.g
        c, k = (_ints(x) for x in h.read(S["curve"], S["place"]))
        n = np.diff(g.prim_start)
        if not len(n):
            return np.zeros(h.n), np.zeros(h.n)
        ok = (c >= 0) & (c < len(n))
        c = np.where(ok, c, 0)
        order = np.arange(g.count("vertex"))
        if S["by"] is not None:
            order = np.lexsort((h.on("vertex").read(S["by"])[0], g.vertex_prim()))
        m = np.maximum(n[c], 1)
        return np.where(ok, g.vertex_point[order[g.prim_start[c] + np.mod(k, m)]], 0), np.where(ok, n[c], 0)

    one = object()
    return tuple(V.host(1, lambda h, i=i: h.once(one, lambda: ask(h))[i], "integer") for i in range(2))


# -- ways along edges ------------------------------------------------------------------------------------------------------
@value_node("edge_paths", "Shortest Edge Paths", {"end": free("yes/no", lambda: V.attr("index", 1, "integer", V.glob("index")) < 0.5),
                                            "cost": num("Cost", 1.0, 0.0, help="How hard each point is to pass; noise makes ways wander")},
            {"length": (ParamSpec("Use Length", toggle=True, help="A long edge costs more than a short one"), False)},
            outs=("next", "cost"), summary="The cheapest way along the edges")  # fmt: skip
def _edge_paths(S, p, ctx):
    """From every point the cheapest way along the edges to an end point: the number of the next point and the cost of all of it.
    Lightning over a shape, cracks, roots, rivers."""

    def ask(h):
        q = h.on("point")
        return R.shortest(h.g, q.mask(S["end"]), q.read(S["cost"])[0].astype(float), p["length"])

    one = object()

    def out(i, kind):
        return V.host(1, lambda h: U.carried(h.g, h.once(one, lambda: ask(h))[i], "point", h.cls), kind)

    return out(0, "integer"), out(1, "number")


_NEXT = whole("Next", -1, lo=-1, help="The number of the next point, from Shortest Edge Paths")


@geo_node("edge_paths_curves", "Edge Paths to Curves", {"start": _WHERE, "next": _NEXT}, summary="A curve along each way")
def _paths_curves(G, S, p, ctx):
    """Draws the ways from Shortest Edge Paths as curves, one from each start point."""
    g = G["geometry"]
    h = U.Here(g, "point", ctx)
    m = h.mask(S["start"])
    pts, n = R.follow(_ints(h.read(S["next"])[0]), np.arange(h.n) if m is None else np.flatnonzero(m))
    keep = n > 1
    pts, n = pts[np.repeat(keep, n)], n[keep]
    none = np.zeros(0, np.int64)
    out = R.pick(g, pts, none, none, none, none)
    out.vertex_point, out.prim_start = np.arange(len(pts)), np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    out.prim_closed = np.zeros(len(n), bool)
    return out


@value_node("edge_paths_on", "Edge Paths to Selection", {"start": free("yes/no"), "next": _NEXT}, outs=("value", "passes"), summary="Whether a way passes here")
def _paths_on(S, p, ctx):
    """Yes for points that a way from a start point passes, and how many ways do: thick roots where many meet."""

    def ask(h):
        q = h.on("point")
        m = q.mask(S["start"])
        nxt = _ints(q.read(S["next"])[0])
        pts, _n = R.follow(nxt, np.arange(q.n) if m is None else np.flatnonzero(m))
        return np.bincount(pts, minlength=q.n)

    one = object()
    return (V.host(1, lambda h: U.carried(h.g, h.once(one, lambda: ask(h)) > 0, "point", h.cls) > 0.999, "yes/no"),
            V.host(1, lambda h: U.carried(h.g, h.once(one, lambda: ask(h)), "point", h.cls)))  # fmt: skip


# -- surfaces ------------------------------------------------------------------------------------------------------------------
@value_node("uv_tangent", "UV Tangent", {"uv": free("vector", lambda: V.attr("uv", 3, "vector"))}, summary="Which way u grows on the surface")
def _uv_tangent(S, p, ctx):
    """The direction on the surface in which a flat map's u grows: the grain of brushed metal, hair along a map."""

    def make(h):
        c = h.on("vertex")
        return R.uv_tangents(h.g, c.read(S["uv"])[0].astype(float), U.normals(h.g, "vertex"))

    return V.host(3, lambda h: U.carried(h.g, h.once("uv tangent", lambda: make(h)), "vertex", h.cls), "vector")


# -- materials ------------------------------------------------------------------------------------------------------------------
_MATERIAL = ParamSpec("Material", text=True, max_len=80, help="A material's name, or the name of a look made with Material Output")


def materials_of(g: Geometry) -> tuple[list[str], np.ndarray]:
    """The materials of a geometry's faces by name (looks by theirs), in the order they first come, and which each face has (-1: none)."""
    from . import looks as K
    from .look_nodes import looks_on

    n = g.count("prim")
    names = np.full(n, "", object)
    if g.has_attrib("prim", "material"):
        names = np.asarray(g.read("prim", "material"), object).copy()
    if g.has_attrib("prim", K.ATTR):
        called = {k: json.loads(t).get("name") or k for k, t in looks_on(g).items()}
        for k in set(g.read("prim", K.ATTR)) - {""}:
            names[g.read("prim", K.ATTR) == k] = called.get(k, k)
    order = [str(x) for x in dict.fromkeys(names) if x]
    at = {x: i for i, x in enumerate(order)}
    return order, np.array([at.get(str(x), -1) for x in names], np.int64)


@value_node("material_info", "Material Selection", options={"material": (_MATERIAL, "steel")}, outs=("value", "index"), texts=("material",), summary="Faces made of {material}")
def _material_info(S, p, ctx):
    """Yes on faces that have a material, and the number of each face's material in the geometry's list, from 0."""

    def made(h):
        return h.once("materials", lambda: materials_of(h.g))

    def is_it(h):
        names, which = made(h)
        k = names.index(p["material"].strip()) if p["material"].strip() in names else -2
        return U.carried(h.g, which == k, "prim", h.cls) > 0.5

    return V.host(1, is_it, "yes/no"), V.host(1, lambda h: U.carried(h.g, made(h)[1], "prim", h.cls), "integer")


@geo_node("material_change", "Replace Material", {"where": _WHERE, "index": whole("Material Index", 0, help="For by index: which material of the list each face gets")},
          {"by": (choice("Mode", ("replace", "number"), help="replace: one material for another; number: each face takes the material of that number"), "replace"),
           "old": (_MATERIAL, "steel"), "new": (_MATERIAL, "glass")},
          geos=(GEO,), summary="{old} becomes {new}")  # fmt: skip
def _material_change(G, S, p, ctx):
    """Swaps one material for another wherever it is, or gives each face one of the geometry's materials by its number. A name that
    a look on the geometry has gives that look."""
    from . import looks as K
    from .look_nodes import looks_on

    g = G["geometry"].copy()
    names, which = materials_of(g)
    h = U.Here(g, "prim", ctx)
    m = h.mask(S["where"])
    m = np.ones(h.n, bool) if m is None else m
    if p["by"] == "replace":
        old, new = p["old"].strip(), p["new"].strip()
        if not new:
            raise GeometryError("choose the new material")
        m = m & (which == (names.index(old) if old in names else -2))
        names, to = [*names, new] if new not in names else names, np.full(h.n, names.index(new) if new in names else len(names))
    else:
        to = _ints(h.read(S["index"])[0])
        m = m & (to >= 0) & (to < len(names))
    looks = {json.loads(t).get("name") or k: k for k, t in looks_on(g).items()}
    text = np.asarray(g.read("prim", "material"), object).copy() if g.has_attrib("prim", "material") else np.full(h.n, "", object)
    look = np.asarray(g.read("prim", K.ATTR), object).copy() if g.has_attrib("prim", K.ATTR) else np.full(h.n, "", object)
    for k in np.unique(to[m]):
        r = m & (to == k)
        look[r] = looks.get(names[k], "")
        text[r] = "" if names[k] in looks else names[k]
    g.set_attrib("prim", "material", text, type="string")
    if looks:
        g.set_attrib("prim", K.ATTR, look, type="string")
    return g


