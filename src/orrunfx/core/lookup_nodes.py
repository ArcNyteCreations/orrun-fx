# SPDX-License-Identifier: GPL-3.0-or-later
"""Value nodes that look at other geometry, or at the neighbours of a point (docs/VALUES.md, core/lookup.py)."""

from __future__ import annotations

import fnmatch

import numpy as np

from . import instances
from . import lookup as L
from . import value_nodes as VN
from . import value_use as U
from . import values as V
from .geometry import CLASSES, Geometry, GeometryError
from .nodegraph import Socket
from .params import ParamSpec
from .value_geo_nodes import GEO, geo_node
from .value_nodes import choice, free, place, value_node, vec3, whole
from .values import Matrix, Value

TARGET = Socket("target", "geometry")
_ANY = free("any")
_GROUP = whole("Group", 0, help="Only elements with the same number go together")
_ON = choice("Domain", ("point", "vertex", "prim"), help="point, vertex (a face's corner) or prim (a face or curve)")


def outs(*names) -> tuple[Socket, ...]:
    return tuple(Socket(n, "value") for n in names)


def across(v, make) -> Value | Matrix:
    """``make(value)`` for a value, or for each row of a matrix."""
    return Matrix([make(r) for r in v.rows]) if isinstance(v, Matrix) else make(v)


def tidy(v: Value, a: np.ndarray) -> np.ndarray:
    """Mixed numbers of a value's kind: a rotation keeps its length."""
    if v.kind == "rotation" and v.size == 4:
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    return a


class There:
    """The geometry a node looks at, and what was worked out on it."""

    def __init__(self, g: Geometry, ctx):
        self.g = g
        self.here = U.Here(g, "point", ctx)

    def read(self, v: Value, cls: str) -> np.ndarray:
        return self.here.on(cls).read(v)[0]

    def surface(self, prims=None, key=None) -> L.Surface:
        return self.here.once(("surface", key), lambda: L.Surface(self.g, prims))

    def blend(self, v: Value, t: np.ndarray, w: np.ndarray, key=None, mixed: bool = True) -> np.ndarray:
        """``v`` at places on triangles, 0 where the triangle is -1."""
        s, ok = self.surface(key=key), t >= 0
        out = np.zeros((len(t),) if v.size == 1 else (len(t), v.size))
        if ok.any():
            a = self.read(v, "vertex").astype(float)
            if not mixed or v.kind in ("integer", "yes/no"):
                w = np.eye(3)[w.argmax(1)]
            out[ok] = tidy(v, s.mixed(a[s.tri[t[ok]]], w[ok]))
        return out


def _target(G, ctx) -> There:
    if G["target"] is None:
        raise V.ValueError_("nothing is wired into 'target'")
    return There(G["target"], ctx)


@geo_node("near_element", "Sample Nearest", {"position": place()}, {"on": (_ON, "point")}, geos=(TARGET,), outs=outs("index", "distance"),
          category="value", summary="The nearest {on} of another geometry")  # fmt: skip
def _near_element(G, S, p, ctx):
    """The number of the nearest point, corner or face of another geometry, and how far it is. Value at Number reads things there."""
    there = _target(G, ctx)

    def ask(here):
        (at,), P = here.read(S["position"]), there.read(V.attr("P", 3), p["on"])
        if not len(P):
            return np.zeros(here.n), np.zeros(here.n)
        s = there.surface() if p["on"] != "point" else None
        if s is None or s.q is None:
            d, i = L.tree(P).query(at, workers=-1)
            return i, d
        _c, d, t, _w = s.nearest(at)  # the face whose surface is nearest, not whose middle is
        face = s.own[t]
        if p["on"] == "prim":
            return face, np.abs(d)
        many = np.diff(there.g.prim_start)[face]
        k = np.arange(many.max())[None, :]
        corner = there.g.prim_start[face][:, None] + np.minimum(k, many[:, None] - 1)
        far = np.linalg.norm(P[corner] - at[:, None], axis=2)
        j = far.argmin(1)
        return corner[np.arange(len(j)), j], far.min(1)

    one = object()
    return (V.host(1, lambda h: h.once(one, lambda: ask(h))[0], "integer"), V.host(1, lambda h: h.once(one, lambda: ask(h))[1]))


@value_node("near_neighbour", "Index of Nearest", {"position": place(), "group": _GROUP}, outs=("index", "found"), summary="The nearest other one")
def _near_neighbour(S, p, ctx):
    """The number of the nearest other element of the same geometry."""

    def ask(here):
        at, ids = here.read(S["position"], S["group"])
        return L.nearest_other(at.astype(float), ids)

    one = object()
    return (V.host(1, lambda h: h.once(one, lambda: ask(h))[0], "integer"), V.host(1, lambda h: h.once(one, lambda: ask(h))[1], "yes/no"))


@geo_node("near_surface", "Geometry Proximity", {"value": _ANY, "position": place(), "group": _GROUP,
                                               "own_group": whole("Sample Group ID", 0, help="Which group of the target each element looks at")},
          {"to": (choice("Target Element", ("faces", "edges", "points"), help="What it looks for the nearest place on"), "faces")}, geos=(TARGET,),
          outs=outs("value", "position", "normal", "distance", "inside", "found"), category="value", summary="The nearest place on the {to}")  # fmt: skip
def _near_surface(G, S, p, ctx):
    """The nearest place on another geometry: where it is, how far, which way the surface faces there, whether we are inside
    (a closed shape), and any value read there."""
    there = _target(G, ctx)
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    one, to = object(), p["to"]

    def ask(here):
        at, own = here.read(S["position"], S["own_group"])
        at, n = at.astype(float), here.n
        pos, dist, ok = np.zeros((n, 3)), np.zeros(n), np.zeros(n, bool)
        nrm, inside, found = np.zeros((n, 3)), np.zeros(n, bool), []
        cls = "prim" if to != "points" else "point"
        ids = there.read(S["group"], cls)
        whole_ = len(np.unique(ids)) <= 1
        for rows, mine in L.by_group(ids, own):
            if to == "points":
                P = np.asarray(there.g.P)[rows]
                d, i = L.tree(P).query(at[mine], workers=-1)
                pos[mine], dist[mine], ok[mine] = P[i], d, True
                found.append((mine, "point", rows[i], None, None))
            elif to == "edges":
                g = there.g if whole_ else there.g.delete("prim", ~np.isin(np.arange(len(ids)), rows))
                if g.count("vertex"):
                    pos[mine], dist[mine] = L.nearest_edge(g, at[mine])
                    ok[mine] = True
            else:
                key = None if whole_ else int(ids[rows[0]])
                s = there.surface(None if whole_ else rows, key)
                c, d, t, w = s.nearest(at[mine])
                hit = t >= 0
                pos[mine], dist[mine], ok[mine], inside[mine] = c, np.abs(d), hit, d < 0
                if hit.any():
                    nrm[mine[hit]] = s.normal(t[hit])
                    found.append((mine, "surface", t, w, key))
        if to == "edges" and ok.any():  # the value of the nearest surface or line place: read from the two ends
            e, _ = L.edges(there.g)
            found.append((np.flatnonzero(ok), "edges", e, pos[ok], None))
        return pos, dist, ok, nrm, inside, found

    def got(h):
        return h.once(one, lambda: ask(h))

    def value(r):
        def fn(h):
            found = got(h)[5]
            out = np.zeros((h.n,) if r.size == 1 else (h.n, r.size))
            for mine, kind, a, b, key in found:
                if kind == "point":
                    out[mine] = there.read(r, "point")[a]
                elif kind == "surface":
                    out[mine] = there.blend(r, a, b, key)
                else:
                    P, x = np.asarray(there.g.P), there.read(r, "point").astype(float)
                    i, t = _which_edge(P, a, b)
                    t = t if r.size == 1 else t[:, None]
                    out[mine] = tidy(r, x[a[i, 0]] * (1 - t) + x[a[i, 1]] * t)
            return out

        return V.host(r.size, fn, r.kind)

    return (across(v, value), V.host(3, lambda h: got(h)[0], "vector"), V.host(3, lambda h: got(h)[3], "vector"), V.host(1, lambda h: got(h)[1]),
            V.host(1, lambda h: got(h)[4], "yes/no"), V.host(1, lambda h: got(h)[2], "yes/no"))  # fmt: skip


def _which_edge(P: np.ndarray, e: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edge a place on the edges lies on, and how far along it is."""
    a, b = P[e[:, 0]], P[e[:, 1]]
    k = min(32, len(e))
    _d, ix = L.tree((a + b) / 2).query(at, k=k, workers=-1)
    ix = ix.reshape(len(at), -1)
    ab = b[ix] - a[ix]
    s = np.clip(((at[:, None] - a[ix]) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-300), 0, 1)
    far = np.linalg.norm(at[:, None] - a[ix] - s[..., None] * ab, axis=2)
    j, row = far.argmin(1), np.arange(len(at))
    return ix[row, j], s[row, j]


@geo_node("near_ray", "Raycast", {"value": _ANY, "position": place(), "direction": vec3("Direction", (0.0, 0.0, -1.0)),
                                  "length": VN.num("Length", 100.0, 0.0, soft=(0.0, 100.0), unit="m")},
          {"read": (choice("Interpolation", ("mixed", "nearest"), help="mixed: the value between the face's corners; nearest: the nearest corner's"), "mixed")},
          geos=(TARGET,), outs=outs("hit", "position", "normal", "distance", "value"), category="value", summary="What a ray from each one hits")  # fmt: skip
def _near_ray(G, S, p, ctx):
    """Sends a ray from each element and says what it hits first: drop things onto the ground, cast shadows, project."""
    there = _target(G, ctx)
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    one = object()

    def ask(h):
        at, d, reach = (a.astype(float) for a in h.read(S["position"], S["direction"], S["length"]))
        long = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(long, 1e-30)
        t, tri, w = there.surface().ray(at, d, np.where(long[:, 0] > 0, reach, -1.0))
        hit = (tri >= 0) & (long[:, 0] > 0)
        nrm = np.zeros((h.n, 3))
        if hit.any():
            nrm[hit] = there.surface().normal(tri[hit])
        return hit, np.where(hit[:, None], at + d * t[:, None], 0.0), nrm, np.where(hit, t, reach), np.where(hit, tri, -1), w

    def got(h):
        return h.once(one, lambda: ask(h))

    def value(r):
        return V.host(r.size, lambda h: there.blend(r, got(h)[4], got(h)[5], None, p["read"] == "mixed"), r.kind)

    return (V.host(1, lambda h: got(h)[0], "yes/no"), V.host(3, lambda h: got(h)[1], "vector"), V.host(3, lambda h: got(h)[2], "vector"),
            V.host(1, lambda h: got(h)[3]), across(v, value))  # fmt: skip


@geo_node("near_uv", "Sample UV Surface", {"value": _ANY, "uv": vec3("Sample UV", help="The place on the flat map to read, u and v")},
          {"map": (ParamSpec("UV Map", text=True, max_len=60, help="The attribute that holds the target's flat map"), "uv")}, geos=(TARGET,),
          outs=outs("value", "found"), category="value", summary="Read where {map} is a given place")  # fmt: skip
def _near_uv(G, S, p, ctx):
    """Finds the place of a surface from its flat map (UV) and reads any value there: stick things onto a moving surface."""
    there = _target(G, ctx)
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    one = object()
    name = p["map"].strip()

    def ask(h):
        g = there.g
        if not any(g.has_attrib(c, name) for c in ("vertex", "point")):
            raise GeometryError(f"the target has no flat map {name!r}")
        flat = there.read(V.attr(name, 3), "vertex").astype(float)
        flat[:, 2] = 0.0
        uv = h.read(S["uv"])[0].astype(float)
        uv[:, 2] = 0.0
        m = Geometry.from_points(flat)
        m.vertex_point, m.prim_start, m.prim_closed = np.arange(len(flat)), g.prim_start, g.prim_closed
        _c, d, t, w = L.Surface(m).nearest(uv)
        return np.where(np.abs(d) < 1e-6, t, -1), w

    def got(h):
        return h.once(one, lambda: ask(h))

    return (across(v, lambda r: V.host(r.size, lambda h: there.blend(r, *got(h)), r.kind)), V.host(1, lambda h: got(h)[0] >= 0, "yes/no"))


@geo_node("near_index", "Sample Index", {"value": _ANY, "index": whole("Index", 0, help="Which element, from 0")},
          {"on": (choice("Domain", CLASSES), "point"), "clamp": (ParamSpec("Clamp", toggle=True, help="Off: a number that isn't there gives 0"), False)},
          geos=(TARGET,), outs=outs("value"), category="value", wanted=False, summary="Read at one {on}")  # fmt: skip
def _near_index(G, S, p, ctx):
    """Any value at the point, corner or face with a given number: of the target, or of the same geometry when no target is wired."""
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    there = There(G["target"], ctx) if G["target"] is not None else None

    def value(r):
        def fn(h):
            a = there.read(r, p["on"]) if there else h.on(p["on"]).read(r)[0]
            i = h.read(S["index"])[0].astype(np.int64)
            if not len(a):
                return np.zeros((h.n, *a.shape[1:]))
            ok = (i >= 0) & (i < len(a))
            got = a[np.clip(i, 0, len(a) - 1)]
            return got if p["clamp"] else np.where(ok if a.ndim == 1 else ok[:, None], got, 0.0)

        return V.host(r.size, fn, r.kind)

    return across(v, value)


@value_node("near_on", "Evaluate on Domain", {"value": _ANY}, {"on": (choice("Domain", CLASSES), "prim")}, summary="Worked out on each {on} first")
def _near_on(S, p, ctx):
    """Works a value out on faces, corners or points first and then carries it over, so every corner of a face gets one number."""
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")
    return across(v, lambda r: V.host(r.size, lambda h: U.carried(h.g, h.on(p["on"]).read(r)[0], p["on"], h.cls), r.kind))


@value_node("near_blur", "Blur Attribute", {"value": free("any"), "times": whole("Iterations", 1, 0, 100_000, (0, 50)), "weight": VN.num("Weight", 1.0, 0.0,
            help="How much each one takes from its neighbours")}, summary="Mixed with its neighbours")  # fmt: skip
def _near_blur(S, p, ctx):
    """Mixes a value with its neighbours along the edges, again and again: smooths positions, colours, masks."""
    v = S["value"] if S["value"] is not None else V.attr("P", 3, "vector")

    def value(r):
        def fn(h):
            a, w, k = h.read(r, S["weight"], S["times"])
            cls = h.cls if h.cls in ("point", "prim") else "point"
            if h.cls != cls:
                raise GeometryError("Blur works on points or faces")
            times = int(k.max()) if h.n else 0
            return tidy(r, L.blur(a, h.once("pairs", lambda: L.neighbours(h.g, cls)), max(times, 0), w))

        return V.host(r.size, fn, "number" if r.kind in ("integer", "yes/no") else r.kind)

    return across(v, value)


@value_node("near_accumulate", "Accumulate Field", {"value": free("any", lambda: V.lit(1.0)), "group": _GROUP}, outs=("leading", "trailing", "total"),
            summary="The sum so far, one after another")  # fmt: skip
def _near_accumulate(S, p, ctx):
    """Adds a value up from element to element: with this one (leading), without it (trailing), and the total of its group. A matrix
    is multiplied up instead: a chain of moves."""
    v = S["value"]
    if isinstance(v, Matrix):
        one = object()

        def chain(h):
            m, ids = h.read(v, S["group"])
            lead, trail, total = (np.empty((h.n, 4, 4)) for _ in range(3))
            for rows, _ in L.by_group(ids, ids):
                now = np.eye(4)
                for i in rows:
                    trail[i] = now
                    now = now @ m[i].astype(float)
                    lead[i] = now
                total[rows] = now
            return lead, trail, total

        return tuple(Matrix([V.host(4, lambda h, k=k, r=r: h.once(one, lambda: chain(h))[k][:, r], "") for r in range(4)]) for k in range(3))

    def part(k):
        one = object()
        kind = "integer" if v.kind == "yes/no" else v.kind
        return V.host(v.size, lambda h: h.once(one, lambda: L.running(*h.read(v, S["group"])))[k], kind)

    return part(0), part(1), part(2)


@value_node("near_statistics", "Attribute Statistic", {"value": free("any", lambda: V.attr("P", 3, "vector")), "group": _GROUP},
            outs=("mean", "median", "least", "most", "deviation", "variance"), summary="Mean, middle, least, most and spread")  # fmt: skip
def _near_statistics(S, p, ctx):
    """The mean, the middle one, the least, the most and the spread of a value over everything, or over each group."""
    v = S["value"]
    if isinstance(v, Matrix):
        raise V.ValueError_("statistics take a number or a vector, not a matrix")
    one = object()
    return tuple(V.host(v.size, lambda h, k=k: h.once(one, lambda: L.spread(*h.read(v, S["group"])))[k], v.kind if v.size == 3 else "")
                 for k in ("mean", "median", "least", "most", "deviation", "variance"))  # fmt: skip


@value_node("near_cluster", "Cluster by Distance", {"position": place(), "distance": VN.num("Distance", 0.05, 0.0, soft=(0.0, 1.0), unit="m"), "group": _GROUP,
                                         "where": free("yes/no")},
            {"how": (choice("Mode", ("round one", "along a chain"), help="round one: all within reach of the first; along a chain: also those near them"), "round one")},
            summary="Close ones share a number, {how}")  # fmt: skip
def _near_cluster(S, p, ctx):
    """Gives points that are close together the same number: the number of the first of them."""

    def fn(h):
        at, d, ids = h.read(S["position"], S["distance"], S["group"])
        m, out = h.mask(S["where"]), np.arange(h.n)
        rows = np.arange(h.n) if m is None else np.flatnonzero(m)
        if len(rows):
            out[rows] = rows[L.cluster(at[rows].astype(float), ids[rows], float(d[rows].max()), p["how"] != "round one")]
        return out

    return V.host(1, fn, "integer")


@geo_node("attribute_transfer", "Attribute Transfer", {"index": whole("Index", 0, help="For by index: which element of the source each one takes")},
          {"names": (ParamSpec("Names", text=True, max_len=200, help="Which attributes: Cd uv, or patterns like tex*; ^ in front leaves one out"), "Cd"),
           "by": (choice("Mapping", ("nearest place", "nearest element", "order", "number"),
                         help="nearest place: mixed between the corners of the nearest face; order: first to first"), "nearest place"),
           "on": (choice("Domain", ("point", "vertex", "prim")), "point")},
          geos=(GEO, Socket("source", "geometry")), summary="{names} from the source, by {by}")  # fmt: skip
def _transfer(G, S, p, ctx):
    """Copies attributes from another geometry: colours of a scan onto a clean mesh, a mask from the frame before."""
    g, src = G["geometry"].copy(), G["source"]
    if src is None:
        raise V.ValueError_("nothing is wired into 'source'")
    src, cls, by = instances.real(src), p["on"], p["by"]
    words = p["names"].split()
    out = [w[1:] for w in words if w.startswith("^")]
    want = [w for w in words if not w.startswith("^")] or ["*"]
    find = "point" if by == "nearest place" else cls
    names = {}
    for c in dict.fromkeys((find, "point", "vertex", "prim")) if by == "nearest place" else (cls,):
        for n in src.attribs[c]:
            if n != "P" and n not in names and any(fnmatch.fnmatchcase(n, w) for w in want) and not any(fnmatch.fnmatchcase(n, w) for w in out):
                names[n] = c
    here = U.Here(g, cls, ctx)
    if not here.n or not names:
        return g
    if by in ("nearest place", "nearest element"):
        at = here.read(V.attr("P", 3))[0].astype(float)
    n = src.count(cls)
    i = np.full(here.n, -1, np.int64)
    if by == "order":
        i = np.arange(here.n)
    elif by == "number":
        i = here.read(S["index"])[0].astype(np.int64)
    elif by == "nearest element" and n:
        i = L.tree(U.Here(src, cls).read(V.attr("P", 3))[0]).query(at, workers=-1)[1]
    elif by == "nearest place":
        s = L.Surface(src)
        _c, _d, t, w = s.nearest(at)
        if s.q is None:  # points without faces: the nearest one
            near = L.tree(np.asarray(src.P)).query(at, workers=-1)[1] if src.count("point") else np.zeros(here.n, np.int64)
    for name, c in names.items():
        a = src.read(c, name)
        if by != "nearest place":
            ok = (i >= 0) & (i < len(a))
            new = np.zeros((here.n, *a.shape[1:]), a.dtype) if a.dtype != object else np.full(here.n, "", object)
            new[ok] = a[i[ok]]
        elif s.q is None:
            if c != "point":
                continue
            new = a[near]
        else:
            corner = a if c == "vertex" else a[src.vertex_point] if c == "point" else a[src.vertex_prim()]
            if a.dtype == object or a.dtype.kind in "iu":
                new = corner[s.tri[t, w.argmax(1)]]
            else:
                new = s.mixed(corner[s.tri[t]].astype(float), w)
        g.set_attrib(cls, name, new, type="string" if a.dtype == object else "int" if a.dtype.kind in "iu" else "float")
    return g
