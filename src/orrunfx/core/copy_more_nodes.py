# SPDX-License-Identifier: GPL-3.0-or-later
"""More ways to lay copies out (docs/PLANTS.md): on the faces, edges and corners of a shape, in rows, rings and along curves,
and each varied at random. Copies stay light until something needs their real faces."""

from __future__ import annotations

import numpy as np

from . import instances as I
from . import path_nodes as PN
from . import strand_ops as O
from . import value_nodes as VN
from . import value_use as U
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket
from .params import ParamSpec
from .value_geo_nodes import GEO, geo_node, need

_WHERE = VN.free("yes/no")
_THINGS = Socket("things", "geometry", multi=True)
MAX_COPIES = 20_000_000
UP = np.array([0.0, 0.0, 1.0])


def num(label, d, lo, hi, soft, unit="", help="", step=0.01, dec=3):
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help), float(d)


def whole(label, d, lo, hi, soft, help=""):
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help), int(d)


def flag(label, d=False, help=""):
    return ParamSpec(label, toggle=True, help=help), d


def pick(label, options, d, help=""):
    return ParamSpec(label, choices=tuple(options), help=help), d


def vec(label, d=(0.0, 0.0, 0.0), unit="", soft=(-2.0, 2.0), help=""):
    return ParamSpec(label, unit, -1e6, 1e6, soft[0], soft[1], 0.01, 3, vector=True, help=help), tuple(map(float, d))


VARY = {"vary_move": vec("Vary the place", unit="m", help="Up to this far either way along each axis"),
        "vary_turn": vec("Vary the turn", unit="°", soft=(0.0, 180.0), help="Up to this much either way about each axis"),
        "vary_scale": num("Vary the size", 0.0, 0.0, 1.0, (0.0, 1.0), help="0.3: from 0.7 to 1.3 times"),
        "vary_axes": pick("Sizes vary", ("together", "each axis"), "together"),
        "flip_x": num("Mirror along x", 0.0, 0.0, 1.0, (0.0, 1.0), help="How many are mirrored"), "flip_y": num("Mirror along y", 0.0, 0.0, 1.0, (0.0, 1.0)), "flip_z": num("Mirror along z", 0.0, 0.0, 1.0, (0.0, 1.0)),
        "seed": whole("Seed", 0, 0, 2**31 - 1, (0, 100), "Another random set")}  # fmt: skip


def euler(a: np.ndarray) -> np.ndarray:
    """Turns about x, then y, then z (radians, (n, 3)) as matrices."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(a).T, np.sin(a).T
    return np.stack([np.stack([cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz], -1), np.stack([cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz], -1),
                     np.stack([-sy, sx * cy, cx * cy], -1)], 1)  # fmt: skip


def varied(M: np.ndarray, p: dict, local: bool = True) -> np.ndarray:
    """Matrices with the ``VARY`` settings acted on them."""
    n = len(M)
    r = np.random.default_rng(p["seed"])
    move, turn, size, flip = (2 * r.random((n, 3)) - 1), (2 * r.random((n, 3)) - 1), (2 * r.random((n, 3)) - 1), r.random((n, 3))
    if p["vary_axes"] == "together":
        size[:] = size[:, :1]
    scale = np.maximum(1.0 + p["vary_scale"] * size, 1e-4) * np.where(flip < [p["flip_x"], p["flip_y"], p["flip_z"]], -1.0, 1.0)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = euler(np.radians(turn * p["vary_turn"])) * scale[:, None, :]
    T[:, :3, 3] = move * p["vary_move"]
    if local:
        return M @ T
    at = M[:, :3, 3].copy()  # along the scene's axes, about each copy's own middle
    out = M.copy()
    out[:, :3, :3] = T[:, :3, :3] @ M[:, :3, :3]
    out[:, :3, 3] = at + T[:, :3, 3]
    return out


def facing(z: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    """Turns whose up is ``z`` and whose x is as near ``x`` as it can be."""
    z = O.unit(z, UP)
    x = np.tile([1.0, 0.0, 0.0], (len(z), 1)) if x is None else x
    x = x - np.einsum("ij,ij->i", x, z)[:, None] * z
    weak = np.linalg.norm(x, axis=1) < 1e-6
    x[weak] = np.cross([0.0, 1.0, 0.0], z[weak]) + 1e-12
    x = O.unit(x)
    return np.stack([x, np.cross(z, x), z], -1)


def _things(G, ctx) -> list[Geometry]:
    return [g for g in G["things"] if g is not None and (g.count("point") or g.refs)]


@geo_node("copies_vary", "Vary Copies", {"where": _WHERE}, {"along": pick("Along", ("own", "scene"), "own", "own: along each copy's own axes; scene: the scene's"), **VARY}, copies=True, summary="Up to {vary_scale} in size")  # fmt: skip
def _vary(G, S, p, ctx):
    """Moves, turns, scales and mirrors every copy at random, within limits."""
    g = G["geometry"]
    I.need_copies(g, "Vary Copies")
    here = U.Here(g, "point", ctx)
    return I.place(g, varied(I.matrices(g), p, p["along"] == "own"), here.mask(S["where"]))


@geo_node("copies_on_parts", "Copies on Parts", {"where": _WHERE, "pick": VN.whole("Which thing", -1, lo=-1, help="Which of the things goes on a part, from 0; -1 uses them in turn"),
          "scale": VN.vec3("Scale", (1.0, 1.0, 1.0), soft=(0.0, 4.0))},
          {"on": pick("On", ("points", "edges", "faces", "corners"), "faces"), "random_pick": flag("Pick at random", False, "Each part gets one of the things by chance"), "lift": num("Off the surface", 0.0, -1e6, 1e6, (-0.5, 0.5), "m"),
           "align": flag("Stand on the surface", True, "Up is the way off the surface; off: they stay upright"), "by_area": flag("Size by face", False, "Big faces get big things"), "area_times": num("Size times", 1.0, 0.0, 1e6, (0.0, 4.0), help="Of the square root of the face's area"),
           "inward": num("Corners inward", 0.0, 0.0, 1.0, (0.0, 1.0), help="How far corners move towards the middle of their face"), "inward_m": num("Corners inward by", 0.0, 0.0, 1e6, (0.0, 1.0), "m"),
           "even": flag("Even from the edges", False, "Corners keep the same distance from both edges"), "every": num("Along edges every", 0.0, 0.0, 1e6, (0.0, 2.0), "m", "0: one in the middle of each edge"), "keep": flag("Keep the shape", False, "The shape itself comes out as well"), **VARY},
          geos=(Socket("shape", "geometry"), _THINGS), summary="A copy on each of the {on}")  # fmt: skip
def _on_parts(G, S, p, ctx):
    """Puts a copy on every point, edge, face or corner of a shape: leaves on a mesh, studs on edges, tiles on faces."""
    g, things = need(ctx, G, "shape"), _things(G, ctx)
    if not things:
        raise GraphError(f"node {ctx.node_id!r}: wire what to copy into 'things'")
    cls = {"points": "point", "edges": "point", "faces": "prim", "corners": "vertex"}[p["on"]]
    here = U.Here(g, cls, ctx)
    which, scale = here.read(S["pick"], S["scale"])
    m, side, area = here.mask(S["where"]), None, None
    P = np.asarray(g.P, float)
    m = np.ones(here.n, bool) if m is None else m
    if p["on"] == "points":
        at, up = P, U.normals(g, "point")
    elif p["on"] == "faces":
        at, up = U.carried(g, P, "point", "prim"), U.normals(g, "prim")
        size = np.diff(g.prim_start)
        first = g.vertex_point[g.prim_start[:-1]]
        side = P[g.vertex_point[g.prim_start[:-1] + (size > 1)]] - P[first]
        area = np.linalg.norm(U.face_normals(g), axis=1) / 2
    elif p["on"] == "corners":
        at, up, side = _corners(g, p)
        area = U.carried(g, np.linalg.norm(U.face_normals(g), axis=1) / 2, "prim", "vertex")
    else:
        at, up, side, src = _edges(g, p)
        m, which, scale = m[src[:, 0]] & m[src[:, 1]], which[src[:, 0]], (scale[src[:, 0]] + scale[src[:, 1]]) / 2
    n = len(at)
    if p["random_pick"]:
        which = np.random.default_rng((p["seed"], 7)).integers(0, len(things), n)
    which = np.where(which < 0, np.arange(n), which).astype(np.int64) % len(things)
    A = facing(up, side) if p["align"] else np.tile(np.eye(3), (n, 1, 1))
    scale = np.asarray(scale, float).copy()
    if p["by_area"] and area is not None:
        scale *= (np.sqrt(area) * p["area_times"])[:, None]
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, :3], M[:, :3, 3] = A * scale[:, None, :], at + O.unit(up, UP) * p["lift"]
    out = _made(varied(M, p)[m], things, which[m])
    out.set_attrib("point", "part", np.flatnonzero(m), type="int")
    return Geometry.merge([g, out]) if p["keep"] else out


def _made(M: np.ndarray, things, which) -> Geometry:
    if len(M) > MAX_COPIES:
        raise GeometryError(f"{len(M):,} copies are too many")
    g = I.make(Geometry.from_points(M[:, :3, 3].copy()), things, which, np.eye(3))
    return I.place(g, M)


def _corners(g: Geometry, p: dict):
    P = np.asarray(g.P, float)
    size = np.diff(g.prim_start)
    prim = np.repeat(np.arange(len(size)), size)
    start, k = g.prim_start[:-1][prim], np.arange(len(prim)) - g.prim_start[:-1][prim]
    here = P[g.vertex_point]
    after, before = P[g.vertex_point[start + (k + 1) % size[prim]]], P[g.vertex_point[start + (k - 1) % size[prim]]]
    middle = U.carried(g, P, "point", "prim")[prim]
    a, b = O.unit(after - here), O.unit(before - here)
    into = middle - here
    long = np.linalg.norm(into, axis=1)
    if p["even"]:  # along the line that halves the corner; as far from both edges
        half = O.unit(a + b, into)
        s = np.sqrt(np.clip((1 - (a * b).sum(1)) / 2, 1e-4, 1.0))
        by = half * (p["inward_m"] / s)[:, None]
    else:
        by = O.unit(into) * np.minimum(p["inward_m"], long)[:, None]
    return here + into * p["inward"] + by, U.normals(g, "prim")[prim], after - here


def _edges(g: Geometry, p: dict):
    P = np.asarray(g.P, float)
    size = np.diff(g.prim_start)
    prim = np.repeat(np.arange(len(size)), size)
    start, k = g.prim_start[:-1][prim], np.arange(len(prim)) - g.prim_start[:-1][prim]
    ok = g.prim_closed[prim] | (k < size[prim] - 1)
    e = np.column_stack([g.vertex_point, g.vertex_point[start + (k + 1) % size[prim]]])[ok]
    N = U.face_normals(g)[prim[ok]]
    e.sort(axis=1)
    e, back = np.unique(e, axis=0, return_inverse=True)
    back = back.ravel()
    up = np.column_stack([np.bincount(back, N[:, i], minlength=len(e)) for i in range(3)])
    along = P[e[:, 1]] - P[e[:, 0]]
    if p["every"] > 0:
        long = np.linalg.norm(along, axis=1)
        n = np.maximum(1, np.floor(long / p["every"] + 1e-9).astype(np.int64))
        if n.sum() > MAX_COPIES:
            raise GeometryError(f"{int(n.sum()):,} copies are too many; use a larger spacing")
        i = np.repeat(np.arange(len(e)), n)
        j = np.arange(len(i)) - np.repeat(np.concatenate([[0], np.cumsum(n)])[:-1], n)
        t = (j + 0.5) / n[i]
    else:
        i, t = np.arange(len(e)), np.full(len(e), 0.5)
    return P[e[i, 0]] + along[i] * t[:, None], O.unit(up, UP)[i], along[i], e[i]


@geo_node("copies_array", "Array of Copies", {}, {
          "layout": pick("Shape", ("line", "circle", "curve", "grid"), "line"), "by": pick("Count by", ("count", "distance"), "count"), "count": whole("Count", 5, 1, 1_000_000, (1, 100)),
          "distance": num("Distance", 1.0, 1e-6, 1e6, (0.01, 10.0), "m", "Between copies, with Count by distance"), "ends": pick("Offset is", ("each step", "the whole row"), "each step", "whether Move, Turn and Scale are from one copy to the next or from the first to the last"),
          "move": vec("Move", (1.0, 0.0, 0.0), "m"), "times": vec("Move by its own size", (0.0, 0.0, 0.0), help="1 on x: each stands right next to the one before"), "turn": vec("Turn", unit="°", soft=(-180.0, 180.0)), "scale": vec("Scale", (1.0, 1.0, 1.0), soft=(0.0, 2.0)),
          "axis": pick("Axis", ("x", "y", "z"), "z", "The circle's middle axis"), "radius": num("Radius", 1.0, 0.0, 1e6, (0.0, 10.0), "m"), "sweep": num("Sweep", 360.0, -36000.0, 36000.0, (0.0, 360.0), "°", "How far round; 360 closes the ring", 1.0, 1),
          "step_angle": num("Angle", 30.0, 0.01, 360.0, (1.0, 180.0), "°", "Between copies, with Count by distance on a circle", 1.0, 1), "per_curve": flag("Count on every curve", True, "Off: shared over all the curves by their length"),
          "columns": whole("Columns", 5, 1, 100_000, (1, 50)), "layers": whole("Layers", 1, 1, 100_000, (1, 20)), "gap": vec("Grid spacing", (1.0, 1.0, 1.0), "m"),
          "align": flag("Turn along the shape", True, "Copies follow the circle or the curve"), "first": whole("Leave out at the start", 0, 0, 1_000_000, (0, 10)), "last": whole("Leave out at the end", 0, 0, 1_000_000, (0, 10)),
          "vary_ends": flag("Vary the first and last too", True), "join": num("Weld within", 0.0, 0.0, 10.0, (0.0, 0.1), "m", "Above 0 the copies become one real shape and points this close join", 0.001, 4), **VARY},
          geos=(_THINGS, Socket("curve", "geometry"), Socket("steps", "geometry")), wanted=False, copies=True, summary="A {layout} of copies")  # fmt: skip
def _array(G, S, p, ctx):
    """Copies in a row, a ring, a grid or along curves. Wire a copy into 'steps' and each step moves by where that copy is: a
    spiral stair, a fern, a chain."""
    things = _things(G, ctx)
    if not things:
        raise GraphError(f"node {ctx.node_id!r}: wire what to repeat into 'things'")
    M = {"line": _line, "circle": _circle, "curve": _along_curves, "grid": _grid}[p["layout"]](G, p, ctx, things)
    n = len(M)
    v = varied(M, p)
    if not p["vary_ends"] and n:
        v[0], v[-1] = M[0], M[-1]
    keep = np.arange(n)[p["first"]: n - p["last"] if p["last"] else n]
    out = _made(v[keep], things, keep % len(things))
    out.set_attrib("point", "id", keep, type="int")
    if p["join"] > 0:
        return weld(I.real(out), p["join"])
    return out


def weld(g: Geometry, within: float) -> Geometry:
    """Points closer than ``within`` become one, at their middle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = g.count("point")
    e = cKDTree(g.P).query_pairs(within, output_type="ndarray")
    if not len(e):
        return g
    _k, group = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    first = np.full(_k, n, np.int64)
    np.minimum.at(first, group, np.arange(n))
    out = g.copy()
    P = U.average(np.asarray(g.P, float), group, _k)
    out.set_attrib("point", "P", P[group])
    out.vertex_point = first[group][g.vertex_point]
    gone = np.ones(n, bool)
    gone[first] = False
    return out.delete("point", gone)


def _step_power(T: np.ndarray, k: np.ndarray, share: bool, n: int) -> np.ndarray:
    """The matrix ``T`` done ``k`` times (or, with ``share``, k / (n - 1) of it)."""
    if not share:
        out, M = np.empty((len(k), 4, 4)), np.eye(4)
        for i in range(len(k)):  # (k counts from 0)
            out[i] = M
            M = M @ T
        return out
    from scipy.spatial.transform import Rotation

    f = k / max(n - 1, 1)
    s = np.linalg.norm(T[:3, :3], axis=0)
    R = Rotation.from_matrix(T[:3, :3] / np.maximum(s, 1e-12)).as_rotvec()
    out = np.tile(np.eye(4), (len(k), 1, 1))
    out[:, :3, :3] = Rotation.from_rotvec(f[:, None] * R).as_matrix() * (1 + (s - 1) * f[:, None])[:, None, :]
    out[:, :3, 3] = f[:, None] * T[:3, 3]
    return out


def _line(G, p, ctx, things):
    lo, hi = I.box_of(things[0])
    move = np.asarray(p["move"], float) + np.asarray(p["times"], float) * (hi - lo)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = euler(np.radians([p["turn"]]))[0] * np.asarray(p["scale"], float), move
    steps = G.get("steps")
    if steps is not None and I.is_copy(steps).any():
        T = I.matrices(steps)[I.is_copy(steps)][0]
    whole_ = p["ends"] == "the whole row"
    n = p["count"]
    if p["by"] == "distance":
        long = np.linalg.norm(T[:3, 3])
        n = int(long / p["distance"] + 1e-9) + 1 if whole_ else n
        if not whole_ and long > 0:
            T[:3, 3] *= p["distance"] / long
    return _step_power(T, np.arange(n), whole_, n)


def _circle(G, p, ctx, things):
    full = abs(abs(p["sweep"]) - 360.0) < 1e-6
    n = p["count"] if p["by"] == "count" else max(1, int(abs(p["sweep"]) / p["step_angle"] + 1e-6) + (not full))
    a = np.radians(p["sweep"]) * np.arange(n) / max(n if full else n - 1, 1)
    c, s, z = np.cos(a), np.sin(a), np.zeros(n)
    i = "xyz".index(p["axis"])
    at = np.zeros((n, 3))
    at[:, (i + 1) % 3], at[:, (i + 2) % 3] = c * p["radius"], s * p["radius"]
    M = np.tile(np.eye(4), (n, 1, 1))
    if p["align"]:
        R = np.column_stack([z, z, z])
        R[:, i] = a
        M[:, :3, :3] = euler(R)
    M[:, :3, 3] = at
    one = np.tile(np.eye(4), (n, 1, 1))
    f = np.arange(n) if p["ends"] == "each step" else np.arange(n) / max(n - 1, 1)
    one[:, :3, :3] = euler(np.radians(np.asarray(p["turn"], float)) * f[:, None]) * (np.asarray(p["scale"], float) ** f[:, None])[:, None, :]
    return M @ one


def _along_curves(G, p, ctx, things):
    c = G.get("curve")
    if c is None:
        raise GraphError(f"node {ctx.node_id!r}: wire the curves to follow into 'curve'")
    g, idx, at = PN._curves(ctx, {"curve": I.real(c)}, "curve")
    L = O.Lines(np.asarray(g.P)[idx], at)
    if p["by"] == "distance":
        n = (L.length / p["distance"] + 1e-9).astype(np.int64) + 1
    elif p["per_curve"]:
        n = np.full(L.count, p["count"])
    else:
        share = L.length / max(L.length.sum(), 1e-12) * p["count"]
        n = np.floor(share).astype(np.int64)
        n[np.argsort(n - share)[: p["count"] - n.sum()]] += 1
    if n.sum() > MAX_COPIES:
        raise GeometryError(f"{int(n.sum()):,} copies are too many")
    who = np.repeat(np.arange(L.count), n)
    k = np.arange(len(who)) - np.repeat(np.concatenate([[0], np.cumsum(n)])[:-1], n)
    loop = np.linalg.norm(L.root - L.tip, axis=1) < 1e-9  # (a ring: the last is not laid on the first)
    d = k * p["distance"] if p["by"] == "distance" else L.length[who] * k / np.maximum(n - np.where(loop, 0, 1), 1)[who]
    M = np.tile(np.eye(4), (len(who), 1, 1))
    M[:, :3, 3] = L.sample(L.P, who, d)
    if p["align"]:
        A, B, T = L.frames()
        t = O.unit(L.sample(T, who, d))
        a = L.sample(A, who, d)
        a = O.unit(a - (a * t).sum(1)[:, None] * t)
        M[:, :3, :3] = np.stack([t, a, np.cross(t, a)], -1)  # x runs along the curve
    return M


def _grid(G, p, ctx, things):
    n = (p["count"], p["columns"], p["layers"])
    if np.prod(np.asarray(n, float)) > MAX_COPIES:
        raise GeometryError(f"{int(np.prod(np.asarray(n, float))):,} copies are too many")
    i = np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, 3)
    M = np.tile(np.eye(4), (len(i), 1, 1))
    M[:, :3, 3] = i * np.asarray(p["gap"], float)
    return M
