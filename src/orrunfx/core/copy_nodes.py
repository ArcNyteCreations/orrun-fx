# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes for copies that stay light (docs/VALUES.md "Copies", core/instances.py)."""

from __future__ import annotations

import numpy as np

from . import instances as I
from . import value_nodes as VN
from . import value_use as U
from . import values as V
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket
from .value_geo_nodes import GEO, _WHERE, geo_node, need
from .value_nodes import turn, value_node, vec3, yes
from .values import lit

_THINGS = Socket("things", "geometry", multi=True)


def turns(q: np.ndarray) -> np.ndarray:
    """Quaternions (n, 4) as matrices (n, 3, 3)."""
    w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)  # fmt: skip


_FRONTS = ("x", "y", "z", "-x", "-y", "-z")


def facing(pts: Geometry, front: str) -> np.ndarray:
    """For each point the turn (n, 3, 3) that points ``front`` of a thing along the point's ``heading`` (or ``v``), its top toward ``up``
    (or the sky). A point that has no direction turns nothing. A thing whose front is its z has its y on top."""
    n = pts.count("point")

    def read(name):
        a = np.asarray(pts.read("point", name), float) if pts.has_attrib("point", name) else np.zeros((n, 3))
        if a.shape != (n, 3):
            raise GeometryError(f"{name} must be a 3-vector on each point; it is {a.shape}")
        return a

    way = read("heading")
    way = np.where((np.linalg.norm(way, axis=1) > 1e-9)[:, None], way, read("v"))
    long = np.linalg.norm(way, axis=1)
    f = way / np.maximum(long, 1e-30)[:, None]
    up = read("up")
    up = np.where((np.linalg.norm(up, axis=1) > 1e-9)[:, None], up, (0.0, 0.0, 1.0))
    # the top at a right angle to the way; straight up or down, x or y takes its place
    for other in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        t = up - (up * f).sum(1)[:, None] * f
        weak = np.linalg.norm(t, axis=1) < 1e-3 * np.linalg.norm(up, axis=1)
        up = np.where(weak[:, None], other, up)
    t = up - (up * f).sum(1)[:, None] * f
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-30)[:, None]
    k = "xyz".index(front[-1])
    top = 2 if k != 2 else 1
    sign = -1.0 if front[0] == "-" else 1.0
    own_f, own_t = sign * np.eye(3)[k], np.eye(3)[top]
    own = np.stack([own_f, own_t, np.cross(own_f, own_t)], 1)  # columns, in the thing
    M = np.stack([f, t, np.cross(f, t)], 2) @ own.T
    M[long < 1e-9] = np.eye(3)
    return M


@geo_node("instance_make", "Geometry to Instance", options={"move": (vec3("Translation", unit="m").spec, (0.0, 0.0, 0.0))}, geos=(_THINGS,), wanted=False,
          copies=True, summary="Each input as one light copy")  # fmt: skip
def _make(G, S, p, ctx):
    """Turns each geometry into one copy that can be moved, turned and copied again at no cost, however heavy it is."""
    things = [g for g in G["things"] if g is not None]
    return I.make(Geometry.from_points(np.broadcast_to(p["move"], (len(things), 3))), things, np.arange(len(things)), np.eye(3))


@geo_node("instance_on_points", "Instance on Points", {
    "where": _WHERE, "pick": VN.whole("Instance Index", -1, lo=-1, help="Which of the things goes on a point, from 0; -1 uses them in turn"),
    "rotation": turn("Rotation"), "scale": vec3("Scale", (1.0, 1.0, 1.0), soft=(0.0, 4.0))},
          {"together": (yes("Whole Geometry", False, help="Every point gets all the things, not one of them").spec, False),
           "random_turn": (VN.num("Random Rotation", 0.0, 0.0, 360.0, (0.0, 360.0), 1.0, 1, "°", help="Each copy turns about its own upright by a "
                                  "random angle up to this: 360 for any way round").spec, 0.0),
           "random_size": (VN.num("Random Scale", 0.0, 0.0, 1.0, help="Each copy is smaller or larger by a random share up to this: 0.5 gives "
                                  "half size to one and a half").spec, 0.0),
           "seed": (VN.whole("Seed", 0, 0, help="Another number, another arrangement of the random turns and sizes").spec, 0),
           "point_size": (yes("Use Point Radius", False, help="Also scale each copy by its point's pscale, as set by Attribute "
                              "Randomize").spec, False),
           "face": (VN.choice("Align to Velocity", ("off", *_FRONTS), help="The side of the thing that points the way its point moves (a flock's "
                              "copies also lean as their boids do). Turn comes on top"), "off")},
          geos=(Socket("points", "geometry"), _THINGS), summary="An instance on each point[, all things together{?together}]")  # fmt: skip
def _on_points(G, S, p, ctx):
    """Puts a copy of a thing on every point. The copies stay light: a million trees cost a million points until something needs
    their real faces. A copy keeps the attributes of its point."""
    pts = need(ctx, G, "points")
    things = [g for g in G["things"] if g is not None]
    if not G["things"]:  # (wired to something that gives nothing yet is fine: no copies)
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'things'")
    here = U.Here(pts, "point", ctx)
    pick, q, scale = here.read(S["pick"], S["rotation"], S["scale"])
    m = here.mask(S["where"])
    which = np.where(pick < 0, np.arange(here.n), pick).astype(np.int64)
    if p["together"] and len(things) > 1:
        things = [I.make(Geometry.from_points(np.zeros((len(things), 3))), things, np.arange(len(things)), np.eye(3))]
    if not things:
        return Geometry()
    loose = Geometry()
    for c in ("point", "detail"):
        loose.attribs[c] = {k: np.asarray(pts.read(c, k)).copy() for k in pts.attribs[c]}
    loose.groups["point"] = {k: pts._read_group("point", k).copy() for k in pts.groups["point"]}
    M = turns(q.astype(float)) * scale[:, None, :].astype(float)
    if p["face"] != "off":
        M = facing(pts, p["face"]) @ M
    if p["random_turn"] > 0 or p["random_size"] > 0:
        u = np.random.default_rng(int(p["seed"])).random((here.n, 2))  # more points: the first ones keep theirs
        a = np.radians(p["random_turn"]) * u[:, 0]
        c, s, o = np.cos(a), np.sin(a), np.zeros(here.n)
        spin = np.stack([c, -s, o, s, c, o, o, o, o + 1.0], 1).reshape(-1, 3, 3)
        M = M @ spin * (1.0 + p["random_size"] * (2.0 * u[:, 1] - 1.0))[:, None, None]
    if p["point_size"] and pts.has_attrib("point", "pscale"):
        M = M * np.asarray(pts.read("point", "pscale"), float).reshape(-1)[:, None, None]
    g = I.make(loose, things, which % len(things), M)
    return g if m is None else g.delete("point", ~m)


def _changed(g: Geometry, ctx, where, label: str, change) -> Geometry:
    I.need_copies(g, label)
    here = U.Here(g, "point", ctx)
    return I.place(g, change(here, I.matrices(g)), here.mask(where))


@geo_node("instance_transform", "Transform Instances", {"where": _WHERE, "move": vec3("Translation", unit="m"), "rotation": turn("Rotation"),
                                               "scale": vec3("Scale", (1.0, 1.0, 1.0), soft=(0.0, 4.0)), "pivot": vec3("Pivot", unit="m")},
          {"space": (VN.choice("Transform Space", ("own", "scene"), help="own: along the copy's own axes and about its own middle; scene: the scene's"), "own")},
          copies=True, summary="Moved {move:pos}, turned {rotation:pos}, scaled {scale}, along {space} axes")  # fmt: skip
def _transform(G, S, p, ctx):
    """Scales, turns and moves every copy by its own values: random sizes, turning wheels, a wave through a crowd."""

    def change(here, M):
        move, q, scale, c = here.read(S["move"], S["rotation"], S["scale"], S["pivot"])
        T = np.zeros_like(M)
        T[:, :3, :3], T[:, 3, 3] = turns(q.astype(float)) * scale[:, None, :], 1.0
        T[:, :3, 3] = c + move - np.einsum("nij,nj->ni", T[:, :3, :3], c.astype(float))
        return M @ T if p["space"] == "own" else T @ M

    return _changed(G["geometry"], ctx, S["where"], "Transform Instances", change)


@geo_node("instance_set_transform", "Set Instance Transform", {"where": _WHERE, "matrix": VN.matrix()}, copies=True, summary="Each copy where a matrix says")
def _set_transform(G, S, p, ctx):
    """Puts every copy exactly where a matrix says, whatever it was before."""
    return _changed(G["geometry"], ctx, S["where"], "Set Instance Transform", lambda here, M: here.read(S["matrix"])[0].astype(float))


@geo_node("instance_to_points", "Instances to Points", {"where": _WHERE, "size": VN.num("Radius", 0.05, 0.0, unit="m", help="How big each point is drawn")},
          copies=True, summary="A point where each copy is")  # fmt: skip
def _to_points(G, S, p, ctx):
    """Leaves a plain point where each copy was, with the copy's attributes."""
    g = G["geometry"]
    here = U.Here(g, "point", ctx)
    m = here.mask(S["where"])
    keep = I.is_copy(g) if m is None else I.is_copy(g) & m
    g = g.copy()
    g.set_attrib("point", "pscale", here.read(S["size"])[0].astype(float), type="float")
    return I.without_copies(g, keep)


@geo_node("instance_realize", "Realize Instances", {"where": _WHERE},
          {"levels": (VN.whole("Depth", 0, 0, I.MAX_DEPTH, (0, 8), help="How many levels of copies of copies become real; 0 for all").spec, 0)},
          copies=True, summary="Copies as real geometry[, {levels} levels deep{?levels}]")  # fmt: skip
def _realize(G, S, p, ctx):
    """Turns copies into real points and faces that can be edited one by one. Nodes that need it do this by themselves."""
    g = G["geometry"]
    m = U.Here(g, "point", ctx).mask(S["where"])
    return I.realize(g, m, int(p["levels"]) or I.MAX_DEPTH) if m is not None or p["levels"] else I.real(g)


@geo_node("instance_split", "Split to Instances", {"where": _WHERE, "group": VN.whole("Group", 0, help="Elements with the same number go together")},
          {"on": (VN.choice("Domain", ("prim", "point"), help="prim: faces and curves; point: loose points"), "prim")},
          outs=(GEO, Socket("group", "value")), summary="A copy for each group of {on}s")  # fmt: skip
def _split(G, S, p, ctx):
    """Takes geometry apart into copies, one for each group number. The number stays on the copy as split_group."""
    g = G["geometry"]
    here = U.Here(g, p["on"], ctx)
    (ids,), m = here.read(S["group"]), here.mask(S["where"])
    ids = ids.astype(np.int64)
    m = np.ones(here.n, bool) if m is None else m
    from .zones import _take

    names = np.unique(ids[m])
    parts = []
    none = np.zeros(0, np.int64)
    order = np.flatnonzero(m)[np.argsort(ids[m], kind="stable")]
    for rows in np.split(order, np.searchsorted(ids[order], names[1:])) if len(names) else ():
        if p["on"] == "point":
            parts.append(_take(g, np.sort(rows), none))
            continue
        starts, ends = g.prim_start[rows], g.prim_start[rows + 1]
        verts = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends, strict=True)]) if len(rows) else none
        parts.append(_take(g, np.unique(g.vertex_point[verts]), np.sort(rows)))
    out = I.make(Geometry.from_points(np.zeros((len(parts), 3))), parts, np.arange(len(parts)), np.eye(3))
    out.set_attrib("point", "split_group", names, type="int")
    return out, V.attr("split_group", 1, "integer")


def _box(k: int, local: bool):
    return V.host(3, lambda here: U.carried(here.g, I.bounds(here.g, local)[k], "point", here.cls), "vector")


@value_node("instance_info", "Instance Info", outs=("matrix", "position", "rotation", "scale", "thing", "low", "high", "own_low", "own_high"),
            summary="Where each copy is, and how big")  # fmt: skip
def _info(S, p, ctx):
    """Where each copy sits, how it is turned and scaled, which thing it is a copy of, and the box round it: in the scene (low,
    high) and before it was placed (own_low, own_high)."""
    m = I.matrix_value()
    move, q, scale = V.separate_transform(m)
    return (m, move, q, scale, V.attr(I.REF, 1, "integer", lit(-1.0)), _box(0, False), _box(1, False), _box(0, True), _box(1, True))
