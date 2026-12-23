# SPDX-License-Identifier: GPL-3.0-or-later
"""Changing the build of a geometry: join points, sort, repeat, hulls, curves from edges, rounded corners (core/shape_nodes.py)."""

from __future__ import annotations

import numpy as np

from .geometry import Geometry, GeometryError, _check_size
from .lookup import add_up, edge_corners, edges


def pick(g: Geometry, points: np.ndarray, corners: np.ndarray, prims: np.ndarray, corner_point: np.ndarray, sizes: np.ndarray) -> Geometry:
    """A geometry made of rows of ``g``: which points, corners and primitives it takes, the (new) point of each corner, and how
    many corners each primitive has."""
    out = Geometry()
    for c, rows in (("point", points), ("vertex", corners), ("prim", prims)):
        out.attribs[c] = {k: np.asarray(g.read(c, k))[rows] for k in g.attribs[c]}
        out.groups[c] = {k: g._read_group(c, k)[rows] for k in g.groups[c]}
    out.attribs["detail"] = {k: np.asarray(g.read("detail", k)).copy() for k in g.attribs["detail"]}
    out.vertex_point = np.asarray(corner_point, np.int64)
    out.prim_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    out.prim_closed = g.prim_closed[prims]
    out.refs = g.refs
    return out


def corners_of(g: Geometry, prims: np.ndarray, back: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The corners of primitives one after another (those in ``back`` last to first), and how many each has."""
    n = np.diff(g.prim_start)[prims]
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    if back is not None:
        k = np.where(np.repeat(back, n), np.repeat(n, n) - 1 - k, k)
    return np.repeat(g.prim_start[prims], n) + k, n


def sort(g: Geometry, cls: str, order: np.ndarray) -> Geometry:
    """``g`` with its points or primitives in another order."""
    allp, allv, allf = (np.arange(g.count(c)) for c in ("point", "vertex", "prim"))
    if cls == "point":
        back = np.empty_like(order)
        back[order] = allp
        out = pick(g, order, allv, allf, back[g.vertex_point], np.diff(g.prim_start))
        return out
    v, n = corners_of(g, order)
    return pick(g, allp, v, order, g.vertex_point[v], n)


def order_by(weight: np.ndarray, group: np.ndarray, where: np.ndarray | None) -> np.ndarray:
    """The order that sorts the elements of ``where`` among their own places, by group and then by weight."""
    out = np.arange(len(weight))
    rows = out if where is None else np.flatnonzero(where)
    out = out.copy()
    out[rows] = rows[np.lexsort((weight[rows], group[rows]))]
    return out


def repeat(g: Geometry, cls: str, times: np.ndarray) -> tuple[Geometry, np.ndarray]:
    """Every element ``times`` times (0: gone), with which copy each one is. Repeated faces get points of their own."""
    times = np.maximum(times, 0)
    none = np.zeros(0, np.int64)
    if cls == "point":
        _check_size(int(times.sum()))
        rows = np.repeat(np.arange(len(times)), times)
        return pick(g, rows, none, none, none, none), np.arange(len(rows)) - np.repeat(np.cumsum(times) - times, times)
    prims = np.repeat(np.arange(len(times)), times)
    _check_size(int((np.diff(g.prim_start) * times).sum()))
    copy = np.arange(len(prims)) - np.repeat(np.cumsum(times) - times, times)
    v, n = corners_of(g, prims)
    # a point once for each primitive that it is a corner of
    own = np.repeat(np.arange(len(prims)), n)
    key = own * max(g.count("point"), 1) + g.vertex_point[v]
    u, at = np.unique(key, return_inverse=True)
    return pick(g, u % max(g.count("point"), 1), v, prims, at.reshape(-1), n), copy


def join(g: Geometry, to: np.ndarray) -> Geometry:
    """Points with the same number in ``to`` become one, in the middle of them; faces and curves that shrink to nothing go."""
    first, at, many = np.unique(to, return_inverse=True, return_counts=True)
    at, n = at.reshape(-1), len(first)
    if n == g.count("point"):
        return g
    lead = np.full(n, g.count("point"))
    np.minimum.at(lead, at, np.arange(len(at)))
    order = np.argsort(lead)  # joined points keep the order of their first
    place = np.empty(n, np.int64)
    place[order] = np.arange(n)
    at, lead, many = place[at], lead[order], many[order]
    vp, own = at[g.vertex_point], g.vertex_prim()
    a, b, side = np.arange(len(vp)), np.arange(len(vp)) + 1, np.diff(g.prim_start) > 0
    ends = g.prim_start[1:][side] - 1
    b[ends] = g.prim_start[:-1][side]
    keep = vp[a] != vp[b] if len(vp) else np.zeros(0, bool)  # a corner on the same point as the next one goes
    keep[ends[~g.prim_closed[side]]] = True
    sizes = np.bincount(own[keep], minlength=g.count("prim"))
    good = sizes >= np.where(g.prim_closed, 3, 2)
    keep &= good[own]
    v = np.flatnonzero(keep)
    out = pick(g, lead, v, np.flatnonzero(good), vp[v], sizes[good])
    for k in g.attribs["point"]:
        x = np.asarray(g.read("point", k))
        if x.dtype.kind == "f":
            s = add_up(x, at, n)
            out.attribs["point"][k] = s / (many if x.ndim == 1 else many[:, None])
    for k in g.groups["point"]:
        out.groups["point"][k] = np.bincount(at, g._read_group("point", k), minlength=n) > 0
    return out


def hull(P: np.ndarray) -> Geometry:
    """The smallest shape without dents round points."""
    from scipy.spatial import ConvexHull, QhullError

    P = np.unique(np.asarray(P, float), axis=0)
    if len(P) < 3:
        return Geometry.from_points(P)
    mid = P.mean(0)
    _u, size, axes = np.linalg.svd(P - mid, full_matrices=False)
    flat = size < max(size[0], 1e-30) * 1e-7
    if flat.sum() >= 2:  # on one line: its two ends
        s = (P - mid) @ axes[0]
        return Geometry.from_polys(P[[s.argmin(), s.argmax()]], [[0, 1]], closed=False)
    try:
        if flat.any():
            h = ConvexHull((P - mid) @ axes[:2].T)
            return Geometry.from_polys(P[h.vertices], [np.arange(len(h.vertices))])
        h = ConvexHull(P)
    except QhullError:
        raise GeometryError("these points have no hull") from None
    t = h.simplices
    n = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    turn = (n * h.equations[:, :3]).sum(1) < 0
    t = np.where(turn[:, None], t[:, ::-1], t)
    used, at = np.unique(t, return_inverse=True)
    return Geometry.from_polys(P[used], at.reshape(-1, 3))


def chains(e: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Edges joined end to end into curves that stop where not exactly two meet: (points, how many in each). A loop ends on the
    point it starts from."""
    if not len(e):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a = np.concatenate([e[:, 0], e[:, 1]])
    order = np.argsort(a, kind="stable")
    start = np.searchsorted(a[order], np.arange(n + 1))
    many = np.diff(start)
    nbr = order % len(e)  # the edges at each point
    used = np.zeros(len(e), bool)
    out, sizes = [], []

    def walk(p: int, k: int) -> None:
        line = [p]
        while True:
            used[k] = True
            p = int(e[k, 1] if e[k, 0] == p else e[k, 0])
            line.append(p)
            if many[p] != 2:
                break
            i, j = nbr[start[p]], nbr[start[p] + 1]
            k = int(j if used[i] else i)
            if used[k]:
                break
        out.append(line)
        sizes.append(len(line))

    for p in np.flatnonzero((many > 0) & (many != 2)).tolist():
        for k in nbr[start[p]:start[p + 1]]:
            if not used[k]:
                walk(int(p), int(k))
    for k in range(len(e)):
        if not used[k]:
            walk(int(e[k, 0]), k)
    return np.concatenate([np.array(x) for x in out]), np.array(sizes)


def border_edges(g: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every edge once, how many faces share it, and the angle between them where there are two (0 elsewhere)."""
    from .value_use import face_normals, unit

    e, which = edges(g)
    _a, _b, own = edge_corners(g)
    closed = g.prim_closed[own]
    many = np.bincount(which[closed], minlength=len(e))
    angle = np.zeros(len(e))
    order = np.argsort(which[closed], kind="stable")
    w, f = which[closed][order], own[closed][order]
    first = np.searchsorted(w, np.arange(len(e)))
    two = np.flatnonzero(many == 2)
    if len(two):
        N = unit(face_normals(g))
        angle[two] = np.arccos(np.clip((N[f[first[two]]] * N[f[first[two] + 1]]).sum(1), -1, 1))
    return e, many, angle


def lines(P: np.ndarray, sizes: np.ndarray) -> Geometry:
    g = Geometry.from_points(P)
    g.vertex_point = np.arange(int(sizes.sum()), dtype=np.int64)
    g.prim_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    g.prim_closed = np.zeros(len(sizes), bool)
    return g


def fillet(g: Geometry, radius: np.ndarray, count: int, limit: bool) -> Geometry:
    """Rounded corners: each inner corner becomes an arc of ``count`` pieces that touches both its sides. ``radius``: one a corner."""
    n, own = g.count("vertex"), g.vertex_prim()
    i, first, last = np.arange(n), g.prim_start[:-1][own], g.prim_start[1:][own] - 1
    ring = g.prim_closed[own]
    before, after = np.where(i == first, last, i - 1), np.where(i == last, first, i + 1)
    P = np.asarray(g.P, float)[g.vertex_point]
    a, b = P[before] - P, P[after] - P
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    a, b = a / np.maximum(la, 1e-30)[:, None], b / np.maximum(lb, 1e-30)[:, None]
    inner = (ring | ((i != first) & (i != last))) & (la > 0) & (lb > 0)
    turn = np.pi - np.arccos(np.clip((a * b).sum(1), -1, 1))
    tan = np.tan(np.minimum(turn, np.pi - 1e-6) / 2)
    cut = np.where(inner, np.maximum(radius, 0) * tan, 0.0)  # how far from the corner the arc begins
    if limit:  # neighbours share a side: both shrink by the same part
        def share(side, other):
            both = cut + cut[other]
            return np.where(both > side, side / np.maximum(both, 1e-30), 1.0)

        cut = cut * np.minimum(share(la, before), share(lb, after))
    r = np.where(tan > 1e-9, cut / np.maximum(tan, 1e-9), 0.0)
    arc = inner & (cut > 1e-12) & (turn > 1e-6)
    m = np.where(arc, count + 1, 1)
    src = np.repeat(i, m)
    k = np.arange(len(src)) - np.repeat(np.cumsum(m) - m, m)
    f = np.where(arc[src], k / count, 0.0)
    # round the centre from the first touching place to the second
    mid = a + b
    mid = mid / np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1e-30)
    c = P + mid * (r / np.maximum(np.cos(turn / 2), 1e-9))[:, None]
    y = b - (b * mid).sum(1, keepdims=True) * mid  # along the arc in its middle
    y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-30)
    t = (f - 0.5) * turn[src]
    place = c[src] - mid[src] * (np.cos(t) * r[src])[:, None] + y[src] * (np.sin(t) * r[src])[:, None]
    sizes = np.bincount(own[src], minlength=g.count("prim"))
    out = pick(g, g.vertex_point[src], src, np.arange(g.count("prim")), np.arange(len(src)), sizes)
    out.attribs["point"]["P"] = np.where(arc[src][:, None], place, P[src])
    loose = np.ones(g.count("point"), bool)
    loose[g.vertex_point] = False
    if loose.any():
        out = Geometry.merge([out, g.delete("point", ~loose)])
    return out


def shortest(g: Geometry, end: np.ndarray, cost: np.ndarray, by_length: bool) -> tuple[np.ndarray, np.ndarray]:
    """For every point: the next point on the cheapest way along the edges to one of ``end`` (itself where there is none, or it is
    one), and what the way costs. ``cost``: one a point; an edge takes the mean of its two."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    n = g.count("point")
    nxt, total = np.arange(n), np.zeros(n)
    e, _ = edges(g)
    goals = np.flatnonzero(end)
    if not len(e) or not len(goals):
        return nxt, total
    w = np.maximum(0.5 * (cost[e[:, 0]] + cost[e[:, 1]]), 0.0)
    if by_length:
        w = w * np.linalg.norm(np.asarray(g.P)[e[:, 0]] - np.asarray(g.P)[e[:, 1]], axis=1)
    m = csr_matrix((np.tile(np.maximum(w, 1e-30), 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    far, before, _src = dijkstra(m, directed=True, indices=goals, return_predecessors=True, min_only=True)
    ok = before >= 0
    nxt[ok] = before[ok]
    return nxt, np.where(np.isfinite(far), far, 0.0)


def follow(nxt: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points each start passes going from next to next until it stops, one path after another, and how many each has."""
    n = len(nxt)
    now, live = starts.copy(), np.ones(len(starts), bool)
    steps, who = [starts], [np.arange(len(starts))]
    for _ in range(n):
        there = nxt[now]
        live &= (there >= 0) & (there < n) & (there != now)
        if not live.any():
            break
        now = np.where(live, there, now)
        rows = np.flatnonzero(live)
        steps.append(now[rows])
        who.append(rows)
        if sum(map(len, steps)) > 20_000_000:
            raise GeometryError("the paths have too many points; start fewer of them")
    pts, own = np.concatenate(steps), np.concatenate(who)
    order = np.argsort(own, kind="stable")
    return pts[order], np.bincount(own, minlength=len(starts))


def tangents(P: np.ndarray, at: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """The direction of curves at each of their points (``at``: where each curve starts; ``loop``: it ends where it starts)."""
    n = len(P)
    d = np.zeros((n, 3))
    d[:-1] = P[1:] - P[:-1]
    last = at[1:] - 1
    d[last] = 0.0
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    prev = np.zeros((n, 3))
    prev[1:] = d[:-1]
    prev[at[:-1]] = 0.0
    prev[at[:-1][loop]] = d[last[loop] - 1]
    fwd = d.copy()
    fwd[last[loop]] = d[at[:-1][loop]]
    t = prev + fwd
    size = np.linalg.norm(t, axis=1, keepdims=True)
    t = np.where(size > 1e-6, t, np.where(np.abs(fwd).sum(1, keepdims=True) > 0, fwd, prev))
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)


def _level(t: np.ndarray) -> np.ndarray:
    """A side that lies level."""
    s = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], 1)
    size = np.linalg.norm(s, axis=1, keepdims=True)
    return np.where(size > 1e-6, s / np.maximum(size, 1e-30), [1.0, 0.0, 0.0])


def sides(t: np.ndarray, at: np.ndarray, loop: np.ndarray, how: str = "least twist") -> np.ndarray:
    """A direction square to each curve at its points: level, or carried along with the least twist (Blender's rules)."""
    if how == "level":
        return _level(t)
    out = np.zeros_like(t)
    n, first = np.diff(at), at[:-1]
    out[first] = _level(t[first])
    order = np.argsort(-n, kind="stable")
    for k in range(1, int(n.max()) if len(n) else 0):
        i = first[order[n[order] > k]] + k
        out[i] = _carry(out[i - 1], t[i - 1], t[i])
    if loop.any():  # spread what is missing to meet the start again over the whole loop
        for c in np.flatnonzero(loop).tolist():
            r = np.arange(at[c], at[c + 1])
            end, want, axis = out[r[-1]], out[r[0]], t[r[-1]]
            off = np.arctan2(np.dot(np.cross(end, want), axis), np.dot(end, want))
            a = off * np.arange(len(r)) / max(len(r) - 1, 1)
            out[r] = out[r] * np.cos(a)[:, None] + np.cross(t[r], out[r]) * np.sin(a)[:, None]
    return out


def _carry(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x`` turned the way that takes direction ``a`` to ``b``."""
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis, axis=1, keepdims=True), (a * b).sum(1, keepdims=True)
    u = axis / np.maximum(s, 1e-30)
    got = x * c + np.cross(u, x) * s + u * (u * x).sum(1, keepdims=True) * (1 - c)
    got = np.where(s > 1e-9, got, x)
    got = got - (got * b).sum(1, keepdims=True) * b
    return got / np.maximum(np.linalg.norm(got, axis=1, keepdims=True), 1e-30)


def uv_tangents(g: Geometry, uv: np.ndarray, N: np.ndarray) -> np.ndarray:
    """The direction in which u grows, at every corner, square to the normals ``N`` (one a corner): the mean of the triangles
    round the point that share its uv and which way round they lie, by their angle there (as MikkTSpace)."""
    from .lookup import corner_triangles

    tri, _own = corner_triangles(g)
    n = g.count("vertex")
    if not len(tri):
        return np.zeros((n, 3))
    P = np.asarray(g.P, float)[g.vertex_point]
    a, b, c = (P[tri[:, k]] for k in range(3))
    ua, ub, uc = (uv[tri[:, k], :2] for k in range(3))
    d1, d2, s, t = b - a, c - a, ub - ua, uc - ua
    det = s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]
    T = d1 * t[:, 1:2] - d2 * s[:, 1:2]
    T = np.where(det[:, None] < 0, -T, T)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-30)
    way = det >= 0
    # corners that meet: same point, uv, normal, and the same way round
    key = np.column_stack([g.vertex_point, np.round(uv[:, :2] * 1e6), np.round(N * 1e4)])
    _u, meet = np.unique(key, axis=0, return_inverse=True)
    meet = meet.reshape(-1)
    side = np.zeros(n, np.int64)
    side[tri.ravel()] = np.repeat(way, 3)
    bucket = meet * 2 + side
    total = np.zeros((int(np.max(meet)) * 2 + 2, 3))
    for k in range(3):
        v = tri[:, k]
        p, q, r = P[v], P[tri[:, (k + 1) % 3]], P[tri[:, (k + 2) % 3]]
        Nv = N[v]
        flat = lambda x, Nv=Nv: x - (x * Nv).sum(1, keepdims=True) * Nv  # noqa: E731
        e1, e2, tt = flat(q - p), flat(r - p), flat(T)
        e1, e2, tt = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30) for x in (e1, e2, tt))
        w = np.arccos(np.clip((e1 * e2).sum(1), -1, 1)) * (np.abs(det) > 1e-20)
        np.add.at(total, bucket[v], tt * w[:, None])
    out = total[bucket]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
