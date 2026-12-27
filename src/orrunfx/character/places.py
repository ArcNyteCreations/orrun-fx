# SPDX-License-Identifier: GPL-3.0-or-later
"""Where people can go and sit: an object's outline on the ground, the way round it, and the seat on it. All in metres,
from above unless a height is named. Used by ``acting_commands.py``."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from scipy.spatial import KDTree

NOT_SOLID = ("liquid_body", "gas_domain", "gas_source", "mpm_domain", "weather", "force", "hair", "garment", "strap")
CELL = 0.02  # metres between the points an object's top is read at
LEVEL = 0.025  # metres a seat may be uneven either way
MESH_CELLS = 96  # along a shape's longest side when it is read
ENDLESS = 50.0  # metres: a shape wider than this is ground, not a thing in the way


@dataclasses.dataclass
class Solid:
    """A shape of the object list (core/object_commands.py) as triangles in the world, at one frame."""

    name: str
    points: np.ndarray
    triangles: np.ndarray


def shape(engine, what: str, frame: float) -> tuple[Solid, Any] | None:
    """(solid, its proxy) of a shape by its id or the name in the list; None when there is no such shape or it is empty."""
    from ..core import scene_objects as SO
    from ..fields.mesh import mesh_field
    from ..scene import scene_map as SM

    data = engine.scene.graph
    if not data:
        return None
    known = SO.records(data)
    key = what if what in known else next((k for k in known if SO.label(data, k) == what), None)
    node = SO.end_of(data, key) if key else None
    if node is None:
        return None
    f = engine.field(node, frame)
    if f is not None:
        lo, hi = (np.asarray(x, float) for x in f.bounds())
        if not np.all(np.isfinite([lo, hi])) or not np.all(hi > lo):
            return None
        pad = 0.02 * float((hi - lo).max())
        pts, quads, _ = mesh_field(f.distance, f.gradient, lo - pad, hi + pad, MESH_CELLS, lipschitz=f.lipschitz())
        tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    else:
        geo = engine.geometry(node, frame=frame)
        if geo is None:
            return None
        pts, tri = np.asarray(geo.P, float), geo.triangles()[0]
    if not len(pts) or not len(tri):
        return None
    proxy = SM.Proxy(what, "shape", SM.box(pts.min(0), pts.max(0)), parts=SM.shape_boxes(pts))
    return Solid(what, pts, tri), proxy


def crossed(solid: Solid, off: np.ndarray, line: np.ndarray, low: float, high: float) -> bool:
    """Whether a path (N, 2) goes through a shape between two heights."""
    p = _tops(solid, None, off)
    p = p[(p[:, 2] > low) & (p[:, 2] < high)]
    return bool(len(p)) and bool((KDTree(line).query(p[:, :2])[0] < 2 * CELL).any())


def _steps(middles: np.ndarray, path: np.ndarray):
    """(frame, the way a person goes past a moving thing until the next frame, as seen from the thing) for each frame."""
    for i in range(len(path) - 1):
        to = path[i + 1] - (middles[i + 1] - middles[i])
        n = max(2, int(np.linalg.norm(to - path[i]) / 0.01) + 1)
        yield i, path[i] + np.linspace(0.0, 1.0, n)[:, None] * (to - path[i])


def box_meets(corners: np.ndarray, path: np.ndarray, low: float, high: float) -> bool:
    """Whether a moving box (its corners (F, 8, 3) at each frame) and someone on a path (F, 2) meet between two heights."""
    middles = corners.mean(1)[:, :2]
    reach = np.linalg.norm(corners[..., :2] - middles[:, None], axis=-1).max(1)
    for i, line in _steps(middles, path):
        q = corners[i]
        if np.linalg.norm(line - middles[i], axis=1).min() > reach[i] or q[:, 2].max() < low or q[:, 2].min() > high:
            continue
        if inside(hull(q[:, :2]), line).any():
            return True
    return False


def shape_meets(solid: Solid, off: np.ndarray, moves: np.ndarray, path: np.ndarray, low: float, high: float) -> bool:
    """The same for a shape: ``moves`` (F, 4, 4) carry it from where ``solid`` has it to where it is at each frame."""
    p = _tops(solid, None, off)
    mid = 0.5 * (p.min(0) + p.max(0))
    size = 0.5 * float(np.linalg.norm(np.ptp(p, axis=0)))

    def at(M, x):
        return (x + off) @ M[:3, :3].T + M[:3, 3] - off

    middles = np.array([at(M, mid) for M in moves])[:, :2]
    for i, line in _steps(middles, path):
        reach = size * float(np.linalg.norm(moves[i][:3, :3], 2)) + 2 * CELL
        if np.linalg.norm(line - middles[i], axis=1).min() > reach:
            continue
        q = at(moves[i], p)
        q = q[(q[:, 2] > low) & (q[:, 2] < high)]
        q = q[((q[:, :2] > line.min(0) - 2 * CELL) & (q[:, :2] < line.max(0) + 2 * CELL)).all(1)]
        if len(q) and (KDTree(line).query(q[:, :2])[0] < 2 * CELL).any():
            return True
    return False


def hull(p) -> np.ndarray:
    """The convex outline (K, 2) of points, counter-clockwise."""
    p = np.unique(np.round(np.asarray(p, float).reshape(-1, 2), 6), axis=0)
    if len(p) < 3:
        return p

    def half(rows):
        out: list[np.ndarray] = []
        for x in rows:
            while len(out) > 1:
                u, v = out[-1] - out[-2], x - out[-2]
                if u[0] * v[1] - u[1] * v[0] > 1e-12:
                    break
                out.pop()
            out.append(x)
        return out[:-1]

    return np.array(half(p) + half(p[::-1]))


def inside(poly: np.ndarray, p) -> np.ndarray:
    """Which of the points (N, 2) lie in a convex outline."""
    p = np.asarray(p, float).reshape(-1, 2)
    if len(poly) < 3:
        return np.zeros(len(p), bool)
    e = np.roll(poly, -1, 0) - poly
    d = p[:, None] - poly
    return (e[:, 0] * d[..., 1] - e[:, 1] * d[..., 0] > 0).all(1)


def goes_through(poly: np.ndarray, path: np.ndarray) -> float:
    """How many metres of a way (N, 2) lie in a convex outline, without what it starts or ends in."""
    at = inside(poly, path)
    if at.all():
        return 0.0
    out = np.flatnonzero(~at)
    path, at = path[out[0] : out[-1] + 1], at[out[0] : out[-1] + 1]
    return float((np.linalg.norm(np.diff(path, axis=0), axis=1) * (at[1:] | at[:-1])).sum())


def wider(poly: np.ndarray, gap: float) -> np.ndarray:
    """A convex outline with ``gap`` metres added all round (corners cut)."""
    a = np.radians(np.arange(0, 360, 45) + 22.5)
    r = gap / np.cos(np.radians(22.5))
    return hull((poly[:, None] + r * np.stack([np.cos(a), np.sin(a)], 1)).reshape(-1, 2))


def footprint(proxy, off: np.ndarray) -> np.ndarray:
    """The outline of an object (scene/scene_map.py Proxy) as far up as a person reaches; ``off`` is taken off."""
    p = np.concatenate([np.asarray(b, float) for b in proxy.boxes]) - off
    low = p[p[:, 2] < 2.2]
    return hull((low if len(low) else p)[:, :2])


def beside(poly: np.ndarray, come: np.ndarray, gap: float) -> np.ndarray:
    """The place ``gap`` metres off the side of an outline that is nearest to ``come``."""
    if inside(poly, come)[0]:
        out = wider(poly, gap)
        a, b = out, np.roll(out, -1, 0)
    else:
        a, b = poly, np.roll(poly, -1, 0)
    e = b - a
    t = np.clip(((come - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    near = a + t[:, None] * e
    at = near[int(np.linalg.norm(near - come, axis=1).argmin())]
    d = come - at
    far = float(np.linalg.norm(d))
    if inside(poly, come)[0] or far < 1e-6:
        return at
    return at + d / far * gap


def around(a: np.ndarray, b: np.ndarray, poly: np.ndarray, gap: float) -> list[np.ndarray]:
    """The corners to pass from ``a`` to ``b`` without walking through an outline: the shortest way, ``gap`` metres off."""
    if len(poly) < 3:
        return []
    corners = wider(poly, gap)
    solid = wider(poly, 0.7 * gap)
    nodes = np.concatenate([[a, b], corners])

    def free(p, q, ends):
        n = max(2, int(np.linalg.norm(q - p) / 0.04))
        x = p + np.linspace(0, 1, n)[:, None] * (q - p)
        # someone may stand right beside it, or have to go there, but not go through it
        close = sum((np.linalg.norm(x - e, axis=1) < gap for e in ends), np.zeros(n, bool))
        return not (inside(solid, x) & ~close.astype(bool)).any() and not inside(poly, x[close.astype(bool)]).any()

    if free(a, b, [a, b]):
        return []
    n = len(nodes)
    cost, last, left = np.full(n, np.inf), np.full(n, -1), set(range(n))
    cost[0] = 0.0
    while left:
        i = min(left, key=lambda k: cost[k])
        left.discard(i)
        if i == 1 or not np.isfinite(cost[i]):
            break
        for j in left:
            c = cost[i] + float(np.linalg.norm(nodes[j] - nodes[i]))
            if c < cost[j] and free(nodes[i], nodes[j], [nodes[k] for k in (i, j) if k < 2]):
                cost[j], last[j] = c, i
    if not np.isfinite(cost[1]):
        return []
    way, i = [], int(last[1])
    while i > 0:
        way.append(nodes[i])
        i = int(last[i])
    return way[::-1]


def _tops(obj, proxy, off: np.ndarray) -> np.ndarray:
    """Points (N, 3) all over an object, close enough together to read its top from above."""
    from ..scene.scene_map import _static_points

    tri = getattr(obj, "triangles", None)
    pts = _static_points(obj) if tri is not None and len(tri) else None
    faces = []
    if pts is not None:
        faces = list((pts - off)[np.asarray(tri, int)])
    else:
        for box in proxy.boxes:
            q = np.asarray(box, float) - off  # corners, x fastest
            for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
                faces += [q[[f[0], f[1], f[2]]], q[[f[0], f[2], f[3]]]]
    T = np.asarray(faces, float)
    u, v = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    flat = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 1e-9  # (one that stands upright adds no top)
    longest = np.linalg.norm(T[:, [1, 2, 2], :2] - T[:, [0, 0, 1], :2], axis=-1).max(1)
    out = [T.reshape(-1, 3)]
    n = np.where(flat, np.minimum(np.ceil(longest / (0.7 * CELL)).astype(int), 600), 0)
    for k in np.unique(n[n > 1]):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        ok = i + j <= k
        u, v = i[ok] / k, j[ok] / k
        w = np.stack([1 - u - v, u, v], 1)
        out.append(np.einsum("nk,tkx->tnx", w, T[n == k]).reshape(-1, 3))
    return np.concatenate(out)


def _sides(p: np.ndarray) -> np.ndarray:
    """The two directions (2, 2) of the smallest rectangle round points."""
    h = hull(p)
    if len(h) < 3:
        return np.eye(2)
    e = np.roll(h, -1, 0) - h
    e = e[np.linalg.norm(e, axis=1) > 1e-6]
    best, at = np.inf, np.eye(2)
    for x in e / np.linalg.norm(e, axis=1, keepdims=True):
        A = np.array([x, [-x[1], x[0]]])
        area = float(np.prod(np.ptp(h @ A.T, axis=0)))
        if area < best - 1e-9:
            best, at = area, A
    return at


def seat(obj, proxy, off: np.ndarray, here: np.ndarray, lowest: float, highest: float, b, yaw: float | None):
    """(the hips' place (x, y, height), yaw to sit facing, outline to walk round) on an object, or None where it has no
    level part between the two heights. ``here``: where they come from; ``b``: their measures; ``yaw``: a facing asked for."""
    p = _tops(obj, proxy, off)
    ij = np.floor(p[:, :2] / CELL).astype(int)
    ij -= ij.min(0)
    if np.prod(ij.max(0) + 1.0) > 4e6:
        return None  # a ground or a wall, not a seat
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    order = np.lexsort((p[:, 2], key))
    last = np.r_[key[order][1:] != key[order][:-1], True]
    top = p[order][last]  # the highest point of each cell
    z = top[:, 2]
    fit = np.sort(z[(z >= lowest) & (z <= highest)])
    if not len(fit):
        return None
    count = np.searchsorted(fit, fit + 2 * LEVEL) - np.arange(len(fit))
    h = float(fit[int(count.argmax())]) + LEVEL
    flat = top[np.abs(z - h) <= LEVEL + 1e-6]
    if len(flat) * CELL**2 < (0.35 * b.thigh) ** 2:
        return None
    h = float(np.median(flat[:, 2]))
    centre = 0.5 * (flat[:, :2].min(0) + flat[:, :2].max(0))
    A = _sides(flat[:, :2])
    centre = A.T @ (0.5 * ((flat[:, :2] @ A.T).min(0) + (flat[:, :2] @ A.T).max(0)))
    half = np.maximum(np.ptp(flat[:, :2] @ A.T, axis=0) / 2, 1e-3)
    ways = np.concatenate([A, -A])
    if yaw is None:
        back = top[(z > h + 0.35 * b.shin) & (z < h + 1.2)]
        d = centre - back[:, :2].mean(0) if len(back) > 0.02 * len(flat) else np.zeros(2)
        if np.linalg.norm(d) > 0.15 * half.min():
            fwd = d / np.linalg.norm(d)
            near = ways[int((ways @ fwd).argmax())]
            fwd = near if near @ fwd > np.cos(np.radians(30)) else fwd
        else:
            fwd = ways[int(((ways @ (np.asarray(here, float)[:2] - centre)) / np.r_[half, half]).argmax())]
        yaw = float(np.arctan2(fwd[0], -fwd[1]))
    fwd = np.array([np.sin(yaw), -np.cos(yaw)])
    side = np.array([-fwd[1], fwd[0]])
    s = (flat[:, :2] - centre) @ side
    wide = float(np.ptp(s))
    at = 0.0
    if wide > 2.2 * b.shoulders[0, 0] * 2 + 0.3:  # a bench: straight ahead of where they come from
        room = wide / 2 - 1.3 * float(b.shoulders[0, 0])
        at = 0.5 * float(s.min() + s.max()) + float(np.clip((np.asarray(here, float)[:2] - centre) @ side, -room, room))
    strip = (flat[:, :2] - centre)[np.abs(s - at) < 0.06] @ fwd
    if not len(strip):
        strip = (flat[:, :2] - centre) @ fwd
    front, rear = float(strip.max()), float(strip.min())
    deep = min(0.7 * b.thigh, 0.7 * (front - rear))
    spot = centre + at * side + (front - deep) * fwd
    return np.array([*spot, h]), yaw, footprint(proxy, off)
