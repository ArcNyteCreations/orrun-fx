# SPDX-License-Identifier: GPL-3.0-or-later
"""A field shape as fixed convex solids, for the rigid solvers (they collide hulls with hulls).

The surface is sampled at the shape's own sharp points: grid points just outside it, moved onto it along its gradient, so
edges and corners stay. A solid that bulges out of its shape by more than ``TOLERANCE`` of the shape's size is cut in two
where the halves fit best, the worst one first, until all fit or there are ``MAX_PARTS``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import Part
from .hull import Hull, convex_hull

GRID = 48  # cells along the longest side
TOLERANCE = 0.012  # of the longest side
MAX_PARTS = 96
CORNERS = 192  # corners kept of a round shape: a ball's hull is within 1 % of its radius


def _surface(f, lo: np.ndarray, hi: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points on the surface, grid points inside, grid points clearly outside, each with its distance)."""
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int) + 4, 5)
    start = 0.5 * (lo + hi) - 0.5 * (n - 1) * cell
    steps = np.stack(np.meshgrid(*[np.arange(float(k)) for k in n], indexing="ij"), -1)
    grid = start + np.asarray(steps, float).reshape(-1, 3) * cell
    d = np.asarray(f.distance(grid), float)
    p = grid[(d > 0) & (d < 1.8 * cell)]
    known = getattr(f, "on_surface", None)
    if known is not None and len(p):  # a shape that can say where its surface is needs no search
        p = known(p, cell)
        return p, grid[d <= 0], np.column_stack([grid[d > 0], d[d > 0]])
    e = 1e-3 * cell
    for _ in range(4):
        if not len(p):
            break
        v = np.asarray(f.distance(p), float)
        g = np.stack([np.asarray(f.distance(p + e * a), float) - np.asarray(f.distance(p - e * a), float) for a in np.eye(3)], 1) / (2 * e)
        p = p - (v / np.maximum(np.einsum("ij,ij->i", g, g), 0.25))[:, None] * g
    if len(p):
        p = p[np.abs(np.asarray(f.distance(p), float)) < 0.05 * cell]
    return p, grid[d <= 0], np.column_stack([grid[d > 0], d[d > 0]])


@dataclass
class _Rough:
    """As much of a hull as says where to cut next: its faces and edges are worked out at the end."""

    verts: np.ndarray
    planes: np.ndarray
    com: np.ndarray


def _rough(points: np.ndarray) -> _Rough | None:
    from scipy.spatial import ConvexHull, QhullError

    if len(points) < 4:
        return None
    try:
        h = ConvexHull(points)
    except (QhullError, ValueError):
        return None
    c = points[h.vertices].mean(0)
    return _Rough(points[h.vertices] - c, np.column_stack([h.equations[:, :3], -h.equations[:, 3] - h.equations[:, :3] @ c]), c)


def _worst(hull: Hull | _Rough, out: np.ndarray) -> float:
    """How far outside the shape the hull reaches [m]. ``out``: points outside it with their distances, the furthest first."""
    if not len(out):
        return 0.0
    lo, hi = hull.verts.min(0) + hull.com, hull.verts.max(0) + hull.com
    near = out[np.all((out[:, :3] >= lo) & (out[:, :3] <= hi), axis=1)]
    for k in range(0, len(near), 1000):  # the furthest come first, so the first one inside is the answer
        few = near[k : k + 1000]
        inside = np.all((few[:, :3] - hull.com) @ hull.planes[:, :3].T <= hull.planes[:, 3], axis=1)
        if inside.any():
            return float(few[np.argmax(inside), 3])
    return 0.0


def _hull(points: np.ndarray, corners: int = CORNERS) -> Hull | None:
    from scipy.spatial import QhullError

    if len(points) < 4:
        return None
    h = None
    for grid in (0.0, 1e-4, 1e-3, 1e-2):  # points almost on one plane can give faces that don't join up: then a little coarser
        p = points
        if grid:
            step = grid * float(np.ptp(points, axis=0).max())
            p = np.unique(np.round(points / step), axis=0) * step
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                h = convex_hull(p, corners)
        except KeyError:
            continue
        except (QhullError, ValueError):  # all on one plane or line: nothing to stand on
            return None
        if np.all(np.isfinite(h.planes)):
            break
        h = None
    if h is None:
        return None
    return h if h.volume > 0 and np.all(np.isfinite(h.inertia)) else None


def sampled(f) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What ``convex_parts`` works on, for asking it more than once about the same field."""
    lo, hi = (np.asarray(x, float) for x in f.bounds())
    size = float(np.max(hi - lo))
    if not np.isfinite(size) or size <= 0:
        raise ValueError("the field is empty or endless: nothing to collide with")
    return _surface(f, lo, hi, size / GRID)


def convex_parts(f, max_parts: int = MAX_PARTS, tolerance: float = TOLERANCE, points: tuple | None = None, tried: int = 0) -> list[Hull]:
    """Convex solids that fill the field ``f`` (its ``distance`` and ``bounds``), each about its own ``com``.
    ``tolerance``: how far one may bulge out of the field, of its size. ``points``: ``sampled(f)``; ``tried``: judge a cut by so many
    of them and by rough hulls, which is several times faster (0: by 1500 and by the hulls themselves)."""
    hull_of: Any = _rough if tried else _hull
    points = sampled(f) if points is None else points
    lo, hi = (np.asarray(x, float) for x in f.bounds())
    size = float(np.max(hi - lo))
    cell = size / GRID
    skin, core, out = points
    out = out[np.argsort(-out[:, 3], kind="stable")]
    whole = hull_of(np.concatenate([skin, core]))
    if whole is None:
        raise ValueError("the field has no surface to collide with")
    tol = tolerance * size
    todo = [(_worst(whole, out), whole, np.concatenate([skin, core]), lo - 2 * cell, hi + 2 * cell)]
    done: list = []
    while todo and len(todo) + len(done) < max_parts:
        todo.sort(key=lambda t: t[0])
        err, hull, pts, a, b = todo.pop()
        if err <= tol:
            todo.append((err, hull, pts, a, b))
            break
        best = None
        few = pts[:: max(1, len(pts) // (tried or 1500))]
        lo_p, hi_p = pts.min(0), pts.max(0)
        for axis in range(3):
            if hi_p[axis] - lo_p[axis] < 4 * cell:
                continue
            for t in np.linspace(0.0, 1.0, 10)[1:-1]:
                at = lo_p[axis] + t * (hi_p[axis] - lo_p[axis])
                vol = 0.0
                for half in (few[few[:, axis] <= at + 0.5 * cell], few[few[:, axis] >= at - 0.5 * cell]):
                    vol += _volume(half)
                if best is None or vol < best[0]:
                    best = (vol, axis, at)
        if best is None:
            done.append((hull, pts))
            continue
        _, axis, at = best
        halves = (pts[:, axis] <= at + 0.5 * cell, pts[:, axis] >= at - 0.5 * cell)
        if any(keep.all() for keep in halves):  # its few points all lie at the cut: no smaller this way, however often
            done.append((hull, pts))
            continue
        for keep in halves:
            part = pts[keep]
            h = hull_of(part)
            if h is not None:
                todo.append((_worst(h, out), h, part, a, b))
    every = done + [(t[1], t[2]) for t in todo]
    if not tried:
        return [h for h, _pts in every]
    return [h for h in (_hull(pts) for _h, pts in every) if h is not None]


def _volume(p: np.ndarray) -> float:
    from scipy.spatial import ConvexHull, QhullError

    if len(p) < 4:
        return 0.0
    try:
        return float(ConvexHull(p).volume)
    except (QhullError, ValueError):
        return 0.0


def field_statics(scene) -> list[Part]:
    """Every field collider of the scene as fixed parts, where it is at the first frame."""
    from scipy.spatial.transform import Rotation

    from ..solvers.field_collider import collider_field, start_place

    parts: list[Part] = []
    cache: dict = {}
    for c in scene.field_colliders:
        if not c.solid:
            continue
        f = collider_field(scene, c, 0.0, cache)
        hulls = f.cached(("convex_parts",), lambda f=f: convex_parts(f))
        pos, q = start_place(c)
        turn = Rotation.from_quat(q)
        parts += [Part(h, np.asarray(pos, float) + turn.apply(h.com), rotation=np.asarray(q, float), friction=c.friction) for h in hulls]
    return parts


__all__ = ["convex_parts", "field_statics"]
