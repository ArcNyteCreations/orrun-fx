# SPDX-License-Identifier: GPL-3.0-or-later
"""A field shape as fixed convex solids, for the rigid solvers (they collide hulls with hulls).

The surface is sampled at the shape's own sharp points: grid points just outside it, moved onto it along its gradient, so
edges and corners stay. A solid that bulges out of its shape by more than ``TOLERANCE`` of the shape's size is cut in two
where the halves fit best, the worst one first, until all fit or there are ``MAX_PARTS``."""

from __future__ import annotations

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


def _worst(hull: Hull, out: np.ndarray) -> float:
    """How far outside the shape the hull reaches [m]."""
    if not len(out):
        return 0.0
    rel = out[:, :3] - hull.com
    r = np.linalg.norm(hull.verts, axis=1).max()
    near = out[np.einsum("ij,ij->i", rel, rel) < r * r]
    if not len(near):
        return 0.0
    inside = np.all((near[:, :3] - hull.com) @ hull.planes[:, :3].T <= hull.planes[:, 3], axis=1)
    return float(near[inside, 3].max()) if inside.any() else 0.0


def _hull(points: np.ndarray, corners: int = CORNERS) -> Hull | None:
    from scipy.spatial import QhullError

    if len(points) < 4:
        return None
    try:
        h = convex_hull(points, corners)
    except (QhullError, ValueError):  # all on one plane or line: nothing to stand on
        return None
    return h if h.volume > 0 and np.all(np.isfinite(h.inertia)) else None


def convex_parts(f, max_parts: int = MAX_PARTS) -> list[Hull]:
    """Convex solids that fill the field ``f`` (its ``distance`` and ``bounds``), each about its own ``com``."""
    lo, hi = (np.asarray(x, float) for x in f.bounds())
    size = float(np.max(hi - lo))
    if not np.isfinite(size) or size <= 0:
        raise ValueError("the field is empty or endless: nothing to collide with")
    cell = size / GRID
    skin, core, out = _surface(f, lo, hi, cell)
    whole = _hull(np.concatenate([skin, core]))
    if whole is None:
        raise ValueError("the field has no surface to collide with")
    tol = TOLERANCE * size
    todo = [(_worst(whole, out), whole, np.concatenate([skin, core]), lo - 2 * cell, hi + 2 * cell)]
    done: list[Hull] = []
    while todo and len(todo) + len(done) < max_parts:
        todo.sort(key=lambda t: t[0])
        err, hull, pts, a, b = todo.pop()
        if err <= tol:
            todo.append((err, hull, pts, a, b))
            break
        best = None
        few = pts[:: max(1, len(pts) // 1500)]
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
            done.append(hull)
            continue
        _, axis, at = best
        for keep in (pts[:, axis] <= at + 0.5 * cell, pts[:, axis] >= at - 0.5 * cell):
            part = pts[keep]
            h = _hull(part)
            if h is not None:
                todo.append((_worst(h, out), h, part, a, b))
    return done + [t[1] for t in todo]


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
