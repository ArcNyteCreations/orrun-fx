# SPDX-License-Identifier: GPL-3.0-or-later
"""Fields drawn solid without a renderer, for the software fallback view (viewport.py): surface splatting (Zwicker et
al. 2001). Every surface cell of the field's bricks covers its own size on screen; the nearest cover each other's gaps
through a depth buffer, and the shades of those at the same depth are blended, so the surface is closed and smooth."""

from __future__ import annotations

import numpy as np

from ..core import native
from ..unified.bricks import BRICK

MOST = 60_000  # cells drawn, about: past this fewer, each as much wider
MOST_PX = 32  # the widest a cell is drawn, in pixels each way from its middle


def splat(camera, P: np.ndarray, N: np.ndarray, shade: np.ndarray, cell, w: int, h: int):
    """(shade (h, w), covered (h, w) bool) of surface cells at P with normals N, each ``cell`` metres wide (one number,
    or one each). ``shade`` may have columns, a colour's say: then the answer has them too, (h, w, columns)."""
    shade = np.asarray(shade, float)
    out, covered = np.zeros((h, w, *shade.shape[1:])), np.zeros((h, w), bool)
    cell = np.broadcast_to(np.asarray(cell, float), len(P))
    f, right, up = (np.asarray(v, float) for v in camera.basis())
    xy, z = camera.project(P, w, h)
    size = cell * 0.5 * h / np.tan(0.5 * camera.fov) / np.maximum(z, 1e-4)  # a cell in pixels
    reach = np.minimum(np.ceil(0.75 * size), MOST_PX).astype(np.int64)  # just over half its diagonal
    ok = (z > 0.01) & (N @ f < 0.2) & (xy[:, 0] > -reach) & (xy[:, 0] < w + reach)
    ok &= (xy[:, 1] > -reach) & (xy[:, 1] < h + reach)
    if not ok.any():
        return out, covered
    xy, z, size, reach, shade, N, cell = xy[ok], z[ok], size[ok], reach[ok], shade[ok], N[ok], cell[ok]
    lean = np.stack([N @ right, -(N @ up)], 1)  # a cell turned away is as much narrower across its lean
    lean /= np.maximum(np.linalg.norm(lean, axis=1), 1e-9)[:, None]
    squash = 1.0 / np.maximum(np.abs(N @ f), 0.3) ** 2 - 1.0
    got, hit = native.core("splat_cells").splat_cells(xy, z, size, reach, lean, squash, cell, shade.reshape(len(shade), -1), w, h)
    return got.reshape(out.shape), hit.reshape(h, w)


def crossed(store) -> int:
    """How many of the finest bricks the surface runs through."""
    fine = store.levels[0]
    if fine.sdf is None or not len(fine):
        return 0
    q = np.asarray(fine.sdf).reshape(len(fine), -1)
    return int(((q.min(1) < 128) & (q.max(1) >= 128)).sum())


def level_for(store, width: float) -> int:
    """The coarsest level of ``store`` whose cells are no wider than ``width``."""
    return max((i for i in range(len(store.levels)) if store.cell_at(i) <= width), default=0)


def cells(store, lv: int):
    """The surface cells (views.surface) of level ``lv``, or of the first finer one without holes: a thin sheet falls
    through wide cells, here and there or all of it. A whole surface has a cell within a cell's width of each of its places."""
    from scipy.spatial import KDTree

    from ..unified.views import surface

    there = _places(store) if lv else None
    while lv:
        got = surface(store, lv)
        if len(got.P) and KDTree(got.P).query(there, workers=-1)[0].max(initial=0.0) <= got.cell:
            return got
        lv -= 1
    return surface(store)


def _places(store) -> np.ndarray:
    """Places on the surface, half a finest cell off at most each way: a third of the cells it runs through."""
    fine = store.levels[0]
    inside = np.asarray(fine.sdf).reshape(-1, BRICK, BRICK, BRICK) < 128  # brick, z, y, x
    hit = np.zeros_like(inside)
    hit[:, :-1] |= inside[:, :-1] != inside[:, 1:]
    hit[:, :, :-1] |= inside[:, :, :-1] != inside[:, :, 1:]
    hit[..., :-1] |= inside[..., :-1] != inside[..., 1:]
    b, z, y, x = (v[::3] for v in np.nonzero(hit))
    return store.origin + (np.asarray(fine.coord, np.int64)[b] * BRICK + np.stack([x, y, z], 1) + 0.5) * store.cell


def even_width(sizes) -> float:
    """How wide the cells of all that is drawn may be for about MOST of them: ``sizes`` = (count, cell) of each solid."""
    return float(np.sqrt(sum(n * float(c) ** 2 for n, c in sizes) / MOST))


def thinned(P: np.ndarray, N: np.ndarray, cell: float, width: float) -> tuple[np.ndarray, float]:
    """(which cells to draw, how wide to draw each) so that they are ``width`` apart and still cover the surface: one
    from every cube of that size and way of facing, for a thin sheet has both its faces in one cube."""
    if width <= cell:
        return np.arange(len(P)), float(cell)
    at = np.floor((P - P.min(0)) / width).astype(np.int64)
    side = np.abs(N).argmax(1)
    way = 2 * side + (N[np.arange(len(N)), side] > 0)
    nx, ny = at[:, 0].max() + 1, at[:, 1].max() + 1
    _, first = np.unique(((at[:, 2] * ny + at[:, 1]) * nx + at[:, 0]) * 6 + way, return_index=True)
    return first, 1.5 * width
