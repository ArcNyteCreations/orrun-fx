# SPDX-License-Identifier: GPL-3.0-or-later
"""Fields drawn solid without a renderer, for the software fallback view (viewport.py): surface splatting (Zwicker et
al. 2001). Every surface cell of the field's bricks covers its own size on screen; the nearest cover each other's gaps
through a depth buffer, and the shades of those at the same depth are blended, so the surface is closed and smooth."""

from __future__ import annotations

import numpy as np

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
    reach = np.minimum(np.ceil(0.75 * size), MOST_PX).astype(int)  # just over half its diagonal
    ok = (z > 0.01) & (N @ f < 0.2) & (xy[:, 0] > -reach) & (xy[:, 0] < w + reach)
    ok &= (xy[:, 1] > -reach) & (xy[:, 1] < h + reach)
    if not ok.any():
        return out, covered
    xy, z, size, reach, shade, N, cell = xy[ok], z[ok], size[ok], reach[ok], shade[ok], N[ok], cell[ok]
    lean = np.stack([N @ right, -(N @ up)], 1)  # a cell turned away is as much narrower across its lean
    lean /= np.maximum(np.linalg.norm(lean, axis=1), 1e-9)[:, None]
    squash = 1.0 / np.maximum(np.abs(N @ f), 0.3) ** 2 - 1.0
    at = np.floor(xy).astype(int)
    pix, dep, who, wgt = [], [], [], []
    for r in np.unique(reach):  # cells of one size on screen at a time
        sel = np.flatnonzero(reach == r)
        d = np.arange(-r, r + 1)
        dx, dy = (v.ravel() for v in np.meshgrid(d, d))
        x, y = at[sel, None, 0] + dx, at[sel, None, 1] + dy
        ex, ey = x + 0.5 - xy[sel, None, 0], y + 0.5 - xy[sel, None, 1]
        off = ex * ex + ey * ey + squash[sel, None] * (ex * lean[sel, None, 0] + ey * lean[sel, None, 1]) ** 2
        rad = np.maximum(0.75 * size[sel], 0.75)[:, None]
        m = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (off <= rad * rad)
        pix.append((y * w + x)[m])
        i = np.broadcast_to(sel[:, None], m.shape)[m]
        who.append(i)
        dep.append(z[i])
        wgt.append(np.exp(-2.0 * (off / (rad * rad))[m]))
    px, i, d, g = (np.concatenate(v) for v in (pix, who, dep, wgt))
    near = np.full(w * h, np.inf)
    np.minimum.at(near, px, d)
    first = d == near[px]
    layer = np.full(w * h, np.inf)  # as thick as the nearest cell: a coarse solid just behind a fine one stays behind
    np.minimum.at(layer, px[first], cell[i[first]])
    front = d <= near[px] + 1.5 * layer[px]  # one layer of the surface, not the one behind it
    px, i, g = px[front], i[front], g[front]
    sums = np.bincount(px, g, w * h)
    hit = sums > 0
    for k, col in enumerate(shade.reshape(len(shade), -1).T):
        out.reshape(w * h, -1)[hit, k] = np.bincount(px, g * col[i], w * h)[hit] / sums[hit]
    covered.reshape(-1)[hit] = True
    return out, covered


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
