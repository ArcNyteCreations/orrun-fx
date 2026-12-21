# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain into the brick store (docs/plans/terrain.md, decision 5).

The terrain is stored as an ordinary signed distance: ``(z - h(x, y)) / sqrt(1 + g^2)``, ``g`` the steepest
slope in the region, which never overstates the distance to a heightfield surface (Lipschitz 1). Far LODs are
the store's own coarser levels. Next to it two voxel channels at 2 cells per sample: ``terrain_splat`` (six u8
material weights, ``core.MATERIALS`` order) and ``terrain_flow`` (u8, log10 of drainage area, 0-10). The 2D
``HeightTile`` (u16 heights quantised between the tile's own min and max) is for the map card, previews and
exports; it is never rendered.

Heights are read from a world-aligned raster at the bake cell (bilinear between its samples), so two regions
baked at the same cell agree where they meet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import MATERIALS, Terrain
from .fmath import bilinear

SPLAT = "terrain_splat"
FLOW = "terrain_flow"


@dataclass
class HeightTile:
    """A compact 2D height tile: ``q`` u16 heights between ``lo`` and ``hi`` metres, sample (i, j) at world
    ``((i0 + i) step, (j0 + j) step)``."""

    i0: int
    j0: int
    step: float
    lo: float
    hi: float
    q: np.ndarray  # (ny, nx) uint16

    @classmethod
    def encode(cls, h: np.ndarray, i0: int, j0: int, step: float) -> HeightTile:
        lo, hi = float(h.min()), float(h.max())
        span = max(hi - lo, 1e-6)
        q = np.clip(np.round((h - lo) / span * 65535.0), 0, 65535).astype(np.uint16)
        return cls(int(i0), int(j0), float(step), lo, hi, q)

    def decode(self) -> np.ndarray:
        return self.lo + self.q.astype(np.float64) / 65535.0 * (self.hi - self.lo)

    @property
    def error(self) -> float:
        """Largest quantisation error, metres."""
        return (self.hi - self.lo) / 65535.0 / 2.0

    def nbytes(self) -> int:
        return int(self.q.nbytes) + 32


def region_indices(box, step: float) -> tuple[int, int, int, int]:
    """World box (x0, y0, x1, y1) as raster indices (i0, j0, nx, ny) at ``step`` covering it."""
    x0, y0, x1, y1 = box
    i0, j0 = math.floor(x0 / step), math.floor(y0 / step)
    i1, j1 = math.ceil(x1 / step), math.ceil(y1 / step)
    return i0, j0, i1 - i0 + 1, j1 - j0 + 1


def to_bricks(t: Terrain, box=None, cell: float | None = None, levels: int | None = None, name: str = "terrain",
              channels: bool = True):
    """A brick store of the terrain over ``box`` (x0, y0, x1, y1; default the whole world) at ``cell`` metres
    (default the macro cell / 4). Returns (store, raster) where the raster is what the heights were read from."""
    from ..unified.bricks import BrickStore, VoxelChannel

    if box is None:
        box = t.extent()
    if cell is None:
        cell = t.cell / 4.0
    cell = float(cell)
    margin = 4 * cell
    bx = (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    i0, j0, nx, ny = region_indices(bx, cell)
    R = t.raster(i0, j0, nx, ny, cell, surface=channels)
    H = R["height"]
    g = float(np.tan(np.radians(min(float(R["slope"].max()), 89.0))))
    lip = 1.0 / math.sqrt(1.0 + g * g)

    def gxy(p):
        return p[:, 0] / cell - i0, p[:, 1] / cell - j0

    base = float(H.min()) - 2 * cell  # the tile is a closed slab: its floor sits under the lowest ground

    def distance(p):
        """The ground (scaled by the steepest slope so it never overshoots), cut off at the tile's sides and floor:
        past them the store reads outside, so coarse levels never stretch the edge heights out sideways."""
        p = np.asarray(p, np.float64)
        gx, gy = gxy(p)
        ground = (p[:, 2] - bilinear(H, gx, gy)) * lip
        side = np.maximum(np.maximum(box[0] - p[:, 0], p[:, 0] - box[2]), np.maximum(box[1] - p[:, 1], p[:, 1] - box[3]))
        return np.maximum(np.maximum(ground, side), base - p[:, 2])

    zlo, zhi = float(H.min()), float(H.max())
    bounds = (np.array([box[0], box[1], zlo - 2 * cell]), np.array([box[2], box[3], zhi + 2 * cell]))
    store = BrickStore.from_distance(distance, bounds, cell, levels=levels, name=name, dense_top=False,
                                     edges=None)
    if channels:
        W = R["materials"]
        logA = np.log10(np.maximum(R["area"], 1.0))

        def splat(p):
            gx, gy = gxy(np.asarray(p, np.float64))
            return np.stack([bilinear(W[..., k], gx, gy) for k in range(len(MATERIALS))], -1)

        def flow(p):
            gx, gy = gxy(np.asarray(p, np.float64))
            return bilinear(logA, gx, gy)

        store.add_channel(VoxelChannel(SPLAT, "u8", width=len(MATERIALS), rate=2), splat)
        store.add_channel(VoxelChannel(FLOW, "u8", width=1, rate=2, lo=0.0, hi=10.0), flow)
    setattr(store, "terrain_tile", HeightTile.encode(H, i0, j0, cell))  # noqa: B010 - read by field view and tests
    return store, R
