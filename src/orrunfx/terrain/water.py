# SPDX-License-Identifier: GPL-3.0-or-later
"""The surface of a land's lakes, rivers and sea as polygons (docs/TERRAIN.md "Water").

Squares wherever there is water, reaching a little under the shore, so the ground itself draws the shoreline however finely it is built.
"""

from __future__ import annotations

import math

import numpy as np

from .core import Terrain
from .shapes import TerrainError

MOST = 4096  # points a side


def spacing(t: Terrain) -> float:
    """A spacing that shows every river of the land."""
    x0, _y0, x1, _y1 = t.extent()
    wide = [float(s.get("width", 30.0)) for s in t.stages if s["kind"] == "river"]
    return max(min([t.cell, *(w / 4.0 for w in wide)]), (x1 - x0) / 2048.0)


def surface(t: Terrain, cell: float = 0.0):
    """The water as a Geometry; ``cell`` metres between its points (0: fine enough for the land's rivers)."""
    from scipy.ndimage import maximum_filter

    from ..core.geometry import Geometry

    cell = float(cell) or spacing(t)
    x0, y0, x1, y1 = t.extent()
    i0, j0 = math.ceil(x0 / cell), math.ceil(y0 / cell)
    nx, ny = math.floor(x1 / cell) - i0 + 1, math.floor(y1 / cell) - j0 + 1
    if max(nx, ny) > MOST:
        raise TerrainError(f"water {cell:g} m fine over this land is over {MOST} points across; raise its Detail")
    level = t.raster(i0, j0, nx, ny, cell, surface=False)["water"]
    wide = maximum_filter(level, 3, mode="nearest")  # its level goes on under the shore
    z = np.where(np.isfinite(level), level, wide)
    wet = np.isfinite(level)
    quad = (wet[:-1, :-1] | wet[1:, :-1] | wet[:-1, 1:] | wet[1:, 1:]) & (np.isfinite(z[:-1, :-1]) & np.isfinite(z[1:, :-1]) & np.isfinite(z[:-1, 1:]) & np.isfinite(z[1:, 1:]))
    # still water a square on is one flat face
    j, i = np.nonzero(quad)
    if not len(j):
        return Geometry()
    corners = np.stack([j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i], -1)
    used, faces = np.unique(corners, return_inverse=True)
    P = np.stack([(i0 + used % nx) * cell, (j0 + used // nx) * cell, z.ravel()[used]], -1)
    return Geometry.from_polys(P, faces.reshape(corners.shape))
