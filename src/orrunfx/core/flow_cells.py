# SPDX-License-Identifier: GPL-3.0-or-later
"""How fast water, spray, foam, sand and snow go, kept small with every frame: the mean velocity of the particles in each cell of
a coarse grid. Their surfaces are made anew every frame, so nothing else says how they move while a shutter is open
(render/orrun.py hands it to orrunrender's flow.py)."""

from __future__ import annotations

import numpy as np

SAMPLES = 250_000  # particles read a surface: more say the same


def cells_of(points, velocities, cell: float) -> dict | None:
    """{"cell": metres, "cells": (n, 3) int32, "velocity": (n, 3) float32 [m/s]} of particles, or None where there are none.
    Cell i spans [i, i + 1) * cell."""
    x, v = np.asarray(points, np.float32).reshape(-1, 3), np.asarray(velocities, np.float32).reshape(-1, 3)
    step = max(1, -(-len(x) // SAMPLES))
    x, v = x[::step], v[::step]
    ok = np.isfinite(x).all(1) & np.isfinite(v).all(1)
    if not ok.all():
        x, v = x[ok], v[ok]
    if not len(x):
        return None
    i = np.floor(x / cell).astype(np.int64)
    lo = i.min(0)
    dim = i.max(0) - lo + 1
    i -= lo
    used, at, n = np.unique((i[:, 0] * dim[1] + i[:, 1]) * dim[2] + i[:, 2], return_inverse=True, return_counts=True)
    mean = np.stack([np.bincount(at, v[:, k], len(used)) / n for k in range(3)], 1)
    cells = np.stack([used // (dim[1] * dim[2]), used // dim[2] % dim[1], used % dim[2]], 1) + lo
    return {"cell": float(cell), "cells": cells.astype(np.int32), "velocity": mean.astype(np.float32)}


__all__ = ["cells_of"]
