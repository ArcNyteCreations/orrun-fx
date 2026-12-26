# SPDX-License-Identifier: GPL-3.0-or-later
"""The line the atlas' elbow turns about (``AXIS`` in orrunfx/flesh/elbow.py): starts from the AXIS there and moves it until
the forearm bends from 10 degrees past straight to 140 without a bone entering the upper arm's. About two minutes.

    python scripts/flesh_atlas/elbow_axis.py"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import KDTree

from orrunfx.flesh.atlas import atlas
from orrunfx.flesh.elbow import hinge
from orrunfx.flesh.geom import inside, sample
from orrunfx.flesh.pose import rot

BENDS = np.radians(np.arange(-10, 141, 10.0))
STEP, N, NEAR = 5e-4, 161, 0.035  # [m] grid step, points a side, how far from the elbow the bones count
SPARE = 3e-4  # [m] room asked for between the bones

for side in ("left", "right"):
    arm, *lower = (atlas().shapes[f"{side.title()} {b}"] for b in ("humerus", "ulna", "radius"))
    h = hinge(side)
    lo = h.at - 0.5 * STEP * (N - 1)
    grid = np.stack(np.meshgrid(*[np.arange(N) * STEP] * 3, indexing="ij"), -1).reshape(-1, 3) + lo
    away = KDTree(sample(arm, 150000)).query(grid, workers=-1)[0]
    away[inside(arm, grid)] *= -1
    away = away.reshape(N, N, N)
    bones = [p[np.linalg.norm(p - h.at, axis=1) < NEAR] for p in (sample(b, 40000) for b in lower)]

    def line(k):
        a = h.axis + [0.0, k[0], k[1]]
        return h.at + [0.0, k[2], k[3]], a / np.linalg.norm(a)

    def room(k):
        at, axis = line(k)
        return [map_coordinates(away, (((p - at) @ rot(axis, -b).T + at - lo) / STEP).T, order=1, mode="nearest") for b in BENDS for p in bones]

    def cost(k):
        return np.r_[[1e3 * np.sqrt((np.minimum(d - SPARE, 0) ** 2).sum() / 50) for d in room(k)], 0.3 * np.asarray(k) / (0.1, 0.1, 0.002, 0.002)]

    k = least_squares(cost, [0.01, 0.01, 2e-4, 2e-4], x_scale=[0.1, 0.1, 0.002, 0.002], diff_step=1e-2).x
    at, axis = line(k)
    print(side, at.round(5), axis.round(3), f"deepest {1e3 * max(0.0, -min(d.min() for d in room(k))):.2f} mm")
