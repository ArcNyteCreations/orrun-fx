# SPDX-License-Identifier: GPL-3.0-or-later
"""Static checks on a cloth state, shared by the unified solver's tests and the side-by-side runner
(experimental/unified-solver/side_by_side.py)."""

from __future__ import annotations

import numpy as np


def crossings(x: np.ndarray, tris: np.ndarray) -> int:
    """Edges that pass through a triangle they do not share a corner with (static test on one state)."""
    from scipy.spatial import cKDTree

    x = np.asarray(x, np.float64)
    tris = np.asarray(tris, np.int64)
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    cen = x[tris].mean(1)
    size = np.linalg.norm(x[tris[:, 0]] - x[tris[:, 1]], axis=1).max() * 1.5
    tree = cKDTree(cen)
    mid = 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    hits = 0
    for i, near in enumerate(tree.query_ball_point(mid, size)):
        a, b = x[e[i, 0]], x[e[i, 1]]
        for t in near:
            tri = tris[t]
            if e[i, 0] in tri or e[i, 1] in tri:
                continue
            p0, p1, p2 = x[tri]
            n = np.cross(p1 - p0, p2 - p0)
            da, db = np.dot(a - p0, n), np.dot(b - p0, n)
            if da * db >= 0:
                continue
            q = a + (b - a) * (da / (da - db))
            c0 = np.dot(np.cross(p1 - p0, q - p0), n)
            c1 = np.dot(np.cross(p2 - p1, q - p1), n)
            c2 = np.dot(np.cross(p0 - p2, q - p2), n)
            if (c0 >= 0 and c1 >= 0 and c2 >= 0) or (c0 <= 0 and c1 <= 0 and c2 <= 0):
                hits += 1
    return hits
