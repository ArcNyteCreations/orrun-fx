# SPDX-License-Identifier: GPL-3.0-or-later
"""Static checks on a cloth state, shared by the unified solver's tests and the side-by-side runner
(experimental/unified-solver/side_by_side.py)."""

from __future__ import annotations

import numpy as np


def crossings(x: np.ndarray, tris: np.ndarray, which: bool = False):
    """Edges that pass through a triangle they do not share a corner with (static test on one state).
    ``which``: the crossed triangles instead of the count."""
    from scipy.spatial import KDTree

    x = np.asarray(x, np.float64)
    tris = np.asarray(tris, np.int64)
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    cen = x[tris].mean(1)
    size = np.linalg.norm(x[tris[:, 0]] - x[tris[:, 1]], axis=1).max() * 1.5
    tree = KDTree(cen)
    mid = 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    hits, crossed = 0, []
    for at in range(0, len(e), 1024):
        near = tree.query_ball_point(mid[at : at + 1024], size)
        i = at + np.repeat(np.arange(len(near)), [len(k) for k in near])
        t = np.concatenate([np.asarray(k, np.int64) for k in near]) if len(near) else i
        t = t.astype(np.int64)
        keep = ((tris[t] != e[i, :1]) & (tris[t] != e[i, 1:])).all(1)
        i, t = i[keep], t[keep]
        a, b = x[e[i, 0]], x[e[i, 1]]
        p0, p1, p2 = x[tris[t, 0]], x[tris[t, 1]], x[tris[t, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        da, db = ((a - p0) * n).sum(1), ((b - p0) * n).sum(1)
        w = da * db < 0
        a, b, p0, p1, p2, n, da, db = (k[w] for k in (a, b, p0, p1, p2, n, da, db))
        q = a + (b - a) * (da / (da - db))[:, None]
        c = np.stack([(np.cross(v - u, q - u) * n).sum(1) for u, v in ((p0, p1), (p1, p2), (p2, p0))], 1)
        hit = (c >= 0).all(1) | (c <= 0).all(1)
        hits += int(hit.sum())
        crossed.append(t[w][hit])
    return np.unique(np.concatenate(crossed)) if which else hits
