# SPDX-License-Identifier: GPL-3.0-or-later
"""Static checks on a cloth state, shared by the unified solver's tests and the speed check
(experimental/unified-solver/speed.py)."""

from __future__ import annotations

import numpy as np


def crossings(x: np.ndarray, tris: np.ndarray, which: bool = False, sewn: np.ndarray | None = None):
    """Edges that pass through a triangle they do not share a corner with (static test on one state).
    ``which``: the crossed triangles instead of the count. ``sewn``: pairs of points stitched together, counted as one
    corner: shut to a hundredth of a millimetre, the two sides of a seam lie across each other there."""
    from scipy.spatial import KDTree

    x = np.asarray(x, np.float64)
    tris = np.asarray(tris, np.int64)
    one = np.arange(len(x))
    if sewn is not None and len(sewn):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        a, b = np.asarray(sewn, np.int64).T
        one = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(x), len(x))), directed=False)[1]
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    cen, mid = x[tris].mean(1), 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    reach = np.linalg.norm(x[tris] - cen[:, None], axis=2).max(1)
    half = 0.5 * np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    hits, crossed = 0, [np.zeros(0, np.int64)]
    # the few long ones apart: one spike must not make every edge look as far as the spike is long
    groups = lambda far: [k for k in (np.flatnonzero(~far), np.flatnonzero(far)) if len(k)]  # noqa: E731
    parts = [es[k : k + 256] for es in groups(half > 4 * np.median(half)) for k in range(0, len(es), 256)]
    trees = [(f, KDTree(cen[f]), reach[f].max()) for f in groups(reach > 4 * np.median(reach))]
    for part, (f, tree, far) in ((p, t) for p in parts for t in trees):
        near = tree.query_ball_point(mid[part], half[part] + far + 1e-9)
        i = part[np.repeat(np.arange(len(near)), [len(k) for k in near])]
        t = f[np.concatenate([np.asarray(k, np.int64) for k in near])]
        keep = ((one[tris[t]] != one[e[i, :1]]) & (one[tris[t]] != one[e[i, 1:]])).all(1)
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
