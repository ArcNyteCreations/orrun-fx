# SPDX-License-Identifier: GPL-3.0-or-later
"""The top of a mesh at places on the map: what is straight below someone looking down."""

from __future__ import annotations

import numpy as np


def top(P, T, x, y, N=None, on_face: bool = False) -> tuple[np.ndarray, ...]:
    """Height (nan off the mesh) and normal at each (x, y). ``on_face``: the triangle there (-1: none) and its corners' shares
    instead of the normal."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z, n = np.full(len(x), np.nan), np.tile([0.0, 0.0, 1.0], (len(x), 1))
    face, share = np.full(len(x), -1, np.int64), np.zeros((len(x), 3))
    if not len(T) or not len(x):
        return (z, face, share) if on_face else (z, n)
    A, B, C = (P[T[:, k]] for k in range(3))
    lo, hi = np.minimum(np.minimum(A, B), C)[:, :2], np.maximum(np.maximum(A, B), C)[:, :2]
    # triangles by the cells of a grid they touch
    a, b = lo.min(0), hi.max(0)
    side = int(np.clip(np.sqrt(len(T)), 1, 512))
    size = np.maximum((b - a) / side, 1e-12)
    i0, i1 = (np.clip(((v - a) / size).astype(int), 0, side - 1) for v in (lo, hi))
    w = i1 - i0 + 1
    many = w[:, 0] * w[:, 1]
    t = np.repeat(np.arange(len(T)), many)
    k = np.arange(len(t)) - np.repeat(np.cumsum(many) - many, many)
    cell = (i0[t, 1] + k // w[t, 0]) * side + i0[t, 0] + k % w[t, 0]
    order = np.argsort(cell, kind="stable")
    t, start = t[order], np.searchsorted(cell[order], np.arange(side * side + 1))
    on = np.flatnonzero((x >= a[0]) & (x <= b[0]) & (y >= a[1]) & (y <= b[1]))
    q = np.clip(((np.stack([x[on], y[on]], 1) - a) / size).astype(int), 0, side - 1)
    c = q[:, 1] * side + q[:, 0]
    n_in = start[c + 1] - start[c]
    who = np.repeat(np.arange(len(on)), n_in)
    k = np.arange(len(who)) - np.repeat(np.cumsum(n_in) - n_in, n_in)
    tri = t[start[c][who] + k]
    px, py = x[on][who], y[on][who]
    p, e, f = A[tri], B[tri], C[tri]
    det = (e[:, 1] - f[:, 1]) * (p[:, 0] - f[:, 0]) + (f[:, 0] - e[:, 0]) * (p[:, 1] - f[:, 1])
    ok = np.abs(det) > 1e-18
    det = np.where(ok, det, 1.0)
    u = ((e[:, 1] - f[:, 1]) * (px - f[:, 0]) + (f[:, 0] - e[:, 0]) * (py - f[:, 1])) / det
    v = ((f[:, 1] - p[:, 1]) * (px - f[:, 0]) + (p[:, 0] - f[:, 0]) * (py - f[:, 1])) / det
    ok &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    h = u * p[:, 2] + v * e[:, 2] + (1 - u - v) * f[:, 2]
    who, tri, u, v, h = (r[ok] for r in (who, tri, u, v, h))
    order = np.lexsort((h, who))
    last = order[np.r_[np.diff(who[order]) != 0, True]] if len(order) else order  # the highest of each
    i = on[who[last]]
    z[i] = h[last]
    if on_face:
        face[i], share[i] = tri[last], np.stack([u[last], v[last], 1 - u[last] - v[last]], 1)
        return z, face, share
    if N is not None:
        m = u[last, None] * N[T[tri[last], 0]] + v[last, None] * N[T[tri[last], 1]] + (1 - u - v)[last, None] * N[T[tri[last], 2]]
    else:
        m = np.cross(B[tri[last]] - A[tri[last]], C[tri[last]] - A[tri[last]])
    m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-300)
    n[i] = np.where(m[:, 2:] < 0, -m, m)
    return z, n
