# SPDX-License-Identifier: GPL-3.0-or-later
"""The Smooth groom brush: evens out grown fibre shapes under a stroke.

Smooth works after growth, on the shapes, not on the groom field: every fibre under the brush bends its
segment directions toward the mean of its neighbours' (each neighbour's turned by the rotation that takes
its skin normal to this fibre's, so a curved scalp does not read as a difference), weighted by the brush
falloff and strength. Each segment keeps its own length, so a smoothed fibre keeps its length exactly, and
the points are pushed back out of the skin. Fibres outside every smooth stroke come back unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

NEIGHBOURS = 9  # the fibre itself and its 8 nearest roots


def _turn(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """v (..., m, 3) turned by the smallest rotation taking unit a (..., 3) to unit b (..., 3)."""
    ax = np.cross(a, b)
    c = np.sum(a * b, axis=-1)
    k = 1.0 / np.maximum(1.0 + c, 1e-6)
    ax_, c_, k_ = ax[..., None, :], c[..., None, None], k[..., None, None]
    return v * c_ + np.cross(np.broadcast_to(ax_, v.shape), v) + ax_ * (np.sum(ax_ * v, -1, keepdims=True) * k_)


def smooth_paths(P: np.ndarray, positions: np.ndarray, normals: np.ndarray, strokes, surface=None,
                 gap=None) -> tuple[np.ndarray, np.ndarray]:
    """Grown paths P (S, n, 3) after the smooth strokes, in order: (new paths, touched mask (S,)).
    P is never changed in place. surface + gap (per point, n - 1 values): push points back out of the skin."""
    from .field import _closest_on_polylines, wendland

    S = len(P)
    touched = np.zeros(S, dtype=bool)
    strokes = [s for s in strokes if s.brush == "smooth" and s.strength > 0]
    if not strokes or S < 2:
        return P, touched
    nrm = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(positions)
    out = P.copy()
    seg_len = np.linalg.norm(np.diff(P, axis=1), axis=2)  # (S, n-1): kept exactly
    for s in strokes:
        sel = s.near(positions)
        if not len(sel):
            continue
        pts = np.asarray(s.points, np.float64)
        d, _, _ = _closest_on_polylines(positions[sel], pts[:-1], pts[1:])
        w = wendland(d / s.radius) * min(float(s.strength), 1.0)
        sel, w = sel[w > 1e-6], w[w > 1e-6]
        if not len(sel):
            continue
        k = min(NEIGHBOURS, S)
        dist, nb = tree.query(positions[sel], k=k, workers=1 if len(sel) < 20_000 else -1)
        D = np.diff(out, axis=1)
        D = D / np.maximum(np.linalg.norm(D, axis=2, keepdims=True), 1e-12)  # unit segment directions
        h = np.maximum(dist[:, -1:], 1e-9)  # neighbours fade out with distance (the farthest counts little)
        wn = np.exp(-((dist / h) ** 2) * 2.0)  # (m, k)
        turned = _turn(D[nb], nrm[nb], np.broadcast_to(nrm[sel][:, None, :], nb.shape + (3,)))
        mean = np.einsum("mk,mkjc->mjc", wn, turned) / wn.sum(1)[:, None, None]
        mean /= np.maximum(np.linalg.norm(mean, axis=2, keepdims=True), 1e-12)
        nd = D[sel] + w[:, None, None] * (mean - D[sel])
        nd /= np.maximum(np.linalg.norm(nd, axis=2, keepdims=True), 1e-12)
        out[sel, 1:] = out[sel, :1] + np.cumsum(nd * seg_len[sel][..., None], axis=1)
        touched[sel] = True
    if surface is not None and gap is not None and touched.any():
        from .grow import push_out

        t = np.flatnonzero(touched)
        flat = out[t, 1:].reshape(-1, 3)
        flat, _ = push_out(flat, surface, np.tile(np.asarray(gap, np.float64), len(t)))
        out[t, 1:] = flat.reshape(len(t), -1, 3)
    return out, touched
