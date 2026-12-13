# SPDX-License-Identifier: GPL-3.0-or-later
"""The Smooth groom brush: evens out grown fibre shapes under a stroke.

Smooth works after growth, on the shapes, not on the groom field: every fibre under the brush bends its
segment directions toward the mean of its neighbours' (each neighbour's turned by the rotation that takes
its skin normal to this fibre's, so a curved scalp does not read as a difference), weighted by the brush
falloff and strength (its sign is ignored). Smoothing applies after growth, so it also evens out comb and part
strokes drawn after it. Each segment keeps its own length, so a smoothed fibre keeps its length exactly, and
the points are pushed back out of the skin. Fibres outside every smooth stroke come back unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

NEIGHBOURS = 9  # the fibre itself and its 8 nearest roots
CHUNK = 20_000  # fibres smoothed at once (memory: CHUNK x 9 x segments x 3 floats per temporary)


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
    strokes = [s for s in strokes if s.brush == "smooth" and s.strength != 0]  # smoothing has no "inverse"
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
        w = wendland(d / s.radius) * min(abs(float(s.strength)), 1.0)
        sel, w = sel[w > 1e-6], w[w > 1e-6]
        if not len(sel):
            continue
        k = min(NEIGHBOURS, S)
        dist, nb = tree.query(positions[sel], k=k, workers=1 if len(sel) < 20_000 else -1)
        src = out.copy() if len(sel) > CHUNK else out  # every chunk reads the shapes from before this stroke
        new = np.empty((len(sel), P.shape[1] - 1, 3))
        for a in range(0, len(sel), CHUNK):  # bounded memory: (chunk, 9, n-1, 3) at a time
            c, b = sel[a:a + CHUNK], slice(a, a + CHUNK)
            Dn = np.diff(src[nb[b]], axis=2)  # (m, k, n-1, 3): the neighbours' (and own) unit segment directions
            Dn /= np.maximum(np.linalg.norm(Dn, axis=3, keepdims=True), 1e-12)
            h = np.maximum(dist[b, -1:], 1e-9)  # neighbours fade out with distance (the farthest counts little)
            wn = np.exp(-((dist[b] / h) ** 2) * 2.0)  # (m, k)
            turned = _turn(Dn, nrm[nb[b]], np.broadcast_to(nrm[c][:, None, :], nb[b].shape + (3,)))
            mean = np.einsum("mk,mkjc->mjc", wn, turned) / wn.sum(1)[:, None, None]
            mean /= np.maximum(np.linalg.norm(mean, axis=2, keepdims=True), 1e-12)
            own = Dn[:, 0]  # the nearest root is the fibre itself
            nd = own + w[b, None, None] * (mean - own)
            nd /= np.maximum(np.linalg.norm(nd, axis=2, keepdims=True), 1e-12)
            new[b] = np.cumsum(nd * seg_len[c][..., None], axis=1)
        out[sel, 1:] = out[sel, :1] + new
        touched[sel] = True
    if surface is not None and gap is not None and touched.any():
        from .grow import push_out

        t = np.flatnonzero(touched)
        flat = out[t, 1:].reshape(-1, 3)
        flat, _ = push_out(flat, surface, np.tile(np.asarray(gap, np.float64), len(t)))
        out[t, 1:] = flat.reshape(len(t), -1, 3)
    return out, touched
