# SPDX-License-Identifier: GPL-3.0-or-later
"""From the simulated tissue back to the character's own skin.

The skin is bound to the tissue pieces it lies in and moves with them, so at rest it is the imported mesh to the bit.
``Relax`` then smooths how the skin moved, only where a fold squeezed it, and keeps the skin's own detail."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


class Bind:
    """Points tied to the tissue piece they lie in, or the nearest one."""

    def __init__(self, points, x, tet, k: int = 60, reach: float = 1.2):
        """``reach``: how far outside its piece a point may lie (in piece sizes) and still count as covered."""
        points, x = np.asarray(points, float), np.asarray(x, float)
        self.rest, k = points, min(k, len(tet))
        near = cKDTree(x[tet].mean(1)).query(points, k)[1].reshape(len(points), k)
        a = x[tet]
        inv = np.linalg.inv(np.stack([a[:, j] - a[:, 0] for j in (1, 2, 3)], 2))
        best, of, w = np.full(len(points), -np.inf), np.zeros(len(points), int), np.zeros((len(points), 4))
        for t in near.T:
            u = np.einsum("nij,nj->ni", inv[t], points - a[t, 0])
            u = np.c_[1 - u.sum(1), u]
            better = u.min(1) > best
            best[better], of[better], w[better] = u.min(1)[better], t[better], u[better]
        self.covered = best > -reach
        self.nodes, self.w, self.x = np.asarray(tet)[of], w, x

    def __call__(self, x):
        """Where the points are when the tissue nodes are at ``x``; points the tissue does not cover stay."""
        moved = np.einsum("nk,nkd->nd", self.w, np.asarray(x, float)[self.nodes] - self.x[self.nodes])
        return self.rest + moved * self.covered[:, None]


class Relax:
    """Smooths a moved skin where it is squeezed, keeping its own detail (offsets from the smoothed rest skin)."""

    def __init__(self, rest, faces, reach: float = 0.02, low: float = 0.02, high: float = 0.15):
        """``reach`` [m]: how far the smoothing looks. ``low``, ``high``: how far a point may stick out of the smoothed skin,
        as a share of ``reach``, before it is smoothed a little, and fully."""
        rest = np.asarray(rest, float)
        _, first, self.weld = np.unique(np.round(rest, 6), axis=0, return_index=True, return_inverse=True)
        self.weld = self.weld.ravel()
        self.rest, self.first = rest[first], first
        f = self.weld[np.asarray(faces)]
        self.f = f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        n = len(self.rest)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        ln = np.linalg.norm(self.rest[e[:, 0]] - self.rest[e[:, 1]], axis=1)
        A = sp.coo_matrix((1 / np.maximum(np.r_[ln, ln], 1e-4), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        size = np.asarray(A.sum(1)).ravel()
        self.S = sp.diags(0.5 / np.maximum(size, 1e-12)) @ A + sp.diags(np.where(size > 0, 0.5, 1.0))
        self.steps = int(np.clip(2 * (reach / float(np.median(ln))) ** 2, 4, 200))
        self.low, self.high = low * reach, high * reach
        self.nb = np.asarray(A.argmax(1)).ravel()  # the neighbour that turns the frame
        smooth = self._smooth(self.rest)
        self.offset = np.einsum("nji,nj->ni", self._frame(smooth), self.rest - smooth)

    def _smooth(self, p, steps=None):
        for _ in range(self.steps if steps is None else steps):
            p = self.S @ p
        return p

    def _frame(self, p):
        """(n, 3, 3) turning frame of every point, columns: normal, along one edge, across."""
        f = self.f
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        t = p[self.nb] - p
        t -= (t * n).sum(1)[:, None] * n
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-20)[:, None]
        return np.stack([n, t, np.cross(n, t)], 2)

    def __call__(self, moved, amount: float = 1.0):
        """The moved skin with its squeezed folds smoothed; everywhere else it comes back untouched."""
        moved = np.asarray(moved, float)
        p = moved[self.first]
        s = self._smooth(p)
        shift = s + np.einsum("nij,nj->ni", self._frame(s), self.offset) - p
        w = np.clip((np.linalg.norm(shift, axis=1) - self.low) / (self.high - self.low), 0, 1)
        if not (w > 0).any() or amount <= 0:
            return moved
        w = self._smooth(w, self.steps // 4 + 1)  # the ground round a fold takes part, so the smoothing has no edge
        w = amount * np.minimum(2 * w, 1)
        return moved + ((w * w * (3 - 2 * w))[:, None] * shift)[self.weld]
