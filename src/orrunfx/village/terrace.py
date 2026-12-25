# SPDX-License-Identifier: Apache-2.0
"""A single building on uneven ground: it stands as high as the land under it reaches, on earth banked up to a level place. (A village
levels the land itself: layout.py.)"""

from __future__ import annotations

import math

import numpy as np

from . import parts as S
from .kit import Built, Kit

EDGE = 0.8  # metres of level ground round what stands there
STEEP = 0.62  # how steep banked earth lies


def terrace(b: Built, land, seed: int = 1, cell: float = 0.25, sheets: bool = False) -> tuple[float, Built | None]:
    """(how high the building has to stand, the bank of earth round it). ``land(x, y)``: the ground's height in the building's own frame.
    ``sheets``: what is one skin and not laid of pieces stands on the ground as well (a trunk, a tent, a heap of rock)."""
    box = b.boxes()
    low = box[box[:, 0, 2] < 0.3]
    if sheets:
        P = np.vstack([np.zeros((0, 3)), *(np.asarray(s.geo.P, float) for s in b.sheets)])
        at = np.unique(np.round(P[P[:, 2] < 0.3, :2] / cell), axis=0) * cell
        low = np.concatenate([low, np.stack([np.column_stack([at - 0.01, 0 * at[:, :1]]), np.column_stack([at + 0.01, 0 * at[:, :1]])], 1)])
    if not len(low):
        return 0.0, None
    a, c = low[:, 0, :2].min(0), low[:, 1, :2].max(0)

    def grid(more):
        n = np.ceil((c - a + 2 * more) / cell).astype(int) + 1
        x, y = a[0] - more + cell * np.arange(n[0]), a[1] - more + cell * np.arange(n[1])
        return x, y, np.asarray(land(np.repeat(x, n[1]), np.tile(y, n[0])), float).reshape(n)

    def apart(x, y):
        from scipy import ndimage as nd

        free = np.ones((len(x), len(y)), bool)
        i0, i1 = ((low[:, k, 0] - x[0]) / cell for k in (0, 1))
        j0, j1 = ((low[:, k, 1] - y[0]) / cell for k in (0, 1))
        for p, q, r, s in zip(np.floor(i0).astype(int), np.ceil(i1).astype(int), np.floor(j0).astype(int), np.ceil(j1).astype(int), strict=True):
            free[max(p, 0) : q + 1, max(r, 0) : s + 1] = False
        free = ~nd.binary_fill_holes(~free)
        return nd.distance_transform_edt(free) * cell

    x, y, z = grid(EDGE)
    lift = float(z[apart(x, y) <= EDGE].max())
    drop = lift - float(z.min())
    if drop < 0.02:
        return lift, None
    more = min(EDGE + 1.6 * drop / STEEP + 0.5, 30.0)
    x, y, z = grid(more)
    q = np.stack([*np.meshgrid(x, y, indexing="ij"), 0 * z], -1)
    rough = S.noise(q.reshape(-1, 3), 0.7, 3, seed % 97).reshape(z.shape)
    out = np.maximum(apart(x, y) - EDGE * (1 + 0.25 * rough), 0)
    h = -0.02 - STEEP * (np.hypot(out, 0.35) - 0.35)  # a round shoulder, then the slope
    under = z - lift
    q[..., 2] = np.maximum(h, under - 0.10) + 0.03 * rough * np.clip(out, 0, 1)
    T = S.grid_tris(len(x), len(y))
    flat = q.reshape(-1, 3)
    T = T[(h > under - 0.05).ravel()[T].any(1)]
    if not len(T):
        return lift, None
    k = Kit((seed, "terrace"), cell, False)
    k.part("terrace")
    k.sheet("street", flat, T, worn=np.clip(0.30 + 0.25 * rough.ravel(), 0, 1), wet=0 * flat[:, 0])
    return lift, k.built()


def turned(land, at, turn: float):
    """``land`` as a building at ``at``, turned by ``turn`` radians, sees it."""
    c, s = math.cos(turn), math.sin(turn)
    return lambda x, y: land(at[0] + c * x - s * y, at[1] + s * x + c * y)


__all__ = ["terrace", "turned"]
