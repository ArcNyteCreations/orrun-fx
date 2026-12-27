# SPDX-License-Identifier: GPL-3.0-or-later
"""Loose stones at the foot of cliffs. What breaks off a wall gathers under it: a bank of broken stone that climbs the wall's
foot, the largest pieces farthest out. The bank is part of the ground, as the dirt round rocks is (``banks.py``): height and
materials as a function of place, added by ``ground.Sheet.raw``. The pieces are copies of the rock models, set down by
``ground.place_rocks``."""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from ..rocks import noise as N
from .cliffs import Cliffs, steepness
from .fmath import bilinear, smoothstep
from .noise import gradient

CHUNK = 64  # samples of the terrain a side that are worked out at once
KEPT = 256
SIZES = (1.7, 1.0, 0.6, 0.35, 0.21, 0.125)  # metres across the smallest loose pieces of each kind, under a cliff of 3 m blocks
SHARE = (0.06, 0.13, 0.25, 0.4, 0.5, 0.5)  # how many of the places each has are taken
SKIRT = 3.0  # x the bank's reach: how wide a wall's worn foot may be
GROW = 1.65  # x its smallest: its largest


class Stones:
    """The stones under the cliffs ``cl``; ``amount``: 1 as in nature, 0 none."""

    def __init__(self, cl: Cliffs, amount: float):
        self.cl, self.amount, self.seed = cl, float(amount), int(cl.t.seed) * 11 + 5
        self.wide = 1.6 * cl.small  # metres the bank reaches from the wall
        self.high = 0.2 * cl.small * min(self.amount, 2.0)
        self._lock, self._got = threading.Lock(), OrderedDict()

    def _chunk(self, i: int, j: int) -> np.ndarray:
        """How much of the bank lies on (CHUNK + 1)^2 samples of the terrain."""
        with self._lock:
            got = self._got.get((i, j))
        if got is not None:
            return got
        from scipy.ndimage import distance_transform_edt, gaussian_filter

        cl, c = self.cl, self.cl.read
        far = int(np.ceil((1.5 + SKIRT) * self.wide / c))
        pad = far + int(np.ceil(3 * cl.small / c)) + 8
        n = CHUNK + 1 + 2 * pad
        h, gx, gy, wall, rise = steepness(cl, i * CHUNK - pad, j * CHUNK - pad, n, n)
        face = (wall > 0.5) & (rise[0] > 0.5 * cl.small)  # steep, and well above the ground before it
        out = np.zeros((n, n))
        if face.any():
            # worn land steepens slowly toward a wall: the bank starts where the ground is no longer broken into blocks
            face |= (wall > 0.03) & (distance_transform_edt(~face) * c < SKIRT * self.wide)
            d, at = distance_transform_edt(~face, return_indices=True)
            up = h[at[0], at[1]] - h  # the nearest part of the wall stands over what lies at its foot, not over its top
            out = np.where(d * c < 1.5 * self.wide, (1 - smoothstep(0.35, 1.0, d * c / self.wide)) * smoothstep(0.0, 0.3 * cl.small, up), 0.0)
            out[face] = 0.6  # the bank runs in under the wall's lowest blocks
            out *= 1 - smoothstep(0.95, 1.3, np.hypot(gx, gy))  # nothing loose stays on the steepest rock
            out = gaussian_filter(out, 1.0, truncate=3.0) * (1 - smoothstep(0.5, 1.1, rise[0] / cl.small) * wall)
        out = out[pad:-pad, pad:-pad]
        with self._lock:
            self._got[i, j] = out
            if len(self._got) > KEPT:
                self._got.popitem(last=False)
        return out

    def bank(self, x, y) -> np.ndarray:
        """0..1 how much of the bank lies at points."""
        u, v = np.ravel(x) / self.cl.read, np.ravel(y) / self.cl.read
        i, j = np.floor(u / CHUNK).astype(np.int64), np.floor(v / CHUNK).astype(np.int64)
        out = np.zeros(len(u))
        pairs, which = np.unique(np.stack([i, j], 1), axis=0, return_inverse=True)
        which = which.ravel()
        for k, (a, b) in enumerate(pairs):
            on = which == k
            got = self._chunk(int(a), int(b))
            if got.any():
                out[on] = bilinear(got, np.clip(u[on] - a * CHUNK, 0, CHUNK - 1e-6), np.clip(v[on] - b * CHUNK, 0, CHUNK - 1e-6))
        return out.reshape(np.shape(x))

    def lay(self, x, y, c: float) -> tuple[np.ndarray, np.ndarray] | None:
        """(metres of broken stone added, 0..1 how much of the surface it is) at points, for cells of ``c``; None: no cliff near."""
        fade = self.cl.fade(c)
        if fade <= 0:
            return None
        bank = self.bank(x, y)
        if not (bank > 0).any():
            return None
        b, n = self._uneven(x, y, bank)
        return fade * self.high * b * (0.8 + 0.5 * n).clip(0.2), fade * smoothstep(0.06, 0.4, b)

    def _uneven(self, x, y, bank) -> tuple[np.ndarray, np.ndarray]:
        """The bank in cones and gaps along the wall, and the waves that make them."""
        w = self.wide
        n = gradient(x / (0.6 * w), y / (0.6 * w), self.seed, 3) + 0.5 * gradient(x / (0.2 * w), y / (0.2 * w), self.seed, 5)
        return np.clip(bank * (1.0 + 0.8 * n), 0, 1), n

    def thrown(self, box, least: float, most: float = np.inf) -> dict | None:
        """Loose pieces from ``least`` to ``most`` metres across in ``box`` (x0, y0, x1, y1): x, y, size, three turns (0..1) and
        a number each. Every size has its own lattice fixed in the world, so any box gives the same pieces."""
        parts = []
        for o in range(len(SIZES)):
            s = SIZES[o] * (self.cl.small / 3.0) ** 0.5
            if s * GROW < least or s >= most:
                continue
            p = 1.3 * s
            i, j = np.meshgrid(np.arange(np.floor(box[0] / p), np.ceil(box[2] / p)), np.arange(np.floor(box[1] / p), np.ceil(box[3] / p)))
            i, j = i.ravel().astype(np.int64), j.ravel().astype(np.int64)
            r = lambda k, i, j: N.unit3(i, j, np.full_like(i, 40 * o + k), self.seed).astype(np.float64)  # noqa: B023
            keep = r(3, i, j)
            on = keep < 0.8  # no spot has more
            i, j, keep = i[on], j[on], keep[on]
            x, y = (i + r(1, i, j)) * p, (j + r(2, i, j)) * p
            b = self._uneven(x, y, self.bank(x, y))[0]
            # the largest roll farthest: they lie at the bank's edge, the small ones up against the wall
            far = smoothstep(0.02, 0.15, b)
            lie = SHARE[o] * far * (1 - 0.7 * smoothstep(0.5, 0.95, b) if o < 3 else 1.0) * self.amount
            size = s * (1 + (GROW - 1) * r(4, i, j))
            on = (keep < np.minimum(lie, 0.8)) & (size >= least) & (size < most) & (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
            if on.any():
                i, j = i[on], j[on]
                parts.append((x[on], y[on], size[on], r(5, i, j), r(6, i, j), r(7, i, j), N.hash3(i, j, np.full_like(i, 40 * o + 8), self.seed).astype(np.int64)))
        if not parts:
            return None
        return dict(zip(("x", "y", "size", "a", "b", "c", "id"), map(np.concatenate, zip(*parts, strict=True)), strict=True))
