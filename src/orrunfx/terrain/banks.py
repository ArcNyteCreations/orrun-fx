# SPDX-License-Identifier: GPL-3.0-or-later
"""Dirt round the foot of scattered rocks. Rain, wind and creeping soil pile earth and small stones up against a rock that has
lain for years, most on its uphill side, so the ground climbs it in an uneven lip and the rock looks grown in, not set down.
Here that lip is part of the ground: height and materials as a function of place, added by ``ground.Sheet.raw``."""

from __future__ import annotations

import hashlib

import numpy as np

from .fmath import bilinear, smoothstep
from .noise import gradient

GRID = 48  # samples across a rock's outline
ROOM = 0.7  # the outline's map reaches this much of the rock's width past it


class Outline:
    """How far spots lie from a rock where it meets the ground, in the rock's own size: below 0 under the rock."""

    def __init__(self, st, foot: float):
        from scipy.ndimage import distance_transform_edt

        lo, hi = (np.asarray(v, np.float64) for v in st.bounds())
        self.tall = float(hi[2] - foot)
        wide = float((hi - lo)[:2].max())
        self.step = wide * (1 + 2 * ROOM) / (GRID - 1)
        self.lo = 0.5 * (lo + hi)[:2] - 0.5 * self.step * (GRID - 1)
        g = np.arange(GRID) * self.step
        x, y = np.meshgrid(self.lo[0] + g, self.lo[1] + g)
        p = np.stack([x, y], -1).reshape(-1, 2)
        near = ((p >= lo[:2]) & (p <= hi[:2])).all(1)  # reading a store far from its bricks is slow
        under = np.zeros(len(p), bool)
        for z in foot + np.array([0.0, 0.06, 0.12]) * self.tall:
            under[near] |= np.asarray(st.distance(np.column_stack([p[near], np.full(near.sum(), z)]))) < 0
        under = under.reshape(GRID, GRID)
        self.any = bool(under.any())
        self.d = (distance_transform_edt(~under) - distance_transform_edt(under)) * self.step if self.any else np.zeros((GRID, GRID))

    def at(self, x, y) -> np.ndarray:
        u, v = (x - self.lo[0]) / self.step, (y - self.lo[1]) / self.step
        a, b = np.clip(u, 0, GRID - 1.001), np.clip(v, 0, GRID - 1.001)
        return bilinear(self.d, a, b) + np.hypot(u - a, v - b) * self.step


class Banks:
    """The lips of every placed rock. ``rocks``: per outline the (n, 3, 4) matrices; ``slope`` its ground's (dz/dx, dz/dy)."""

    def __init__(self, outlines: list[Outline], rocks: list[np.ndarray], slopes: list[np.ndarray], amount: float, seed: int):
        self.outlines, self.seed = outlines, seed
        which = [np.full(len(m), i) for i, m in enumerate(rocks) if outlines[i].any]
        self.which = np.concatenate(which) if which else np.zeros(0, np.int64)
        keep = [i for i in range(len(rocks)) if outlines[i].any]
        M = np.concatenate([rocks[i] for i in keep]) if keep else np.zeros((0, 3, 4))
        self.slope = np.concatenate([slopes[i] for i in keep]) if keep else np.zeros((0, 2))
        self.at = M[:, :2, 3]
        self.size = np.linalg.norm(M[:, :, 0], axis=1)
        self.back = np.linalg.inv(M[:, :2, :2]) if len(M) else np.zeros((0, 2, 2))  # the tilt is left out: the lip is soft
        tall = np.array([o.tall for o in outlines])[self.which] * self.size if len(M) else np.zeros(0)
        self.high = amount * 0.17 * np.minimum(tall, 1.5 * tall**0.5)  # a tower's lip is not as tall as a boulder's for its size
        self.wide = 0.05 * tall + 2.6 * self.high
        span = np.array([o.step * (GRID - 1) for o in outlines])[self.which] if len(M) else np.zeros(0)
        mid = np.array([o.lo + 0.5 * o.step * (GRID - 1) for o in outlines])[self.which] if len(M) else np.zeros((0, 2))
        self.mid = self.at + np.einsum("nij,nj->ni", M[:, :2, :2], mid)
        self.r = 0.5 * span * self.size + 1.6 * self.wide
        self.sort = hashlib.blake2b(b"".join(o.d.tobytes() for o in outlines), digest_size=12).digest()

    def near(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        """The rocks whose lips reach a box."""
        m, r = self.mid, self.r
        return np.flatnonzero((m[:, 0] + r > x0) & (m[:, 0] - r < x1) & (m[:, 1] + r > y0) & (m[:, 1] - r < y1))

    def key(self, x0: float, y0: float, x1: float, y1: float) -> bytes:
        """What the ground in a box depends on here."""
        on = self.near(x0, y0, x1, y1)
        if not len(on):
            return b""
        return self.sort + b"".join(v[on].tobytes() for v in (self.which, self.at, self.back, self.slope, self.high))

    def lift(self, X, Y, c: float) -> tuple[np.ndarray, np.ndarray] | None:
        """(metres of dirt, 0..1 how much of the surface is that dirt) on a lattice of cells ``c``; None: no rock near. Lips
        too narrow for the cell are left out, as every other fine thing is."""
        on = self.near(X[0, 0], Y[0, 0], X[0, -1], Y[-1, 0])
        fade = np.clip(self.wide[on] / (1.5 * c) - 1, 0, 1)
        on, fade = on[fade > 0], fade[fade > 0]
        if not len(on):
            return None
        up, soil = np.zeros(X.shape), np.zeros(X.shape)
        for i, f in zip(on, fade, strict=True):
            r, m = self.r[i], self.mid[i]
            a, b = np.searchsorted(X[0], (m[0] - r, m[0] + r))
            u, v = np.searchsorted(Y[:, 0], (m[1] - r, m[1] + r))
            if a >= b or u >= v:
                continue
            s = (slice(u, v), slice(a, b))
            z, m = self._round(i, f, X[s], Y[s])
            up[s], soil[s] = np.maximum(up[s], z), np.maximum(soil[s], m)
        return up, soil

    def lift_at(self, x, y, c: float) -> np.ndarray:
        """The metres of dirt at any points, as ``lift`` has them on a lattice of cells ``c``."""
        up = np.zeros(len(x))
        fade = np.clip(self.wide / (1.5 * c) - 1, 0, 1)
        on = np.flatnonzero(fade > 0)
        if len(on) and len(x):
            from scipy.spatial import KDTree

            for i, hit in zip(on, KDTree(np.stack([x, y], 1)).query_ball_point(self.mid[on][:, :2], self.r[on]), strict=True):
                if hit:
                    up[hit] = np.maximum(up[hit], self._round(i, fade[i], x[hit], y[hit])[0])
        return up

    def _round(self, i, f, x, y) -> tuple[np.ndarray, np.ndarray]:
        """The dirt one rock has round it and how much it covers, at points."""
        m = self.mid[i]
        dx, dy = x - self.at[i, 0], y - self.at[i, 1]
        B = self.back[i]
        d = self.outlines[self.which[i]].at(B[0, 0] * dx + B[0, 1] * dy, B[1, 0] * dx + B[1, 1] * dy) * self.size[i]
        w, high = self.wide[i], self.high[i]
        # uneven all the way round, and higher where the slope brings earth down
        n = gradient(x / (3.1 * w), y / (3.1 * w), self.seed, 941) + 0.5 * gradient(x / w, y / w, self.seed, 943)
        q = np.maximum(np.hypot(x - m[0], y - m[1]), 1e-6)
        hill = ((x - m[0]) * self.slope[i, 0] + (y - m[1]) * self.slope[i, 1]) / q
        much = np.clip(0.72 + 0.75 * n + 1.3 * hill, 0.12, 1.9)
        t = np.clip(d / (w * (0.55 + 0.45 * much)), 0, 1)
        return f * high * much * (1 - t) ** 2 * (1 + 0.6 * t), f * (1 - smoothstep(0.2, 1.1, d / w - 0.7 * n))
