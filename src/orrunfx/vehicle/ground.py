# SPDX-License-Identifier: GPL-3.0-or-later
"""The ground under a vehicle: how high it is at a spot, seen from the wheel above it.

- :class:`Flat`: a level floor.
- :class:`Along`: the path itself: its height, slope and lean (a banked road drawn with a curve's tilt).
- :class:`Field`: any field model (a terrain tile, a street, a ramp). Heights are read once per small tile, looking down
  from the wheel, so a bridge can be driven over and under; the body is tested against the field itself.
"""

from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
NONE = -1.0e9  # no ground there
TILE = 24  # cells along a tile's side


class Flat:
    def __init__(self, z: float = 0.0):
        self.z = float(z)

    def height(self, p: np.ndarray) -> np.ndarray:
        """Height under points ``p`` (n, 3), each looked for from its own height down."""
        return np.full(len(p), self.z)

    def distance(self, p: np.ndarray) -> np.ndarray:
        return p[:, 2] - self.z

    def normal(self, p: np.ndarray) -> np.ndarray:
        return np.broadcast_to(UP, p.shape)


class Along:
    """The path as the ground, level to its sides but for its lean."""

    def __init__(self, path, step: float):
        n = int(np.clip(math.ceil(path.length / max(step, 1e-6)), 2, 200_000))
        m = np.linspace(0.0, path.length, n + 1)
        s = path.at(m)
        from scipy.spatial import KDTree

        from ..anim.curve_path import frames

        self.p, R = s.place, frames(s)
        self.n = R[:, :, 2] / np.maximum(R[:, 2, 2], 0.05)[:, None]  # z falls by n.xy per metre
        self.tree = KDTree(self.p[:, :2])

    def height(self, p: np.ndarray) -> np.ndarray:
        # (of the few nearest spots the one nearest in height: a path may cross over itself)
        d, k = self.tree.query(p[:, :2], min(4, len(self.p)))
        near = np.argmin(d + 0.5 * np.abs(self.p[k, 2] - p[:, 2:3]), axis=1)
        i = k[np.arange(len(p)), near]
        off = p[:, :2] - self.p[i, :2]
        return self.p[i, 2] - (off * self.n[i, :2]).sum(1)

    def distance(self, p: np.ndarray) -> np.ndarray:
        return p[:, 2] - self.height(p)

    def normal(self, p: np.ndarray) -> np.ndarray:
        return _slope(self, p, 0.05)


def _slope(g, p: np.ndarray, e: float) -> np.ndarray:
    dx, dy = np.array([e, 0, 0]), np.array([0, e, 0])
    h = g.height(np.vstack([p + dx, p - dx, p + dy, p - dy])).reshape(4, -1)
    n = np.stack([(h[1] - h[0]) / (2 * e), (h[3] - h[2]) / (2 * e), np.ones(len(p))], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


class Field:
    """A field model as the ground, over a floor at ``z`` (None: nothing below it)."""

    def __init__(self, f, cell: float, z: float | None = None):
        self.f = f
        self.cell = float(cell)
        self.floor = NONE if z is None else float(z)
        lo, hi = f.bounds()
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.tiles: dict[tuple[int, int, int], np.ndarray] = {}
        self.level = 12.0 * self.cell  # a tile is read from this far apart levels

    def _tile(self, key: tuple[int, int, int]) -> np.ndarray:
        got = self.tiles.get(key)
        if got is None:
            got = self.tiles[key] = self._read(key)
        return got

    def _read(self, key: tuple[int, int, int]) -> np.ndarray:
        c = self.cell
        k = np.arange(TILE + 1)
        x, y = np.meshgrid((key[0] * TILE + k) * c, (key[1] * TILE + k) * c, indexing="ij")
        top = min((key[2] + 1) * self.level, self.hi[2] + c) if np.isfinite(self.hi[2]) else (key[2] + 1) * self.level
        out = np.full(x.size, self.floor)
        p = np.stack([x.ravel(), y.ravel(), np.full(x.size, top)], 1)
        on = np.flatnonzero(np.all((p[:, :2] >= self.lo[:2] - 1e-9) & (p[:, :2] <= self.hi[:2] + 1e-9), axis=1))
        bottom = max(self.floor, self.lo[2] - c) if np.isfinite(self.lo[2]) else max(self.floor, top - 400.0 * self.level)
        near = 0.02 * c
        for _ in range(400):
            if not len(on):
                break
            d = self.f.distance(p[on])
            hit = d < near
            out[on[hit]] = p[on[hit], 2] - d[hit]
            on, d = on[~hit], d[~hit]
            p[on, 2] -= np.maximum(0.8 * d, near)
            on = on[p[on, 2] > bottom]
        return np.maximum(out, self.floor).reshape(x.shape)

    def height(self, p: np.ndarray) -> np.ndarray:
        u = p[:, :2] / self.cell
        i = np.floor(u).astype(np.int64)
        t = u - i
        key = np.column_stack([i // TILE, np.floor(p[:, 2] / self.level).astype(np.int64)])
        j = i % TILE
        out = np.empty(len(p))
        for q in {(int(r[0]), int(r[1]), int(r[2])) for r in key}:
            m = np.all(key == q, axis=1)
            h = self._tile(q)
            a, b, s, r = j[m, 0], j[m, 1], t[m, 0], t[m, 1]
            v = np.stack([h[a, b], h[a + 1, b], h[a, b + 1], h[a + 1, b + 1]])
            w = np.stack([(1 - s) * (1 - r), s * (1 - r), (1 - s) * r, s * r])
            edge = (v == NONE).any(0)
            out[m] = np.where(edge, v[np.argmax(w, 0), np.arange(v.shape[1])], (np.where(v == NONE, 0.0, v) * w).sum(0))
        return out

    def distance(self, p: np.ndarray) -> np.ndarray:
        return np.minimum(self.f.distance(p), p[:, 2] - self.floor)

    def normal(self, p: np.ndarray) -> np.ndarray:
        n = self.f.gradient(p)
        return np.where((p[:, 2] - self.floor < self.f.distance(p))[:, None], UP, n)
