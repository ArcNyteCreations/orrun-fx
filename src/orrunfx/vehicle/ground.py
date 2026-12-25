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
TILE = 8  # cells along a tile's side
WIDE = 4  # cells between the spots read first


class Flat:
    def __init__(self, z: float = 0.0):
        self.z = float(z)

    def height(self, p: np.ndarray, eye: np.ndarray | None = None) -> np.ndarray:
        """Height under points ``p`` (n, 3), each looked for from its own height down, or from ``eye`` (n,)."""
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
        self.tree = KDTree(self.p)
        self.closed, self.near = path.closed, np.arange(-10, 11)

    def height(self, p: np.ndarray, eye: np.ndarray | None = None) -> np.ndarray:
        # the nearest spot in space tells which part of a path that crosses itself it is on; there, the one right under it
        _, i = self.tree.query(p)
        k = i[:, None] + self.near
        k = k % len(self.p) if self.closed else np.clip(k, 0, len(self.p) - 1)
        i = k[np.arange(len(p)), np.argmin(((self.p[k, :2] - p[:, None, :2]) ** 2).sum(-1), axis=1)]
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
        self.level = 12.0 * self.cell  # a tile is read from this far apart levels
        self.where: dict[tuple[int, int, int], int] = {}  # (tile, tile, level) -> its place in ``tiles``
        self.tiles = np.zeros((64, TILE + 1, TILE + 1))
        self.used = 0

    # -- reading -----------------------------------------------------------------------------------------------
    def fetch(self, xy: np.ndarray, high: float) -> None:
        """Reads the ground under points (n, 2) ahead of time, all at once and so much quicker, looking down from ``high``."""
        t = np.unique(np.floor(xy / (self.cell * TILE)).astype(np.int64), axis=0)
        top = int(math.floor(high / self.level))
        t = np.array([q for q in t if not any((int(q[0]), int(q[1]), top - k) in self.where for k in range(12))], np.int64).reshape(-1, 2)
        if len(t):
            self._add(np.column_stack([t, np.full(len(t), top)]))

    def _add(self, keys: np.ndarray) -> None:
        got = self._read(keys)
        while self.used + len(got) > len(self.tiles):
            self.tiles = np.concatenate([self.tiles, np.zeros_like(self.tiles)])
        self.tiles[self.used : self.used + len(got)] = got
        for n, (k, h) in enumerate(zip(keys.tolist(), got, strict=True)):
            self.where[k[0], k[1], k[2]] = self.used + n
            lev = k[2] - 1  # seen from any lower level that is still above all of it, it is the same
            while (lev + 1) * self.level > h.max() + self.cell and lev > k[2] - 12:
                self.where.setdefault((k[0], k[1], lev), self.used + n)
                lev -= 1
        self.used += len(got)

    def _read(self, keys: np.ndarray) -> np.ndarray:
        """The tiles' heights. Spots a few cells apart are looked for from above; the rest are found from the surface between
        those, unless something stands on it there (then that tile is looked at from above everywhere)."""
        c = self.cell
        k = np.arange(TILE + 1)
        ij = np.stack(np.meshgrid(k, k, indexing="ij"), -1)  # (w, w, 2)
        base = keys[:, None, None, :2] * TILE
        top = np.minimum((keys[:, 2] + 1) * self.level, self.hi[2] + c)

        def xy(at):  # (tiles, .., 2) m of corners ``at`` of every tile
            return (base + at) * c

        def down(which, at):
            p = xy(at)[which]
            return self._down(p.reshape(-1, 2), np.repeat(top[which], at.shape[0] * at.shape[1])).reshape(p.shape[:3])

        every = np.ones(len(keys), bool)
        few = down(every, ij[::WIDE, ::WIDE])
        t = k / WIDE
        a = np.minimum(t.astype(int), few.shape[1] - 2)
        r = t - a
        rows = few[:, a] * (1 - r)[None, :, None] + few[:, a + 1] * r[None, :, None]
        out = rows[:, :, a] * (1 - r) + rows[:, :, a + 1] * r
        good = few.min((1, 2)) > max(self.floor, NONE) + c
        if good.any():
            gx, gy = np.gradient(out, c, axis=(1, 2))
            steep = np.sqrt(1.0 + gx * gx + gy * gy)
            up = 0.7 * WIDE * c
            mid = (slice(None), slice(WIDE // 2, None, WIDE), slice(WIDE // 2, None, WIDE))
            p = np.concatenate([xy(ij), (out + 0.0)[..., None]], -1)
            q = p[mid][good]
            d = self.f.distance((q + [0.0, 0.0, up]).reshape(-1, 3)).reshape(q.shape[:3]) * steep[mid][good]
            good[np.flatnonzero(good)[(d < 0.5 * up).any((1, 2))]] = False
            on = np.stack(np.nonzero(good[:, None, None] & np.ones(out.shape, bool)))
            for _ in range(5):
                if not on.shape[1]:
                    break
                w = tuple(on)
                d = self.f.distance(np.concatenate([p[w][:, :2], out[w][:, None]], 1))
                out[w] -= d * np.minimum(steep[w], 1.5)
                on = on[:, np.abs(d) > 0.03 * c]
            good[np.unique(on[0])] = False
            good &= np.abs(out - p[..., 2]).max((1, 2)) < up
        if not good.all():
            out[~good] = down(~good, ij)
        return out

    def _down(self, xy: np.ndarray, top: np.ndarray) -> np.ndarray:
        """Heights at points (n, 2), looking down from ``top`` (n,)."""
        c = self.cell
        out = np.full(len(xy), self.floor)
        p = np.column_stack([xy, top])
        on = np.flatnonzero(np.all((p[:, :2] >= self.lo[:2] - 1e-9) & (p[:, :2] <= self.hi[:2] + 1e-9), axis=1))
        bottom = max(self.floor, self.lo[2] - c) if np.isfinite(self.lo[2]) else max(self.floor, float(top.min()) - 400.0 * self.level)
        near = 0.02 * c
        was = np.full(len(xy), np.inf)  # each one's last distance and step: how quickly it nears a slope
        went = np.ones(len(xy))
        for _ in range(400):
            if not len(on):
                break
            d = self.f.distance(p[on])
            hit = d < near
            out[on[hit]] = p[on[hit], 2] - d[hit]
            on, d = on[~hit], d[~hit]
            rate = np.clip((was[on] - d) / went[on], 0.5, 1.0)
            step = np.maximum(np.where((d < 4.0 * c) & np.isfinite(was[on]), 0.99 * d / rate, 0.8 * d), near)
            was[on], went[on] = d, step
            p[on, 2] -= step
            on = on[p[on, 2] > bottom]
        return np.maximum(out, self.floor)

    # -- asking ------------------------------------------------------------------------------------------------
    def height(self, p: np.ndarray, eye: np.ndarray | None = None) -> np.ndarray:
        u = p[:, :2] / self.cell
        i = np.floor(u).astype(np.int64)
        s, r = (u - i).T
        key = np.column_stack([i // TILE, np.floor((p[:, 2] if eye is None else eye) / self.level).astype(np.int64)])
        lo = key.min(0)
        n = key.max(0) - lo + 1
        one = ((key[:, 0] - lo[0]) * n[1] + key[:, 1] - lo[1]) * n[2] + key[:, 2] - lo[2]
        _, first, back = np.unique(one, return_index=True, return_inverse=True)
        keys = [tuple(k) for k in key[first].tolist()]
        new = [k for k in keys if k not in self.where]
        if new:
            self._add(np.array(new, np.int64))
        at = np.array([self.where[k] for k in keys])[back]
        a, b = (i % TILE).T
        h = self.tiles
        v = np.stack([h[at, a, b], h[at, a + 1, b], h[at, a, b + 1], h[at, a + 1, b + 1]])
        w = np.stack([(1 - s) * (1 - r), s * (1 - r), (1 - s) * r, s * r])
        edge = (v == NONE).any(0)
        return np.where(edge, v[np.argmax(w, 0), np.arange(v.shape[1])], (np.where(v == NONE, 0.0, v) * w).sum(0))

    def distance(self, p: np.ndarray) -> np.ndarray:
        return np.minimum(self.f.distance(p), p[:, 2] - self.floor)

    def normal(self, p: np.ndarray) -> np.ndarray:
        n = self.f.gradient(p)
        return np.where((p[:, 2] - self.floor < self.f.distance(p))[:, None], UP, n)
