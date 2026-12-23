# SPDX-License-Identifier: GPL-3.0-or-later
"""Whitecaps on the drawn sea (docs/LIQUID.md "Whitecaps"): foam where the waves break.

Water breaks where its surface falls away harder than a share of gravity (Snyder and Kennedy 1983): the downward
acceleration of the summed waves is held against a threshold. What broke stays where it was and thins out over ``LIFE``
seconds. The threshold is the one that covers the share of the sea a wind of that speed does (Monahan and
O'Muircheartaigh 1980, W = 3.84e-6 U^3.41), read off the sea's own waves once.

Nothing is stored from frame to frame: the foam at a time is worked out from the waves of the ``SLOTS`` moments before
it, so any frame gives the same foam however it is reached.
"""

from __future__ import annotations

import math

import numpy as np

EVERY = 0.25  # s between the moments looked at
LIFE = 3.0  # s over which foam loses one standard deviation of the acceleration that made it
SLOTS = 32  # moments looked back at (8 s)
LACE = 7.0  # how much foam's own web adds to it or takes, in standard deviations, but
MORE = 1.0  # it adds no more than this (what is further under the threshold needs no look)
NEAR = 48.0  # m round the middle at the finest spacing; twice as coarse each time the distance doubles
GRAIN = 1.0 / 32.0  # m between the points of foam's own web within NEAR, four times that in the next ring, and twice as much in each after it
WIDEST = 1024  # points a side of the grids the waves are read on
MOST = 1_000_000  # fine cells drawn at most
OVER = 0.006  # m the foam lies on the water at its edge, and
THICK = 0.05  # how much thicker it is where it is thickest


def cover(wind: float) -> float:
    """The share of the sea a ``wind`` [m/s, 10 m up] covers with whitecaps (Monahan and O'Muircheartaigh 1980)."""
    return min(3.84e-6 * float(wind) ** 3.41, 1.0)


def _hash(i, j, seed: int) -> np.ndarray:
    h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _noise(x, y, seed: int) -> np.ndarray:
    """Smooth noise, 0 to 1, a lump a unit."""
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a, b, c, d = (_hash(i + p, j + q, seed) for p, q in ((0, 0), (1, 0), (0, 1), (1, 1)))
    return (a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v


class Whitecaps:
    """Foam on ``ocean`` (flip/ocean.py), ``amount`` times as much as its wind makes at sea."""

    def __init__(self, ocean, amount: float = 1.0):
        self.ocean, self.amount = ocean, float(amount)
        self.sigma = math.sqrt(sum(float((np.abs(p.h0 * p.w**2) ** 2).sum()) / 2.0 for p in ocean.patches))
        self._tables: dict = {}  # moment -> the downward acceleration's tables
        self._seen: dict = {}  # (grid, moment) -> its values there
        self.share = min(cover(ocean.wind) * self.amount, 0.95)
        self.limit = self._limit() if self.share > 0 and self.sigma > 0 else math.inf

    def _table(self, slot: int) -> list:
        t = self._tables.get(slot)
        if t is None:
            t = [p.field(p.modes(slot * EVERY) * p.w**2) for p in self.ocean.patches]
            self._tables[slot] = t
            while len(self._tables) > 2 * SLOTS:
                self._tables.pop(next(iter(self._tables)))
        return t

    def _falls(self, xy: np.ndarray, slot: int) -> np.ndarray:
        """Downward acceleration of the surface at ``xy`` at a moment, in standard deviations."""
        from scipy.ndimage import map_coordinates

        out = np.zeros(len(xy), np.float32)
        for p, a in zip(self.ocean.patches, self._table(slot), strict=True):
            out += map_coordinates(a, (xy * (p.n / p.size)).T % p.n, order=1, mode="grid-wrap")
        return out / self.sigma

    def score(self, xy: np.ndarray, time: float, key=None) -> np.ndarray:
        """How hard the water at ``xy`` broke lately: the hardest fall of the last moments, less what it lost since."""
        now = math.floor(time / EVERY)
        out = np.full(len(xy), -np.inf, np.float32)
        for slot in range(now - SLOTS + 1, now + 1):
            age = time - slot * EVERY
            a = self._seen.get((key, slot)) if key is not None else None
            if a is None:
                a = self._falls(xy, slot)
                if key is not None:
                    self._seen[key, slot] = a
            # (a moment comes in over EVERY, so nothing pops up from one frame to the next)
            np.maximum(out, a - age / LIFE - 3.0 * max(1.0 - age / EVERY, 0.0) ** 2, out=out)
        if key is not None:
            for k in [k for k in self._seen if k[0][1:] != key[1:] or k[0] == key and not now - SLOTS < k[1] <= now]:
                del self._seen[k]
        return out

    def lace(self, xy: np.ndarray) -> np.ndarray:
        """What makes the edge ragged and thin foam full of holes: long along the wind."""
        c, s = math.cos(self.ocean.angle), math.sin(self.ocean.angle)
        a, b = xy[:, 0] * c + xy[:, 1] * s, xy[:, 1] * c - xy[:, 0] * s
        a = a + 0.5 * _noise(a / 1.3, b / 1.3, 4)
        b = b + 0.35 * _noise(a / 0.9, b / 0.9, 5)
        # strands round holes, large and small, in streaks (rounded: triangles would cut a sharp ridge off)
        web = [(1.0 - (2.0 * _noise(a / p, b / q, k) - 1.0) ** 2) ** 4 for p, q, k in ((0.5, 0.3, 1), (0.2, 0.13, 2))]
        n = 0.24 * _noise(a / 3.5, b / 0.6, 3) + 0.42 * web[0] + 0.34 * web[1]
        return np.minimum(LACE * (n - 0.55), MORE).astype(np.float32)

    def _limit(self) -> float:
        rng = np.random.default_rng(12345)
        got = []
        for t in (1000.0, 1117.3, 1261.9, 1403.1):  # far from any shot's times
            xy = rng.uniform(-5e3, 5e3, (20_000, 2))
            got.append(self.score(xy, t) + self.lace(xy))
        self._tables.clear()
        return float(np.quantile(np.concatenate(got), 1.0 - self.share))

    def covered(self, xy: np.ndarray, time: float) -> np.ndarray:
        xy = np.asarray(xy, np.float64)
        return self.score(xy, time) + self.lace(xy) > self.limit

    def mesh(self, sheet, time: float, middle) -> tuple[np.ndarray, np.ndarray]:
        """(points, triangles) of the foam on ``sheet`` (flip/sheet.py), finest round ``middle`` (x, y)."""
        none = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
        if not math.isfinite(self.limit):
            return none
        # (a sea with tiny ripples is not drawn with foam as fine: each grid stays under WIDEST points a side)
        g = max(2.0 ** math.floor(math.log2(0.25 * self.ocean.shortest)), 2.0 ** math.ceil(math.log2(2.0 * NEAR / WIDEST)))
        lo, hi = np.array([sheet.x[0], sheet.y[0]]), np.array([sheet.x[-1], sheet.y[-1]])
        mid = np.round(np.asarray(middle, np.float64)[:2] / 16.0) * 16.0
        far = float(np.abs(np.stack([lo - mid, hi - mid])).max())
        found, level, inner = [], 0, 0.0
        while inner < far:
            step, outer = g * 2.0**level, NEAR * 2.0**level
            c, s = self._level(mid, step, inner, outer, lo, hi, time, level)
            found.append((step, c, s, 1.0 if level == 0 else 0.5))
            inner, level = outer, level + 1
        n = sum(len(c) * share**2 for _, c, _, share in found)
        fine = min(g / GRAIN, math.sqrt(MOST / max(n, 1)))
        pts = [self._cells(step, c, s, max(int(fine * share), 1)) for step, c, s, share in found if len(c)]
        if not pts:
            return none
        p = np.concatenate(pts)  # (x, y, how far over the threshold)
        z, on = _height(sheet, p[:, :2])
        ok = on.reshape(-1, 3).all(1).repeat(3)
        p, z = p[ok], z[ok]
        # froth: thicker where it broke harder, and lumpy
        thick = THICK * (1.0 - np.exp(-1.5 * p[:, 2])) * (0.35 + 0.65 * _noise(p[:, 0] / 0.11, p[:, 1] / 0.11, 6))
        p = np.column_stack([p[:, :2], z + OVER + thick]).astype(np.float32)
        if not len(p):
            return none
        key = np.round((p[:, :2].astype(np.float64) - lo) * 4096.0).astype(np.int64)  # (corners shared to 1/4 mm)
        _, one, idx = np.unique(key[:, 0] << 32 | key[:, 1] & 0xFFFFFFFF, return_index=True, return_inverse=True)
        return p[one], idx.reshape(-1, 3).astype(np.int32)

    def _level(self, mid, step, inner, outer, lo, hi, time, level):
        """The cells of ``step`` metres between two squares round ``mid`` that may hold foam, and the score at their
        corners."""
        n = round(outer / step)
        x = mid[0] + np.arange(-n, n + 1) * step
        y = mid[1] + np.arange(-n, n + 1) * step
        xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        s = self.score(xy, time, key=(level, float(mid[0]), float(mid[1]))).reshape(len(x), len(y)) - self.limit
        top = np.maximum(np.maximum(s[:-1, :-1], s[1:, :-1]), np.maximum(s[:-1, 1:], s[1:, 1:]))
        m = round(inner / step)
        top[n - m : n + m, n - m : n + m] = -np.inf
        cx, cy = x[:-1] + 0.5 * step, y[:-1] + 0.5 * step
        top[(cx < lo[0]) | (cx > hi[0])] = -np.inf
        top[:, (cy < lo[1]) | (cy > hi[1])] = -np.inf
        c = np.argwhere(top > -MORE)
        corners = np.stack([s[c[:, 0], c[:, 1]], s[c[:, 0] + 1, c[:, 1]], s[c[:, 0], c[:, 1] + 1], s[c[:, 0] + 1, c[:, 1] + 1]], 1)
        return np.column_stack([x[c[:, 0]], y[c[:, 1]]]), corners

    def _cells(self, step, at, s, fine) -> np.ndarray:
        """The foam in those cells: corners of triangles, three by three (x, y, how far over the threshold)."""
        t = np.linspace(0.0, 1.0, fine + 1)
        u, v = (q.ravel() for q in np.meshgrid(t, t, indexing="ij"))
        xy = at[:, None] + np.stack([u, v], 1) * step
        f = (s[:, :1] * (1 - u) * (1 - v) + s[:, 1:2] * u * (1 - v) + s[:, 2:3] * (1 - u) * v + s[:, 3:] * u * v)
        f = f + self.lace(xy.reshape(-1, 2)).reshape(f.shape)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(fine), np.arange(fine), indexing="ij"))
        a = i * (fine + 1) + j
        tri = np.concatenate([np.stack([a, a + fine + 1, a + fine + 2], 1), np.stack([a, a + fine + 2, a + 1], 1)])
        return _clip(np.concatenate([xy, f[..., None]], -1)[:, tri].reshape(-1, 3, 3), f[:, tri].reshape(-1, 3))


def _clip(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The part of the triangles ``p`` (m, 3, any) where ``f`` (at the corners, linear between) is over 0."""
    up = f > 0.0
    k = up.sum(1)
    out = [p[k == 3].reshape(-1, p.shape[2])]
    for count in (1, 2):
        q = np.nonzero(k == count)[0]
        if not len(q):
            continue
        odd = np.argmax(up[q] == (count == 1), 1)  # the corner on its own side
        o, a, b = ((odd + r) % 3 for r in (0, 1, 2))
        P, A, B = p[q, o], p[q, a], p[q, b]
        fo, fa, fb = f[q, o], f[q, a], f[q, b]
        ab = P + (A - P) * (fo / (fo - fa))[:, None]
        ac = P + (B - P) * (fo / (fo - fb))[:, None]
        if count == 1:
            out.append(np.stack([P, ab, ac], 1).reshape(-1, p.shape[2]))
        else:
            out += [np.stack(c, 1).reshape(-1, p.shape[2]) for c in ((ab, A, B), (ab, B, ac))]
    return np.concatenate(out)


def _height(sheet, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The drawn sheet's height at ``xy``, on its own triangles, and whether it is what shows there."""
    nx, ny = len(sheet.x), len(sheet.y)
    i = np.clip(np.searchsorted(sheet.x, xy[:, 0], "right") - 1, 0, nx - 2)
    j = np.clip(np.searchsorted(sheet.y, xy[:, 1], "right") - 1, 0, ny - 2)
    u = (xy[:, 0] - sheet.x[i]) / (sheet.x[i + 1] - sheet.x[i])
    v = (xy[:, 1] - sheet.y[j]) / (sheet.y[j + 1] - sheet.y[j])
    z = sheet.points[: nx * ny, 2].reshape(nx, ny)
    a, b, c, d = z[i, j], z[i + 1, j], z[i, j + 1], z[i + 1, j + 1]
    out = np.where(u >= v, a + (b - a) * u + (d - b) * v, a + (c - a) * v + (d - c) * u)
    inside = (u >= -1e-9) & (u <= 1 + 1e-9) & (v >= -1e-9) & (v <= 1 + 1e-9)
    return out, inside & sheet.shows[i, j]
