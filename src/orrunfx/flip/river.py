# SPDX-License-Identifier: GPL-3.0-or-later
"""A river or flood as open water (docs/LIQUID.md "Rivers and floods"): the height map (flip/flood.py) as the source
the patches of full water read (flip/patches.py), where it asks for full water itself (falls, breaking water), the
ground it runs over, and how it is drawn."""

from __future__ import annotations

import math

import numpy as np

STEEP = 0.4  # the slope of the surface over which water falls or breaks: full water there
THICK = 1.5  # cells of full water a flow must be deep for it to be worth simulating
DEEP = 8  # cells of full water simulated under the surface of deep water


class River:
    """``flood`` as a source of water for ``Patches`` whose tiles are ``size`` wide (whole map cells)."""

    is_map, level, wave = True, None, 0.0

    def __init__(self, flood):
        self.flood = flood
        self.now = np.zeros((0, 0, 4), np.float32)  # the map as of the last ``read``

    corner = property(lambda self: tuple(float(v) for v in self.flood.first * self.flood.dx))
    cell = property(lambda self: self.flood.dx)
    shape = property(lambda self: self.flood.shape)

    def read(self) -> None:
        self.now = self.flood.read_map() if self.flood.nx else np.zeros((0, 0, 4), np.float32)

    def begin(self, bufs, time: float, deep: float) -> float:
        if self.flood.nx:
            bufs["map"], bufs["mapw"] = self.flood.bufs["map"], self.flood.bufs["mapw"]
        return self.flood.speed

    def base(self, dx: float) -> float:
        return DEEP * dx

    def lowest(self) -> float:
        b = self.flood.bed
        return float(np.nanmin(b)) - 1.0 if np.isfinite(b).any() else -math.inf

    def highest(self) -> float:
        wet = self.now[..., 3] > 0
        return float(np.max(self.now[..., 0][wet])) if wet.any() else self.lowest()

    def crest(self, lo, hi) -> float:
        a, b = (np.floor(np.asarray(v, np.float64) / self.cell).astype(np.int64) - self.flood.first for v in (lo, hi))
        a, b = np.maximum(a, 0), np.minimum(b + 1, self.shape)
        if (a >= b).any():
            return -math.inf
        m = self.now[a[0] : b[0], a[1] : b[1]]
        wet = m[..., 3] > 0.01
        return float(np.max(m[..., 0][wet])) if wet.any() else -math.inf

    # -- per tile ---------------------------------------------------------------------------------------------------
    def _of(self, field: np.ndarray, tiles: np.ndarray, size: float, fill: float) -> np.ndarray:
        """(m, k) the values of the map cells in each tile (``fill`` off the map)."""
        k = round(size / self.cell)
        g = np.arange(k)
        i = tiles[:, None] * k + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(1, -1, 2) - self.flood.first
        ok = ((i >= 0) & (i < self.shape)).all(-1)
        out = np.full(ok.shape, fill, np.float64)
        out[ok] = field[i[ok][:, 0], i[ok][:, 1]]
        return out

    def floors(self, tiles: np.ndarray, size: float, dx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per tile: just under its ground, what its water needs, and its highest water."""
        bed = self._of(np.where(np.isfinite(self.flood.bed), self.flood.bed, np.inf), tiles, size, np.inf).min(1)
        top = self._of(np.where(self.now[..., 3] > 0, self.now[..., 0], np.inf), tiles, size, np.inf).min(1)
        under = np.where(np.isfinite(bed), bed - 2 * dx, self.lowest())
        high = self._of(np.where(self.now[..., 3] > 0, self.now[..., 0], -np.inf), tiles, size, -np.inf).max(1)
        return under, np.where(np.isfinite(top), top - self.base(dx), under), np.maximum(high, under)

    def tops(self, centre: np.ndarray, size: float) -> np.ndarray:
        t = np.floor(centre / size).astype(np.int64)
        wet = np.where(self.now[..., 3] > 0, self.now[..., 0], -np.inf)
        z = np.max([self._of(wet, t + (i, j), size, -np.inf).max(1) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
        return np.where(np.isfinite(z), z, self.lowest())

    def volume(self, tiles: np.ndarray, floor: np.ndarray, size: float) -> np.ndarray:
        d = self._of(self.now[..., 3], tiles, size, 0.0)
        z = self._of(self.now[..., 0], tiles, size, -np.inf)
        return np.minimum(d, np.maximum(z - floor[:, None], 0.0)).mean(1) * size * size

    def kept_out(self, size: float) -> np.ndarray:
        """(m, 2) the tiles that springs and drains are in."""
        out = [np.zeros((0, 2), np.int64)]
        for q in self.flood.inlets:
            a = np.floor((np.array([q.x, q.y]) - q.radius) / size).astype(np.int64)
            b = np.floor((np.array([q.x, q.y]) + q.radius) / size).astype(np.int64) + 1
            out.append(np.stack(np.meshgrid(*(np.arange(i, j) for i, j in zip(a, b, strict=True)), indexing="ij"), -1).reshape(-1, 2))
        return np.concatenate(out)

    def rough_water(self, size: float, dx: float) -> np.ndarray:
        """(m, 2) the tiles where the water falls or breaks, the steepest first, with those it lands in."""
        z, u, v, d = (self.now[..., k] for k in range(4))
        if min(self.shape) < 2:
            return np.zeros((0, 2), np.int64)
        wet = d > THICK * dx
        steep, drop = np.zeros(self.shape), np.zeros(self.shape)
        for a in (0, 1):
            s = np.abs(np.diff(z, axis=a))
            # over a brink the lower side may be a thin sheet: one deep side is enough, the other only has to be wet
            both = np.where(np.logical_or(*_pairs(wet, a)) & np.logical_and(*_pairs(d > 1e-3, a)), s, 0.0)
            for k in (0, 1):
                at = tuple(slice(k, k - 1 or None) if q == a else slice(None) for q in (0, 1))
                np.maximum(steep[at], both / self.cell, out=steep[at])
                np.maximum(drop[at], both, out=drop[at])
        i = np.argwhere(steep > STEEP)
        if not len(i):
            return np.zeros((0, 2), np.int64)
        k = round(size / self.cell)
        t = np.floor_divide(i + self.flood.first, k)
        far = np.hypot(u, v)[i[:, 0], i[:, 1]] * np.sqrt(2.0 * drop[i[:, 0], i[:, 1]] / 9.81)
        r = np.minimum(1 + np.ceil(far / size), 4).astype(np.int64)
        hard = steep[i[:, 0], i[:, 1]]
        out = [np.column_stack([t[m] + (a, b), hard[m]]) for n in np.unique(r) for m in [r == n]
               for a in range(-n, n + 1) for b in range(-n, n + 1)]
        q = np.concatenate(out)
        q = q[np.lexsort((q[:, 1], q[:, 0], -q[:, 2]))]
        _, one = np.unique(q[:, :2], axis=0, return_index=True)
        return q[np.sort(one), :2].astype(np.int64)

    # -- at places --------------------------------------------------------------------------------------------------
    def _filled(self) -> tuple[np.ndarray, np.ndarray]:
        """The surface carried on into the dry cells beside the water (under their ground), and which cells to draw."""
        from scipy.ndimage import binary_dilation, uniform_filter

        z, wet = self.now[..., 0].astype(np.float64), self.now[..., 3] > 1e-3
        near = drawn = wet
        for k in range(3):
            w = uniform_filter(near.astype(np.float64), 3, mode="constant")
            s = uniform_filter(np.where(near, z, 0.0), 3, mode="constant")
            more = binary_dilation(near, np.ones((3, 3))) & ~near
            z = np.where(more, np.minimum(s / np.maximum(w, 1e-9), self.flood.bed - 0.02 * self.cell), z)
            z = np.where(np.isfinite(z), z, s / np.maximum(w, 1e-9))
            near = near | more
            drawn = near if k == 1 else drawn  # (the third ring only keeps the last drawn cells level)
        return z, drawn

    def look(self, time: float = 0.0):
        """surface(xy): the drawn surface's height."""
        z, _ = self._filled()
        return lambda xy: self._at(z, xy)

    seen = look  # (flip/patches.py Sea.seen)

    def _at(self, field: np.ndarray, xy: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        if not self.flood.nx:
            return np.full(len(xy), -np.inf)
        return map_coordinates(field.astype(np.float64), (np.asarray(xy, np.float64) / self.cell - self.flood.first - 0.5).T,
                               order=1, mode="nearest")

    def height(self, xy: np.ndarray, time: float = 0.0) -> np.ndarray:
        """The water's surface (-inf where there is none)."""
        i = np.floor(np.asarray(xy, np.float64) / self.cell).astype(np.int64) - self.flood.first
        out, ok = np.full(len(xy), -np.inf), ((i >= 0) & (i < self.shape)).all(1)
        m = self.now[i[ok, 0], i[ok, 1]] if self.flood.nx else np.zeros((0, 4))
        out[ok] = np.where(m[:, 3] > 1e-3, m[:, 0], -np.inf)
        return out

    def drawn(self):
        """draw(xy): whether there is water to draw (a cell past its edge, where its ground hides it)."""
        near = self._filled()[1].astype(np.float64)
        return lambda xy: self._at(near, xy) > 0.5

    def wet(self, xy: np.ndarray) -> np.ndarray:
        return self._at(self.now[..., 3], xy) > 1e-3 if self.flood.nx else np.zeros(len(xy), bool)

    def current(self, xy: np.ndarray) -> np.ndarray:
        """(m, 3) how the water moves there."""
        out = np.zeros((len(xy), 3))
        if self.flood.nx:
            out[:, 0], out[:, 1] = self._at(self.now[..., 1], xy), self._at(self.now[..., 2], xy)
        return out


def _pairs(a: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    return (a[:-1], a[1:]) if axis == 0 else (a[:, :-1], a[:, 1:])


# -- the ground ------------------------------------------------------------------------------------------------------
def ground_height(sdf, x: np.ndarray, y: np.ndarray, lo: float, hi: float, cell: float) -> np.ndarray:
    """The ground's height at (x, y): from ``lo`` up, the top of the first solid met, so a bridge is passed under.
    ``sdf(points)``: distance to the solids; nan where there is none up to ``hi``."""
    n = len(x)
    z, out = np.full(n, lo), np.full(n, np.nan)
    inside, gone = np.zeros(n, bool), np.zeros(n)  # (gone: the last step up)
    live = np.arange(n)
    least = 0.05 * cell
    for _ in range(20_000):
        if not len(live):
            break
        d = sdf(np.column_stack([x[live], y[live], z[live]]))
        was = inside[live]
        done = was & (d > 0.0)
        if done.any():  # out of its top: halve back to it
            i = live[done]
            a, b = z[i] - gone[i], z[i].copy()
            for _ in range(20):
                m = 0.5 * (a + b)
                up = sdf(np.column_stack([x[i], y[i], m])) > 0.0
                a, b = np.where(up, a, m), np.where(up, m, b)
            out[i] = 0.5 * (a + b)
        inside[live] = was | (d <= 0.0)
        live, d = live[~done], d[~done]
        step = np.maximum(0.9 * np.abs(d), least)
        gone[live] = step
        z[live] += step
        live = live[z[live] <= hi]
    return out
