# SPDX-License-Identifier: GPL-3.0-or-later
"""What weather does to the ground (docs/WEATHER.md): rain wets it and stands in the hollows, snow lies on what the
flakes can reach, slides off steep slopes, drifts in behind obstacles and melts.

The ground is a height per column (the highest surface seen from above). Water and snow are kept as mass
[kg/m^2 = mm of water], so everything that lands is accounted for: on the ground, dried up, or run off.

- Reach: a column is sheltered when higher ground stands in the way of the falling direction (fall speed and wind),
  softened over a few directions (the exposure idea of Fearing 2000, "Computer modelling of fallen snow").
- Puddles: the hollows are found once by priority flood (Barnes et al. 2014); what the ground does not hold as a film
  runs down to its hollow, which fills with a level surface and spills over into the next one.
- Snow slides to lower neighbours past the angle of repose; wind moves part of what falls from exposed columns to
  sheltered ones; it melts by degree-days (Hock 2003), and rain on snow wets it.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

FILM = 0.4  # mm of water a surface holds before it runs off
FRESH_SNOW = 110.0  # kg/m^3 of snow just fallen
REPOSE = 48.0  # degrees fresh snow stands at
MELT = 4.0 / 86400.0 / 1.0  # mm of water per kelvin above freezing per second (4 mm per degree-day)
NEIGHBOURS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass
class GroundSettings:
    cell: float = 0.1
    snow_density: float = FRESH_SNOW
    repose: float = REPOSE
    drying: float = 0.5  # mm of water an hour the air takes up between showers
    drift: float = 1.0  # how much wind sorts the falling snow into the lee (0: none)
    hollows: float = 0.0  # depth [m] of small hollows added to ground that is perfectly flat, so puddles can stand
    seed: int = 0


def _shifted(a: np.ndarray, dj: float, di: float) -> np.ndarray:
    """``a`` read ``(dj, di)`` cells further on (bilinear, the edge repeated)."""
    ny, nx = a.shape
    y = np.clip(np.arange(ny) + dj, 0, ny - 1)
    x = np.clip(np.arange(nx) + di, 0, nx - 1)
    j, i = np.minimum(y.astype(int), ny - 2), np.minimum(x.astype(int), nx - 2)
    t, s = (y - j)[:, None], (x - i)[None]
    A = a[np.ix_(j, i)] * (1 - s) + a[np.ix_(j, i + 1)] * s
    B = a[np.ix_(j + 1, i)] * (1 - s) + a[np.ix_(j + 1, i + 1)] * s
    return A * (1 - t) + B * t


def reach(height: np.ndarray, cell: float, lean: tuple[float, float], spread: float = 0.12) -> np.ndarray:
    """Share (0..1) of the falling rain or snow that reaches each column. ``lean``: metres the fall drifts sideways per
    metre down (wind over fall speed); ``spread``: the scatter of its direction, which softens the shelter's edge."""
    h = np.asarray(height, np.float64)
    if h.size < 9 or float(np.ptp(h)) < 1e-6:
        return np.ones_like(h)
    top = float(h.max())
    out = np.zeros_like(h)
    dirs = [(0.0, 0.0)] + [(spread * math.cos(a), spread * math.sin(a)) for a in np.arange(6) * math.pi / 3]
    for ox, oy in dirs:
        lx, ly = lean[0] + ox, lean[1] + oy
        slope = math.hypot(lx, ly)
        if slope < 1e-6:
            out += 1.0
            continue
        # up the falling direction: 1 / slope metres of height gained per metre sideways
        reach_cells = min((top - float(h.min())) * slope / cell, 1.5 * max(h.shape))
        clear = np.ones_like(h)
        s = 1.0
        while s <= reach_cells + 1.0:
            higher = _shifted(h, -s * ly / slope, -s * lx / slope) - (h + s * cell / slope)
            clear = np.minimum(clear, np.clip(1.0 - higher / (0.5 * cell / slope + 1e-9), 0.0, 1.0))
            s += max(1.0, 0.03 * s)
        out += clear
    return out / len(dirs)


class Hollows:
    """Where water collects: per column the hollow it drains to, per hollow its cells sorted by height (to find the
    level a volume of water stands at) and where it spills."""

    def __init__(self, h: np.ndarray):
        ny, nx = h.shape
        self.shape = h.shape
        filled = np.full(h.shape, np.inf)
        parent = np.full(h.size, -1, np.int64)
        order = []
        heap = []
        done = np.zeros(h.shape, bool)
        for j in range(ny):
            for i in range(nx):
                if j in (0, ny - 1) or i in (0, nx - 1):
                    filled[j, i] = h[j, i]
                    done[j, i] = True
                    heap.append((float(h[j, i]), j, i))
        heapq.heapify(heap)
        H = h.tolist()
        while heap:
            z, j, i = heapq.heappop(heap)
            order.append(j * nx + i)
            for dj, di in NEIGHBOURS:
                a, b = j + dj, i + di
                if a < 0 or b < 0 or a >= ny or b >= nx or done[a, b]:
                    continue
                done[a, b] = True
                f = max(H[a][b], z)
                filled[a, b] = f
                parent[a * nx + b] = j * nx + i
                heapq.heappush(heap, (f, a, b))
        self.filled = filled
        from scipy.ndimage import label

        wet = filled > h + 1e-6
        lab, n = label(wet, structure=np.ones((3, 3), int))
        self.label = lab.astype(np.int64)  # 0: no hollow here
        lab1 = self.label.ravel()
        drains = np.zeros(h.size, np.int64)  # the hollow each column's water runs to (0: off the edge)
        spill = np.zeros(n + 1, np.int64)
        seen = np.zeros(n + 1, bool)
        for c in order:  # a column's parent comes before it
            p = parent[c]
            up = drains[p] if p >= 0 else 0
            if lab1[c]:
                if not seen[lab1[c]]:
                    seen[lab1[c]] = True
                    spill[lab1[c]] = up  # the first cell flooded is the outlet's: past it the water runs on
                drains[c] = lab1[c]
            else:
                drains[c] = up
        self.drains, self.spill, self.n = drains.reshape(h.shape), spill, n
        self.order = [int(k) for k in dict.fromkeys(lab1[np.array(order[::-1], np.int64)]) if k]  # upstream first
        self.cells, self.heights, self.capacity = [None], [None], np.zeros(n + 1)
        flat = h.ravel()
        idx = np.argsort(lab1, kind="stable")
        cut = np.searchsorted(lab1[idx], np.arange(1, n + 2))
        for k in range(1, n + 1):
            c = idx[cut[k - 1] : cut[k]]
            c = c[np.argsort(flat[c], kind="stable")]
            self.cells.append(c)
            self.heights.append(flat[c])
            self.capacity[k] = float((filled.ravel()[c] - flat[c]).sum())  # metres x columns

    def settle(self, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Volumes [m x columns] per hollow (index 0: off the edge) after spilling over; the level of each; and what
        ran off the edge."""
        v = volume.copy()
        for k in self.order:
            over = v[k] - self.capacity[k]
            if over > 0.0:
                v[k] = self.capacity[k]
                v[self.spill[k]] += over
        level = np.full(self.n + 1, -np.inf)
        for k in range(1, self.n + 1):
            if v[k] <= 0.0:
                continue
            hs = self.heights[k]
            n = np.arange(1, len(hs) + 1)
            need = n * hs - np.cumsum(hs)  # the volume that just reaches each next height
            m = int(np.searchsorted(need, v[k], side="right"))
            level[k] = (v[k] + hs[:m].sum()) / m
        off = float(v[0])
        v[0] = 0.0
        return v, level, off


class Ground:
    """Water and snow on ``height`` (ny, nx) [m], columns ``cell`` apart. ``step`` it with what falls."""

    def __init__(self, height: np.ndarray, s: GroundSettings):
        self.s = s
        self.height = np.asarray(height, np.float64)
        self.flat = float(np.ptp(self.height)) < 1e-4
        self.relief = self._hollow_noise() if s.hollows > 0.0 else np.zeros_like(self.height)
        self._hollows: Hollows | None = None
        self.film = np.zeros_like(self.height)  # mm
        self.pool = np.zeros(1)  # water per hollow [m x columns]
        self.snow = np.zeros_like(self.height)  # mm of water
        self.fell = np.zeros(2)  # kg/m^2 x columns of rain and of snow so far
        self.dried = 0.0
        self.ran_off = 0.0
        self._reach: tuple = (None, None)
        self.version = 0  # changes whenever snow or puddles do

    # -- derived ---------------------------------------------------------------------------------------------------
    @property
    def hollows(self) -> Hollows:
        if self._hollows is None:
            self._hollows = Hollows(self.height + self.relief)
            if len(self.pool) != self._hollows.n + 1:
                self.pool = np.zeros(self._hollows.n + 1)
        return self._hollows

    def _hollow_noise(self) -> np.ndarray:
        """Shallow dips a metre or two across, none of them above the ground."""
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(self.s.seed + 11)
        out = np.zeros_like(self.height)
        for size, amount in ((1.6, 1.0), (0.6, 0.35)):
            n = gaussian_filter(rng.standard_normal(self.height.shape), size / self.s.cell / 2.5, mode="wrap")
            out += amount * n / max(float(n.std()), 1e-12)
        return self.s.hollows * np.minimum(out / 1.6 - 0.25, 0.0)

    def shelter(self, lean: tuple[float, float]) -> np.ndarray:
        key = (round(lean[0], 2), round(lean[1], 2))
        if self._reach[0] != key:
            self._reach = (key, reach(self.height, self.s.cell, key))
        return self._reach[1]

    def depth(self) -> np.ndarray:
        """Snow depth [m]."""
        return self.snow / self.s.snow_density

    def puddles(self) -> np.ndarray:
        """Depth [m] of standing water in every column."""
        if self.pool.sum() <= 0.0:
            return np.zeros_like(self.height)
        _, level, _ = self.hollows.settle(self.pool)
        lv = level[self.hollows.label]
        lv[self.hollows.label == 0] = -np.inf
        return np.maximum(lv - (self.height + self.relief), 0.0)

    def wetness(self) -> np.ndarray:
        """0 dry .. 1 soaked: how far the surface looks wet (water film, puddles and melting snow's edge)."""
        return np.clip(self.film / FILM, 0.0, 1.0)

    def budget(self) -> dict:
        """Totals [mm x columns]: what fell equals the rest."""
        return {"fell": float(self.fell.sum()), "film": float(self.film.sum()), "puddles": float(self.pool.sum() * 1e3),
                "snow": float(self.snow.sum()), "dried": self.dried, "ran_off": self.ran_off}

    # -- step ------------------------------------------------------------------------------------------------------
    def start(self, wet: float = 0.0, snow: float = 0.0) -> None:
        """The state the shot opens on: ``wet`` mm of rain already fallen, ``snow`` metres of snow already lying."""
        if wet > 0.0:
            self._rain(np.full_like(self.height, wet), (0.0, 0.0))
        if snow > 0.0:
            self._snowfall(np.full_like(self.height, snow * self.s.snow_density), (0.0, 0.0), 0.0)
            self._slide(400)

    def step(self, dt: float, rain, snow, temperature: float, wind: tuple[float, float], rain_speed: float,
             snow_speed: float) -> None:
        """``rain`` and ``snow`` [mm/s] (one number or a map) over ``dt`` seconds, air at ``temperature`` [C]."""
        rain, snow = np.asarray(rain, np.float64), np.asarray(snow, np.float64)
        if rain.max() > 0.0:
            self._rain(np.broadcast_to(rain * dt, self.height.shape), (wind[0] / rain_speed, wind[1] / rain_speed))
        if snow.max() > 0.0:
            self._snowfall(np.broadcast_to(snow * dt, self.height.shape),
                           (wind[0] / snow_speed, wind[1] / snow_speed), math.hypot(*wind))
        if self.snow.max() > 0.0:
            if temperature > 0.0:
                melted = np.minimum(self.snow, MELT * temperature * dt)
                self.snow -= melted
                self._wet(melted)
            self._slide(24)
        dry = np.minimum(self.film, self.s.drying * dt / 3600.0)
        if rain.max() <= 0.0 and dry.max() > 0.0:
            self.film -= dry
            self.dried += float(dry.sum())
        self.version += 1

    def _rain(self, mm: np.ndarray, lean) -> None:
        mm = mm * self.shelter(lean)
        self.fell[0] += mm.sum()
        self._wet(mm)

    def _wet(self, mm: np.ndarray) -> None:
        self.film += mm
        over = np.maximum(self.film - FILM, 0.0)
        if over.max() <= 0.0:
            return
        self.film -= over
        hol = self.hollows
        add = np.bincount(hol.drains.ravel(), weights=over.ravel() * 1e-3, minlength=hol.n + 1)
        self.pool, _, off = hol.settle(self.pool + add)
        self.ran_off += off * 1e3

    def _snowfall(self, mm: np.ndarray, lean, wind: float) -> None:
        got = mm * self.shelter(lean)
        if self.s.drift > 0.0 and wind > 3.0 and not self.flat:
            # wind keeps snow from settling where it blows hard and drops it where the ground shelters it
            from scipy.ndimage import gaussian_filter

            up = np.array(lean) / max(math.hypot(*lean), 1e-9)
            lee = np.zeros_like(self.height)
            for d in (2.0, 5.0, 10.0):
                lee += np.clip((_shifted(self.height, -d * up[1], -d * up[0]) - self.height) / (d * self.s.cell), -1.0, 1.0)
            k = np.exp(self.s.drift * min((wind - 3.0) / 7.0, 1.5) * gaussian_filter(lee / 3.0, 1.0) * 1.5)
            total = got.sum()
            got = got * k
            got *= total / max(got.sum(), 1e-30)
        self.fell[1] += got.sum()
        self.snow += got

    def _slide(self, rounds: int) -> None:
        """Snow steeper than the angle of repose moves to its lower neighbours, keeping its mass."""
        t = math.tan(math.radians(self.s.repose)) * self.s.cell
        per_m = self.s.snow_density
        d = self.snow / per_m
        h = np.pad(self.height, 1, mode="edge")
        for _ in range(rounds):
            H = h.copy()
            H[1:-1, 1:-1] += d
            H[0], H[-1], H[:, 0], H[:, -1] = H[1], H[-2], H[:, 1], H[:, -2]
            c = H[1:-1, 1:-1]
            ex = [np.maximum(c - H[1 + dj : H.shape[0] - 1 + dj, 1 + di : H.shape[1] - 1 + di] - t * math.hypot(dj, di), 0.0)
                  for dj, di in NEIGHBOURS]
            total = np.sum(ex, axis=0)
            if total.max() < 1e-5:
                break
            give = np.minimum(d, 0.5 * np.max(ex, axis=0))
            share = give / np.maximum(total, 1e-12)
            new = np.pad(d - give, 1)
            for (dj, di), e in zip(NEIGHBOURS, ex, strict=True):
                new[1 + dj : new.shape[0] - 1 + dj, 1 + di : new.shape[1] - 1 + di] += share * e
            d = new[1:-1, 1:-1]
        self.snow = d * per_m


# ---------------------------------------------------------------------------------------------------------------
# the surfaces drawn: snow and standing water as field models (brick stores), like every other surface in the app
def _read(a: np.ndarray, gx, gy) -> np.ndarray:
    ny, nx = a.shape
    gx, gy = np.clip(gx, 0, nx - 1.001), np.clip(gy, 0, ny - 1.001)
    i, j = gx.astype(np.int64), gy.astype(np.int64)
    s, t = gx - i, gy - j
    return (a[j, i] * (1 - s) + a[j, i + 1] * s) * (1 - t) + (a[j + 1, i] * (1 - s) + a[j + 1, i + 1] * s) * t


def layer_store(top: np.ndarray, there: np.ndarray, base: np.ndarray, lo_xy, cell: float, name: str):
    """A brick store of the layer between ``base`` and ``top`` [m] where ``there`` (0..1) is over a half: None when
    it is nowhere. ``lo_xy``: the corner of column (0, 0)."""
    from scipy.ndimage import maximum_filter

    from ..unified.bricks import BrickStore

    if not (there > 0.5).any():
        return None
    # past the layer's edge its top dives under the ground, so its rim closes on the surface it lies on
    edge = top * there + (base - 0.75 * cell) * (1.0 - there)
    gy, gx = np.gradient(edge, cell)
    slope = maximum_filter(np.hypot(gx, gy), 5)
    lip = 1.0 / np.sqrt(1.0 + np.minimum(slope, 6.0) ** 2)
    floor = base - 1.5 * cell

    def distance(p):
        p = np.asarray(p, np.float64)
        x, y = (p[:, 0] - lo_xy[0]) / cell - 0.5, (p[:, 1] - lo_xy[1]) / cell - 0.5
        side = np.maximum(np.maximum(-x, x - (edge.shape[1] - 1)), np.maximum(-y, y - (edge.shape[0] - 1))) * cell
        d = (p[:, 2] - _read(edge, x, y)) * _read(lip, x, y)
        return np.maximum(np.maximum(d, _read(floor, x, y) - p[:, 2]), side)

    j, i = np.nonzero(there > 0.0)
    a = np.array([lo_xy[0] + i.min() * cell, lo_xy[1] + j.min() * cell, floor[there > 0].min()]) - cell
    b = np.array([lo_xy[0] + (i.max() + 1) * cell, lo_xy[1] + (j.max() + 1) * cell, edge[there > 0].max()]) + cell
    return BrickStore.from_distance(distance, (a, b), cell, name=name, dense_top=False, edges=None)


def snow_store(g: Ground, lo_xy, name: str = "snow"):
    from scipy.ndimage import gaussian_filter

    d = g.depth()
    there = np.clip(d / 0.004 - 0.25, 0.0, 1.0)  # a skin under a millimetre is not a layer yet
    soft = np.minimum(gaussian_filter(d, 0.7), 2.0 * d)  # (columns are samples of a soft surface, not steps)
    return layer_store(g.height + np.maximum(soft, 0.002), there, g.height, lo_xy, g.s.cell, name)


def puddle_store(g: Ground, lo_xy, name: str = "puddles"):
    d = g.puddles()
    if g.flat:  # hollows only stand for a flat floor's unevenness: the water lies on the floor that is drawn
        top = g.height + 0.0015 + np.minimum(d, 0.0015)
    else:
        top = g.height + d
    return layer_store(top, np.clip(d / 0.002, 0.0, 1.0), g.height, lo_xy, g.s.cell, name)
