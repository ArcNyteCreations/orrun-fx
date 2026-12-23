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
from types import SimpleNamespace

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
    hollows: float = 0.0  # depth [m] of small hollows added where the ground is perfectly flat, so puddles can stand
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
    top, bottom = float(np.max(h)), float(np.min(h))
    out = np.zeros_like(h)
    dirs = [(0.0, 0.0)] + [(spread * math.cos(a), spread * math.sin(a)) for a in np.arange(6) * math.pi / 3]
    for ox, oy in dirs:
        lx, ly = lean[0] + ox, lean[1] + oy
        slope = math.hypot(lx, ly)
        if slope < 1e-6:
            out += 1.0
            continue
        # up the falling direction: 1 / slope metres of height gained per metre sideways
        reach_cells = min((top - bottom) * slope / cell, 1.5 * max(h.shape))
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
        self.cells: list[np.ndarray] = [np.zeros(0, np.int64)]
        self.heights: list[np.ndarray] = [np.zeros(0)]
        self.capacity = np.zeros(n + 1)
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
        from scipy.ndimage import maximum_filter, minimum_filter

        self.s = s
        self.height = np.asarray(height, np.float64)
        self.flat = float(np.ptp(self.height)) < 1e-4
        self.level = maximum_filter(self.height, 3) - minimum_filter(self.height, 3) < 1e-4  # flat round this column
        self.relief = self._hollow_noise() * self.level if s.hollows > 0.0 else np.zeros_like(self.height)
        self._made = SimpleNamespace(hollows=None, reach=(None, None))  # follows from the height (not checkpointed)
        self.film = np.zeros_like(self.height)  # mm
        self.pool = np.zeros(1)  # water per hollow [m x columns]
        self.snow = np.zeros_like(self.height)  # mm of water
        self.fell = np.zeros(2)  # kg/m^2 x columns of rain and of snow so far
        self.kept_out = 0.0  # of that: hit the side of something that stands in the way of slanting rain or snow
        self.dried = 0.0
        self.ran_off = 0.0
        self.version = 0  # changes whenever snow or puddles do

    # -- derived ---------------------------------------------------------------------------------------------------
    @property
    def hollows(self) -> Hollows:
        if self._made.hollows is None:
            self._made.hollows = Hollows(self.height + self.relief)
            if len(self.pool) != self._made.hollows.n + 1:
                self.pool = np.zeros(self._made.hollows.n + 1)
        return self._made.hollows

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
        if self._made.reach[0] != key:
            self._made.reach = (key, reach(self.height, self.s.cell, key))
        return self._made.reach[1]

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

    def sheen(self) -> np.ndarray:
        """``wetness`` as it is drawn: crowns of the floor are damp, dips soaked, and from 1 up to 2 a puddle spreads
        into a mirror. Towards the map's rim it evens out to what lies beyond."""
        from scipy.ndimage import gaussian_filter

        wet = self.wetness()
        if not (self.relief < 0.0).any():
            return wet
        low = np.clip(gaussian_filter(-self.relief, 0.15 / self.s.cell) / (0.5 * self.s.hollows), 0.0, 1.0)
        n = np.arange(max(self.height.shape))
        ny, nx = self.height.shape
        rim = np.minimum(np.minimum(n[:nx], nx - 1 - n[:nx])[None], np.minimum(n[:ny], ny - 1 - n[:ny])[:, None])
        rim = np.clip(rim * self.s.cell / min(1.0, 0.1 * nx * self.s.cell), 0.0, 1.0)
        mean = float(np.median(low[self.level]))
        wet = wet * np.where(self.level, CROWN + (1.0 - CROWN) * (mean + (low - mean) * rim), 1.0)
        t = np.clip(self.puddles() / SHORE, 0.0, 1.0) * (self.relief < 0.0)
        return wet + (2.0 - wet) * t * t * (3.0 - 2.0 * t)

    def budget(self) -> dict:
        """Totals [mm x columns]: what fell equals the rest."""
        return {"fell": float(self.fell.sum()), "kept_out": self.kept_out, "film": float(self.film.sum()), "puddles": float(self.pool.sum() * 1e3),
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
        if np.max(self.snow) > 0.0:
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
        got = mm * self.shelter(lean)
        self.fell[0] += mm.sum()
        self.kept_out += float(mm.sum() - got.sum())
        self._wet(got)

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
        self.fell[1] += mm.sum()
        self.kept_out += float(mm.sum() - got.sum())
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
        self.snow += got

    def _slide(self, rounds: int) -> None:
        """Snow steeper than the angle of repose moves to its lower neighbours, keeping its mass."""
        t = math.tan(math.radians(self.s.repose)) * self.s.cell
        per_m = self.s.snow_density
        d = self.snow / per_m
        h = np.pad(self.height, 1, constant_values=np.inf)  # a wall round the map: no snow leaves it
        for _ in range(rounds):
            H = h.copy()
            H[1:-1, 1:-1] += d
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
# how wet ground looks (the same numbers in app/vk/shaders/film.slang and orrunrender's film.slang)
WET_ROUGH = 0.25  # roughness of a soaked surface: its film of water still follows the bumps
WATER_ROUGH = 0.03  # of standing water
_R_IN = 0.02  # reflected by the film at normal incidence
_R_BACK = 1.0 - (1.0 - 0.066) / 1.333**2  # share of the light coming back up that the film sends down again


CROWN = 0.55  # a soaked floor's high spots: the water runs off them
SHORE = 0.003  # [m] water this deep hides the floor's own roughness


def porous(rough):
    """0 (polished: already as dark as wet) .. 1 (rough stone, soil, concrete)."""
    t = np.clip((np.asarray(rough, float) - 0.3) / 0.4, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wet_albedo(albedo, wet, rough):
    """Albedo of a surface ``wet`` 0..1 (more is a puddle, as dark as soaked; Lekner and Dorf 1988): light scattered back is partly caught under the film
    and goes through the surface again, so every colour deepens, dark ones the most."""
    a, wet = np.asarray(albedo, float), np.minimum(wet, 1.0)
    soaked = (1.0 - _R_IN) * a * (1.0 - _R_BACK) / (1.0 - _R_BACK * a)
    return a + (soaked - a) * wet * porous(rough)


def wet_rough(rough, wet):
    r = rough + (np.minimum(WET_ROUGH, rough) - rough) * np.minimum(wet, 1.0)
    return r + (np.minimum(WATER_ROUGH, rough) - r) * np.clip(np.asarray(wet) - 1.0, 0.0, 1.0)


def wet_outside(w: dict) -> float:
    """How wet the ground is past the map of ``w`` (WeatherSolver.view): over a flat floor as wet as the open floor
    inside, over a model not at all."""
    if not w["flat"]:
        return 0.0
    open_floor = np.abs(w["height"] - w["height"][0, 0]) < 1e-4
    return float(np.median(w["wet"][open_floor]))


# ---------------------------------------------------------------------------------------------------------------
# the surfaces drawn: snow and standing water as field models (brick stores), like every other surface in the app
def _read(a: np.ndarray, gx, gy) -> np.ndarray:
    ny, nx = a.shape
    gx, gy = np.clip(gx, 0, nx - 1.001), np.clip(gy, 0, ny - 1.001)
    i, j = gx.astype(np.int64), gy.astype(np.int64)
    s, t = gx - i, gy - j
    return (a[j, i] * (1 - s) + a[j, i + 1] * s) * (1 - t) + (a[j + 1, i] * (1 - s) + a[j + 1, i + 1] * s) * t


SOLID = 3.0  # cells a landscape's snow reaches into it: a thinner sheet loses its shape between the bricks' samples
CLIFF = 3.0  # neighbouring columns this many cells apart in height are two surfaces, not one slope


def layer_store(top: np.ndarray, there: np.ndarray, base: np.ndarray, lo_xy, cell: float, name: str,
                skin: float = 1.1):
    """A brick store of the layer between ``base`` and ``top`` [m] where ``there`` (0..1) is over a half: None when
    it is nowhere. ``lo_xy``: the corner of column (0, 0). A table top and the floor beside it are separate sheets:
    nothing is drawn down the drop between them. ``skin``: how far
    it reaches into the ground [cells]."""
    from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

    from ..unified.bricks import BrickStore

    if not (there > 0.5).any():
        return None
    ny, nx = base.shape
    skin, gone = skin * cell, (skin + 1.1) * cell
    # past the layer's edge its top dives under its own (buried) underside, so its rim closes on what it lies on
    edge = np.where(there > 0.0, top * there + (base - gone) * (1.0 - there), base - gone)
    cliff = CLIFF * cell
    slope = np.zeros_like(base)
    for ax in (0, 1):
        step = np.abs(np.diff(edge, axis=ax)) / cell * (np.abs(np.diff(base, axis=ax)) < cliff)
        slope = np.maximum(slope, np.maximum(np.pad(step, [(1, 0) if k == ax else (0, 0) for k in (0, 1)]),
                                             np.pad(step, [(0, 1) if k == ax else (0, 0) for k in (0, 1)])))
    lip = 1.0 / np.sqrt(1.0 + np.minimum(maximum_filter(slope, 3), 6.0) ** 2)
    # Beside a drop the nearest surface can be the other sheet's rim: no distance may promise more than the way there
    high, low = maximum_filter(base, 3), minimum_filter(base, 3)
    rim = maximum_filter(there, 3) * (high - low > cliff) > 0.0
    if rim.any():
        away, (rj, ri) = distance_transform_edt(~rim, return_indices=True)
        thick = float((edge - base).max(where=there > 0.0, initial=0.0))
        sheets = [b[rj, ri] for b in (base, high, low)]

    def distance(p):
        p = np.asarray(p, np.float64)
        z = p[:, 2]
        x, y = (p[:, 0] - lo_xy[0]) / cell - 0.5, (p[:, 1] - lo_xy[1]) / cell - 0.5
        out = (np.maximum(np.maximum(-x, x - (nx - 1)), np.maximum(-y, y - (ny - 1))) - 0.5) * cell
        gx, gy = np.clip(x, 0, nx - 1.001), np.clip(y, 0, ny - 1.001)
        i, j = gx.astype(np.int64), gy.astype(np.int64)
        s, t = gx - i, gy - j
        n = (j + (t > 0.5), i + (s > 0.5))  # the column it is in says which sheet
        own = base[n]
        T, B, k, wsum = (np.zeros(len(p)) for _ in range(4))
        for dj, di in ((0, 0), (0, 1), (1, 0), (1, 1)):
            c = (j + dj, i + di)
            w = (t if dj else 1.0 - t) * (s if di else 1.0 - s)
            step = base[c] - own
            w = np.where(step > cliff, 0.0, w)  # (a wall: the layer runs up to it)
            drop = step < -cliff  # (the brink: the layer rounds off)
            T += w * np.where(drop, own - gone, edge[c])
            B += w * np.where(drop, own, base[c])
            k += w * lip[c]
            wsum += w
        T, B, k = T / wsum, B / wsum, k / wsum
        d = np.maximum((z - T) * k, B - skin - z)
        if rim.any():
            across = np.maximum(away[n] - 1.5, 1.0) * cell
            up = np.min([np.maximum(np.maximum(z - b[n] - thick, b[n] - skin - z), 0.0) for b in sheets], axis=0)
            way = np.hypot(across, up)
            m = np.nonzero((away[n] < 3.0) & (d > 0.0))[0]  # beside a rim: the columns round it, one by one
            for dj, di in NEIGHBOURS:
                q = (n[0][m] + dj, n[1][m] + di)
                ok = (q[0] >= 0) & (q[1] >= 0) & (q[0] < ny) & (q[1] < nx)
                k, q = m[ok], (q[0][ok], q[1][ok])
                ok = there[q] > 0.0
                k, q = k[ok], (q[0][ok], q[1][ok])
                side = np.hypot(np.maximum(np.abs(x[k] - q[1]) - 0.5, 0.0), np.maximum(np.abs(y[k] - q[0]) - 0.5, 0.0))
                gap = np.maximum(np.maximum((z[k] - edge[q]) * lip[q], base[q] - skin - z[k]), 0.0)
                way[k] = np.minimum(way[k], np.hypot(side * cell, gap))
            d = np.where(d > 0.0, np.minimum(d, way), d)
        return np.maximum(d, out)

    j, i = np.nonzero(there > 0.0)
    a = np.array([lo_xy[0] + i.min() * cell, lo_xy[1] + j.min() * cell, base[there > 0].min() - skin]) - cell
    b = np.array([lo_xy[0] + (i.max() + 1) * cell, lo_xy[1] + (j.max() + 1) * cell, edge[there > 0].max()]) + cell
    return BrickStore.from_distance(distance, (a, b), cell, name=name, dense_top=False, edges=None)


def snow_store(g: Ground, lo_xy, name: str = "snow", fine: np.ndarray | None = None):
    """The snow as a brick store. ``fine``: the ground's height in columns a whole number of times narrower, for a
    landscape whose own shape between two columns is more than the snow is deep."""
    from scipy.ndimage import gaussian_filter

    d = g.depth()
    there = np.clip(d / 0.004 - 0.25, 0.0, 1.0)  # a skin under a millimetre is not a layer yet
    soft = np.minimum(gaussian_filter(d, 0.7), 2.0 * d)  # (columns are samples of a soft surface, not steps)
    base, cell, soft, skin = g.height, g.s.cell, np.maximum(soft, 0.002), 1.1
    if fine is not None:
        k = len(fine) // len(base)
        x = (np.arange(len(fine)) + 0.5) / k - 0.5
        X, Y = np.meshgrid(x, x)
        base, cell, soft, there = fine, cell / k, _read(soft, X, Y), _read(there, X, Y)
        skin = SOLID
        # a ridge between two samples stands higher than the straight line between them: the snow lies on the ridge
        q = np.pad(base, 1, mode="edge")
        bend = np.abs(q[2:, 1:-1] - 2.0 * base + q[:-2, 1:-1]) + np.abs(q[1:-1, 2:] - 2.0 * base + q[1:-1, :-2])
        soft = soft + np.minimum(0.25 * bend, soft) * (there > 0.0)
    return layer_store(base + soft, there, base, lo_xy, cell, name, skin)


def puddle_store(g: Ground, lo_xy, name: str = "puddles"):
    """Water that stands above the ground as it is drawn. Added hollows only stand for a flat floor's unevenness: the
    puddles in them are part of the wet floor (``Ground.sheen``), only real hollows are filled with a body of water."""
    d = np.maximum(g.puddles() + g.relief, 0.0)
    return layer_store(g.height + d, np.clip(d / 0.002, 0.0, 1.0), g.height, lo_xy, g.s.cell, name)
