# SPDX-License-Identifier: GPL-3.0-or-later
"""A terrain: a world (seed + fixed macro grid), authoring features, the macro solve and the fine stages.

``Terrain`` is immutable and cheap: nodes make a new one with one more feature or stage, and nothing is
computed until something samples it. The macro solve is cached by its content key. Everything finer than the
macro grid is a pure function of world position (see docs/plans/terrain.md and ``fmath``):

- ``sample(x, y)``: height and the base layers at any points;
- ``raster(i0, j0, nx, ny, step)``: a world-aligned grid (point (i, j) is at ``(i * step, j * step)``) with every
  layer, slopes from a one-sample halo, climate and materials. Two rasters that share an edge give it the same
  bits, which the seam gate checks.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from ..core import progress
from . import erosion as _erosion
from . import grading as _grading
from . import heightmap as _heightmap
from . import patterns as _patterns
from . import phasor as _phasor
from . import rivers as _rivers
from . import sculpt as _sculpt
from . import sea as _sea
from .erosion import Solved
from .fmath import bicubic, bilinear, fatan2, fexp, flog, smoothstep
from .noise import fbm
from .shapes import Path, TerrainError, eval_mask, falloff, shape_profile, spline_poly  # noqa: F401 - TerrainError and shape_profile are read from here too

WORLD_DEFAULTS = {"seed": 1, "size": 1025, "cell": 7.5}
MACRO_DEFAULTS = _erosion.START
GRIDS = ("erode", "place")  # stages that work out new land on a grid of their own: all that is known of it starts again there
SHAPE_STAGES = (*GRIDS, "amplify", "strata", "pattern", "image", "sculpt", "river", "sea")
SURFACE_STAGES = ("climate", "material", "scatter", "cliffs", "snow", "cover", "colour")  # cliffs: 3D, built with the bricks (cliffs.py); snow: snow.py
MATERIALS = ("rock", "scree", "dirt", "grass", "sand", "snow")
HIDDEN_LAYERS = ("gx", "gy", "shore", "bed", "sandy", "bent", "running")  # layers a raster or sample does not return
_SOLVED: OrderedDict = OrderedDict()
_BUSY: dict[str, threading.Lock] = {}
_CACHE_LOCK = threading.RLock()
_MOST_SOLVED = 10


def _k(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=float).encode()).hexdigest()


class Terrain:
    """An immutable terrain recipe (see the module doc)."""

    __slots__ = ("_key", "_snow", "features", "macro_params", "stages", "world")

    def __init__(self, world: dict | None = None, macro: dict | None = None, features=(), stages=()):
        w = dict(WORLD_DEFAULTS)
        w.update(world or {})
        if int(w["size"]) < 16 or int(w["size"]) > _erosion.MOST:
            raise TerrainError(f"the land must be 16 to {_erosion.MOST - 1} cells across: raise the cell or make it smaller")
        if float(w["cell"]) <= 0:
            raise TerrainError("the cell must be above 0 m")
        mp = dict(MACRO_DEFAULTS)
        mp.update(macro or {})
        self.world = w
        self.macro_params = mp
        self.features = tuple(copy.deepcopy(f) for f in features)
        self.stages = tuple(copy.deepcopy(s) for s in stages)
        self._key = None
        self._snow: Any = None  # snow.layers

    # -- recipe ---------------------------------------------------------------------------------
    def with_feature(self, f: dict) -> Terrain:
        return Terrain(self.world, self.macro_params, self.features + (f,), self.stages)

    def with_stage(self, s: dict) -> Terrain:
        if s.get("kind") not in SHAPE_STAGES + SURFACE_STAGES:
            raise TerrainError(f"unknown terrain stage {s.get('kind')!r}")
        return Terrain(self.world, self.macro_params, self.features, self.stages + (s,))

    def with_macro(self, **params) -> Terrain:
        mp = dict(self.macro_params)
        mp.update(params)
        return Terrain(self.world, mp, self.features, self.stages)

    def recipe(self) -> dict:
        return {"world": self.world, "macro": self.macro_params, "features": list(self.features),
                "stages": list(self.stages)}

    def key(self) -> str:
        if self._key is None:
            self._key = _k(self.recipe())
        return self._key

    def macro_key(self) -> str:
        shapes = [f for f in self.features if f["kind"] != "grading"]  # levelled ground is laid over the land, not solved with it
        return _k({"world": self.world, "macro": self.macro_params, "features": shapes})

    @property
    def seed(self) -> int:
        return int(self.world["seed"])

    @property
    def cell(self) -> float:
        return float(self.world["cell"])

    def extent(self) -> tuple[float, float, float, float]:
        """World box (x0, y0, x1, y1) in metres, centred on the origin."""
        n = int(self.world["size"])
        half = (n - 1) * self.cell / 2.0
        return (-half, -half, half, half)

    def __repr__(self) -> str:
        n = int(self.world["size"])
        return (f"Terrain({n}x{n} x {self.cell:g} m, seed {self.seed}, {len(self.features)} features, "
                f"stages {[s['kind'] for s in self.stages]})")

    def draft(self) -> Terrain:
        """The same land worked out coarsely: a first look in about a second."""
        return Terrain({**self.world, "draft": True}, self.macro_params, self.features, self.stages)

    def solved(self) -> bool:
        """Whether the land is worked out already, so that sampling it takes no time."""
        last = max((i for i, s in enumerate(self.stages) if s["kind"] in GRIDS), default=-1)
        with _CACHE_LOCK:
            return (self.macro_key() if last < 0 else self._before(last)) in _SOLVED

    def quick(self) -> Terrain:
        """The land itself when it is worked out, else its draft."""
        return self if self.solved() else self.draft()

    # -- solved land ----------------------------------------------------------------------------
    def solve(self) -> Solved:
        """The land the finer stages stand on: the last grid worked out for it."""
        last = max((i for i, s in enumerate(self.stages) if s["kind"] in GRIDS), default=-1)
        return self._start() if last < 0 else self._solved(last)

    def _start(self) -> Solved:
        return self._once(self.macro_key(), lambda: _erosion.begin(self))

    def _solved(self, i: int) -> Solved:
        """The grid of stage ``i``, which is of a kind in GRIDS."""
        s = self.stages[i]
        make = _erosion.erode if s["kind"] == "erode" else _heightmap.place
        return self._once(self._before(i), lambda: make(self, s, lambda x, y, step: self._bare()._eval(x, y, i, step)))

    def _bare(self) -> Terrain:
        """Without the ground levelled under buildings: it is laid over the land, not solved with it."""
        if not any(f["kind"] == "grading" for f in self.features):
            return self
        return Terrain(self.world, self.macro_params, [f for f in self.features if f["kind"] != "grading"], self.stages)

    def _before(self, i: int) -> str:
        """What stage ``i`` and everything before it hangs off."""
        t = self._bare()
        return _k({"t": Terrain(t.world, t.macro_params, t.features, [s for s in t.stages[: i + 1] if s["kind"] in SHAPE_STAGES]).recipe()})

    def _once(self, k: str, make) -> Solved:
        with _CACHE_LOCK:  # the map preview solves on a worker thread
            hit = _SOLVED.get(k)
            if hit is not None:
                _SOLVED.move_to_end(k)
                return hit
            busy = _BUSY.setdefault(k, threading.Lock())
        while not busy.acquire(timeout=0.1):  # a second thread that wants the same land waits for the first
            progress.check()
        try:
            with _CACHE_LOCK:
                hit = _SOLVED.get(k)
            if hit is None:
                hit = make()
                with _CACHE_LOCK:
                    _SOLVED[k] = hit
                    while len(_SOLVED) > _MOST_SOLVED:
                        _SOLVED.popitem(last=False)
        finally:
            busy.release()
        with _CACHE_LOCK:
            _BUSY.pop(k, None)
        return hit

    # -- fine sampling --------------------------------------------------------------------------
    def _eval(self, x, y, upto: int | None = None, step: float = 0.0) -> tuple[np.ndarray, dict]:
        """Height and layers at (x, y) after the shape stages before index ``upto``. ``step`` (metres between samples, 0 = full
        detail) drops what a grid that coarse cannot show (level of detail, the same for every tile)."""
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        stages = self.stages if upto is None else self.stages[:upto]
        begin = -1  # a grid stage that covers everything makes what came before it needless
        for i, s in enumerate(stages):
            if s["kind"] == "place" and not s.get("mask") and _heightmap.covers(self, s, x, y):
                begin = i
        h, layers = self._start().layers(x, y) if begin < 0 else (np.zeros(np.broadcast(x, y).shape), {})
        for i, s in enumerate(stages):
            k = s["kind"]
            if k not in SHAPE_STAGES or i < begin:
                continue
            strength = 1.0
            if s.get("mask") and layers:
                strength = eval_mask(s["mask"], x, y, dict(layers, height=h, slope=_macro_slope(layers), sun=_sun(layers["gx"], layers["gy"])), self.extent())
            if k in GRIDS:
                h = self._regrid(i, s, x, y, h, layers, strength, step)
            elif k == "amplify":
                h = h + _phasor.amplify(x, y, layers["gx"], layers["gy"], s, self.seed, strength, step)
            elif k == "strata":  # benches show on slopes; flat ground is left alone
                gx, gy = layers["gx"], layers["gy"]
                on = smoothstep(float(s.get("min_slope", 0.08)), float(s.get("min_slope", 0.08)) * 3.0,
                                np.sqrt(gx * gx + gy * gy))
                h = h + strength * on * _strata(h, x, y, s, self.seed)
            elif k == "pattern":
                h = _patterns.apply(h, x, y, s, self.seed, strength, self.extent(), step)
            elif k == "image":
                h = _heightmap.apply(h, x, y, s, strength)
            else:
                h = self._drawn(k, i, s, x, y, h, layers, strength)
        for f in self.features:  # roads flatten last, at full resolution
            if f["kind"] == "spline" and f["spline"] == "road":
                h = _road(self, f, x, y, h)
            elif f["kind"] == "grading":
                h = _grading.graded(f, x, y, h)
        water = layers["water"]
        layers["water"] = np.where(water > h, water, -np.inf)
        return h, layers

    def _regrid(self, i: int, s: dict, x, y, h, layers: dict, strength, step: float) -> np.ndarray:
        r = self._solved(i)
        if s["kind"] == "place":
            new, on = _heightmap.real(self, s, x, y, step)
            on = on * strength
            got = r.layers(x, y)[1]
        else:
            # what is finer than the grid stays: only the difference it made is added
            at = r.grid_xy(x, y)
            from .fmath import layers as read

            now, was = read([r.height, r.before], [True, True], *at)
            new, on = h + now - was, strength * np.ones(np.shape(h))
            got = r.layers(x, y)[1]
        if s["kind"] == "erode" and layers and any(q["kind"] in ("sea", "river") for q in self.stages[:i]):
            deep = np.where(np.isfinite(layers["water"]), layers["water"] - h, -1.0)  # the sea and the rivers that were laid stay, and so does their bed
            on = on * smoothstep(1.0, 0.0, deep)
            for k in ("water", "shore"):
                if k in got and k in layers:
                    got[k] = np.where(np.isfinite(layers[k]), layers[k], got[k])
        else:
            for k in ("bed", "sandy"):
                layers.pop(k, None)
        if not layers:
            layers.update(got)
            return new
        whole = np.all(on >= 1.0)
        for k, v in got.items():
            layers[k] = v if whole else np.where(on > 0.5, v, layers[k]) if k in ("water", "shore") else layers[k] + on * (v - layers[k])
        return h + on * (new - h)

    def _drawn(self, k: str, i: int, s: dict, x, y, h, layers: dict, strength) -> np.ndarray:
        """Stages that are laid out once on the whole land and then followed at every place."""
        t = self._bare()
        if k == "sculpt":
            marks = _sculpt.strokes(s.get("strokes", ""))
            if not marks:
                return h
            def ground(X, Y, st):
                h, lay = t._eval(X, Y, i, st)
                return h, lay["water"]

            return _sculpt.add(_sculpt.shape(self._before(i), marks, ground), x, y, h, layers, strength * float(s.get("amount", 1.0)))
        if k == "river":
            sea = max((float(q.get("level", 0.0)) for q in self.stages[:i] if q["kind"] == "sea"), default=None)
            across = [f for f in t.features if f["kind"] == "spline" and f["spline"] == "river" and f.get("levels")]

            def before(X, Y):
                h, lay = t._eval(X, Y, i, self.cell)
                return h, lay["water"], lay.get("running", np.zeros_like(h))

            reaches = _rivers.lay_out(self._before(i), s, t._until(i).solve(), self.extent(), before, sea, across)
            return _rivers.carve(reaches, s, x, y, h, layers, strength, sea)
        n, x0, y0, cell = _erosion.frame(self)
        key = self._before(i)
        X, Y = np.meshgrid(x0 + np.arange(n) * cell, y0 + np.arange(n) * cell)
        grids = _sea.shore(key, s, X, Y, lambda: t._eval(X, Y, i, cell), cell)
        return _sea.lay(grids, (x - x0) / cell, (y - y0) / cell, s, x, y, h, layers, strength)

    def _until(self, i: int) -> Terrain:
        return Terrain(self.world, self.macro_params, self.features, self.stages[:i])

    def sample(self, x, y) -> dict:
        """Height (m) and base layers at world points: ``height``, ``area`` (m^2), ``water`` (lake level or
        -inf), ``eroded``, ``debris``."""
        h, layers = self._eval(x, y)
        out = {"height": h}
        out.update({k: v for k, v in layers.items() if k not in HIDDEN_LAYERS})
        return out

    def height(self, x, y) -> np.ndarray:
        return self._eval(x, y)[0]

    def raster(self, i0: int, j0: int, nx: int, ny: int, step: float, surface: bool = True) -> dict:
        """Every layer on the world-aligned grid ``x = (i0 + i) step``, ``y = (j0 + j) step`` (arrays (ny, nx)).
        Adds ``slope`` (degrees), ``curvature`` (1/m), ``normal`` and, with the surface stages, ``snow``,
        ``rain``, ``materials`` (ny, nx, 6) in ``MATERIALS`` order."""
        I = np.arange(int(i0) - 1, int(i0) + int(nx) + 1)
        J = np.arange(int(j0) - 1, int(j0) + int(ny) + 1)
        X = (I[None, :] * float(step)) + np.zeros((len(J), 1))
        Y = (J[:, None] * float(step)) + np.zeros((1, len(I)))
        h, layers = self._eval(X, Y, step=float(step))
        bare, snowy = h, any(s["kind"] == "snow" for s in self.stages)
        if snowy:
            from . import snow

            for sn in snow.layers(self):
                got = sn.lay(X, Y, h, float(step))
                h = h if got is None else h + got[0]
        st = float(step)
        dzdx = (h[1:-1, 2:] - h[1:-1, :-2]) / (2.0 * st)
        dzdy = (h[2:, 1:-1] - h[:-2, 1:-1]) / (2.0 * st)
        g = np.sqrt(dzdx * dzdx + dzdy * dzdy)
        out = {k: v[1:-1, 1:-1] for k, v in layers.items() if k not in ("gx", "gy")}
        out["bent"] = out["curvature"]  # of the solved grid: the raster's own jumps from cell to cell
        out["height"] = h[1:-1, 1:-1]
        out["slope"] = np.degrees(fatan2(g, 1.0))
        out["curvature"] = (h[1:-1, 2:] + h[1:-1, :-2] + h[2:, 1:-1] + h[:-2, 1:-1] - 4.0 * h[1:-1, 1:-1]) / (st * st)
        nz = 1.0 / np.sqrt(1.0 + g * g)
        out["normal"] = np.stack([-dzdx * nz, -dzdy * nz, nz], -1)
        out["sun"] = _sun(dzdx, dzdy)
        out["x"] = X[1:-1, 1:-1]
        out["y"] = Y[1:-1, 1:-1]
        if surface:
            _surface(self, out)
            if snowy:
                snow.add(self, out, bare[1:-1, 1:-1], st)
        for k in HIDDEN_LAYERS:
            out.pop(k, None)
        return out


# -------------------------------------------------------------------------------------------------
# fine stages
# -------------------------------------------------------------------------------------------------
def _sun(gx, gy) -> np.ndarray:
    """0 (never sunny) to 1 (faces the midday sun, which stands 45 degrees high in the south)."""
    return np.clip((gy + 1.0) / (np.sqrt(1.0 + gx * gx + gy * gy) * 1.4142135623730951), 0.0, 1.0)


def _macro_slope(layers):
    gx, gy = layers["gx"], layers["gy"]
    return np.degrees(fatan2(np.sqrt(gx * gx + gy * gy), 1.0))


def _strata(h, x, y, s, seed):
    """Strata / terraces: steps every ``spacing`` metres, tilted and warped by noise, cut ``strength`` of the
    way to flat (rocky benches)."""
    spacing = max(float(s.get("spacing", 25.0)), 1e-3)
    tilt = float(s.get("tilt", 0.0))
    ang = np.radians(float(s.get("tilt_direction", 0.0)))
    warp = float(s.get("warp", 8.0))
    z = h + tilt * (x * np.cos(ang) + y * np.sin(ang)) + warp * fbm(x, y, seed, float(s.get("warp_scale", 400.0)),
                                                                     3, salt=41)
    u = z / spacing
    f = np.floor(u)
    vary = float(s.get("vary", 0.0))
    deep = 1.0
    if vary > 0:  # beds of their own thickness, some hard (a wall over a bench), some soft (a plain slope)
        from ..rocks.noise import unit3

        rnd = lambda i, k: unit3(i.astype(np.int64), np.full(i.shape, 17 + k, np.int64), np.zeros(i.shape, np.int64), int(seed) + 41)  # noqa: E731
        edge = lambda i: i + 0.8 * vary * (rnd(i, 0) - 0.5)  # noqa: E731
        f = f - (u < edge(f)) + (u >= edge(f + 1))
        low, high = edge(f), edge(f + 1)
        t = np.clip((u - low) / (high - low), 0.0, 1.0)
        spacing = spacing * (high - low)
        u, deep = f + t, 1.0 - vary * rnd(f, 1)
    t = u - f
    sharp = float(s.get("sharpness", 4.0))
    # a smooth step per band: flat bench, steep riser
    a = fexp(sharp * flog(t))
    b = fexp(sharp * flog(1.0 - t))
    step = a / (a + b)
    return (f + step - u) * spacing * float(s.get("amount", 0.6)) * deep


_ROAD_CACHE: dict = {}


def _road(t: Terrain, f: dict, x, y, h):
    k = (t._before(len(t.stages)), json.dumps(f, sort_keys=True, default=float))
    prof = _ROAD_CACHE.get(k)
    if prof is None:
        poly = spline_poly(f, t.cell * 0.25)
        r = t.solve()
        gx, gy = r.grid_xy(poly[:, 0], poly[:, 1])
        z = bicubic(r.height, gx, gy)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        win = max(1, int(float(f.get("smooth", 200.0)) / (t.cell * 0.25)))
        ker = np.ones(2 * win + 1) / (2 * win + 1)
        zs = np.convolve(np.pad(z, win, mode="edge"), ker, mode="valid")
        grade = float(f.get("grade", 0.08))
        for _ in range(2):  # limit the grade both ways
            for i in range(1, len(zs)):
                ds = s[i] - s[i - 1]
                zs[i] = np.clip(zs[i], zs[i - 1] - grade * ds, zs[i - 1] + grade * ds)
            for i in range(len(zs) - 2, -1, -1):
                ds = s[i + 1] - s[i]
                zs[i] = np.clip(zs[i], zs[i + 1] - grade * ds, zs[i + 1] + grade * ds)
        prof = (Path(poly), s, zs)
        _ROAD_CACHE[k] = prof
        while len(_ROAD_CACHE) > 64:
            _ROAD_CACHE.pop(next(iter(_ROAD_CACHE)))
    path, s, zs = prof
    wide, soft = float(f.get("width", 8.0)), float(f.get("soft", 12.0))
    d, arc = path.near(x, y, 0.5 * wide + soft)
    w = falloff(d, wide, soft) * float(f.get("strength", 1.0))
    zr = np.interp(arc, s, zs)
    return h + w * (zr - h)


def _surface(t: Terrain, out: dict) -> None:
    """Climate, materials (and nothing for scatter and cliffs: points, and a 3D shape) on a raster, in place."""
    climate = next((s for s in t.stages if s["kind"] == "climate"), None)
    mat = next((s for s in t.stages if s["kind"] == "material"), None)
    h, slope = out["height"], out["slope"]
    x, y = out["x"], out["y"]
    c = climate or {}
    rain = _rain(t, c, x, y)
    snow_line = float(c.get("snow_line", 1e9 if climate is None else 2200.0))
    blend = max(float(c.get("snow_blend", 150.0)), 1e-3)
    jitter = blend * fbm(x, y, t.seed, 300.0, 3, salt=71)
    snow = smoothstep(snow_line - blend, snow_line + blend, h + jitter)
    snow = snow * smoothstep(float(c.get("snow_slope", 45.0)) + 5.0, float(c.get("snow_slope", 45.0)) - 5.0, slope)
    snow = snow * (0.4 + 0.6 * rain) * (1.0 - 0.5 * smoothstep(0.8, 1.0, out["sun"]) * smoothstep(snow_line + 2 * blend, snow_line, h))
    out["rain"] = rain
    out["snow"] = snow
    m = mat or {}
    talus = float(m.get("rock_slope", float(t.macro_params.get("talus", 38.0)) + 2.0))
    tree = float(m.get("grass_line", snow_line - 300.0 if climate else 1e9))
    # ground of one kind ends where slope, water and wear say so, never along one line of height or steepness
    n = fbm(x, y, t.seed, 240.0, 5, gain=0.6, salt=73)
    fine = fbm(x, y, t.seed, 28.0, 4, gain=0.6, salt=79)
    soil, bent = out["soil"], out["bent"]
    held = smoothstep(0.15, 1.5, soil + 0.4 * n)  # loose ground lies here
    damp = 0.35 + 0.45 * rain + 0.35 * smoothstep(0.5, 4.0, soil) - 0.35 * smoothstep(0.75, 1.0, out["sun"]) * float(m.get("sunburn", 0.6)) + 1.2 * max(float(m.get("grass", 1.0)) - 1.0, 0.0)  # over 1 it closes up
    grows = smoothstep(tree + 120.0, tree - 120.0, h + 90.0 * n) * np.clip(damp + 0.8 * n + 0.5 * fine, 0.0, 1.0)
    green = grows * min(float(m.get("grass", 1.0)), 1.0)
    talus = talus + 6.0 * green  # roots hold steeper ground
    rock = smoothstep(talus - 7.0, talus + 3.0, slope + 5.0 * n + 4.0 * fine - 5.0 * held)
    rock = np.maximum(rock, smoothstep(0.004, 0.02, -bent - 0.004 * n) * smoothstep(16.0, 28.0, slope) * (1.0 - held) * (1.0 - green))  # worn crests
    scree = held * (1.0 - rock) * smoothstep(17.0, 27.0, slope + 6.0 * n + 3.0 * fine) * (1.0 - 0.85 * green)
    if m.get("dry"):  # no standing water: craters and quarries stay empty
        out["water"] = np.full_like(h, np.nan)
        out.pop("shore", None)
    water = out["water"]
    shore = out.pop("shore", None)  # lake level reaching past each lake
    zero = np.zeros_like(h)
    bed, sandy = out.pop("bed", zero), out.pop("sandy", zero)
    lakeside = np.isfinite(water) | (False if shore is None else (h - shore) < 1.2 + 0.8 * n)  # under water or just above it
    stream = smoothstep(5.6, 6.8, np.log10(np.maximum(out["area"], 1.0)) + 0.3 * n) * smoothstep(9.0, 3.0, slope) * smoothstep(60.0, 0.0, out["to_water"])
    wash = np.clip(np.maximum(bed, 0.8 * stream) * float(m.get("sand", 1.0)), 0.0, 1.0)  # gravel and sand of rivers
    sand = np.clip(np.maximum(lakeside * 0.9, sandy) * float(m.get("sand", 1.0)), 0.0, 1.0)
    sand, gravel = np.maximum(sand, wash * (0.45 + 0.4 * np.clip(2.0 * fine, -1.0, 1.0))), wash * (1.0 - sand)
    rock, scree = rock * (1.0 - np.maximum(sand, gravel) * 0.9), np.maximum(scree * (1.0 - sand), gravel * (1.0 - sand))
    left = np.clip(1.0 - rock - scree - sand, 0.0, 1.0)
    grass = left * grows * smoothstep(np.maximum(talus, 38.0) + 2.0, np.maximum(talus, 38.0) - 7.0, slope + 5.0 * n)
    grass = np.minimum(grass * float(m.get("grass", 1.0)), left)
    dirt = np.clip(left - grass, 0.0, 1.0)
    w = np.stack([rock, scree, dirt, grass, sand, np.zeros_like(rock)], -1)
    w = w * (1.0 - snow)[..., None]
    w[..., 5] = snow
    tot = w.sum(-1, keepdims=True)
    w = np.where(tot > 1e-9, w / np.where(tot > 1e-9, tot, 1.0), np.eye(6)[2])
    for s in t.stages:
        if s["kind"] == "cover":
            w = _cover(t, s, out, w)
    out["materials"] = w


def _cover(t: Terrain, s: dict, out: dict, w: np.ndarray) -> np.ndarray:
    """One material where a painted area says so, its edge broken up by noise."""
    x, y = out["x"], out["y"]
    v = float(s.get("strength", 1.0)) * np.ones(np.shape(x))
    for m in (s.get("map"), s.get("mask")):
        if m:
            v = v * eval_mask(m, x, y, out, t.extent())
    rough = float(s.get("rough", 0.5))
    if rough > 0:
        n = fbm(x, y, t.seed, max(float(s.get("rough_size", 2.0)), 0.05), 4, salt=83)
        v = np.clip(v + rough * n * 4.0 * v * (1.0 - v), 0.0, 1.0)
    steep = float(s.get("holds", 90.0))
    if steep < 90.0:
        v = v * smoothstep(steep + 5.0, steep - 5.0, out["slope"])
    w = w * (1.0 - v)[..., None]
    w[..., MATERIALS.index(s["material"])] += v
    return w


_RAIN_CACHE: OrderedDict = OrderedDict()


def _rain(t: Terrain, c: dict, x, y):
    """Rain in [0, 1]: 1 where moist air arrives, less in the lee of ridges (rain shadow along the wind)."""
    if not c:
        return np.ones_like(x)
    k = (t._before(len(t.stages)), float(c.get("wind", 270.0)), float(c.get("shadow", 600.0)))
    grid = _RAIN_CACHE.get(k)
    if grid is None:
        grid = 1.0 - 0.75 * _erosion.lee(t.solve().height, k[1], k[2])
        with _CACHE_LOCK:
            _RAIN_CACHE[k] = grid
            while len(_RAIN_CACHE) > 8:
                _RAIN_CACHE.popitem(last=False)
    r = t.solve()
    gx, gy = r.grid_xy(x, y)
    return bilinear(grid, gx, gy)
