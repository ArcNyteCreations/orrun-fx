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
from typing import Any
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import detail as _detail
from . import grading as _grading
from . import macro as M
from . import heightmap as _heightmap
from . import patterns as _patterns
from . import phasor as _phasor
from .fmath import bicubic, bilinear, fatan2, fexp, flog, smoothstep
from .noise import fbm, ridged
from .shapes import TerrainError, eval_mask, falloff, polyline_query, shape_profile, spline_poly

WORLD_DEFAULTS = {"seed": 1, "size": 256, "cell": 30.0}
MACRO_DEFAULTS = {
    "uplift": 1.0,  # mm per year
    "uplift_scale": 4000.0,  # m: feature size of the uplift pattern
    "uplift_variation": 0.8,  # 0 = even uplift
    "base_relief": 120.0,  # m: relief of the starting ground (also the border heights)
    "base_scale": 6000.0,
    "erodibility": 1.0,  # x 1e-4 (K in m^(1-2m) / yr)
    "m": 0.4,  # drainage area exponent (n = 1)
    "years": 2.0e6,
    "steps": 60,  # implicit steps on the coarsest level (finer levels take fewer)
    "levels": 3,  # coarse to fine levels (each twice the last)
    "diffusion": 0.005,  # m^2 / yr hillslope diffusion
    "talus": 38.0,  # degrees: thermal erosion's angle of repose
    "talus_variation": 4.0,  # degrees the angle of repose wanders (rock strength)
    "thermal_iterations": 20,
    "lake_fill": 0.25,
    "lake_min_depth": 1.0,  # m: shallower hollows are not drawn as water
    "lake_min_cells": 4,
}
SHAPE_STAGES = ("detail", "amplify", "strata", "noise", "pattern", "image")
SURFACE_STAGES = ("climate", "material", "scatter", "cliffs", "snow", "cover")  # cliffs: 3D, built with the bricks (cliffs.py); snow: snow.py
CHANNEL_AREA = 1.0e5  # m^2: above this a cell is a channel (no hillslope diffusion)
MATERIALS = ("rock", "scree", "dirt", "grass", "sand", "snow")
HIDDEN_LAYERS = ("gx", "gy")  # internal layers a raster or sample does not return
_MACRO_CACHE: OrderedDict = OrderedDict()
_CACHE_LOCK = threading.RLock()
_MACRO_MAX = 8


@dataclass
class MacroResult:
    """The solved macro grid (rows = y, columns = x; point (i, j) at ``x0 + i * cell, y0 + j * cell``)."""

    x0: float
    y0: float
    cell: float
    height: np.ndarray
    area: np.ndarray  # m^2 drained through each cell
    water: np.ndarray  # lake level (m), -inf where no lake
    eroded: np.ndarray  # m of rock taken away
    debris: np.ndarray  # m deposited by thermal erosion and lake infill
    ground0: np.ndarray  # the starting ground with shapes stamped (pin targets are relative to it)
    rcv: Any = field(repr=False, default=None)
    extra: dict = field(default_factory=dict, repr=False)

    def grid_xy(self, x, y):
        return (np.asarray(x, np.float64) - self.x0) / self.cell, (np.asarray(y, np.float64) - self.y0) / self.cell


def _k(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=float).encode()).hexdigest()


class Terrain:
    """An immutable terrain recipe (see the module doc)."""

    __slots__ = ("_key", "_snow", "features", "macro_params", "stages", "world")

    def __init__(self, world: dict | None = None, macro: dict | None = None, features=(), stages=()):
        w = dict(WORLD_DEFAULTS)
        w.update(world or {})
        if int(w["size"]) < 16 or int(w["size"]) > 2048:
            raise TerrainError("the macro grid must be 16 to 2048 cells across")
        if float(w["cell"]) <= 0:
            raise TerrainError("the macro cell must be above 0 m")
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

    # -- macro ----------------------------------------------------------------------------------
    def solve(self) -> MacroResult:
        k = self.macro_key()
        with _CACHE_LOCK:  # the map preview solves on a worker thread
            hit = _MACRO_CACHE.get(k)
            if hit is not None:
                _MACRO_CACHE.move_to_end(k)
                return hit
        res = _solve(self)
        with _CACHE_LOCK:
            _MACRO_CACHE[k] = res
            while len(_MACRO_CACHE) > _MACRO_MAX:
                _MACRO_CACHE.popitem(last=False)
        return res

    # -- fine sampling --------------------------------------------------------------------------
    def _base(self, x, y) -> tuple[np.ndarray, dict]:
        r = self.solve()
        gx, gy = r.grid_xy(x, y)
        h = bicubic(r.height, gx, gy)
        la = r.extra["log_area"]
        layers = {
            "area": fexp(bicubic(la, gx, gy)),
            "eroded": np.maximum(bilinear(r.eroded, gx, gy), 0.0),
            "debris": np.maximum(bilinear(r.debris, gx, gy), 0.0),
            "water": bilinear(r.extra["water_fill"], gx, gy),
            "gx": bicubic(r.extra["sgx"], gx, gy),
            "gy": bicubic(r.extra["sgy"], gx, gy),
            "curvature": bilinear(r.extra["curv"], gx, gy),
            "shore": r.extra["shore"][np.clip(np.rint(gy).astype(np.int64), 0, r.height.shape[0] - 1),
                                      np.clip(np.rint(gx).astype(np.int64), 0, r.height.shape[1] - 1)],
        }
        return h, layers

    def _eval(self, x, y, upto: int | None = None, step: float = 0.0) -> tuple[np.ndarray, dict]:
        """Height and layers at (x, y) after the shape stages before index ``upto``. ``step`` (metres between
        samples, 0 = full detail) drops what a grid that coarse cannot show: detail erosion finer than a quarter
        of the step and ravine octaves shorter than two steps (level of detail, the same for every tile)."""
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        h, layers = self._base(x, y)
        stages = self.stages if upto is None else self.stages[:upto]
        for i, s in enumerate(stages):
            k = s["kind"]
            if k not in SHAPE_STAGES:
                continue
            strength = 1.0
            if s.get("mask"):
                lay = dict(layers, height=h, slope=_macro_slope(layers))
                strength = eval_mask(s["mask"], x, y, lay, self.extent())
            if k == "detail":
                if step <= float(s.get("cell", self.cell / 8.0)) * 4.0:
                    h = h + strength * self._detail(i, s, x, y)
            elif k == "amplify":
                h = h + _phasor.amplify(x, y, layers["gx"], layers["gy"], s, self.seed, strength, step)
            elif k == "strata":  # benches show on slopes; flat ground is left alone
                gx, gy = layers["gx"], layers["gy"]
                on = smoothstep(float(s.get("min_slope", 0.08)), float(s.get("min_slope", 0.08)) * 3.0,
                                np.sqrt(gx * gx + gy * gy))
                h = h + strength * on * _strata(h, x, y, s, self.seed)
            elif k == "noise":
                h = h + strength * _noise(x, y, s, self.seed)
            elif k == "pattern":
                h = _patterns.apply(h, x, y, s, self.seed, strength, self.extent(), step)
            elif k == "image":
                h = _heightmap.apply(h, x, y, s, strength)
        for f in self.features:  # roads flatten last, at full resolution
            if f["kind"] == "spline" and f["spline"] == "road":
                h = _road(self, f, x, y, h)
            elif f["kind"] == "grading":
                h = _grading.graded(f, x, y, h)
        water = layers["water"]
        layers["water"] = np.where(water > h, water, -np.inf)
        return h, layers

    def _detail(self, i: int, s: dict, x, y) -> np.ndarray:
        cell = float(s.get("cell", self.cell / 8.0))
        bare = Terrain(self.world, self.macro_params, [f for f in self.features if f["kind"] != "grading"], self.stages[:i])
        prefix_key = _k({"t": bare.recipe(), "s": s})
        p = dict(s, coarse_cell=self.cell)

        def prefix(X, Y):
            return bare._eval(X, Y)[0]

        def area_of(X, Y):
            r = self.solve()
            gx, gy = r.grid_xy(X, Y)
            return fexp(bicubic(r.extra["log_area"], gx, gy))

        return _detail.delta(prefix_key, x, y, cell, prefix, area_of, p)

    def sample(self, x, y) -> dict:
        """Height (m) and base layers at world points: ``height``, ``area`` (m^2), ``water`` (lake level or
        -inf), ``eroded``, ``debris``."""
        h, layers = self._eval(x, y)
        out = {"height": h}
        out.update({k: v for k, v in layers.items() if k not in HIDDEN_LAYERS and k != "shore"})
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
        out = {k: v[1:-1, 1:-1] for k, v in layers.items() if k not in HIDDEN_LAYERS}
        out["height"] = h[1:-1, 1:-1]
        out["slope"] = np.degrees(fatan2(g, 1.0))
        out["curvature"] = (h[1:-1, 2:] + h[1:-1, :-2] + h[2:, 1:-1] + h[:-2, 1:-1] - 4.0 * h[1:-1, 1:-1]) / (st * st)
        nz = 1.0 / np.sqrt(1.0 + g * g)
        out["normal"] = np.stack([-dzdx * nz, -dzdy * nz, nz], -1)
        out["x"] = X[1:-1, 1:-1]
        out["y"] = Y[1:-1, 1:-1]
        if surface:
            _surface(self, out)
            if snowy:
                snow.add(self, out, bare[1:-1, 1:-1], st)
        out.pop("shore", None)
        return out


# -------------------------------------------------------------------------------------------------
# the macro solve
# -------------------------------------------------------------------------------------------------
def _level_grid(t: Terrain, n: int):
    x0, y0, x1, _ = t.extent()
    cell = (x1 - x0) / (n - 1)
    xs = x0 + np.arange(n) * cell
    X, Y = np.meshgrid(xs, y0 + np.arange(n) * cell)
    return X, Y, cell


def _features_on(t: Terrain, X, Y, cell, h, layers_h=None):
    """Uplift multiplier, erodibility multiplier, stamped heights and the pin / carve list on one grid."""
    up = np.ones_like(X)
    kmul = np.ones_like(X)
    stamp = np.zeros_like(X)
    pins = []
    gy_, gx_ = np.gradient(h, cell)
    lay = {"height": h, "slope": np.degrees(np.arctan(np.hypot(gx_, gy_))), "area": np.full_like(h, cell * cell),
           "curvature": _laplacian(h, cell)}
    if layers_h is not None:
        lay.update(layers_h)
    for f in t.features:
        k = f["kind"]
        if k == "shape":
            prof = shape_profile(f, X, Y)
            mode = f.get("mode", "stamp")
            if mode == "stamp":
                stamp += prof * float(f.get("strength", 1.0))
            elif mode == "uplift":
                H = max(abs(float(f["height"])), 1e-6)
                up *= 1.0 + float(f.get("gain", 2.0)) * np.clip(prof / H, -1.0, 1.0) * float(f.get("strength", 1.0))
            else:  # pin
                R = float(f["radius"])
                cx, cy = f.get("center", (0.0, 0.0))[:2]
                inside = smoothstep(R, R * 0.85, np.hypot(X - cx, Y - cy))
                stamp += prof
                pins.append(("pin", prof, inside * float(f.get("strength", 0.5))))
        elif k == "spline":
            poly = spline_poly(f, cell * 0.5)
            d, s = polyline_query(poly, X, Y)
            w = falloff(d, float(f.get("width", 200.0)), float(f.get("soft", 300.0))) * float(f.get("strength", 1.0))
            kind = f["spline"]
            if kind == "ridge":
                up *= 1.0 + float(f.get("gain", 1.5)) * w
                stamp += float(f.get("height", 150.0)) * w
            elif kind == "river":
                up *= 1.0 - 0.8 * w
                kmul *= 1.0 + 2.0 * w
                end = poly[-1]
                near = np.hypot(X - end[0], Y - end[1]) < max(cell * 2.0, 1.0)
                h_end = float(h[near].min()) if near.any() else float(h.min())
                pins.append(("river", f, h_end, d, s, w))
        elif k == "mask":
            use = f.get("use", "uplift")
            if use == "strength":
                continue
            wv = eval_mask(f, X, Y, lay, t.extent())
            gain = float(f.get("gain", 2.0))
            if use == "uplift":
                up *= 1.0 + (gain - 1.0) * wv
            elif use == "erodibility":
                kmul *= 1.0 + (gain - 1.0) * wv
    return np.maximum(up, 0.0), np.maximum(kmul, 0.0), stamp, pins


def _apply_pins(h, ground0, pins, X, Y, cell):
    for p in pins:
        if p[0] == "pin":
            w = p[2]
            h = h + w * (ground0 - h)
        else:
            # the bed falls at ``grade`` toward the downstream end (its height fixed when the level starts)
            _, f, h_end, d, s, w = p
            grade = float(f.get("grade", 0.004))
            target = h_end + grade * (np.max(s) - s)
            half = max(float(f.get("width", 200.0)) * 0.5, 1e-6)
            bank = float(f.get("depth", 8.0)) * (np.minimum(d / half, 1.5) ** 2) - float(f.get("depth", 8.0))
            tgt = np.minimum(h, target + bank)
            h = h + w * (tgt - h)
    return h


def _uplift_base(t: Terrain, X, Y):
    p = t.macro_params
    n = fbm(X, Y, t.seed, float(p["uplift_scale"]), 5, salt=11)
    return float(p["uplift"]) * 1e-3 * np.clip(1.0 + float(p["uplift_variation"]) * n * 1.6, 0.05, 3.0)


def _ground_base(t: Terrain, X, Y):
    p = t.macro_params
    return float(p["base_relief"]) * (0.5 + 0.5 * fbm(X, Y, t.seed, float(p["base_scale"]), 4, salt=23))


def _solve(t: Terrain) -> MacroResult:
    p = t.macro_params
    size = int(t.world["size"])
    L = max(1, int(p["levels"]))
    sizes = [max(16, (size - 1) // (1 << (L - 1 - k)) + 1) for k in range(L)]
    sizes[-1] = size
    K0 = 1e-4 * float(p["erodibility"])
    m = float(p["m"])
    h: np.ndarray | None = None
    eroded = debris = np.zeros(0)
    X = Y = np.zeros(0)
    cell = t.cell
    ground0 = np.zeros(0)
    for lvl, n in enumerate(sizes):
        X, Y, cell = _level_grid(t, n)
        base = _ground_base(t, X, Y)
        if h is None:
            h = base.copy()
            up, kmul, stamp, pins = _features_on(t, X, Y, cell, h)
            h = h + stamp
            eroded = np.zeros_like(h)
            debris = np.zeros_like(h)
        else:  # bicubic up from the last level (same world box)
            prev, pe, pd, pn = h, eroded, debris, h.shape[0]
            gx = (X - X[0, 0]) / (X[0, -1] - X[0, 0]) * (pn - 1)
            gy = (Y - Y[0, 0]) / (Y[-1, 0] - Y[0, 0]) * (pn - 1)
            h = bicubic(prev, gx, gy)
            eroded = bilinear(pe, gx, gy)
            debris = bilinear(pd, gx, gy)
            up, kmul, stamp, pins = _features_on(t, X, Y, cell, h)
        ground0 = base + stamp
        fixed = M.border_mask(h.shape)
        h = np.where(fixed, ground0, h)
        U = np.where(fixed, 0.0, _uplift_base(t, X, Y) * up)
        Kf = K0 * kmul
        steps = max(1, int(p["steps"]) // (1 + lvl))
        years = float(p["years"]) * (1.0 if lvl == 0 else 0.3)
        dt = years / steps
        for _ in range(steps):
            h = _apply_pins(h, ground0, pins, X, Y, cell)
            r = M.route(h, cell)
            a = M.accumulate(r.rcv, r.groups, np.full(h.size, cell * cell))
            before = h + U * dt
            h = M.stream_power(h, r, a, U, Kf, m, dt, float(p["lake_fill"]))
            eroded += np.maximum(before - h, 0.0)
            debris += np.maximum(h - before, 0.0)
            hill = smoothstep(CHANNEL_AREA, CHANNEL_AREA * 0.1, a.reshape(h.shape))  # hillslopes, not channels
            h = M.diffuse(h, float(p["diffusion"]), dt, cell, fixed, hill)
        h = _apply_pins(h, ground0, pins, X, Y, cell)
    assert h is not None  # at least one level ran
    # a talus angle that wanders a few degrees (rock strength varies) so slopes do not end in flat facets
    talus = float(p["talus"]) + float(p.get("talus_variation", 4.0)) * fbm(X, Y, t.seed, 600.0, 3, salt=31)
    h, deb = M.thermal(h, talus, cell, int(p["thermal_iterations"]))
    debris += deb
    r = M.route(h, cell)
    a = M.accumulate(r.rcv, r.groups, np.full(h.size, cell * cell)).reshape(h.shape)
    x0, y0 = float(X[0, 0]), float(Y[0, 0])
    res = MacroResult(x0, y0, cell, h, a, r.level, eroded, debris, ground0, r.rcv)
    # smoothed slope for ravine orientation, log area for interpolation, lake level filled for interpolation
    sm = h.copy()
    for _ in range(3):
        q = np.pad(sm, 1, mode="edge")
        sm = (q[1:-1, 1:-1] * 4 + q[1:-1, 2:] + q[1:-1, :-2] + q[2:, 1:-1] + q[:-2, 1:-1]) / 8.0
    sgy, sgx = np.gradient(sm, cell)
    res.extra["sgx"], res.extra["sgy"] = sgx, sgy
    res.extra["log_area"] = flog(a)
    lake = _real_lakes(h, r, float(p.get("lake_min_depth", 1.0)), int(p.get("lake_min_cells", 4)))
    res.water = np.where(lake, r.level, -np.inf)
    res.extra["water_fill"] = np.where(lake, r.level, h - 1000.0)  # steep fall-off: shores stay within a cell
    res.extra["lake"] = lake
    # the lake level reaching one cell past each lake (shore sand), -1e9 elsewhere; and the macro curvature
    shore = np.where(lake, r.level, -1e9)
    q = np.pad(shore, 1, mode="constant", constant_values=-1e9)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            shore = np.maximum(shore, q[1 + dj:1 + dj + h.shape[0], 1 + di:1 + di + h.shape[1]])
    res.extra["shore"] = shore
    res.extra["curv"] = _laplacian(h, cell)
    return res


def _laplacian(h: np.ndarray, cell: float) -> np.ndarray:
    q = np.pad(h, 1, mode="edge")
    return (q[1:-1, 2:] + q[1:-1, :-2] + q[2:, 1:-1] + q[:-2, 1:-1] - 4.0 * h) / (cell * cell)


def _real_lakes(h, r, min_depth: float, min_cells: int) -> np.ndarray:
    """Lake cells, leaving out puddles: lakes shallower than ``min_depth`` or smaller than ``min_cells``."""
    from scipy import ndimage

    lab, n = ndimage.label(r.lake, structure=np.ones((3, 3)))
    if n == 0:
        return r.lake
    depth = np.where(r.lake, r.level - h, 0.0)
    deepest = ndimage.maximum(depth, lab, index=np.arange(1, n + 1))
    cells = ndimage.sum(np.ones_like(depth), lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], (np.asarray(deepest) >= min_depth) & (np.asarray(cells) >= min_cells)])
    return keep[lab]


# -------------------------------------------------------------------------------------------------
# fine stages
# -------------------------------------------------------------------------------------------------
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


def _noise(x, y, s, seed):
    amp = float(s.get("amplitude", 2.0))
    scale = float(s.get("scale", 40.0))
    oct_ = int(s.get("octaves", 4))
    if s.get("type", "fbm") == "ridged":
        return amp * (ridged(x, y, seed, scale, oct_, salt=61) - 0.5) * 2.0
    return amp * fbm(x, y, seed, scale, oct_, salt=61)


_ROAD_CACHE: dict = {}


def _road(t: Terrain, f: dict, x, y, h):
    k = (t.macro_key(), json.dumps(f, sort_keys=True, default=float))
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
        prof = (poly, s, zs)
        _ROAD_CACHE[k] = prof
    poly, s, zs = prof
    d, arc = polyline_query(poly, x, y)
    w = falloff(d, float(f.get("width", 8.0)), float(f.get("soft", 12.0))) * float(f.get("strength", 1.0))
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
    snow = snow * (0.4 + 0.6 * rain)
    out["rain"] = rain
    out["snow"] = snow
    m = mat or {}
    talus = float(m.get("rock_slope", t.macro_params.get("talus", 38.0) - 6.0))
    tree = float(m.get("grass_line", snow_line - 300.0 if climate else 1e9))
    rock = smoothstep(talus - 8.0, talus + 2.0, slope)
    scree = smoothstep(0.3, 3.0, out["debris"]) * (1.0 - rock) * smoothstep(8.0, 20.0, slope)
    if m.get("dry"):  # no standing water: craters and quarries stay empty
        out["water"] = np.full_like(h, np.nan)
        out.pop("shore", None)
    water = out["water"]
    shore = out.pop("shore", None)
    lakeside = np.isfinite(water) | (False if shore is None else (h - shore) < 2.0)  # under water or just above it
    flow_bed = smoothstep(5.5, 7.0, np.log10(np.maximum(out["area"], 1.0))) * smoothstep(10.0, 3.0, slope)
    sand = np.maximum(lakeside.astype(float), flow_bed) * (1.0 - rock) * float(m.get("sand", 1.0))
    left = np.clip(1.0 - rock - scree - sand, 0.0, 1.0)
    grass = left * smoothstep(tree + 100.0, tree - 100.0, h) * (0.3 + 0.7 * rain) * smoothstep(30.0, 18.0, slope)
    grass = grass * float(m.get("grass", 1.0))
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
    k = (t.macro_key(), float(c.get("wind", 270.0)), float(c.get("shadow", 600.0)))
    grid = _RAIN_CACHE.get(k)
    if grid is None:
        r = t.solve()
        h = r.height
        ang = np.radians(k[1])
        ux, uy = np.cos(ang), np.sin(ang)  # wind blows toward (ux, uy)
        ny, nx = h.shape
        J, I = np.mgrid[0:ny, 0:nx].astype(np.float64)
        up = np.full(h.shape, -np.inf)
        for d in range(1, 64):
            up = np.maximum(up, bilinear(h, I - ux * d, J - uy * d))
        grid = 1.0 - 0.75 * np.clip((up - h) / k[2], 0.0, 1.0)
        with _CACHE_LOCK:
            _RAIN_CACHE[k] = grid
            while len(_RAIN_CACHE) > 8:
                _RAIN_CACHE.popitem(last=False)
    r = t.solve()
    gx, gy = r.grid_xy(x, y)
    return bilinear(grid, gx, gy)
