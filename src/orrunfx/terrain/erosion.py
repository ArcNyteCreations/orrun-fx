# SPDX-License-Identifier: GPL-3.0-or-later
"""Erosion: rivers that cut, gravel that comes to rest, slopes that slide, lakes (docs/TERRAIN.md "How it works").

``begin(terrain)`` makes the land a terrain starts from: uplift and starting relief, steered by its shapes, ranges and masks,
eroded coarse to fine. ``erode`` is the ``erode`` stage: it wears any land there is, imported or sculpted ones too. Both drive the
compiled ``Erosion`` (native/orrunfx-core/src/erode.rs) a few steps at a time, so the work says how far it is
(core/progress.py) and can be stopped, and give a :class:`Solved`: the grid every finer layer reads.

The land is worked out with a margin round it. Water has to leave somewhere, and where it does the ground is held still; with
the margin that happens outside the picture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import native, progress
from . import fmath
from .fmath import bicubic, bilinear, smoothstep
from .noise import fbm
from .shapes import Path, TerrainError, eval_mask, falloff, shape_profile, spline_poly

if TYPE_CHECKING:
    from .core import Terrain

#: What wears land down, for the start of a terrain and for the ``erode`` stage alike.
ROCK: dict[str, Any] = {
    "years": 2.0e6,
    "erodibility": 1.0,  # x the ordinary: a river draining 1 km2 wears a slope of 1 by 25 mm a year
    "m": 0.4,  # drainage area exponent (n = 1)
    "rock_variation": 0.0,  # 0 = one rock, 1 = patches ten times softer than others
    "gravel": 0.35,  # share of what is cut that can come to rest again: fans, valley floors
    "rest": 0.05,  # slope gravel rests at where 1 km2 drains
    "floors": 0.0,  # m of gravel in the bed of a big valley, level from side to side
    "talus": 36.0,  # degrees loose rock and soft beds hold
    "cliff": 60.0,  # degrees hard beds hold
    "beds": 0.0,  # m: thickness of rock layers, 0 = none
    "bed_contrast": 1.0,
    "dip": 0.01,
    "dip_direction": 20.0,
    "diffusion": 0.005,  # m2 / yr
    "lake_fill": 0.25,
    "lake_min_depth": 1.0,  # m: shallower hollows are not drawn as water
    "rain_variation": 0.0,  # patches of more and less rain
    "rain_shadow": 0.0,  # how much drier the lee of a range is
    "wind": 270.0,  # degrees the moist air blows toward
}
START: dict[str, Any] = {
    "uplift": 1.0,  # mm per year
    "uplift_scale": 4000.0,  # m: feature size of the uplift pattern
    "uplift_variation": 0.8,  # 0 = even uplift
    "base_relief": 120.0,  # m: relief of the starting ground (also the border heights)
    "base_scale": 6000.0,
    "steps": 60,  # steps on the coarsest level (finer levels take fewer)
    **ROCK,
}
STAGE: dict[str, Any] = {**ROCK, "years": 1.0e5, "steps": 16, "cell": 0.0}  # cell 0: the land's own
MARGIN = 0.125  # of the land's width, on every side
FINER = 0.08  # of a land's years, on the second level (the first has the rest)
FINEST = 0.03  # and on every finer one: enough for its own gullies, too little to make it another land
CHANNEL = 5.0e4  # m^2 a stream drains to be kept in ``Solved.channels``
COARSEST = 160  # a land of fewer cells across has no coarser level
DRAFT = 200  # cells across a draft
MOST = 4097  # cells across, margin not counted
_HASTE = 4.0  # steps in which a drawn crest that is too low is to be as high as asked
_DRY = 1000.0  # m under the ground: the water level where there is none
_SHORE = 2  # cells a lake's level reaches past it, so its shore is where the ground meets it


@dataclass
class Solved:
    """Worked-out land (rows = y, columns = x; sample (i, j) at ``x0 + i * cell, y0 + j * cell``)."""

    x0: float
    y0: float
    cell: float
    height: np.ndarray
    log_area: np.ndarray  # ln of the m^2 drained through each cell
    lake: np.ndarray  # water level (m), -inf where there is no lake
    wear: np.ndarray  # m of rock taken away
    soil: np.ndarray  # m of loose ground laid down
    before: np.ndarray  # the ground it began with
    channels: np.ndarray  # its rivers, a row a point: x, y (samples), m^2 drained, the row it runs to (-1: out)
    grids: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        sm = self.height
        for _ in range(3):
            q = np.pad(sm, 1, mode="edge")
            sm = (q[1:-1, 1:-1] * 4 + q[1:-1, 2:] + q[1:-1, :-2] + q[2:, 1:-1] + q[:-2, 1:-1]) / 8.0
        gy, gx = np.gradient(sm, self.cell)
        level = fmath.spread(np.where(np.isfinite(self.lake), self.lake, -1e9), _SHORE)
        from scipy.ndimage import distance_transform_edt

        wet = level > self.height
        big = self.channels[self.channels[:, 2] > 3.0e5]
        i, j = (np.clip(np.rint(big[:, k]).astype(int), 0, n - 1) for k, n in ((0, wet.shape[1]), (1, wet.shape[0])))
        wet[j, i] = True
        away = distance_transform_edt(~wet) * self.cell if wet.any() else np.full(self.height.shape, 1e6)
        self.grids = {"to_water": away, "gx": gx, "gy": gy, "curvature": laplacian(sm, self.cell),
                      "water": np.where(level > -1e8, level, self.height - _DRY)}

    def grid_xy(self, x, y):
        return (np.asarray(x, np.float64) - self.x0) / self.cell, (np.asarray(y, np.float64) - self.y0) / self.cell

    def layers(self, x, y) -> tuple[np.ndarray, dict]:
        """The height and what else is known at world places."""
        g = self.grids
        got = fmath.layers([self.height, self.log_area, g["gx"], g["gy"], self.wear, self.soil, g["water"], g["curvature"], g["to_water"]],
                           [True, True, True, True, False, False, False, False, False], *self.grid_xy(x, y))
        return got[0], {"area": fmath.fexp(got[1]), "gx": got[2], "gy": got[3], "wear": np.maximum(got[4], 0.0),
                        "soil": np.maximum(got[5], 0.0), "water": np.where(got[6] > got[0] - 0.5 * _DRY, got[6], -np.inf), "curvature": got[7], "to_water": got[8], "shore": got[6]}


def laplacian(h: np.ndarray, cell: float) -> np.ndarray:
    q = np.pad(h, 1, mode="edge")
    return (q[1:-1, 2:] + q[1:-1, :-2] + q[2:, 1:-1] + q[:-2, 1:-1] - 4.0 * h) / (cell * cell)


def frame(t: Terrain, cell: float = 0.0) -> tuple[int, float, float, float]:
    """(samples a side, x0, y0, cell) of the grid a terrain is worked out on, margin and all."""
    x0, y0, x1, _y1 = t.extent()
    wide = x1 - x0
    n = int(t.world["size"]) if cell <= 0 else int(round(wide / cell)) + 1
    n = min(max(n, 16), MOST, DRAFT if t.world.get("draft") else MOST)
    c = wide / (n - 1)
    pad = max(4, int(round((n - 1) * MARGIN)))
    return n + 2 * pad, x0 - pad * c, y0 - pad * c, c


def _xy(n: int, x0: float, y0: float, cell: float):
    return np.meshgrid(x0 + np.arange(n) * cell, y0 + np.arange(n) * cell)


def _ground(p: dict, seed: int, X, Y, h) -> tuple[np.ndarray, np.ndarray]:
    """How soft the rock is and how much it rains, each about 1."""
    soft = np.ones_like(X)
    v = float(p["rock_variation"])
    if v > 0:  # a few hard and soft bodies of rock, with sharp-ish borders as real contacts have
        soft = 10.0 ** (v * np.clip(2.2 * fbm(X, Y, seed, 1800.0, 4, salt=31), -0.7, 0.5))
    rain = np.ones_like(X)
    v = float(p["rain_variation"])
    if v > 0:
        rain = np.clip(1.0 + 2.0 * v * fbm(X, Y, seed, 3000.0, 3, salt=37), 0.05, 3.0)
    v = float(p["rain_shadow"])
    if v > 0:
        rain = rain * np.clip(1.0 - v * lee(h, float(p["wind"]), max(float(np.ptp(h)) * 0.5, 1.0)), 0.05, 1.0)
    return soft, rain


def lee(h: np.ndarray, wind: float, dries: float) -> np.ndarray:
    """0 where moist air arrives to 1 behind ground ``dries`` metres higher (the wind blows toward ``wind`` degrees)."""
    a = np.radians(wind)
    ny, nx = h.shape
    k = max(1, max(ny, nx) // 200)  # clouds don't feel single cells
    low = h[::k, ::k]
    J, I = np.mgrid[0:low.shape[0], 0:low.shape[1]].astype(np.float64)
    up = np.full(low.shape, -np.inf)
    for d in range(1, 64):
        up = np.maximum(up, bilinear(low, I - np.cos(a) * d, J - np.sin(a) * d))
    dry = np.clip((up - low) / dries, 0.0, 1.0)
    return bilinear(dry, *np.meshgrid(np.arange(nx) / k, np.arange(ny) / k)) if k > 1 else dry


class _Work:
    """How far a run of several levels is, for whoever waits for it."""

    def __init__(self, cells: list[int], steps: list[int], message: str):
        self.weigh, self.message = cells, message
        self.total, self.done = sum(c * (s + 3) for c, s in zip(cells, steps, strict=True)), 0

    def tell(self, level: int, steps: int) -> None:
        self.done += self.weigh[level] * steps
        progress.check()
        progress.report(int(1000 * self.done / max(self.total, 1)), 1000, self.message)


def _run(h, x0, y0, cell, p, uplift, soft, rain, soil, seed, steps, years, work: _Work, level: int, last: bool, sea: float = -1e30, sheet: float = 0.0, keep=None, crests=(), lifts=()):
    dip, way = float(p["dip"]), np.radians(float(p["dip_direction"]))
    beds = (float(p["beds"]), min(max(float(p["bed_contrast"]), 0.0), 1.0), dip * float(np.cos(way)), dip * float(np.sin(way))) if float(p["beds"]) > 0 else None
    c = np.ascontiguousarray
    e = native.core("Erosion").Erosion(c(h), cell, c(uplift), c(soft), c(rain), np.zeros(h.shape, bool), c(soil), int(seed) & 0xFFFFFFFF, beds)
    if keep is not None:
        e.keep(*(c(v) for v in keep))
    todo, bite = steps, max(1, int(3e6 / h.size))
    if crests:
        bite = 1 if level < 2 else bite
        e.push(c(sum(r.lift(v) for r, v in zip(crests, lifts, strict=True))))
    while todo > 0:
        n = min(bite, todo)
        e.run(n, years / steps, 1e-4 * float(p["erodibility"]) * 1e6 ** (0.4 - float(p["m"])), float(p["m"]), float(p["gravel"]), float(p["diffusion"]), float(p["talus"]),
              max(float(p["cliff"]), float(p["talus"])), float(p["lake_fill"]), sea, 0.9, float(p["rest"]), sheet)
        todo -= n
        if crests and level < 2 and todo:  # as long as a drawn crest is too low the ground under it rises faster, and slower when it is too high
            now, soon = e.result()[0], np.zeros_like(h)
            for r, v in zip(crests, lifts, strict=True):
                want = r.short(now, x0, y0, cell) / (_HASTE * years / steps)  # m a year that would make up for it in a few steps
                if level == 0:  # what it takes to keep it there, which the finer levels go on with
                    v[:] = np.maximum(v + want / 8.0, 0.0)
                soon = soon + r.lift(np.maximum(v + want, 0.0))
            e.push(c(soon))
        work.tell(level, n)
    if last and float(p["floors"]) > 0:
        e.valley_floors(float(p["floors"]), 3.0e5, 5.0e6)
    out = e.result()
    work.tell(level, 3)
    return [*out, e.channels(CHANNEL)] if last else out


def _lakes(level: np.ndarray, h: np.ndarray, cell: float, least: float) -> np.ndarray:
    """Lake levels without the puddles and the strips of still water behind every gravel bar: ``least`` metres deep, and open water
    some 5 cells (and 40 m) across somewhere."""
    from scipy import ndimage

    on = np.isfinite(level) & (level > h)
    lab, n = ndimage.label(on, structure=np.ones((3, 3)))
    if n == 0:
        return np.full_like(h, -np.inf)
    ids = np.arange(1, n + 1)
    deep = ndimage.maximum(np.where(on, level - h, 0.0), lab, index=ids)
    open_ = ndimage.maximum(ndimage.distance_transform_edt(np.pad(on, 1, mode="edge"))[1:-1, 1:-1], lab, index=ids)
    keep = np.concatenate([[False], (np.asarray(deep) >= least) & (np.asarray(open_) >= max(2.5, 20.0 / cell))])
    return np.where(keep[lab], level, -np.inf)


def _no_pits(top: np.ndarray) -> np.ndarray:
    """High plains without closed holes: ground between mesas is where water has run off, so it is open to the plain outside."""
    from scipy.ndimage import binary_dilation, binary_fill_holes

    high = np.pad(top > 0.5 * top.max(), 1)
    pits = (binary_fill_holes(high) & ~high)[1:-1, 1:-1]
    return np.where(binary_dilation(pits, iterations=6), np.maximum(top, top.max()), top) if pits.any() else top


@dataclass
class _Crest:
    """A drawn range: how much each place belongs to it, how far along it that is (0 to 1), and the heights its crest is to have."""

    near: np.ndarray
    along: np.ndarray
    path: Path
    levels: np.ndarray

    def lift(self, v: np.ndarray) -> np.ndarray:
        return self.near * np.interp(self.along, np.linspace(0.0, 1.0, len(v)), v)

    def short(self, h: np.ndarray, x0: float, y0: float, cell: float) -> np.ndarray:
        """Metres the crest is too low, along the line."""
        from scipy.ndimage import gaussian_filter1d

        s = np.linspace(0.0, self.path.length, len(self.levels))
        x, y = (np.interp(s, self.path.s, self.path.points[:, k]) for k in (0, 1))
        n = h.shape[0] - 1.0
        now = bilinear(h, np.clip((x - x0) / cell, 0.0, n), np.clip((y - y0) / cell, 0.0, n))
        return gaussian_filter1d(self.levels - now, max(len(s) / 40.0, 0.7), mode="nearest")


# -- the land a terrain starts from -----------------------------------------------------------------
def _steer(t: Terrain, X, Y, cell, h):
    """What the terrain's shapes, ranges, valleys and masks do: uplift and softness multipliers, heights to add, and the heights the ground is
    kept between, and the crests that are to come out at a height."""
    up, soft, add = np.ones_like(X), np.ones_like(X), np.zeros_like(X)
    least, most, crests = np.full_like(X, -np.inf), np.full_like(X, np.inf), []
    gy, gx = np.gradient(h, cell)
    lay = {"height": h, "slope": np.degrees(np.arctan(np.hypot(gx, gy))), "area": np.full_like(h, cell * cell), "curvature": laplacian(h, cell)}
    for f in t.features:
        k, much = f["kind"], float(f.get("strength", 1.0))
        if k == "shape":
            prof, mode = shape_profile(f, X, Y), f.get("mode", "stamp")
            if f["shape"] == "mesas":
                prof = _no_pits(prof)
            if mode == "uplift":
                up *= 1.0 + float(f.get("gain", 2.0)) * np.clip(prof / max(abs(float(f["height"])), 1e-6), -1.0, 1.0) * much
            else:
                add += prof * (much if mode == "stamp" else 1.0)
            if mode == "pin":  # harder rock: the land round it wears, it stays
                R = float(f["radius"]) * 1.05
                cx, cy = f.get("center", (0.0, 0.0))[:2]
                soft *= 0.01 ** (much * smoothstep(R * 1.25, R, np.hypot(X - cx, Y - cy)))
        elif k == "spline" and f["spline"] in ("ridge", "river"):
            path = Path(spline_poly(f, max(cell * 0.5, 1.0)))
            width, edge = float(f.get("width", 200.0)), float(f.get("soft", 300.0))
            levels = [float(v) for v in str(f.get("levels", "")).split()]
            bays = levels and f["spline"] == "river" and float(f.get("hard", 0.0)) <= 0.5  # a drawn valley: its sides go in and out, or a lake in it looks dug
            d, s = path.near(X, Y, width * (2.0 if bays else 0.5) + edge)
            if bays:
                d = np.maximum(d + 1.5 * width * smoothstep(0.0, 0.5 * width, d) * fbm(X, Y, t.seed, 4.0 * width, 4, salt=67), 0.0)
            w = falloff(d, width, edge) * much
            if levels and much > 0:
                z = np.interp(np.where(np.isfinite(d), s, 0.0), np.linspace(0.0, path.length, len(levels)), levels) if len(levels) > 1 else np.full_like(X, levels[0])
                on = d <= max(0.5 * width, 0.75 * cell)
            if f["spline"] == "ridge":
                crest = float(f.get("height", 150.0)) * (0.75 + 0.6 * fbm(X, Y, t.seed, max(width + edge, cell * 8), 4, salt=53))
                up *= 1.0 + float(f.get("gain", 1.5)) * w
                add += crest * w
                soft *= 1.0 - min(float(f.get("hard", 0.0)), 0.98) * w
                if levels and much > 0:
                    crests.append(_Crest(w, np.where(np.isfinite(d), s, 0.0) / path.length, path, np.asarray(levels)))
            else:  # a valley the water will follow
                if not levels:
                    up *= 1.0 - 0.8 * w
                    soft *= 1.0 + 2.0 * w
                add -= float(f.get("depth", 8.0)) * w + w * (float(f.get("grade", 0.004)) * s)
                if levels and much > 0:
                    if float(f.get("hard", 0.0)) > 0.5:  # a river's stops short of its end: the river or the sea it runs into lies in ground of its own
                        on &= s < path.length - 0.4 * width
                    most = np.where(on, np.minimum(most, z), most)
                    if float(f.get("hard", 0.0)) > 0.5:  # a river's bed: nor does anything wear it deeper
                        least = np.where(on, np.maximum(least, z - 1.0), least)
        elif k == "mask" and f.get("use", "uplift") != "strength":
            w = 1.0 + (float(f.get("gain", 2.0)) - 1.0) * eval_mask(f, X, Y, lay, t.extent())
            if f.get("use", "uplift") == "uplift":
                up *= w
            else:
                soft *= w
    return np.maximum(up, 0.0), np.maximum(soft, 0.0), add, (np.minimum(least, most), most) if np.isfinite(most).any() else None, crests


def begin(t: Terrain) -> Solved:
    """The land before the first stage."""
    p = {**START, **t.macro_params}
    # every land begins as its own draft does, on the same samples: the sharp one adds to the first look, it is not another land
    from scipy.ndimage import gaussian_filter

    levels = [frame(t)]
    rough = frame(t.draft())
    if levels[0][0] > 1.5 * rough[0]:
        between = max(int(round(np.log2((levels[0][0] - 1) / (rough[0] - 1)))), 1)
        n, x0, y0, cell = levels[0]
        levels = [((n - 1) // 2**k + 1, x0, y0, (n - 1) * cell / ((n - 1) // 2**k)) for k in range(between - 1, -1, -1)]
        levels.insert(0, rough)
    if levels[0][0] > COARSEST:
        n, x0, y0, cell = levels[0]
        levels.insert(0, ((n - 1) // 2 + 1, x0, y0, (n - 1) * cell / ((n - 1) // 2)))
    sizes = [v[0] for v in levels]
    steps = [max(int(p["steps"]) // (1 + k), min(12, int(p["steps"]))) for k in range(len(sizes))]
    work = _Work([m * m for m in sizes], steps, "Eroding the land")
    h = soil = wear = np.zeros(0)
    out: list[np.ndarray] = []
    first = np.zeros(0)
    lifts: list[np.ndarray] = []  # m a year along each drawn crest, found on the coarse levels
    for k, (m, x0, y0, c) in enumerate(levels):
        X, Y = _xy(m, x0, y0, c)
        if k:
            _m, fx, fy, fc = levels[k - 1]
            at = np.clip((X - fx) / fc, 0.0, _m - 1.0), np.clip((Y - fy) / fc, 0.0, _m - 1.0)
            if k == 1:  # what is one coarse cell wide would show as a square patch
                h = gaussian_filter(h, 0.7, mode="nearest")
            h, soil, wear = bicubic(h, *at), np.maximum(bilinear(soil, *at), 0.0), bilinear(wear, *at)
        base = float(p["base_relief"]) * (0.5 + 0.5 * fbm(X, Y, t.seed, float(p["base_scale"]), 5, salt=23))
        up, soft, add, keep, crests = _steer(t, X, Y, c, base if k == 0 else h)
        first = base + add
        if k == 0:
            h, soil, wear = first.copy(), np.zeros_like(X), np.zeros_like(X)
        rise = float(p["uplift"]) * 1e-3 * up * np.clip(1.0 + 1.6 * float(p["uplift_variation"]) * fbm(X, Y, t.seed, float(p["uplift_scale"]), 5, salt=11), 0.05, 3.0)
        rock, rain = _ground(p, t.seed, X, Y, h)
        years = float(p["years"]) * (1.0 - FINER if k == 0 else FINER if k == 1 else FINEST)
        lifts = lifts or [np.zeros(len(r.levels)) for r in crests]
        out = _run(h, x0, y0, c, p, rise, soft * rock, rain, soil, t.seed + k, steps[k], years, work, k, k == len(sizes) - 1, sheet=rough[3], keep=keep, crests=crests, lifts=lifts)
        h, soil, wear = out[0], out[4], wear + out[3]
    return Solved(x0, y0, c, h, out[1], _lakes(out[2], h, c, float(p["lake_min_depth"])), wear, soil, first, out[5])


# -- the erode stage ----------------------------------------------------------------------------------
def erode(t: Terrain, stage: dict, ground) -> Solved:
    """Wear the land that is there: ``ground(X, Y, step)`` gives its height and layers on a grid."""
    p = {**STAGE, **stage}
    n, x0, y0, cell = frame(t, float(p["cell"]))
    if n > MOST * (1 + 2 * MARGIN) + 1:
        raise TerrainError("erosion this fine needs over 4096 cells across: raise its cell or make the land smaller")
    X, Y = _xy(n, x0, y0, cell)
    h, lay = ground(X, Y, cell)
    steps = max(1, int(p["steps"]))
    work = _Work([n * n], [steps], "Eroding the land")
    rock, rain = _ground(p, t.seed + 7, X, Y, h)
    at = next((i for i, s in enumerate(t.stages) if s == stage), len(t.stages))
    sea = max((float(s.get("level", 0.0)) for s in t.stages[:at] if s["kind"] == "sea"), default=-1e30)  # no river cuts deeper than the sea it runs to
    out = _run(h, x0, y0, cell, p, np.zeros_like(h), rock, rain, np.maximum(lay["soil"], 0.0), t.seed + 101, steps, float(p["years"]), work, 0, True, sea)
    return Solved(x0, y0, cell, out[0], out[1], _lakes(out[2], out[0], cell, float(p["lake_min_depth"])), np.maximum(lay["wear"], 0.0) + out[3], out[4], h, out[5])
