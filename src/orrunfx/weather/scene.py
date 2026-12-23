# SPDX-License-Identifier: GPL-3.0-or-later
"""A scene's ``Weather`` object as solver settings, the ground it falls on (the scene's field models seen from above),
and the checks that refuse weather the solver could not build."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..scene.scene import WEATHER_FALL, FieldCollider, Scene, Weather
from .cover import names as cover_names
from .sounding import KINDS, Sounding, build

MAX_GROUND = 1024  # columns a side
FINE = 18.0  # [m] a landscape's snow is drawn in columns no wider than this
DRIFT = 0.4  # a storm sails with the wind at the ground plus this share of the shear (measured on the storm preset)
MAX_SKY_CELLS = 2_000_000_000  # of the whole box; only awake tiles cost memory


# -- the air -------------------------------------------------------------------------------------------------------
def sounding_of(w: Weather) -> Sounding:
    """The still sky a Weather starts from."""
    kw = dict(humidity=w.humidity, wind=w.wind, wind_direction=w.wind_direction, shear=w.wind_shear, altitude=w.altitude)
    temperature = None
    if w.warmer:
        own = build(w.sky, altitude=w.altitude).at(np.zeros(1))["T"][0]
        temperature = float(own) - 273.15 + w.warmer
    return build(w.sky, temperature=temperature, **kw)


def triggers(w: Weather, mid) -> tuple:
    """The warm lumps that start a storm: the big one in the middle, and ``trigger_count`` - 1 smaller and weaker ones
    scattered round it, upwind by as far as they sail during the head start (``DRIFT``), so that the grown storm stands
    over the middle of the sky. Storms grow in clusters: towers of every age that share one ice top (Weisman and Klemp 1986)."""
    from .vk import Bubble

    if w.trigger_warm <= 0.0:
        return ()
    speed = (w.wind + DRIFT * w.wind_shear) * 60.0 * w.head_start
    turn = math.radians(w.wind_direction)
    side = 0.35 * min(w.hi[0] - w.lo[0], w.hi[1] - w.lo[1])  # (they still have to start well inside the box)
    back = round(min(max(speed, -side), side) / w.cell) * w.cell
    mid = (mid[0] - back * math.cos(turn), mid[1] - back * math.sin(turn))
    rng = np.random.default_rng(w.seed + 77)
    out = []
    for k in range(w.trigger_count):
        size, far, turn = 1.0, 0.0, 0.0
        if k:
            size = rng.uniform(0.35, 0.75)
            far, turn = w.trigger_radius * rng.uniform(1.0, 2.4), 2.4 * k + rng.uniform(-0.5, 0.5)  # golden angle
        r = size * w.trigger_radius
        high = w.trigger_height * (1.0 if not k else 0.85)
        out.append(Bubble((mid[0] + far * math.cos(turn), mid[1] + far * math.sin(turn), w.lo[2] + high),
                          (r, r, min(r, max(high, w.cell))), w.trigger_warm * (0.6 + 0.4 * size)))
    return tuple(out)


def settings_of(w: Weather):
    """``vk.WeatherSettings`` of a scene's Weather."""
    from .vk import WeatherSettings

    mid = (0.5 * (w.lo[0] + w.hi[0]), 0.5 * (w.lo[1] + w.hi[1]))
    bubbles = triggers(w, mid)
    side = min(w.hi[0] - w.lo[0], w.hi[1] - w.lo[1])
    return WeatherSettings(lo=tuple(w.lo), hi=tuple(w.hi), dx=w.cell, sounding=sounding_of(w), bubbles=bubbles,
                           heat=w.ground_heat, evaporation=w.ground_moisture, patch=w.patch_size, patchiness=w.patchiness,
                           lift=w.lift, edge=0.15 * side, max_tiles=w.max_tiles, seed=w.seed)


# -- the ground ----------------------------------------------------------------------------------------------------
def height_map(distance, bounds, lo_xy, cell: float, shape: tuple[int, int], floor: float) -> np.ndarray:
    """Height (ny, nx) of the highest surface of a signed distance in every column, ``floor`` where there is none:
    rays straight down, stepping by the distance, then halving onto the surface."""
    ny, nx = shape
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    out = np.full(shape, floor, np.float64)
    x, y = lo_xy[0] + (np.arange(nx) + 0.5) * cell, lo_xy[1] + (np.arange(ny) + 0.5) * cell
    i, j = np.flatnonzero((x > lo[0]) & (x < hi[0])), np.flatnonzero((y > lo[1]) & (y < hi[1]))
    if not len(i) or not len(j) or hi[2] <= floor:
        return out
    J, I = (a.ravel() for a in np.meshgrid(j, i, indexing="ij"))
    p = np.stack([x[I], y[J], np.full(len(I), hi[2] + 0.5 * cell)], 1)
    bottom = max(floor, lo[2])
    least = 0.1 * min(cell, max(hi[2] - bottom, cell) / 16)  # a grazed edge may not stop the ray
    act = np.arange(len(p))
    above = p[:, 2].copy()
    hit = np.zeros(len(p), bool)
    while len(act):
        d = np.asarray(distance(p[act]), np.float64)
        inside = d <= 0.0
        hit[act[inside]] = True
        act, d = act[~inside], d[~inside]
        above[act] = p[act, 2]
        p[act, 2] -= np.maximum(0.7 * d, least)  # (a field's distance may run ahead of the true one)
        act = act[p[act, 2] > bottom]
    k = np.flatnonzero(hit)
    under = p[k, 2].copy()
    for _ in range(12):
        m = 0.5 * (above[k] + under)
        q = p[k].copy()
        q[:, 2] = m
        d = np.asarray(distance(q), np.float64) <= 0.0 if len(k) else np.zeros(0, bool)
        under, above[k] = np.where(d, m, under), np.where(d, above[k], m)
    out[J[k], I[k]] = np.maximum(under, floor)
    return out


def surfaces_of(scene: Scene, w: Weather) -> list:
    """What the weather lies on, as (distance, (lo, hi)): the ``surface`` node's field, else the field colliders."""
    from ..solvers.animated import _quat_from_euler

    if w.surface:
        c = FieldCollider(name=w.surface, node=w.surface)
        f = _field(scene, c)
        return [(f.distance, f.bounds())]
    out = []
    for c in scene.field_colliders:
        if c.keys:
            continue  # a moving part gives no shelter that stays
        f = _field(scene, c)
        lo, hi = (np.asarray(v, float) for v in f.bounds())
        R = _matrix(np.asarray(_quat_from_euler(c.rotation), float))
        t = np.asarray(c.position, float)
        corners = np.array([[a, b, d] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])]) @ R.T + t
        out.append((lambda p, f=f, R=R, t=t: f.distance((np.asarray(p, float) - t) @ R), (corners.min(0), corners.max(0))))
    return out


def _matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _field(scene: Scene, c: FieldCollider):
    from ..core import nodegraph as G
    from ..fields.model import FieldModel
    from ..fields.physical import part_field

    graph = scene.graph or {"nodes": {}}
    if c.node not in graph["nodes"]:
        raise ValueError(f"weather: no node {c.node!r} to lie on")
    g = G.Graph(graph)
    outs = [s for s in g.type_of(c.node).outputs if s.type == "field"]
    if not outs:
        raise ValueError(f"weather: node {c.node!r} is not a field model")
    f = g.evaluate(c.node, {}, 0.0, float(scene.settings.fps))[outs[0].name]
    if not isinstance(f, FieldModel):
        raise ValueError(f"weather: node {c.node!r} gave no field model")
    return part_field(f, c.part) if c.part else f


def ground_grid(w: Weather) -> tuple[tuple[float, float], float, int]:
    """(corner of the patch, column width, columns a side)."""
    n = max(4, round(w.ground_size / w.ground_cell))
    cell = w.ground_size / n
    return (w.ground_center[0] - 0.5 * w.ground_size, w.ground_center[1] - 0.5 * w.ground_size), cell, n


def ground_height(surfaces: list, w: Weather) -> np.ndarray:
    lo_xy, cell, n = ground_grid(w)
    h = np.full((n, n), float(w.ground_center[2]))
    for dist, bounds in surfaces:
        h = np.maximum(h, height_map(dist, bounds, lo_xy, cell, (n, n), float(w.ground_center[2])))
    return h


def fine_ground_height(surfaces: list, w: Weather) -> np.ndarray | None:
    """``ground_height`` in columns narrower than a landscape's own shape needs, to draw snow on it: None where the
    patch's own columns do (``FINE``)."""
    lo_xy, cell, n = ground_grid(w)
    k = min(math.ceil(cell / FINE), MAX_GROUND // n)
    if not surfaces or k < 2 or cell <= FINE:
        return None
    return ground_height(surfaces, replace(w, ground_cell=cell / k))


def land_height(surfaces: list, w: Weather) -> np.ndarray | None:
    """The surface's height [m] above the sky box's floor in every column of the simulated air."""
    if not w.land or not surfaces:
        return None
    ny, nx = (math.ceil((w.hi[a] - w.lo[a]) / w.cell - 1e-6) for a in (1, 0))
    shape = (ny, nx)
    h = np.zeros(shape)
    for dist, bounds in surfaces:
        h = np.maximum(h, height_map(dist, bounds, w.lo[:2], w.cell, shape, w.lo[2]) - w.lo[2])
    return h if np.max(h) > 0.0 else None


def fit_ground(scene: Scene, params: dict, centre: bool, size: bool) -> None:
    """Put the patch of ground in ``params`` on its ``surface``: over its middle and as wide as it is."""
    f = _field(scene, FieldCollider(name=params["surface"], node=params["surface"]))
    lo, hi = (np.asarray(v, float) for v in f.bounds())
    if not np.isfinite([lo, hi]).all():
        raise ValueError(f"weather: the field of {params['surface']!r} is endless; cut it with a box first")
    if centre:
        params["ground_center"] = [float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1])), float(lo[2])]
    if size:
        params["ground_size"] = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        params["ground_cell"] = params["ground_size"] / 256


# -- checks --------------------------------------------------------------------------------------------------------
def check_scene(scene: Scene, seen: set) -> None:
    from ..core import params as P
    from ..core.validate import _check_finite, check_name

    if len(scene.weathers) > 1:
        raise ValueError("a scene has one weather")
    for w in scene.weathers:
        check_name(w.name)
        if w.name in seen:
            raise ValueError(f"object {w.name!r} appears twice")
        seen.add(w.name)
        _check_finite(w, f"weather {w.name!r}")
        for key, spec in P.SPECS["weather"].items():
            v = getattr(w, key)
            spec.check(f"weather {w.name!r}: {key}", list(v) if isinstance(v, tuple) else v)
        if w.sky not in KINDS or w.fall not in WEATHER_FALL:
            raise ValueError(f"weather {w.name!r}: unknown sky or fall")
        if w.cover not in cover_names():
            raise ValueError(f"weather {w.name!r}: unknown sky cover {w.cover!r}")
        if w.clouds:
            size = [b - a for a, b in zip(w.lo, w.hi, strict=True)]
            if min(size) < 8 * w.cell:
                raise ValueError(f"weather {w.name!r}: the sky must be at least 8 voxels wide and high")
            cells = math.prod(math.ceil(s / w.cell) for s in size)
            if cells > MAX_SKY_CELLS:
                raise ValueError(f"weather {w.name!r} spans ~{cells:,} voxels; the limit is {MAX_SKY_CELLS:,} "
                                 "(raise the voxel size or shrink the sky)")
            if w.altitude + size[2] > 24_000.0:
                raise ValueError(f"weather {w.name!r}: the sky may reach 24 km above the sea at most")
        elif w.fall == "clouds":
            raise ValueError(f"weather {w.name!r}: nothing can fall from the clouds while Clouds is off")
        if w.ground and w.ground_size / w.ground_cell > MAX_GROUND + 0.5:
            raise ValueError(f"weather {w.name!r}: the ground has {w.ground_size / w.ground_cell:.0f} cells a side; the "
                             f"limit is {MAX_GROUND} (raise the ground cell or shrink the patch)")
