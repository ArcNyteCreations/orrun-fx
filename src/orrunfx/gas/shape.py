# SPDX-License-Identifier: GPL-3.0-or-later
"""Shapes smoke and fire come out of that are not a plain ball or box: a cylinder, a field model, the painted parts of a
My Map, a layer under any of these' surfaces, and the trails of things that fly.

Each is one array of floats the emission kernels read (``shape_sdf`` in gas.slang and gas/sources.py):

* a **grid** of distances over the shape's box, in its own frame: points along x, y, z, their spacing along each, two
  spare, then the distances [m], x fastest;
* **capsules**: how many, seven spare, then for each its two ends and its radius and one spare (world axes).
"""

from __future__ import annotations

import math

import numpy as np

HEAD = 8
GRID = 72  # distance samples along a shape's longest side
MAP = 384  # and along a painted map's
GRAVITY = 9.81
DRAG = 0.4  # 1/s: how the air slows a flying lump
THIN = 0.35  # share of its size a trail still has when it goes out


class Field:
    """The array and what the solvers ask of it. Two are the same only if they are one (a cache key)."""

    def __init__(self, data: np.ndarray, boxes=None):
        self.data = np.ascontiguousarray(data, np.float32)
        self.boxes = boxes  # capsules: [(low, high)] of each
        self._on: dict = {}  # its copies on devices

    def on(self, key, make):
        """This array on a device: ``make(data)`` the first time ``key`` asks."""
        if key not in self._on:
            self._on[key] = make(self.data)
        return self._on[key]

    def sample(self, q: np.ndarray) -> np.ndarray:
        """A grid's distance at places (..., 3) in its own frame, as the kernels read it."""
        n, h = self.data[:3].astype(int), self.data[3:6].astype(float)
        f = q / h + 0.5 * (n - 1)
        c = np.clip(f, 0.0, n - 1.0)
        out = np.linalg.norm((f - c) * h, axis=-1)
        i = np.minimum(c.astype(int), n - 2)
        w = c - i
        d = self.data[HEAD:]
        v = np.zeros(q.shape[:-1])
        for a in range(8):
            o = np.array([a & 1, a >> 1 & 1, a >> 2 & 1])
            j = i + o
            v += np.prod(np.where(o, w, 1.0 - w), axis=-1) * d[j[..., 0] + n[0] * (j[..., 1] + n[1] * j[..., 2])]
        return v + out


def _grid(sdf, half, most: int) -> Field:
    step = 2.0 * float(np.max(half)) / most
    n = np.ceil(2.0 * np.asarray(half) / step).astype(int) + 5  # (two steps round it: the edge fades over a voxel)
    ax = [(np.arange(k) - 0.5 * (k - 1)) * step for k in n]
    return _baked(sdf, ax, (step,) * 3)


def _baked(sdf, ax, step) -> Field:
    out = []
    for z in ax[2]:  # (in slices: a model asks its field at every place)
        y, x = np.meshgrid(ax[1], ax[0], indexing="ij")
        out.append(sdf(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])))
    return Field(np.concatenate([[len(a) for a in ax], step, (0.0, 0.0), *out]))


def _layer(d: np.ndarray, skin: float) -> np.ndarray:
    return np.maximum(d, -(d + skin)) if skin > 0 else d


def _own_map(scene, s):
    from ..core import nodegraph as G

    nodes = (scene.graph or {}).get("nodes") or {}
    if s.model not in nodes or not nodes[s.model]["type"].startswith("own_map"):
        raise ValueError(f"gas source {s.name!r}: no My Map node {s.model!r} (set Model to one)")
    return G.Graph(scene.graph).evaluate(s.model, {}, 0.0, float(scene.settings.fps))["map"]


def _painted(scene, s) -> Field:
    """Where a My Map is painted (a value of a half or more), as a slab: the map lies in the world, ``center`` and
    ``size`` say which part of it and how high the slab is. A ``skin`` keeps the rim alone: mist along a shore."""
    from scipy.ndimage import distance_transform_edt

    from ..usermaps import MapError

    m = _own_map(scene, s)
    half = np.array(s.size, float)
    step = 2.0 * float(half[:2].max()) / MAP
    n = np.ceil(2.0 * half[:2] / step).astype(int) + 5
    ax = [(np.arange(k) - 0.5 * (k - 1)) * step for k in n]
    y, x = np.meshgrid(ax[1], ax[0], indexing="ij")
    try:
        on = m.at(x + s.center[0], y + s.center[1]).reshape(x.shape) >= 0.5
    except MapError as e:
        raise ValueError(f"gas source {s.name!r}: {e}") from None
    on &= (np.abs(x) <= half[0]) & (np.abs(y) <= half[1])
    if not on.any():
        raise ValueError(f"gas source {s.name!r}: nothing of {s.model!r} is painted inside its box, at half strength or more")
    far = 4.0 * float(half[:2].max())
    out = distance_transform_edt(~on, sampling=step)
    ins = distance_transform_edt(on, sampling=step) if not on.all() else np.full(on.shape, far)
    flat = _layer(np.where(on, 0.5 * step - ins, out - 0.5 * step) - s.grow, s.skin).ravel()
    dz = 0.5 * half[2]
    return _baked(lambda p: np.maximum(flat, np.abs(p[:, 2]) - half[2]), [*ax, (np.arange(9) - 4) * dz], (step, step, dz))


def of_source(scene, s) -> Field | None:
    """The grid of a ``GasSource`` (None: a plain ball or box, which the kernels know)."""
    if s.shape in ("sphere", "box") and not s.skin and not s.grow:
        return None
    if s.shape == "map":
        return _painted(scene, s)
    from ..flip.shapes import Shape
    from ..solvers.liquid import model_field

    f = model_field(scene, s, "gas source")
    half = (s.size[0],) * 3 if s.shape == "sphere" else s.size
    try:
        shape = Shape(s.shape, half, *(() if f is None else (f.distance, f.bounds())), grow=s.grow)
    except ValueError as e:
        raise ValueError(f"gas source {s.name!r}: {e}") from None
    return _grid(lambda p: _layer(shape.sdf(p), s.skin), shape.half, GRID)


def painted_box(scene, s, height: float) -> tuple[np.ndarray, np.ndarray]:
    """The box round what a My Map has painted, half a metre high from ``height`` on (higher over a wide one)."""
    pts, wide = [], 0.0
    for k in _own_map(scene, s).data.get("marks") or []:
        if k.get("off") or k.get("erase"):
            continue
        if k["kind"] == "fill":
            raise ValueError(f"{s.model!r} fills the whole land: draw where the smoke is to come from")
        for r in k.get("rings") or [k.get("points") or [k["at"]]]:
            pts += [p[:2] for p in r]
        v = k.get("size", 10.0) if k["kind"] in ("spot", "brush") else k.get("width", 8.0) if k["kind"] == "line" else 0.0
        wide = max(wide, max(float(x) for _f, x in v["keys"]) if isinstance(v, dict) else float(v))
    if not pts:
        raise ValueError(f"nothing is painted on {s.model!r} yet")
    p = np.asarray(pts, float)
    lo, hi = p.min(0) - wide, p.max(0) + wide
    thick = max(0.5, 0.004 * float((hi - lo).max()))
    return np.array([*lo, height]), np.array([*hi, height + thick])


def _fire(big: float, s) -> dict:
    kw = 700.0 * 4.0 * s.size[0] * s.size[1]  # a well burning surface gives about 0.7 MW a square metre
    return {"temperature": 900.0, "density": 0.0, "fire_power": kw, "noise": 0.6, "noise_size": 0.25 * big}


EFFECTS = {  # what smoke_from_model gives a source of this size: a start, every value can be changed
    "smoke": lambda big, s: {"density": 1.5, "temperature": 150.0, "noise": 0.6, "noise_size": 0.25 * big},
    "fire": _fire,
    "mist": lambda big, s: {"density": 0.25, "temperature": 3.0, "noise": 0.8, "noise_size": 0.03 * big, "speed": 0.2, "spread": 40.0},
    "explosion": lambda big, s: {"density": 0.3, "temperature": 1500.0, "fuel": 2.5, "noise": 0.6, "noise_size": 0.35 * big, "end": 3,
                                 "speed": 6.0 * big**0.5, "spread": 60.0, "trails": 16, "trail_speed": 10.0 * big**0.5,
                                 "trail_size": 0.12 * big, "trail_time": 1.2 * big**0.5}}


def extent(s) -> tuple:
    """Half the box a source's shape fills, in its own frame."""
    half = (s.size[0],) * 3 if s.shape == "sphere" else s.size
    more = np.array((s.grow, s.grow, 0.0 if s.shape == "map" else s.grow))
    return tuple(float(x) for x in np.asarray(half, float) + more)


# -- trails -----------------------------------------------------------------------------------------------------------
def capsules(a: np.ndarray, b: np.ndarray, r: np.ndarray) -> Field:
    """Balls of radius ``r`` drawn out from ``a`` to ``b``."""
    rows = np.column_stack([a, b, r, np.zeros(len(r))])
    lo, hi = np.minimum(a, b) - r[:, None], np.maximum(a, b) + r[:, None]
    return Field(np.concatenate([[len(r)], np.zeros(7), rows.ravel()]), list(zip(lo, hi, strict=True)))


def thrown(s, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(speeds, sizes) of a source's flying lumps in its own frame: ``trails`` of them inside a cone of ``trail_spread``
    degrees round its Z, evenly spread over it, the slower half as fast as the fastest."""
    n = int(s.trails)
    rng = np.random.default_rng((seed, 11))
    k = np.arange(n) + rng.uniform(0.2, 0.8, n)
    z = 1.0 - (1.0 - math.cos(math.radians(min(s.trail_spread, 180.0)))) * k / max(n, 1)
    a = np.arange(n) * math.pi * (3.0 - math.sqrt(5.0)) + rng.uniform(-0.4, 0.4, n)
    rim = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    v = np.column_stack([rim * np.cos(a), rim * np.sin(a), z]) * (s.trail_speed * rng.uniform(0.5, 1.0, n))[:, None]
    return v, s.trail_size * rng.uniform(0.6, 1.0, n)


def flown(at: np.ndarray, v: np.ndarray, t: float, gravity: float, floor: float | None) -> np.ndarray:
    """Where lumps thrown from ``at`` are after ``t`` seconds in air that slows them; on the floor they stop sinking."""
    e = (1.0 - math.exp(-DRAG * t)) / DRAG
    p = at + v * e
    p[:, 2] -= gravity * (t - e) / DRAG
    if floor is not None:
        p[:, 2] = np.maximum(p[:, 2], floor)
    return p


def trail(s, pose, t: float, before: float, gravity: float, floor: float | None, seed: int):
    """(capsules, strength 1 to 0) of a source's trails between ``before`` and ``t`` seconds after they were thrown from ``pose``
    (place, quaternion); None when none are in the air."""
    from scipy.spatial.transform import Rotation

    if s.trails <= 0 or t <= 0.0 or before >= s.trail_time:
        return None
    t, before = min(t, s.trail_time), max(before, 0.0)
    v, r = thrown(s, seed)
    v = Rotation.from_quat(pose[3:7]).apply(v)
    age = t / s.trail_time
    a, b = (flown(np.tile(np.asarray(pose[:3], float), (len(v), 1)), v, x, gravity, floor) for x in (before, t))
    return capsules(a, b, r * (1.0 - (1.0 - THIN) * age)), 1.0 - age
