# SPDX-License-Identifier: GPL-3.0-or-later
"""The sea: the ``sea`` stage (docs/TERRAIN.md "The sea").

Waves eat into the land where it stands out into the water and carry what they win to the bays. So the shore moves
inland by a distance that is largest at headlands, high ground ends there in a cliff, and sand lies where the coast bends in.
The distance to the shore is worked out on a grid; the profile across the shore is a function of it, so a cliff's edge and the
water's line are sharp at any cell.
"""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from .fmath import layers as grid_layers
from .fmath import smoothstep
from .noise import fbm
from .shapes import Path, densify, parse_points

DEFAULTS: dict[str, Any] = {
    "level": 0.0,
    "cliffs": 60.0,  # m the waves have cut into headlands
    "steep": 72.0,  # degrees the cliffs stand at
    "beach": 45.0,  # m of sand in a bay
    "shelf": 0.09,  # how fast it gets deep: depth = shelf * distance^(2/3) (Dean 1977)
    "deepest": 60.0,
    "seed": 1,
    "coast": "",  # a drawn shoreline, land on its left; "": wherever the land lies under the level
    "flip": False,  # ... on its right
    "ragged": 0.5,  # bays and points the drawn line has none of
}
_CACHE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()


@functools.lru_cache(maxsize=32)
def _coast(text: str) -> Path:
    P = parse_points(text)
    return Path(densify(P, max(float(np.ptp(P, axis=0).max()) / 200.0, 1.0)))


def along(s: dict, x, y, h) -> np.ndarray:
    """The land with the drawn shoreline: raised above the sea on one side of it, under it on the other."""
    s = {**DEFAULTS, **s}
    if not s["coast"]:
        return h
    line = _coast(s["coast"])
    d, _along, left = line.side(x, y)
    e = np.where(left > 0, d, -d) * (-1.0 if s["flip"] else 1.0)
    wide = min(0.09 * line.length, 260.0) * float(s["ragged"])
    e = e + wide * 1.6 * fbm(x, y, int(s["seed"]), 0.22 * min(line.length, 6000.0), 5, gain=0.55, salt=331)
    sea = float(s["level"])
    land = np.maximum(h, sea + 1.5 + 0.002 * np.clip(e, 0.0, 600.0))
    under = np.minimum(h, sea - 0.5 - np.minimum(float(s["shelf"]) * np.cbrt(e * e), float(s["deepest"])))
    return np.where(e > 0, land, under)


def shore(key: str, s: dict, X, Y, ground, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """On a grid, whose heights and layers before the sea ``ground()`` gives: metres to the shore (land positive), how open to the waves, the ragged
    width the waves have taken, and the lakes that run out into the sea (1)."""
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    from scipy import ndimage as nd
    from scipy.special import erf

    s = {**DEFAULTS, **s}
    was, lay_ = ground()
    h = along(s, X, Y, was)
    z = h - float(s["level"])
    low = z < 0
    lab, n = nd.label(low)
    if n:  # only what the border's water reaches is sea
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        low = np.isin(lab, edge[edge > 0])
    if low.any() and not low.all():
        gy, gx = np.gradient(z, cell)
        within = np.clip(np.abs(z) / np.maximum(np.hypot(gx, gy), 1e-3), 0.0, 0.5 * cell)  # where in its cell the shore lies
        out, isea = nd.distance_transform_edt(~low, return_indices=True)
        into, iland = nd.distance_transform_edt(low, return_indices=True)
        d = np.where(low, -(into * cell - cell + within[iland[0], iland[1]]), out * cell - cell + within[isea[0], isea[1]])
        d = nd.gaussian_filter(d, 1.0, mode="nearest")
        wide = max(3.0 * float(s["cliffs"]), 6.0 * cell, 120.0)
        water = nd.gaussian_filter(low.astype(float), wide / cell, mode="nearest")
        # beside a straight shore half of what is around is sea: more on a headland, less in a bay
        straight = 0.5 * (1.0 - erf(d / (wide * 1.41421356)))
        open_ = np.clip(0.5 + 2.2 * (water - straight), 0.0, 1.0)
    else:
        d, open_ = np.full_like(h, -1e6 if low.all() else 1e6), np.full_like(h, 0.5)
    n_ = 0.5 + 0.5 * np.clip(1.6 * fbm(X, Y, int(s["seed"]), 260.0, 5, gain=0.6, salt=311), -1.0, 1.0)
    taken = float(s["cliffs"]) * (0.25 + 0.75 * open_) * (0.35 + 1.0 * n_)
    lakes, _n = nd.label((lay_["water"] > was) & (np.asarray(lay_.get("running", 0.0)) < 0.05), structure=np.ones((3, 3)))
    opened = np.unique(lakes[(d < taken + 2.0 * cell) & (lakes > 0)])
    runs_out = nd.binary_dilation(np.isin(lakes, opened), iterations=2).astype(float) if len(opened) else np.zeros_like(h)
    got = (d, open_, taken, runs_out)
    with _LOCK:
        _CACHE[key] = got
        while len(_CACHE) > 6:
            _CACHE.popitem(last=False)
    return got


def lay(grids, gx, gy, s: dict, x, y, h, layers: dict, strength=1.0) -> np.ndarray:
    """The coast at places whose grid coordinates are ``gx``, ``gy``."""
    s = {**DEFAULTS, **s}
    sea = float(s["level"])
    d, open_, taken, runs_out = grid_layers(list(grids), [True, False, True, False], gx, gy)
    lake = (runs_out > 0.5) & (np.asarray(layers.get("running", 0.0)) < 0.05) & (layers["water"] > sea)
    layers["water"] = np.where(lake, np.where(h < sea, sea, -np.inf), layers["water"])
    river = np.clip(np.asarray(layers.get("running", 0.0), np.float64), 0.0, 1.0) * smoothstep(-0.5 * float(s["beach"]), 0.0, d)  # behind the shore it keeps its bed
    was, up = h, along(s, x, y, h)
    h = up + river * (np.minimum(up, h) - up)
    small = fbm(x, y, int(s["seed"]), 34.0, 4, gain=0.6, salt=313) * min(0.16 * float(s["cliffs"]), 9.0)
    e = d - np.maximum(taken, 0.0) - small  # metres inland of the new shore
    out = np.maximum(-e, 0.0)
    sandy = smoothstep(0.62, 0.42, open_)
    # under water: a platform off the headlands, a sandy slope in the bays, never above what waves leave
    deep = np.minimum(float(s["shelf"]) * (0.55 + 0.45 * sandy) * np.cbrt(out * out), float(s["deepest"]))
    rock = fbm(x, y, int(s["seed"]), 11.0, 4, gain=0.6, salt=317) * 0.9 * (1.0 - sandy) * smoothstep(0.0, 12.0, out)
    under = np.minimum(h, sea - deep + rock)
    # sand fills a bay's floor up to the same slope
    under = under + np.maximum(sea - deep - under, 0.0) * sandy * smoothstep(400.0, 150.0, out)
    # on land: beach, then the cliff's foot
    wide = float(s["beach"]) * sandy * smoothstep(-0.05, 0.3, open_) + 4.0
    inn = np.maximum(e, 0.0)
    berm = 2.6 * (1.0 - np.exp(-inn / np.maximum(0.32 * wide, 1.0)))
    face = np.tan(np.radians(min(max(float(s["steep"]), 10.0), 88.0)))
    foot = smoothstep(0.0, 14.0, inn - 0.5 * wide) * 3.0  # fallen stones at the foot
    most = sea + berm + np.maximum(inn - wide, 0.0) * face + foot * (1.0 - sandy)
    top = h - most
    k = 0.5
    t = np.clip(0.5 + 0.5 * top / k, 0.0, 1.0)
    above = h - top * t - k * t * (1.0 - t)
    # and a bay's low ground is not under the beach
    above = np.maximum(above, sea + berm * sandy * smoothstep(1.6 * wide, wide, inn) - 1e3 * (river > 0.5))
    new = np.where(e < 0, under, above)
    layers["sandy"] = np.maximum(layers.get("sandy", 0.0), sandy * smoothstep(1.35 * wide, 0.8 * wide, inn) * smoothstep(sea + 5.0, sea + 3.0, new))
    layers["to_water"] = np.minimum(layers.get("to_water", np.inf), inn)
    layers["wear"] = layers["wear"] + np.maximum(was - new, 0.0)
    h = was + (new - was) * strength
    layers["water"] = np.where(layers["water"] > sea, np.maximum(layers["water"] - np.maximum(was - h, 0.0), sea), layers["water"])  # a river's follows its bed down
    wet = (e < 0.5 * wide) & (h < sea)
    layers["water"] = np.where(wet, np.where(e < 0, sea, np.maximum(layers["water"], sea)), layers["water"])  # a river that was here ends in it
    return h
