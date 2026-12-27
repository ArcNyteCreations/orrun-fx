# SPDX-License-Identifier: GPL-3.0-or-later
"""Shaping the land by hand: the ``sculpt`` stage (docs/TERRAIN.md "Shaping by hand").

The strokes are kept as strokes (the marks ``land_draw`` takes, each with a ``tool``), one after the other on whatever land comes in: change the
mountain under them and they are laid on the new one. They are worked out on a grid as fine as the smallest brush needs and
added to the land as a difference, so what is finer than the brush stays.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

import numpy as np

from .fmath import bicubic, smoothstep
from .noise import fbm
from .shapes import Path, TerrainError, densify

TOOLS = ("raise", "lower", "smooth", "flatten")
MOST = 2049  # samples across what was shaped
_CACHE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()


def strokes(text: str) -> list[dict]:
    try:
        out = json.loads(text) if str(text or "").strip() else []
        for k in out:
            if k["tool"] not in TOOLS or not len(k["points"]) or not float(k["size"]) > 0:
                raise ValueError(k["tool"])
            np.asarray([p[:2] for p in k["points"]], np.float64)
    except (ValueError, TypeError, KeyError) as e:
        raise TerrainError(f"these strokes can't be read: {e}") from None
    return out


def _brush(k: dict, X, Y) -> np.ndarray:
    """0 to 1: how strongly a stroke touches each place."""
    P = np.asarray([p[:2] for p in k["points"]], np.float64)
    r = float(k["size"])
    d = np.hypot(X - P[0, 0], Y - P[0, 1])
    if len(P) > 1 and np.ptp(P, axis=0).max() > 1e-6:
        d = np.minimum(d, Path(P).near(X, Y, r)[0])
    core = r * (1.0 - min(max(float(k.get("soft", 0.5)), 0.02), 1.0))
    return smoothstep(r, core, d)


def _ragged(P: np.ndarray, r: float, X, Y) -> np.ndarray:
    """A line with the cross-section of a range: a crest that goes up and down, and spurs with hollows between them down both sides."""
    d, s = Path(densify(P, 0.1 * r)).near(X, Y, r)
    d = np.where(np.isfinite(d), d, r)
    spur = 1.0 - 2.4 * np.abs(fbm(X, Y, 1, 0.75 * r, 5, gain=0.5, salt=61))  # 1 on a spur, less in a hollow
    u = np.clip(d / r, 0.0, 1.0)
    side = np.clip(1.0 - u * (1.25 - 0.35 * spur), 0.0, 1.0) ** 1.15
    return side * (1.0 + 0.7 * fbm(X, Y, 1, 2.2 * r, 4, salt=59)) * smoothstep(1.0, 0.75, u)


def shape(key: str, marks: list[dict], ground) -> tuple[float, float, float, np.ndarray]:
    """(x0, y0, cell, difference) of all the strokes. ``ground(X, Y, step)`` gives the land's height before them."""
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    from scipy.ndimage import gaussian_filter

    P = [np.asarray([p[:2] for p in k["points"]], np.float64) for k in marks]
    r = [float(k["size"]) for k in marks]
    lo = np.min([p.min(0) - 1.15 * a for p, a in zip(P, r, strict=True)], axis=0)
    hi = np.max([p.max(0) + 1.15 * a for p, a in zip(P, r, strict=True)], axis=0)
    cell = max(min(r) / 12.0, float((hi - lo).max()) / (MOST - 1))
    nx, ny = (int(np.ceil(v / cell)) + 1 for v in hi - lo)
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * cell, lo[1] + np.arange(ny) * cell)
    was = ground(X, Y, cell)
    h = was.copy()
    for k, p, a in zip(marks, P, r, strict=True):
        i0, j0 = np.maximum(((p.min(0) - a - lo) / cell).astype(int) - 1, 0)
        i1, j1 = ((p.max(0) + a - lo) / cell).astype(int) + 2
        at = (slice(j0, j1), slice(i0, i1))
        w = _brush(k, X[at], Y[at])
        much = float(k.get("strength", 1.0))
        if k["tool"] in ("raise", "lower"):
            if k.get("ragged"):  # a range or a valley, not a bank: crests, saddles and spurs of its own
                w = _ragged(p, a, X[at], Y[at])
            h[at] += w * much * (1.0 if k["tool"] == "raise" else -1.0)
        elif k["tool"] == "smooth":
            pad = int(a / cell)
            wide = (slice(max(j0 - pad, 0), j1 + pad), slice(max(i0 - pad, 0), i1 + pad))
            soft = gaussian_filter(h[wide], 0.3 * a / cell, mode="nearest")
            soft = soft[j0 - wide[0].start : j0 - wide[0].start + w.shape[0], i0 - wide[1].start : i0 - wide[1].start + w.shape[1]]
            h[at] += np.clip(much, 0.0, 1.0) * w * (soft - h[at])
        else:  # flatten: to the height where the stroke began
            gx, gy = (p[0] - lo) / cell
            h[at] += np.clip(much, 0.0, 1.0) * w * (float(bicubic(h, np.array([gx]), np.array([gy]))[0]) - h[at])
    got = (float(lo[0]), float(lo[1]), cell, h - was)
    with _LOCK:
        _CACHE[key] = got
        while len(_CACHE) > 16:
            _CACHE.popitem(last=False)
    return got


def add(got: tuple[float, float, float, np.ndarray], x, y, h, layers: dict, strength=1.0) -> np.ndarray:
    x0, y0, cell, dz = got
    ny, nx = dz.shape
    gx, gy = (np.asarray(x, np.float64) - x0) / cell, (np.asarray(y, np.float64) - y0) / cell
    on = (gx >= 0) & (gy >= 0) & (gx <= nx - 1) & (gy <= ny - 1)
    d = np.where(on, bicubic(dz, gx, gy), 0.0) * strength
    layers["gx"], layers["gy"] = _tilt(dz, cell, gx, gy, on, layers, strength)
    return h + d


def _tilt(dz, cell, gx, gy, on, layers, strength):
    """Later stages that follow the slope follow the shaped one."""
    ty, tx = np.gradient(dz, cell) if min(dz.shape) > 1 else (np.zeros_like(dz), np.zeros_like(dz))
    return (layers["gx"] + np.where(on, bicubic(tx, gx, gy), 0.0) * strength, layers["gy"] + np.where(on, bicubic(ty, gx, gy), 0.0) * strength)
