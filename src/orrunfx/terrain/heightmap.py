# SPDX-License-Identifier: GPL-3.0-or-later
"""A height picture laid on the terrain (a real elevation tile, a painted or sculpted map): the ``image`` stage."""

from __future__ import annotations

import functools
import os

from typing import Any

import numpy as np

from . import patterns
from .fmath import bicubic, fcos, fsin, smoothstep

DEFAULTS: dict[str, Any] = {"path": "", "center": (0.0, 0.0), "width": 1000.0, "height": 100.0, "midlevel": 0.0, "angle": 0.0, "repeat": False,
            "edge": 0.1, "blur": 0.0, "mix": "add", "amount": 1.0}


def stamp(path: str) -> list:
    """What tells one version of the file from another; raises OSError when it isn't there."""
    st = os.stat(path)
    return [st.st_mtime_ns, st.st_size]


@functools.lru_cache(maxsize=4)
def _picture(path: str, version: tuple, blur: float) -> np.ndarray:
    """Grey values, row 0 at the bottom (south); an EXR's own numbers, else 0 to 1."""
    if path.lower().endswith(".exr"):
        a = _exr(path)
    else:
        from .images import read_grey

        a = read_grey(path)
    a = np.where(np.isfinite(a), a, 0.0)[::-1]
    if blur > 0:
        from scipy.ndimage import gaussian_filter

        a = gaussian_filter(a, blur)
    return np.ascontiguousarray(a)


def _exr(path: str) -> np.ndarray:
    try:
        import slangpy as spy

        b = spy.Bitmap(path)
        a = np.asarray(b, np.float64)
        return a if a.ndim == 2 else a[..., _which(b.channel_names)]
    except ImportError:
        from .export import read_exr

        layers = read_exr(path)
        return np.asarray(layers[list(layers)[_which(list(layers))]], np.float64)


def _which(names: list[str]) -> int:
    """The channel that holds the height: by its name (a tile exported from here has many), a grey one, red, or the first."""
    low = [n.lower().rsplit(".", 1)[-1] for n in names]
    return next((low.index(k) for k in ("height", "elevation", "y", "z", "r") if k in low), 0)


def apply(h, x, y, s: dict, strength) -> np.ndarray:
    """The ground ``h`` with the picture mixed in."""
    s = {**DEFAULTS, **s}
    try:
        im = _picture(s["path"], tuple(s.get("stamp") or stamp(s["path"])), float(s["blur"]))
    except (OSError, RuntimeError, ValueError, StopIteration) as e:
        raise ValueError(f"can't read the height picture {s['path']!r}: {e}") from None
    ny, nx = im.shape
    a = np.radians(float(s["angle"]))
    ca, sa = float(fcos(np.array(a))), float(fsin(np.array(a)))
    X, Y = np.asarray(x, np.float64) - s["center"][0], np.asarray(y, np.float64) - s["center"][1]
    W = float(s["width"])
    u, v = (X * ca + Y * sa) / W + 0.5, (Y * ca - X * sa) / (W * ny / nx) + 0.5
    on = 1.0
    if s["repeat"]:
        u, v = u - np.floor(u), v - np.floor(v)
        im = np.pad(im, 2, mode="wrap")
        px, py = u * nx + 1.5, v * ny + 1.5
    else:
        e = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
        on = smoothstep(0.0, 1.0, np.clip(e / max(float(s["edge"]), 1e-9), 0, 1)) * (e >= 0)
        px, py = np.clip(u, 0, 1) * (nx - 1) + 2, np.clip(v, 0, 1) * (ny - 1) + 2
        im = np.pad(im, 2, mode="edge")
    n = float(s["height"]) * (bicubic(im, px, py) - float(s["midlevel"]))
    return h + (patterns.mix(h, n, s["mix"], float(s["height"])) - h) * strength * float(s["amount"]) * on
