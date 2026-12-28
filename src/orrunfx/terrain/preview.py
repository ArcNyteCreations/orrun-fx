# SPDX-License-Identifier: GPL-3.0-or-later
"""Small pictures of a terrain for the map card (docs/TERRAIN.md "Terrain board").

Qt-free and pure numpy, so it runs on a worker thread: ``preview(t)`` samples the whole world once at a coarse
step and returns RGB images for PLAN (materials lit by a hillshade, water, contours), HEIGHT (a fixed-range ramp)
and FLOW (log drainage area), plus the side silhouette for SIDE. Display ranges come from the terrain itself, not
from the view, so a picture means the same thing however it is panned or zoomed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..look.ground import MATERIALS as GROUND
from .core import MATERIALS, Terrain

# rock, scree, dirt, grass, sand, snow (sRGB 0..1), muted to sit on the dark panels
MATERIAL_RGB = np.array([[0.42, 0.40, 0.38], [0.55, 0.52, 0.47], [0.45, 0.36, 0.26], [0.30, 0.42, 0.22],
                         [0.78, 0.70, 0.52], [0.93, 0.95, 0.98]])
WATER_RGB = np.array([0.16, 0.36, 0.55])
# HEIGHT ramp stops (low to high): deep green, olive, ochre, umber, grey, white
HEIGHT_STOPS = np.array([[0.10, 0.25, 0.16], [0.36, 0.45, 0.22], [0.66, 0.58, 0.32], [0.50, 0.36, 0.24],
                         [0.62, 0.60, 0.58], [0.96, 0.96, 0.98]])
SUN = np.array([-0.5, 0.5, 0.707])  # from the north-west, 45 degrees up (map convention)
assert len(MATERIAL_RGB) == len(MATERIALS)


@dataclass
class Preview:
    key: str
    extent: tuple[float, float, float, float]  # world x0, y0, x1, y1 of the images (row 0 = y0)
    hrange: tuple[float, float]  # the HEIGHT ramp's fixed range, metres
    plan: np.ndarray  # (n, n, 3) uint8
    height: np.ndarray
    flow: np.ndarray
    profile_x: np.ndarray  # SIDE: world x of each sample
    profile_top: np.ndarray  # the silhouette seen from the south (max height over y)
    profile_mid: np.ndarray  # the section through y = 0
    rough: bool = False  # of the land's draft: the real one is on its way


def _u8(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def ramp(v: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour ramp of ``v`` in 0..1."""
    t = np.clip(v, 0.0, 1.0) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1.0 - f) + stops[i + 1] * f


def contour_step(relief: float) -> float:
    """About ten contour lines over the relief, at 1, 2 or 5 times a power of ten metres."""
    raw = max(relief / 10.0, 1e-3)
    p = 10 ** np.floor(np.log10(raw))
    return float(next(m * p for m in (1, 2, 5, 10) if m * p >= raw))


def material_rgb(t: Terrain) -> np.ndarray:
    """The colour each material is drawn with: the land's own (terrain/colour.py), else the map's."""
    from .colour import colours, srgb

    from .ground import TERRAIN_LAYERS, surfaces

    of = dict(zip(MATERIALS, MATERIAL_RGB, strict=True))
    for m, s, usual in zip(MATERIALS, surfaces(t), TERRAIN_LAYERS, strict=True):
        if s != usual:
            of[m] = np.asarray(GROUND[s].rgb) * np.asarray(GROUND[s].gain) ** (1 / 2.2)
    want = colours(t.stages, lambda m: of[m] ** 2.2)
    return np.array([srgb(1.25 * want[m]) if m in want else of[m] for m in MATERIALS])


def preview(t: Terrain, n: int = 193) -> Preview:
    n = int(n) | 1  # odd: the grid's centre sample sits on the world origin
    x0, y0, x1, y1 = t.extent()
    step = (x1 - x0) / (n - 1)
    i0 = -(n - 1) // 2
    R = t.raster(i0, i0, n, n, step, surface=True)
    h = R["height"]
    lo, hi = float(h.min()), float(h.max())
    span = max(hi - lo, 1e-6)
    shade = np.clip(R["normal"] @ SUN, 0.0, 1.0)
    lit = 0.35 + 0.75 * shade[..., None]
    mats = R.get("materials")
    base = (mats @ material_rgb(t)) if mats is not None else ramp((h - lo) / span, HEIGHT_STOPS)
    water = np.isfinite(R["water"]).astype(np.float64)[..., None] if "water" in R else 0.0  # lake level or -inf
    plan = base * lit
    plan = plan * (1.0 - 0.85 * water) + WATER_RGB * 0.85 * water
    cs = contour_step(span)
    band = np.floor((h - lo) / cs)
    edge = np.zeros_like(h, bool)
    edge[:, 1:] |= band[:, 1:] != band[:, :-1]
    edge[1:, :] |= band[1:, :] != band[:-1, :]
    plan[edge] = plan[edge] * 0.72
    height = ramp((h - lo) / span, HEIGHT_STOPS) * (0.55 + 0.5 * shade[..., None])
    area = R.get("area")
    if area is None:
        flow = np.zeros((*h.shape, 3))
    else:
        a = np.log10(np.maximum(area, 1.0))
        fa = np.clip((a - 4.0) / 4.0, 0.0, 1.0)[..., None]  # 1e4 m2 (a hollow) .. 1e8 m2 (a big river)
        flow = 0.06 + 0.10 * shade[..., None] + fa * (np.array([0.35, 0.75, 1.0]) - 0.06)
    xs = R["x"][0]
    mid = h[int(np.argmin(np.abs(R["y"][:, 0])))]
    return Preview(key=t.key(), extent=(float(xs[0]), float(R["y"][0, 0]), float(xs[-1]), float(R["y"][-1, 0])),
                   hrange=(lo, hi), plan=_u8(plan), height=_u8(height), flow=_u8(flow), profile_x=xs.copy(),
                   profile_top=h.max(0), profile_mid=mid.copy())
