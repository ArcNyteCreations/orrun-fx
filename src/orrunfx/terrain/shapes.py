# SPDX-License-Identifier: GPL-3.0-or-later
"""Authoring inputs for terrain: shape primitives, splines and masks (docs/plans/terrain.md, decision 6).

All are plain dicts (so they hash into a terrain's content key and save with the scene) evaluated on arrays of
world (x, y) in metres. Shapes return a height profile; splines a distance, arc length and falloff; masks a
weight in [0, 1].
"""

from __future__ import annotations

import json

import numpy as np

from .fmath import bilinear, fexp, smoothstep
from .noise import fbm

SHAPES = ("volcano", "crater", "mesa", "plateau", "island", "hill")
SHAPE_MODES = ("stamp", "pin", "uplift")
SPLINE_KINDS = ("ridge", "river", "road")
MASK_SOURCES = ("altitude", "slope", "flow", "curvature", "noise", "paint", "image")
MASK_USES = ("uplift", "erodibility", "strength")


class TerrainError(ValueError):
    """A terrain input that cannot be used (the message says why)."""


# -- shapes ---------------------------------------------------------------------------------------
def shape_profile(s: dict, x, y) -> np.ndarray:
    """Height (metres, added to the ground) of shape ``s`` at (x, y)."""
    cx, cy = s.get("center", (0.0, 0.0))[:2]
    R = float(s["radius"])
    H = float(s["height"])
    ddx = np.asarray(x, np.float64) - cx
    ddy = np.asarray(y, np.float64) - cy
    rag = float(s.get("ragged", 0.0))
    if rag > 0:  # a natural outline: bays and spurs of every size, each place its own
        salt = int(abs(cx) * 7 + abs(cy) * 13) % 9973
        ddx, ddy = (d + rag * 0.55 * R * fbm(x, y, salt, 0.75 * R, 5, gain=0.55, salt=n) for d, n in ((ddx, 2101), (ddy, 2201)))
    r = np.sqrt(ddx * ddx + ddy * ddy)
    u = r / R
    k = s["shape"]
    if k == "volcano":
        cr = float(s.get("caldera", 0.15))
        c = np.clip(1.0 - u, 0.0, 1.0)
        cone = H * c * np.sqrt(np.sqrt(c * np.sqrt(c)))  # c^1.375
        rim = H * (1.0 - cr) ** 1.375
        bowl = rim - 0.35 * H * cr * (1.0 - (u / max(cr, 1e-6)) ** 2)
        return np.where(u < cr, bowl, cone)
    if k == "crater":
        # bowl below the ground, a raised rim at R and ejecta falling off outside (H is the depth)
        bowl = -H * np.clip(1.0 - u * u, 0.0, 1.0)
        q = (u - 1.0) / 0.18
        rim = 0.25 * H * fexp(-q * q)
        return bowl + rim
    if k in ("mesa", "plateau"):
        edge = float(s.get("edge", 0.08 if k == "mesa" else 0.35))
        return H * smoothstep(1.0, 1.0 - edge, u)
    if k == "island":
        return H * smoothstep(1.0, 0.25, u) - H * 0.3 * smoothstep(0.9, 1.4, u)
    if k == "hill":
        return H * fexp(-2.5 * u * u)
    raise TerrainError(f"unknown shape {k!r} (one of {', '.join(SHAPES)})")


# -- splines --------------------------------------------------------------------------------------
def parse_points(text: str) -> np.ndarray:
    """Spline points from text: ``"x y; x y; ..."`` (metres) or a JSON list of [x, y]."""
    t = (text or "").strip()
    if not t:
        return np.zeros((0, 2))
    try:
        if t.startswith("["):
            pts = np.asarray(json.loads(t), np.float64)
        else:
            pts = np.asarray([[float(v) for v in p.replace(",", " ").split()] for p in t.split(";") if p.strip()],
                             np.float64)
    except (ValueError, TypeError) as e:
        raise TerrainError(f"spline points must be 'x y; x y; ...' in metres ({e})") from None
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise TerrainError("spline points must be pairs: 'x y; x y; ...'")
    return pts[:, :2]


def densify(pts: np.ndarray, step: float) -> np.ndarray:
    """A Catmull-Rom curve through ``pts`` sampled about every ``step`` metres."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return pts
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = [pts[:1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        n = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0))))
    return np.vstack(out)


def polyline_query(poly: np.ndarray, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Distance from (x, y) to the polyline and the arc length of the nearest point."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    shape = np.broadcast(x, y).shape
    px, py = np.broadcast_to(x, shape).ravel(), np.broadcast_to(y, shape).ravel()
    best = np.full(px.shape, np.inf)
    arc = np.zeros(px.shape)
    seg = np.diff(poly, axis=0)
    L = np.linalg.norm(seg, axis=1)
    s0 = np.concatenate([[0.0], np.cumsum(L)])
    for i in range(len(seg)):
        if L[i] <= 0:
            continue
        ax, ay = poly[i]
        dx, dy = seg[i]
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / (L[i] * L[i]), 0.0, 1.0)
        qx, qy = ax + t * dx - px, ay + t * dy - py
        d = np.sqrt(qx * qx + qy * qy)
        m = d < best
        best = np.where(m, d, best)
        arc = np.where(m, s0[i] + t * L[i], arc)
    return best.reshape(shape), arc.reshape(shape)


def spline_poly(s: dict, step: float) -> np.ndarray:
    pts = parse_points(s.get("points", ""))
    if len(pts) < 2:
        raise TerrainError("a spline needs at least two points")
    return densify(pts, step)


def falloff(d, width: float, soft: float) -> np.ndarray:
    """1 inside half the width, easing to 0 over ``soft`` metres past it."""
    return smoothstep(width * 0.5 + max(soft, 1e-6), width * 0.5, d)


# -- masks ----------------------------------------------------------------------------------------
def parse_strokes(text: str) -> np.ndarray:
    """Paint strokes ``"x y radius value; ..."`` (metres, value 0..1) as an (n, 4) array."""
    t = (text or "").strip()
    if not t:
        return np.zeros((0, 4))
    try:
        rows = [[float(v) for v in p.replace(",", " ").split()] for p in t.split(";") if p.strip()]
        arr = np.asarray([r + [1.0] * (4 - len(r)) if len(r) == 3 else r for r in rows], np.float64)
    except ValueError as e:
        raise TerrainError(f"paint strokes must be 'x y radius value; ...' ({e})") from None
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise TerrainError("paint strokes must be 'x y radius [value]; ...'")
    return arr


_IMAGES: dict[str, np.ndarray] = {}


def load_mask_image(path: str) -> np.ndarray:
    """A greyscale image as floats in [0, 1], row 0 at the world's north (top) edge."""
    if path not in _IMAGES:
        from .images import read_grey

        try:
            _IMAGES[path] = read_grey(path)
        except OSError as e:
            raise TerrainError(f"cannot read mask image {path!r}: {e}") from None
    return _IMAGES[path]


def eval_mask(m: dict, x, y, layers: dict, extent: tuple[float, float, float, float]) -> np.ndarray:
    """Mask ``m`` at (x, y). ``layers`` holds what the place knows: ``height``, ``slope`` (degrees), ``area``
    (m^2), ``curvature``; ``extent`` is the world box (x0, y0, x1, y1) an image maps onto."""
    src = m["source"]
    lo, hi = float(m.get("lo", 0.0)), float(m.get("hi", 1.0))
    soft = max(float(m.get("soft", 0.0)), 1e-9)
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if src in ("altitude", "slope", "flow", "curvature"):
        key = {"altitude": "height", "slope": "slope", "flow": "area", "curvature": "curvature"}[src]
        if key not in layers:
            raise TerrainError(f"a {src} mask cannot be used here (no {key} layer yet)")
        v = layers[key]
        if src == "flow":
            v = np.log10(np.maximum(v, 1.0))
        w = smoothstep(lo - soft, lo, v) * smoothstep(hi + soft, hi, v)
    elif src == "noise":
        n = fbm(x, y, int(m.get("seed", 1)), float(m.get("scale", 500.0)), 4)
        w = smoothstep(lo - soft, lo + soft, n * 0.5 + 0.5)
    elif src == "paint":
        st = parse_strokes(m.get("strokes", ""))
        w = np.zeros(np.broadcast(x, y).shape)
        for sx, sy, r, val in st:
            d = np.sqrt((x - sx) * (x - sx) + (y - sy) * (y - sy))
            k = smoothstep(r, r * 0.5, d)
            w = w + (val - w) * k
    elif src == "map":  # one the user made (usermaps.py)
        from ..usermaps import value

        w = value(json.loads(m["map"]), x, y, None, float(m.get("frame", 1.0)))
    elif src == "image":
        img = load_mask_image(m.get("path", ""))
        x0, y0, x1, y1 = extent
        gx = (x - x0) / (x1 - x0) * (img.shape[1] - 1)
        gy = (y1 - y) / (y1 - y0) * (img.shape[0] - 1)
        w = bilinear(img, gx, gy)
    else:
        raise TerrainError(f"unknown mask source {src!r} (one of {', '.join(MASK_SOURCES)})")
    w = np.clip(w, 0.0, 1.0)
    if m.get("invert"):
        w = 1.0 - w
    return w * float(m.get("strength", 1.0))
