# SPDX-License-Identifier: GPL-3.0-or-later
"""How true a field's distances are near its surface (docs/SCULPT_MODE.md "Field health").

A distance field changes by one metre a metre everywhere except on its creases. Trims, bevels, offsets, collisions
and the viewport's march all rely on that: where the field changes faster they overstep the surface, where it changes
slower they crawl. ``measure`` samples points near the surface and says how much of it holds.
"""

from __future__ import annotations

import numpy as np

NEAR = 3.0  # cells either side of the surface that count
LOW, HIGH = 0.8, 1.2  # an 8-bit page alone moves a one-cell slope by up to 0.13
GOOD_SHARE, GOOD_STEEP = 0.95, 1.3


def gradient(f, p: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The gradient's length at points by central differences over ``h`` either side, and how much it turns there
    (the second difference; near 1 on a crease, where no field has a slope of one)."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    e = np.concatenate([np.eye(3), -np.eye(3)]) * h
    v = np.asarray(f((p[None] + e[:, None]).reshape(-1, 3)), np.float64).reshape(6, -1)
    mid = np.asarray(f(p), np.float64).reshape(-1)
    slope = (v[:3] - v[3:]) / (2 * h)
    return np.linalg.norm(slope, axis=0), np.linalg.norm(v[:3] + v[3:] - 2 * mid, axis=0) / h


def near_surface(f, lo, hi, reach: float, n: int, seed: int = 0) -> np.ndarray:
    """Up to ``n`` points within ``reach`` of the surface in the box: random points stepped toward it."""
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    got = 0
    for _ in range(6):
        p = rng.uniform(lo, hi, (max(4 * n, 4000), 3))
        d = np.asarray(f(p), np.float64)
        want = rng.uniform(-reach, reach, len(p))
        for _step in range(4):
            e = np.eye(3) * 0.25 * reach
            g = np.stack([f(p + e[k]) - f(p - e[k]) for k in range(3)], 1) / (0.5 * reach)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            p = p - (d - want)[:, None] * g
            d = np.asarray(f(p), np.float64)
        keep = (np.abs(d) <= reach) & ((p >= lo) & (p <= hi)).all(1)
        out.append(p[keep])
        got += int(keep.sum())
        if got >= n:
            break
    return np.concatenate(out)[:n]


def measure(field, cell: float = 0.0, box=None, under=None, n: int = 20000) -> dict:
    """``field``'s health in ``box`` (lo, hi; its bounds when left out). ``under``: a distance function; only points
    where the field differs from it count (what a sculpt layer changed)."""
    f = field.distance
    lo, hi = (np.asarray(v, np.float64) for v in (box or field.bounds()))
    if not cell:
        cell = max(float((hi - lo).max()) / 256, 1e-5)
    p = near_surface(f, lo, hi, NEAR * cell, n)
    if under is not None and len(p):
        p = p[np.abs(np.asarray(f(p)) - np.asarray(under(p))) > 0.02 * cell]
    if len(p) < 20:
        return {"within": 1.0, "steepest": 1.0, "healthy": True, "points": len(p), "cell": cell}
    slope, turn = gradient(f, p, cell)
    flat = turn < 0.5  # off the creases
    close = np.abs(np.asarray(f(p))) <= cell
    within = float(((slope[flat] >= LOW) & (slope[flat] <= HIGH)).mean()) if flat.any() else 1.0
    steep = float(np.percentile(slope[close], 99)) if close.any() else 1.0
    return {"within": round(within, 4), "steepest": round(steep, 3),
            "healthy": within >= GOOD_SHARE and steep <= GOOD_STEEP, "points": len(p), "cell": cell}
