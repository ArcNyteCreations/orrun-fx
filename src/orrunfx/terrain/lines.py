# SPDX-License-Identifier: GPL-3.0-or-later
"""What a line drawn on the land has to know about it (docs/TERRAIN.md "Shape by hand"): whether hills stand in a river's way, where it
meets another river, how it gets down a land that can't be worn any more, and at what heights its valley, or a drawn range or valley, is kept."""

from __future__ import annotations

import numpy as np

from .core import Terrain
from .fmath import smoothstep
from .shapes import Path, densify, parse_points

STEP = 220  # cells across the grid a river looks for its way on


def _heights(t: Terrain, way: np.ndarray) -> np.ndarray:
    return t.sample(way[:, 0], way[:, 1])["height"]


def in_the_way(t: Terrain, P: np.ndarray, size: float) -> tuple[float, bool]:
    """Metres of hill a river along ``P`` would have to cut through (the higher ground its level floor takes in counts for a part), and
    whether it was drawn from its mouth up."""
    way = densify(P, max(size, 1.0))
    h = _heights(t, way)
    down, up = (float((v - np.minimum.accumulate(v)).max()) for v in (h, h[::-1]))
    turn = up < down and h[-1] > h[0]
    if turn:
        way, h, down = way[::-1], h[::-1], up
    d = np.gradient(way, axis=0)
    d = np.stack([-d[:, 1], d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    beside = (
        np.minimum(*(_heights(t, way + k * 4.0 * size * d) for k in (-1.0, 1.0))) if len(way) > 1 else h
    )  # hills on both sides: a valley there is
    slope = np.maximum(*(_heights(t, way + k * 4.0 * size * d) for k in (-1.0, 1.0))) - h if len(way) > 1 else h * 0.0
    return max(down, 0.6 * float(np.percentile(np.where(beside > h, 0.0, slope), 90))), turn


def much_hill(size: float) -> float:
    """More than this in its way and a river gets a valley instead of a cut."""
    return max(15.0, min(1.5 * size, 40.0))


def until_a_river(t: Terrain, P: np.ndarray, size: float, fills: float = 5.0) -> np.ndarray:
    """The line as far as the first river it runs into: there its water goes on in that one. ``fills``: metres its valley's floor can be raised to meet it."""
    if not any(s["kind"] == "river" for s in t.stages):
        return P
    dry = Terrain(t.world, t.macro_params, t.features, [s for s in t.stages if s["kind"] != "river"])
    way = densify(P, max(0.25 * size, 1.0))
    wet = np.isfinite(t.sample(way[:, 0], way[:, 1])["water"]) & ~np.isfinite(dry.sample(way[:, 0], way[:, 1])["water"])
    first = int(np.argmin(wet)) if not wet.all() else 0  # one that branches off a river starts in it
    meets = np.flatnonzero(wet[first:])
    if not len(meets) or meets[0] < 4:
        return P
    end = way[first + meets[0]]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])[first + meets[0]]
    along = np.array([int(np.argmin(np.linalg.norm(way - q, axis=1))) for q in P])
    kept = P[along < first + meets[0]]
    if s <= size:
        return P
    # water that stands higher than ground the line has been on can't be reached: it goes on down, to a lower stretch of that river
    h = _heights(t, way[first : first + meets[0]])
    k = first + int(np.argmin(h))
    lowest, stands = float(h.min()), float(t.sample(end[:1], end[1:])["water"][0])
    if stands > lowest + fills:
        for r in (Path(densify(parse_points(str(q["points"])), max(size, 1.0))) for q in t.stages if q["kind"] == "river" and q.get("points")):
            z = _heights(t, r.points)
            lower = np.flatnonzero((z < lowest - 5.0) & (r.s > float(r.near(end[:1], end[1:])[1][0])))
            if len(lower) and np.linalg.norm(r.points - end, axis=1).min() < 40.0 * size:
                down = densify(downhill(t, np.stack([way[k], r.points[lower[0]]]), size), size)
                beside = np.flatnonzero(r.near(down[:, 0], down[:, 1])[0] < 4.0 * size)  # it doesn't run along beside that one: it joins it there
                if len(beside) and beside[0] < len(down) - 1:
                    down = np.concatenate([down[: beside[0]], r.points[np.linalg.norm(r.points - down[beside[0]], axis=1).argmin()][None]])
                down = np.concatenate([down[:-1:4], down[-1:]])
                return np.concatenate([P[along < k], down] if (along < k).any() else [P[:1], down])
    return np.concatenate([kept if len(kept) else P[:1], end[None]])


def to_the_sea(t: Terrain, P: np.ndarray, size: float) -> np.ndarray:
    """The part of the line that is on land, and a little of the sea at its ends: a river ends at its mouth."""
    sea = next((float(s.get("level", 0.0)) for s in t.stages if s["kind"] == "sea"), None)
    if sea is None:
        return P
    way = densify(P, max(0.25 * size, 1.0))
    land = np.flatnonzero(_heights(t, way) > sea)
    more = int(np.ceil(3.0 * size / max(0.25 * size, 1.0)))
    if not len(land) or (land[0] <= more and land[-1] >= len(way) - 1 - more):
        return P
    i, j = max(land[0] - more, 0), min(land[-1] + more, len(way) - 1)
    along = np.array([int(np.argmin(np.linalg.norm(way - q, axis=1))) for q in P])
    return np.concatenate([way[i][None], P[(along > i) & (along < j)], way[j][None]])


def downhill(t: Terrain, P: np.ndarray, size: float) -> np.ndarray:
    """A way from the first to the last point that keeps near the line and climbs as little as it can: down the valleys there are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    x0, y0, x1, y1 = t.extent()
    c = (x1 - x0) / STEP
    X, Y = np.meshgrid(x0 + np.arange(STEP + 1) * c, y0 + np.arange(STEP + 1) * c)
    h = t.sample(X, Y)["height"]
    length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    aside = 1.0 + (Path(densify(P, c)).near(X, Y)[0] / (4.0 * size + 0.25 * length)) ** 2
    n = STEP + 1
    at = np.arange(n * n).reshape(n, n)
    rows, cols, cost = [], [], []
    for oy, ox in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
        a = np.s_[max(-oy, 0) : n - max(oy, 0), max(-ox, 0) : n - max(ox, 0)]
        b = np.s_[max(oy, 0) : n - max(-oy, 0), max(ox, 0) : n - max(-ox, 0)]
        rows.append(at[a].ravel())
        cols.append(at[b].ravel())
        cost.append((c * np.hypot(ox, oy) * aside[b] + 60.0 * np.maximum(h[b] - h[a], 0.0)).ravel())
    g = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tocsr()
    i, j = (int(at[tuple(np.clip(np.rint((q[::-1] - (y0, x0)) / c), 0, n - 1).astype(int))]) for q in (P[0], P[-1]))
    before = dijkstra(g, indices=i, return_predecessors=True)[1]
    way = [j]
    while way[-1] != i:
        way.append(int(before[way[-1]]))
    Q = np.stack([X.ravel()[way[::-1]], Y.ravel()[way[::-1]]], -1)
    from scipy.ndimage import gaussian_filter1d

    Q = gaussian_filter1d(Q, 1.5, axis=0, mode="nearest")[:: max(int(2.0 * size / c), 3)]
    return np.concatenate([P[:1], Q[1:-1], P[-1:]]) if len(Q) > 2 else P


def _text(z: np.ndarray) -> str:
    return " ".join(f"{v:.1f}" for v in z)


def _evenly(P: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Places evenly along a line, no more than some 240, and how far along it they are."""
    path = Path(densify(P, max(0.25 * size, 1.0)))
    s = np.linspace(0.0, path.length, int(np.clip(path.length / size, 12, 240)))
    return np.stack([np.interp(s, path.s, path.points[:, k]) for k in (0, 1)], -1), s


def river_levels(t: Terrain, P: np.ndarray, size: float) -> str:
    """How high a river's valley lies along its line: as the land falls, through what is in the way, and never under the sea, lake or river it ends in."""
    from scipy.ndimage import gaussian_filter1d

    way, s = _evenly(P, size)
    got = t.sample(way[:, 0], way[:, 1])
    h, w = got["height"], got["water"]
    end = float(w[-1]) if np.isfinite(w[-1]) else float(h.min())
    z = np.minimum.accumulate(np.where(np.isfinite(w), np.maximum(h, w), h))
    z = gaussian_filter1d(z, max(len(z) / 40.0, 1.0), mode="nearest")
    left = np.maximum(s[-1] - s - 2.5 * size, 0.0)
    steep = max(0.1, 1.5 * float((np.maximum(z - end, 0.0) / np.maximum(left, 0.1 * s[-1])).max()))  # it cuts down to the water it ends in: no fall at the end
    return _text(np.clip(z, end + 0.003 * left, end + steep * left))


def as_asked(t: Terrain, spline: dict, much: float) -> dict:
    """The settings of a range or a valley under the erosion that leave it ``much`` metres high or deep: the heights its crest or its floor is kept at."""
    from scipy.ndimage import gaussian_filter1d

    from .noise import fbm

    P = np.array([[float(v) for v in q.split()] for q in spline["points"].split(";")])
    size = float(spline["width"])
    way, s = _evenly(P, size)
    h = _heights(t, way)
    even = gaussian_filter1d(h, len(h) / 14.0, mode="nearest")
    if spline["spline"] == "river":
        z = even - much
        return {**spline, "depth": min(much, 5000.0), "levels": _text(z - np.median(z - (h - much)))}
    crest = 1.0 + 0.3 * fbm(way[:, 0], way[:, 1], t.seed, 4.0 * size, 4, salt=67)
    ends = smoothstep(0.0, 1.0, np.minimum(s, s[-1] - s) / (0.12 * s[-1]))
    return {**spline, "height": min(much, 1e4), "hard": 0.3, "gain": 0.0, "levels": _text(even + much * crest * ends)}
