# SPDX-License-Identifier: GPL-3.0-or-later
"""What a line drawn on the land has to know about it (docs/TERRAIN.md "Shape by hand"): whether hills stand in a river's way, where it
meets another river, how it gets down a land that can't be worn any more, and how hard to push for a range as high as asked."""

from __future__ import annotations

import numpy as np

from .core import Terrain
from .shapes import densify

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


def until_a_river(t: Terrain, P: np.ndarray, size: float) -> np.ndarray:
    """The line as far as the first river it runs into: there its water goes on in that one."""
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
    along = np.array([np.linalg.norm(way - q, axis=1).argmin() for q in P])
    kept = P[along < first + meets[0]]
    return np.concatenate([kept if len(kept) else P[:1], end[None]]) if s > size else P


def downhill(t: Terrain, P: np.ndarray, size: float) -> np.ndarray:
    """A way from the first to the last point that keeps near the line and climbs as little as it can: down the valleys there are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from .shapes import Path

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


def as_asked(t: Terrain, spline: dict, much: float) -> dict:
    """The settings of a range or a valley under the erosion that leave it ``much`` metres high or deep: tried on a coarse land, which takes a
    fraction of a second, and corrected, since how much of it is worn away or added to differs from land to land."""
    x0, _y0, x1, _y1 = t.extent()
    bare = Terrain({**t.world, "size": 101, "cell": (x1 - x0) / 100.0}, t.macro_params, t.features)
    sharper = Terrain(t.world, t.macro_params, t.features).draft()
    P = np.array([[float(v) for v in q.split()] for q in spline["points"].split(";")])
    way = densify(P, (x1 - x0) / 200.0)
    way = way[(np.abs(way - (0.5 * (x0 + x1), 0.5 * (_y0 + _y1))) < 0.48 * (x1 - x0)).all(1)]
    if len(way) < 3 or much <= 0:
        return spline
    way = way[len(way) // 10 : len(way) - len(way) // 10]
    was = _heights(bare, way)
    ridge = spline["spline"] == "ridge"
    lo, hi = np.percentile(bare.solve().height, (5, 95))
    push, best, hard = 1.0, (np.inf, spline), 0.0
    for k in range(8):
        if k == 6 or (
            k and best[0] < 0.12 * much and bare is not sharper
        ):  # near enough on the coarse one: on to the one that will be seen
            bare, best = sharper, (np.inf, best[1])
            was = _heights(bare, way)
        p = dict(spline)
        if ridge:
            if (
                k == 3 and best[0] > 0.3 * much and push > 3.0
            ):  # it wears as fast as it is piled up: give it harder rock
                hard, push = 0.95, 1.0
            p.update(
                hard=hard,
                height=min(much * push, 1e4),
                gain=float(np.clip(push * much / max(hi - lo, 1.0), 0.05, 20.0)),
            )
        else:
            p.update(depth=min(much * max(push, 1.0), 5000.0), strength=float(np.clip(push, 0.02, 1.0)))
        got = float(np.median(_heights(bare.with_feature({"kind": "spline", **p}), way) - was)) * (
            1.0 if ridge else -1.0
        )
        if abs(got - much) < best[0]:
            best = (abs(got - much), p)
        if best[0] < 0.2 * much and bare is sharper:
            break
        if bare is not sharper and best[0] < 0.12 * much:
            continue
        push = float(np.clip(push * np.clip(much / max(got, 0.1 * much), 0.3, 3.0), 0.02, 40.0))
    return best[1]
