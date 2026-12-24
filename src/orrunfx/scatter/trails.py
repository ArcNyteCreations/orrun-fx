# SPDX-License-Identifier: GPL-3.0-or-later
"""Animal trails: a drawn line, or the easiest way between places, and what walking it does to the growth.

Animals and people alike keep to gentle ground, go round water and thick wood, and follow each other: a way that has
been trodden is easier, so trails join and part instead of running side by side."""

from __future__ import annotations

import numpy as np

from .ground import ScatterError

MOST = 400  # cells across the search


def _grid(ground, box, n):
    x0, y0, x1, y1 = box
    cell = max(x1 - x0, y1 - y0) / n
    nx, ny = max(int(np.ceil((x1 - x0) / cell)) + 1, 2), max(int(np.ceil((y1 - y0) / cell)) + 1, 2)
    X, Y = np.meshgrid(x0 + np.arange(nx) * cell, y0 + np.arange(ny) * cell)
    P, _N, know = ground.at(X.ravel(), Y.ravel())
    shape = (ny, nx)
    return cell, shape, P[:, 2].reshape(shape), {k: np.asarray(v, float).reshape(shape) for k, v in know.items()}


def easiest(ground, places, avoid=None, steep: float = 12.0, follow: float = 0.6, box=None, fine: int = 220) -> list[np.ndarray]:
    """The easiest ways that join ``places`` [[x, y], ...] in turn, as lines (n, 2).

    ``steep``: the slope in degrees at which a step costs twice as much; ``avoid(x, y)``: 0..1, how hard a place is to get through
    (thick wood, a map of the user's); ``follow``: how much a trodden way is preferred, 0..1. Water deeper than a hand is waded only
    where there is no way round."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    A = np.asarray(places, float)[:, :2]
    if len(A) < 2:
        raise ScatterError("a trail needs at least two places to go between")
    if box is None:
        pad = 0.35 * max(np.ptp(A[:, 0]), np.ptp(A[:, 1]), 1.0)
        x0, y0, x1, y1 = getattr(ground, "box", (-np.inf, -np.inf, np.inf, np.inf))
        box = (max(A[:, 0].min() - pad, x0), max(A[:, 1].min() - pad, y0), min(A[:, 0].max() + pad, x1), min(A[:, 1].max() + pad, y1))
    out_of = (A[:, 0] < box[0] - 1e-6) | (A[:, 0] > box[2] + 1e-6) | (A[:, 1] < box[1] - 1e-6) | (A[:, 1] > box[3] + 1e-6)
    if out_of.any():
        raise ScatterError(f"place {int(np.flatnonzero(out_of)[0]) + 1} of the trail is off the land")
    cell, (ny, nx), z, know = _grid(ground, box, min(fine, MOST))
    i = np.arange(ny * nx).reshape(ny, nx)
    hard = np.ones((ny, nx))
    if "under_water" in know:
        hard += 30.0 * np.clip(know["under_water"] / 0.15, 0, 1)
    if avoid is not None:
        X, Y = np.meshgrid(box[0] + np.arange(nx) * cell, box[1] + np.arange(ny) * cell)
        hard += 6.0 * np.clip(np.asarray(avoid(X.ravel(), Y.ravel()), float).reshape(ny, nx), 0, 1)
    pairs = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1), (2, 1), (1, 2), (-1, 2), (-2, 1)):  # eight more ways than a chess king: smooth lines
        a = i[max(0, -dy) : ny - max(0, dy), max(0, -dx) : nx - max(0, dx)]
        pairs.append((a.ravel(), (a + dy * nx + dx).ravel(), np.hypot(dx, dy) * cell))
    p = np.concatenate([a for a, _, _ in pairs])
    q = np.concatenate([b for _, b, _ in pairs])
    far = np.concatenate([np.full(len(a), d) for a, _, d in pairs])
    climb = np.degrees(np.arctan(np.abs(z.ravel()[q] - z.ravel()[p]) / far))
    base = far * (1.0 + (climb / max(steep, 0.1)) ** 2)
    trodden = np.ones(ny * nx)
    at = lambda v: int(round((v[1] - box[1]) / cell)) * nx + int(round((v[0] - box[0]) / cell))  # noqa: E731
    lines = []
    for a, b in zip(A[:-1], A[1:], strict=True):
        w = base * 0.5 * (hard.ravel()[p] * trodden[p] + hard.ravel()[q] * trodden[q])
        n = ny * nx
        G = coo_matrix((w, (p, q)), (n, n)).tocsr()
        s, e = min(at(a), n - 1), min(at(b), n - 1)
        _d, before = dijkstra(G, directed=False, indices=s, return_predecessors=True)
        way = [e]
        while way[-1] != s and before[way[-1]] >= 0:
            way.append(int(before[way[-1]]))
        way = np.array(way[::-1])
        trodden[way] = 1.0 - 0.75 * np.clip(follow, 0, 1)
        L = np.stack([box[0] + (way % nx) * cell, box[1] + (way // nx) * cell], 1)
        L[0], L[-1] = a, b
        lines.append(_smooth(L))
    return lines


def _smooth(L: np.ndarray, times: int = 12) -> np.ndarray:
    """Without the corners of the search grid; the ends stay."""
    if len(L) < 3:
        return L
    for _ in range(times):
        L = np.concatenate([L[:1], 0.25 * L[:-2] + 0.5 * L[1:-1] + 0.25 * L[2:], L[-1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
    n = max(int(s[-1] / max(np.median(np.diff(s)) * 3, 1e-6)), 2)
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, L[:, k]) for k in (0, 1)], 1)


def trail(lines, width: float = 0.6, use: float = 0.7, name: str = "trail", wander: float = 0.12, seed: int = 0) -> dict:
    """A map (usermaps.py) of how trodden each place is. ``use`` 0..1: a few animals now and then .. a path worn to bare earth.
    ``wander``: how much its width comes and goes."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 95])
    marks = []
    for L in lines:
        L = np.asarray(L, float)[:, :2]
        w = width * np.clip(1 + wander * 2 * np.convolve(rng.normal(0, 1, len(L) + 4), np.ones(5) / 5, "valid"), 0.5, 1.8)
        # a worn middle in a wider band where the growth is only brushed aside
        marks.append({"kind": "line", "points": [[float(a), float(b), float(c) * 2.6] for (a, b), c in zip(L, w, strict=True)], "width": width * 2.6, "strength": 0.35 * use, "soft": 1.0})
        marks.append({"kind": "line", "points": [[float(a), float(b), float(c)] for (a, b), c in zip(L, w, strict=True)], "width": width, "strength": float(use), "soft": 0.6})
    return {"name": name, "join": "strongest", "most": 1.0, "marks": marks}


def trodden(P, m: dict, step: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """How trodden each place is, and which way growth is pushed there (level, unit): out from the middle of the trail."""
    from ..usermaps import value

    x, y = P[:, 0], P[:, 1]
    v = value(m, x, y)
    g = np.stack([value(m, x + step, y) - value(m, x - step, y), value(m, x, y + step) - value(m, x, y - step)], 1)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    way = np.where(n > 1e-9, -g / np.maximum(n, 1e-9), 0.0)
    way[(n[:, 0] <= 1e-9) & (v > 0)] = [1.0, 0.0]  # in the very middle nothing says left or right
    return v, way


def press(A: np.ndarray, how: np.ndarray, way: np.ndarray, most: float = 75.0) -> np.ndarray:
    """The turns ``A`` (n, 3, 3) of plants pushed over: leaned along ``way`` by up to ``most`` degrees, and pressed flatter."""
    a = np.radians(most) * np.clip(how, 0, 1) ** 0.8
    on = np.linalg.norm(way, axis=1) > 1e-9
    axis = np.stack([-way[:, 1], way[:, 0], 0 * a], 1)
    axis[~on] = [1.0, 0.0, 0.0]
    from .rules import _spin

    return _spin(axis, np.where(on, a, 0.0)) @ A


def steps(line, ground, stride: float = 0.45, side: float = 0.10, seed: int = 0, feet: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where feet came down along a line: places, the ground's normals and the way each points."""
    L = np.asarray(line, float)[:, :2]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 96])
    n = max(int(s[-1] / stride * feet / 2), 1)
    k = np.arange(n)
    at = (k + 0.5) * s[-1] / n + rng.normal(0, 0.06 * stride, n)
    c = np.stack([np.interp(at, s, L[:, j]) for j in (0, 1)], 1)
    d = np.stack([np.interp(at + 0.2, s, L[:, j]) - np.interp(at - 0.2, s, L[:, j]) for j in (0, 1)], 1)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    c = c + np.stack([-d[:, 1], d[:, 0]], 1) * (np.where(k % 2, 1, -1) * side + rng.normal(0, 0.15 * side, n))[:, None]
    P, N, _know = ground.at(c[:, 0], c[:, 1])
    turn = np.arctan2(-d[:, 0], d[:, 1]) + rng.normal(0, 0.08, n)
    return P, N, turn


__all__ = ["easiest", "press", "steps", "trail", "trodden"]
