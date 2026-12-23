# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawn surface of open water round its simulated patches (docs/LIQUID.md "Open water"): one sheet of triangles,
fine at the patches and coarser away from them, with the patches left out.

Where the two meet, both are the same surface: outside, the sheet eases from its own height to the simulated water's
(over ``EASE`` cells); inside, it goes on as that water's own drawn surface, height and slope, for ``CROSS`` cells, and
only there dips under it, by hundredths of a cell at first. So there is no line where one crosses the other at an angle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EASE = 10.0  # cells outside a patch over which the sheet comes to the simulated water's height
FOLLOW = (-1.0, 1.0)  # cells inside between which it goes from that height to the drawn surface itself
OUT = 2.0  # cells outside the drawn water may still reach: the sheet stays over it there
CROSS = 3.0  # cells inside where it goes under
INSIDE = 5  # cells it reaches inside
OVER = 0.01  # cells it lies over the water before that, and
DIP = 0.12  # cells it is under it at its inner end
RIM = 3.0  # cells the inner rim hangs down: no slit shows the sky under the water
MEASURE = (1.0, 6.0)  # cells inside a patch between which the two heights are compared


@dataclass
class Sheet:
    points: np.ndarray  # the grid's, row by row, then the rim's
    triangles: np.ndarray
    x: np.ndarray  # the grid's lines
    y: np.ndarray
    kept: np.ndarray  # (len(x) - 1, len(y) - 1) quads drawn
    shows: np.ndarray  # those of them that are not under the simulated water


def _steps(length: float, first: float, grow: float, widest: float) -> np.ndarray:
    """Steps that add up to ``length``, each ``grow`` times the one before from ``first`` on, at most ``widest``."""
    if length <= 1e-9:
        return np.zeros(0)
    out, s, total = [], first, 0.0
    while total < length - 1e-9:
        out.append(s)
        total += s
        s = min(s * grow, widest)
    a = np.asarray(out)
    return a * (length / total)


def _between(a: float, b: float, first: float, grow: float, widest: float, ends: tuple[bool, bool]) -> np.ndarray:
    """Points inside (a, b), fine at the ends that touch a patch."""
    if b - a <= 1e-9:
        return np.zeros(0)
    if all(ends):
        up = _steps(0.5 * (b - a), first, grow, widest)
        s = np.concatenate([up, up[::-1]])
    else:
        s = _steps(b - a, first, grow, widest)
        s = s if ends[0] else s[::-1]
    return a + np.cumsum(s)[:-1]


def axis(spans, lo: float, hi: float, dx: float, most: int, widest: float = np.inf) -> np.ndarray:
    """Grid lines from ``lo`` to ``hi``: half a cell apart in ``spans`` (whole cells) if ``most`` allows, else a cell,
    and wider away from them (at most ``widest``)."""
    joined: list[list[float]] = []
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in spans):
        if b < a:
            continue
        if joined and a <= joined[-1][1] + 4 * dx:
            joined[-1][1] = max(b, joined[-1][1])
        else:
            joined.append([a, b])
    if not joined:
        c = 0.5 * (lo + hi)
        joined = [[c, c]]
    fine = 0.5 * dx
    if sum(b - a for a, b in joined) / fine > 0.6 * most:
        fine = dx

    def lines(grow):
        out, at = [], lo
        for k, (a, b) in enumerate(joined):
            out += [[at], _between(at, a, fine, grow, widest, (k > 0, True))]
            out.append(np.linspace(a, b, max(round((b - a) / fine), 1) + 1)[:-1] if b > a else [])
            at = b
        out += [[at], _between(at, hi, fine, grow, widest, (True, False)), [hi]]
        x = np.concatenate([np.asarray(o, np.float64) for o in out])
        return x[np.concatenate([[True], np.diff(x) > 1e-6 * dx])]

    a, b = 1.0, 4.0
    if len(lines(1.03)) <= most:
        return lines(1.03)
    for _ in range(20):
        g = 0.5 * (a + b)
        a, b = (g, b) if len(lines(g)) > most else (a, g)
    return lines(b)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spread(gap: np.ndarray, known: np.ndarray) -> np.ndarray:
    """``gap`` where it is known, smoothed and carried on into the cells round about."""
    from scipy.ndimage import gaussian_filter

    out, weight = np.zeros(gap.shape), np.zeros(gap.shape)
    w = known.astype(np.float64)
    for sigma, share in ((1.5, 1.0), (4.0, 1e-2), (10.0, 1e-4)):
        m = gaussian_filter(w, sigma, mode="constant")
        out += share * gaussian_filter(w * gap, sigma, mode="constant")
        weight += share * m
    return np.where(weight > 1e-9, out / np.maximum(weight, 1e-9), 0.0)


def build(surface, dx: float, lo, hi, first=(0, 0), mask: np.ndarray | None = None, top=None, most: int = 560,
          widest: float = np.inf, draw=None) -> Sheet:
    """The sheet over ``lo`` .. ``hi`` (x, y). ``surface(xy)``: open water's height. ``mask``: the cell columns that are
    simulated, from cell ``first`` on (whole cells of ``dx`` from 0). ``top(xy, z)``: the height of the simulated
    water's drawn surface near ``z`` (nan: none there). ``draw(xy)``: where there is open water to draw (everywhere)."""
    from scipy.ndimage import distance_transform_edt, label, find_objects, map_coordinates

    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    spans: tuple[list, list] = ([], [])
    some = mask is not None and mask.any()
    if some:
        assert mask is not None
        pad = int(EASE) + 2
        mask, first = np.pad(mask, pad), np.asarray(first) - pad
        for box in find_objects(label(mask, np.ones((3, 3)))[0]):
            for a in range(2):
                spans[a].append(((first[a] + box[a].start - 2) * dx, (first[a] + box[a].stop + 2) * dx))
        d = np.where(mask, distance_transform_edt(mask) - 0.5, 0.5 - distance_transform_edt(~mask))
    gx, gy = (axis(spans[a], lo[a], hi[a], dx, most, widest) for a in range(2))
    xy = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    z = np.asarray(surface(xy), np.float64)
    inside = np.full(len(xy), -1e9)
    if mask is not None and some:
        def at(field, p, fill):
            return map_coordinates(field, (p / dx - first - 0.5).T, order=1, mode="constant", cval=fill)

        inside = at(d, xy, -1e9)
        near = inside > -EASE
        if top is not None:
            ring = np.argwhere(mask & (d >= MEASURE[0]) & (d <= MEASURE[1]))
            p = (ring + first + 0.5) * dx
            s = surface(p)
            g = np.asarray(top(p, s), np.float64) - s
            ok = np.isfinite(g)
            gap, known = np.zeros(mask.shape), np.zeros(mask.shape, bool)
            gap[ring[ok, 0], ring[ok, 1]], known[ring[ok, 0], ring[ok, 1]] = g[ok], True
            lift = np.zeros(len(xy))
            lift[near] = map_coordinates(_spread(gap, known), (xy[near] / dx - first - 0.5).T, order=3, mode="nearest")
            z += lift * _smooth(1.0 + inside / EASE)
            follow = (inside > -OUT) & (inside < INSIDE + 1.5)
            real, ours = np.asarray(top(xy[follow], z[follow]), np.float64), z[follow]
            w = _smooth((inside[follow] - FOLLOW[0]) / (FOLLOW[1] - FOLLOW[0]))
            met = ours + w * (real - ours)
            over = 0.5 * (met + real + np.hypot(met - real, 0.02 * dx * (1.0 - w)))  # (a rounded max: never under it)
            z[follow] = np.where(np.isfinite(real), over, ours)
        z += dx * OVER * _smooth(1.0 + inside / EASE)
        t = np.clip(inside - (CROSS - 1.5), 0.0, None)  # (a parabola: it leaves the surface at no angle)
        z -= dx * np.minimum(OVER * (t / 1.5) ** 2 + (DIP / 4.0) * np.clip(inside - CROSS, 0.0, None) ** 2, 1.0)
    nx, ny = len(gx), len(gy)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    kept = shows = np.ones((nx - 1, ny - 1), bool)
    if some:
        c = np.stack(np.meshgrid(0.5 * (gx[1:] + gx[:-1]), 0.5 * (gy[1:] + gy[:-1]), indexing="ij"), -1).reshape(-1, 2)
        deep = at(d, c, -1e9).reshape(nx - 1, ny - 1)
        kept, shows = deep <= INSIDE, deep < CROSS - 1.0
    a = (i * ny + j)[kept]
    tris = np.concatenate([np.stack([a, a + ny, a + ny + 1], 1), np.stack([a, a + ny + 1, a + 1], 1)])
    pts = np.column_stack([xy, z])
    pts, tris = _hang(pts, tris, kept, ny, RIM * dx)
    if draw is not None:
        tris = tris[draw(pts[tris].mean(1)[:, :2])]
    return Sheet(pts.astype(np.float32), tris.astype(np.int32), gx, gy, kept, shows)


def _hang(pts, tris, kept, ny: int, down: float):
    """The holes' rims hang down (points of their own, so the sheet's shading does not bend towards them)."""
    k = np.pad(kept, 1, constant_values=True)
    e = []
    for axis_, step, ends in ((0, -1, ((0, 1), (0, 0))), (0, 1, ((1, 0), (1, 1))), (1, -1, ((0, 0), (1, 0))),
                              (1, 1, ((1, 1), (0, 1)))):
        # a quad left out whose neighbour on that side is drawn
        rim = np.argwhere(~kept & np.roll(k, -step, axis_)[1:-1, 1:-1])
        p, q = ends
        e.append(np.stack([(rim[:, 0] + p[0]) * ny + rim[:, 1] + p[1], (rim[:, 0] + q[0]) * ny + rim[:, 1] + q[1]], 1))
    e = np.concatenate(e)
    if not len(e):
        return pts, tris
    own, idx = np.unique(e, return_inverse=True)
    idx = idx.reshape(-1, 2) + len(pts)
    m = len(own)
    low = idx + m
    pts = np.concatenate([pts, pts[own], pts[own] - (0.0, 0.0, down)])
    more = np.concatenate([np.stack([idx[:, 0], idx[:, 1], low[:, 1]], 1), np.stack([idx[:, 0], low[:, 1], low[:, 0]], 1)])
    return pts, np.concatenate([tris, more])
