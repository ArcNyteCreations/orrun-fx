# SPDX-License-Identifier: GPL-3.0-or-later
"""The land as a matched camera sees it: its skyline, what of it is in sight, and a mask of the photo laid on it.

All three come from one table round the camera: for each heading and distance, how steeply one looks at the ground there and the
steepest look at anything nearer. Ground is in sight when nothing nearer is looked at more steeply. The table depends on where the
camera stands and not on how it is turned, so turning and zooming in a fit cost nothing."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import map_coordinates

from . import outline
from .lens import PhotoCamera

NEAR = 0.5  # metres: where the table begins
CELLS = 2400  # an area is worked out on at most this many cells a side, unless a cell size is asked for
FINEST = 0.05  # metres


@dataclass(frozen=True)
class Land:
    """``height(x, y)`` in metres, water counted as ground, over ``box`` (x0, y0, x1, y1)."""

    height: Callable[[np.ndarray, np.ndarray], np.ndarray]
    box: tuple[float, float, float, float]


def of_terrain(t) -> Land:
    def height(x, y):
        h, layers = t._eval(x, y)
        w = layers["water"]
        return np.where(w > h, w, h)

    return Land(height, t.extent())


@dataclass(frozen=True)
class Table:
    """Round ``eye``: headings ``a`` (radians from +x, going up), distances ``r``; ``steep`` is the slope of the look at each place
    (n_a, n_r), -inf off the land; ``over`` the steepest up to and with it. ``end`` is where the land stops that way: the first
    distance past it stands for that."""

    eye: np.ndarray
    a: np.ndarray
    r: np.ndarray
    steep: np.ndarray
    over: np.ndarray
    end: np.ndarray

    def far(self, i, j) -> np.ndarray:
        """The distance that row ``i``, column ``j`` stands for."""
        return np.minimum(self.r[j], self.end[i])


def headings(cam: PhotoCamera, margin: float = 0.05) -> tuple[float, float]:
    """The headings the photo covers, ``margin`` of that more on each side; the whole circle when it sees straight up or down."""
    w, h = cam.size
    t = np.linspace(0, 1, 33)
    rim = np.concatenate([np.stack([t * w, 0 * t], 1), np.stack([t * w, 0 * t + h], 1), np.stack([0 * t, t * h], 1), np.stack([0 * t + w, t * h], 1)])
    for z in (1.0, -1.0):
        p, front = cam.project(cam.eye + np.array([[0, 0, z]]))
        if front[0] > 0 and (p[0] >= 0).all() and (p[0] <= cam.size).all():
            return -math.pi, math.pi
    d = cam.rays(rim)
    mid = cam.rays([[w / 2, h / 2]])[0]
    m = math.atan2(mid[1], mid[0])
    off = (np.arctan2(d[:, 1], d[:, 0]) - m + math.pi) % (2 * math.pi) - math.pi
    lo, hi = float(off.min()), float(off.max())
    pad = margin * (hi - lo)
    if hi - lo + 2 * pad >= 2 * math.pi:
        return m - math.pi, m + math.pi
    return m + lo - pad, m + hi + pad


def beside(run, pieces) -> None:
    """``run`` each piece, several at once: a real terrain takes about two seconds for a million places on one core."""
    pieces = list(pieces)
    if not pieces:
        return
    run(pieces[0])  # alone: a terrain works itself out on the first look
    with ThreadPoolExecutor(max(1, min((os.cpu_count() or 2) - 1, 8))) as pool:
        list(pool.map(run, pieces[1:]))


def round_eye(land: Land, eye, a0: float, a1: float, n: int, m: int) -> Land:
    """The same land, quick to read from places near ``eye``: its heights are taken once, along ``n`` headings from ``a0`` to ``a1`` at
    ``m`` distances, each a fixed part further than the last, and read off between those. Elsewhere it asks the land itself."""
    x0, y0, x1, y1 = land.box
    far = max(math.hypot(x - eye[0], y - eye[1]) for x in (x0, x1) for y in (y0, y1))
    lo, hi = math.log(NEAR), math.log(max(far, 2 * NEAR))
    a, r = np.linspace(a0, a1, n), np.exp(np.linspace(lo, hi, m))
    got = np.empty((n, m), np.float32)
    rows = max(1, 500_000 // m)

    def fill(i: int) -> None:
        c, s = np.cos(a[i : i + rows, None]), np.sin(a[i : i + rows, None])
        x, y = np.clip(eye[0] + c * r, x0, x1), np.clip(eye[1] + s * r, y0, y1)
        got[i : i + rows] = np.asarray(land.height(x.ravel(), y.ravel())).reshape(x.shape)

    beside(fill, range(0, n, rows))
    mid = (a0 + a1) / 2

    def height(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        dx, dy = x - eye[0], y - eye[1]
        i = ((np.arctan2(dy, dx) - mid + math.pi) % (2 * math.pi) - math.pi + mid - a0) / (a1 - a0) * (n - 1)
        j = (np.log(np.maximum(np.hypot(dx, dy), 1e-9)) - lo) / (hi - lo) * (m - 1)
        on = (i >= 0) & (i <= n - 1) & (j >= 0)
        out = np.empty(x.shape)
        if on.all():
            return map_coordinates(got, [i, j], order=1, mode="nearest", output=np.float64)
        out[on] = map_coordinates(got, [i[on], j[on]], order=1, mode="nearest", output=np.float64)
        out[~on] = land.height(x[~on], y[~on])
        return out

    return Land(height, land.box)


def table(land: Land, eye, a0: float, a1: float, n: int, m: int) -> Table:
    """``n`` headings, ``m`` distances, each a fixed part further than the last."""
    eye = np.asarray(eye, float)
    x0, y0, x1, y1 = land.box
    far = max(math.hypot(x - eye[0], y - eye[1]) for x in (x0, x1) for y in (y0, y1))
    a = np.linspace(a0, a1, n)
    r = np.geomspace(NEAR, max(far, 2 * NEAR), m)
    steep = np.full((n, m), -np.inf, np.float32)
    c, s = np.cos(a), np.sin(a)
    with np.errstate(divide="ignore", invalid="ignore"):  # where each heading leaves the box
        leave = [np.where(d > 0, (hi - e) / d, np.where(d < 0, (lo - e) / d, np.inf)) for d, e, lo, hi in ((c, eye[0], x0, x1), (s, eye[1], y0, y1))]
    end = np.maximum(np.minimum(*leave), 0.0) * (1.0 - 1e-9)
    first = np.minimum(np.searchsorted(r, end), m - 1)  # the first distance past the end
    rows = max(1, 500_000 // m)

    def fill(i: int) -> None:
        d = np.minimum(r, end[i : i + rows, None])
        x, y = eye[0] + c[i : i + rows, None] * d, eye[1] + s[i : i + rows, None] * d
        on = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (np.arange(m) <= first[i : i + rows, None]) & (d > 0)
        if on.any():
            t = np.full(x.shape, -np.inf)
            t[on] = (np.asarray(land.height(x[on], y[on]), float) - eye[2]) / d[on]
            steep[i : i + rows] = t

    beside(fill, range(0, n, rows))  # in pieces, so that a fine table doesn't need gigabytes in between
    return Table(eye, a, r, steep, np.maximum.accumulate(steep, axis=1), end)


def for_camera(land: Land, cam: PhotoCamera, fine: float = 1.0, margin: float = 0.05, along: float = 2.0) -> Table:
    """A table as fine as the photo: ``fine`` headings for each column, ``along`` distances for each heading (2: about as far apart as those)."""
    a0, a1 = headings(cam, margin)
    n = int(np.clip(cam.size[0] * fine * (1 + 2 * margin), 64, 6000))
    return table(land, cam.eye, a0, a1, n, int(np.clip(along * n, 400, 6000)))


def ridge(t: Table, land: Land | None = None) -> np.ndarray:
    """The land's skyline as world points, one for each heading that has land. With ``land`` the highest look is sought again on the land
    itself between the table's distances on either side."""
    j = np.argmax(t.steep, axis=1)
    top = t.steep[np.arange(len(t.a)), j]
    ok = np.isfinite(top) & (j > 0)
    r = t.far(np.arange(len(t.a)), j)
    if land is not None and ok.any():
        i, last = np.nonzero(ok)[0], len(t.r) - 1
        near, far = t.far(i, j[i] - 1), t.far(i, np.minimum(j[i] + 1, last))
        d = near[:, None] + (far - near)[:, None] * np.linspace(0, 1, 25)
        z = np.asarray(land.height((t.eye[0] + np.cos(t.a[i, None]) * d).ravel(), (t.eye[1] + np.sin(t.a[i, None]) * d).ravel())).reshape(d.shape)
        steep = (z - t.eye[2]) / d
        k = np.argmax(steep, axis=1)
        r[i], top[i] = d[np.arange(len(i)), k], steep[np.arange(len(i)), k]
    return np.stack([t.eye[0] + np.cos(t.a) * r, t.eye[1] + np.sin(t.a) * r, t.eye[2] + top * r], 1)[ok]


class View:
    """The land from a camera's place, for :func:`solve.to_land`: kept while the camera only turns."""

    def __init__(self, land: Land, fine: float = 0.5):
        self.land, self.fine = land, fine
        self._t: Table | None = None
        self._near: tuple | None = None  # (eye, headings, the land read once round it)
        self._circle: Table | None = None

    def rough(self, cam: PhotoCamera) -> np.ndarray:
        """The skyline all round from the camera's place, about two photo pixels fine: for trying many headings and lenses."""
        c = self._circle
        if c is None or np.abs(c.eye - cam.eye).max() > 1e-6:
            n = int(np.clip(math.pi * cam.size[0] * cam.focal / 2, 720, 3000))
            c = self._circle = table(self.land, cam.eye, -math.pi, math.pi, n, 800)
        return ridge(c, self.land)

    def _land(self, cam: PhotoCamera) -> Land:
        a0, a1 = headings(cam, 0.3)
        if self._near is None or np.linalg.norm(cam.eye - self._near[0]) > 100.0 or a0 < self._near[1] - 1e-9 or a1 > self._near[2] + 1e-9:
            b0, b1 = headings(cam, 0.4)
            n = int(np.clip(cam.size[0] * self.fine * 1.8, 1500, 6000))
            self._near = cam.eye, b0, b1, round_eye(self.land, cam.eye, b0, b1, n, int(np.clip(2 * n, 400, 6000)))
        return self._near[3]

    def table(self, cam: PhotoCamera) -> Table:
        a0, a1 = headings(cam, 0.0)
        t = self._t
        if t is None or np.abs(t.eye - cam.eye).max() > 1e-6 or a0 < t.a[0] - 1e-9 or a1 > t.a[-1] + 1e-9:
            t = self._t = for_camera(self._land(cam), cam, self.fine, 0.3, 1.0)
        return t

    def ridge(self, cam: PhotoCamera) -> np.ndarray:
        return ridge(self.table(cam), self.land)

    def quick(self, cam: PhotoCamera) -> tuple[Table, np.ndarray]:
        """A table and skyline good for a small picture, wherever near the last fine one the camera stands."""
        a0, a1 = headings(cam, 0.25)
        t = table(self._land(cam), cam.eye, a0, a1, 480, 600)
        return t, ridge(t, self._land(cam))

    def level(self, cam: PhotoCamera, z: float, t: Table | None = None) -> np.ndarray:
        """Where the camera sees ground at height ``z``: (h, w) bool."""
        w, h = cam.size
        X, Y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        p = hit(self.table(cam) if t is None else t, cam.rays(np.stack([X.ravel(), Y.ravel()], 1)))
        d = np.linalg.norm(p - cam.eye, axis=1)
        with np.errstate(invalid="ignore"):
            return (np.abs(p[:, 2] - z) < 0.3 + 0.002 * d).reshape(h, w)

    def sees(self, cam: PhotoCamera, points: np.ndarray) -> np.ndarray:
        return in_sight(self.table(cam), points, 4.0 / (cam.size[0] * cam.focal))


def shoreline(land: Land, level: float | None, x: float, y: float, reach: float, cells: int = 800) -> np.ndarray:
    """Points (n, 3) round the water that (x, y) is in, evenly spread: ground lower than ``level``, or, without one, as level as the
    ground is at (x, y). Looked for within ``reach`` metres."""
    from scipy.ndimage import label

    x0, y0, x1, y1 = land.box
    x0, y0, x1, y1 = max(x0, x - reach), max(y0, y - reach), min(x1, x + reach), min(y1, y + reach)
    step = max(x1 - x0, y1 - y0) / cells
    if not (x0 < x1 and y0 < y1):
        return np.zeros((0, 3))
    X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    H = np.asarray(land.height(X.ravel(), Y.ravel()), float).reshape(X.shape)
    if level is None:
        level = float(land.height(np.array([x]), np.array([y]))[0])
    deep = level + 0.05 - H  # over 0 on the water
    parts, _n = label(deep > 0)
    me = parts[int(np.clip(round((y - y0) / step), 0, H.shape[0] - 1)), int(np.clip(round((x - x0) / step), 0, H.shape[1] - 1))]
    if me == 0:
        return np.zeros((0, 3))
    value = np.where(parts == me, 1.0, 0.0)
    value = np.where((parts == me) | (parts == 0), np.clip(0.5 + deep / 0.2, 0.0, 1.0), value)
    out = []
    for ring in outline.rings(value, 0.5, 9.0):
        nxt = np.roll(ring, -1, 0)
        n = np.maximum(np.ceil(np.linalg.norm(nxt - ring, axis=1)).astype(int), 1)
        t = np.concatenate([np.arange(k) / k for k in n])
        i = np.repeat(np.arange(len(ring)), n)
        p = ring[i] + (nxt[i] - ring[i]) * t[:, None]
        rim = (p <= 0.5).any(1) | (p[:, 0] >= X.shape[1] - 1.5) | (p[:, 1] >= X.shape[0] - 1.5)  # cut off by the search, not a shore
        out.append(p[~rim])
    p = np.concatenate(out) if out else np.zeros((0, 2))
    return np.stack([x0 + p[:, 0] * step, y0 + p[:, 1] * step, np.full(len(p), level)], 1)


def _heading(t: Table, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which row of the table each direction is in (as a fraction), and whether the table has it."""
    a = (np.arctan2(d[..., 1], d[..., 0]) - t.a[0]) % (2 * math.pi)
    f = a / (t.a[1] - t.a[0])
    return np.minimum(f, len(t.a) - 1.0), f <= len(t.a) - 0.5


def hit(t: Table, rays: np.ndarray) -> np.ndarray:
    """Where rays from the eye meet the land: (n, 3), NaN where they meet the sky."""
    f, ok = _heading(t, rays)
    flat = np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-12)
    look = rays[:, 2] / flat
    out = np.full((len(rays), 3), np.nan)
    i = np.rint(f).astype(int)
    lo, hi = np.zeros(len(rays), int), np.full(len(rays), len(t.r))  # the first distance at which the ground is looked at as steeply
    while (hi > lo).any():
        mid = (lo + hi) // 2
        at = t.over[i, np.minimum(mid, len(t.r) - 1)] >= look
        go = hi > lo
        hi = np.where(go & at, mid, hi)
        lo = np.where(go & ~at, mid + 1, lo)
    ok &= (lo < len(t.r)) & (lo > 0)
    j = np.clip(lo, 1, len(t.r) - 1)
    s0, s1 = t.over[i, j - 1], t.over[i, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(np.isfinite(s0), (look - s0) / np.maximum(s1 - s0, 1e-12), 1.0)
    near, far = t.far(i, j - 1), t.far(i, j)
    r = near + np.clip(u, 0, 1) * (far - near)
    out[ok] = (t.eye + rays / flat[:, None] * r[:, None])[ok]
    return out


def in_sight(t: Table, points: np.ndarray, slack: float) -> np.ndarray:
    """Whether nothing nearer hides these points of the ground, ``slack`` (as a slope) forgiven."""
    d = points - t.eye
    r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    f, ok = _heading(t, d)
    i = np.rint(f).astype(int)
    step = math.log(t.r[1] / t.r[0])
    j = np.floor(np.log(np.maximum(r, NEAR) / NEAR) / step).astype(int) - 1  # what is right beside a point doesn't hide it
    before = np.where(j >= 0, t.over[i, np.clip(j, 0, len(t.r) - 1)], -np.inf)
    return ok & (d[:, 2] / r >= before - slack)


def distances(t: Table, cam: PhotoCamera, step: int = 4) -> np.ndarray:
    """How far the land is for every ``step``-th pixel, straight ahead of the camera; NaN for sky."""
    w, h = cam.size
    X, Y = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
    p = hit(t, cam.rays(np.stack([X.ravel(), Y.ravel()], 1)))
    return ((p - cam.eye) @ cam.turn[2]).reshape(X.shape)


def in_front(near: np.ndarray, t: Table, cam: PhotoCamera, step: int = 4, times: float = 2.0) -> np.ndarray:
    """0..1 for every ``step``-th pixel: things standing well in front of the land (a person, a tree against the far side), told by the
    depth network's ``near`` (h, w). Its scale is unknown and bends with distance, so a smooth curve is fitted to the land first;
    what looks ``times`` nearer than the curve is in front. Low growth on the ground itself is too close to it to be told."""
    far = distances(t, cam, step)
    d = near[step // 2 :: step, step // 2 :: step][: far.shape[0], : far.shape[1]].astype(float)
    ok = np.isfinite(far) & (far > 0) & (d > 0)
    if ok.sum() < 50:
        return np.zeros(far.shape)
    x, y = np.log(np.maximum(far[ok], NEAR)), np.log(d[ok])
    mid, wide = float(x.mean()), max(float(x.std()), 1e-6)
    A = np.stack([np.ones(len(x)), (x - mid) / wide, ((x - mid) / wide) ** 2], 1)
    weight, k = np.ones(len(x)), np.zeros(3)
    for _ in range(12):
        k = np.linalg.lstsq(A * weight[:, None], y * weight, rcond=None)[0]
        e = y - A @ k
        s = 1.4826 * float(np.median(np.abs(e))) + 1e-6
        weight = 1.0 / (1.0 + (np.maximum(e, 0.3 * -e) / s) ** 2)  # what stands in front is nearer than the land, never further
    if k[1] >= 0:
        return np.zeros(far.shape)  # the depth doesn't agree with this land at all: leave nothing out
    out = np.zeros(far.shape)
    out[ok] = np.clip((y - A @ k) / max(math.log(times), 2.5 * s) - 0.5, 0.0, 1.0)
    return out


@dataclass
class Laid:
    rings: list[np.ndarray]  # metres, (n, 2)
    cell: float
    square_metres: float
    seen: float  # how much of the outline in the photo lies on land, 0 to 1


def lay(mask: np.ndarray, cam: PhotoCamera, land: Land, t: Table, cell: float = 0.0, close: float = 0.0, smallest: float = 0.0,
        front: np.ndarray | None = None) -> Laid:
    """The rings on the land of a soft mask (h, w) over the photo. ``cell`` 0 picks one. ``close``: gaps up to this wide that the
    photo can't see into (behind a bush, a dip) are taken in when the area is on both sides. ``smallest``: square metres."""
    from scipy.ndimage import distance_transform_edt, map_coordinates

    w, h = cam.size
    ys, xs = np.nonzero(mask > 0.5)
    if not len(ys):
        return Laid([], cell, 0.0, 0.0)
    few = np.linspace(0, len(ys) - 1, min(len(ys), 400_000)).astype(int)
    p = hit(t, cam.rays(np.stack([xs[few] + 0.5, ys[few] + 0.5], 1)))
    on = np.isfinite(p[:, 0])
    seen = float(on.mean())
    if not on.any():
        return Laid([], cell, 0.0, 0.0)
    p = p[on]
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    if cell <= 0:
        cell = max(float((hi - lo).max()) / CELLS, FINEST)
    lo, hi = np.maximum(lo - 3 * cell, land.box[:2]), np.minimum(hi + 3 * cell, land.box[2:])
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1) + 1
    X, Y = np.meshgrid(lo[0] + np.arange(n[0]) * cell, lo[1] + np.arange(n[1]) * cell)
    value, clear = np.zeros(X.shape, np.float32), np.zeros(X.shape, bool)
    pixel = 2.0 / (w * cam.focal)
    rows = max(1, 1_000_000 // n[0])
    for i in range(0, n[1], rows):
        x, y = X[i : i + rows].ravel(), Y[i : i + rows].ravel()
        P = np.stack([x, y, np.asarray(land.height(x, y), float)], 1)
        px, z = cam.project(P)
        ok = (z > 0) & (px[:, 0] >= 0) & (px[:, 0] <= w) & (px[:, 1] >= 0) & (px[:, 1] <= h)
        ok[ok] = in_sight(t, P[ok], pixel)
        v = np.zeros(len(x), np.float32)
        at = [px[ok, 1] - 0.5, px[ok, 0] - 0.5]
        v[ok] = map_coordinates(mask, at, order=1, mode="nearest", output=np.float32)
        if front is not None:
            s = w / front.shape[1]
            hid = map_coordinates(front, [px[ok, 1] / s - 0.5, px[ok, 0] / s - 0.5], order=1, mode="nearest") > 0.5
            ok[ok] = ~hid
            v[~ok] = 0.0
        value[i : i + rows], clear[i : i + rows] = v.reshape(-1, n[0]), ok.reshape(-1, n[0])
    if close > 0:
        reach = 0.5 * close / cell
        pad = int(math.ceil(reach)) + 1
        yes = np.pad(value > 0.5, pad)
        if yes.any():
            wide = distance_transform_edt(~yes) <= reach
            full = distance_transform_edt(wide) > reach
            value = np.where(full[pad:-pad, pad:-pad] & ~clear, 1.0, value)
    rs = [lo + r * cell for r in outline.rings(value, 0.5, smallest / cell**2)]
    return Laid(rs, cell, abs(float(sum(outline.area(r) for r in rs))), seen)


def skyline(sky: np.ndarray) -> np.ndarray:
    """The height (px) in each column at which the sky ends, from a mask (h, w) over a half where there is sky; -inf where a column has
    none (the land goes on over the top), inf where it has nothing else."""
    s = np.asarray(sky, np.float32)
    h, w = s.shape
    on = s > 0.5
    j = np.argmin(on, axis=0)  # the first that isn't sky, coming down
    ok = on[0] & ~on.all(0)
    c = np.arange(w)
    a, b = s[np.maximum(j - 1, 0), c], s[j, c]
    return np.where(ok, j - 0.5 + (a - 0.5) / np.maximum(a - b, 1e-6), np.where(on.all(0), np.inf, -np.inf))


def shaded(t: Table, cam: PhotoCamera, land: Land, size: tuple[int, int]) -> np.ndarray:
    """What the camera sees of the land as a plain lit picture (h, w, 3) uint8 to place points on: level ground bluish, sky dark."""
    w, h = size
    c = cam.scaled(size)
    X, Y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    p = hit(t, c.rays(np.stack([X.ravel(), Y.ravel()], 1)))
    on = np.isfinite(p[:, 0])
    out = np.full((w * h, 3), 28, np.uint8)
    if on.any():
        x, y = p[on, 0], p[on, 1]
        d = np.maximum(np.linalg.norm(p[on] - cam.eye, axis=1) * 2.0 / (w * cam.focal), 0.05)  # over about a pixel, so far hills don't sparkle
        gx = (np.asarray(land.height(x + d, y)) - np.asarray(land.height(x - d, y))) / (2 * d)
        gy = (np.asarray(land.height(x, y + d)) - np.asarray(land.height(x, y - d))) / (2 * d)
        lamp = cam.turn[0] * 0.6 - cam.turn[2] * [0.5, 0.5, 0.0] + [0, 0, 0.7]  # from the side, so folds show
        lamp /= np.linalg.norm(lamp)
        lit = np.clip((-gx * lamp[0] - gy * lamp[1] + lamp[2]) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
        colour = np.where((np.hypot(gx, gy) < 1e-4)[:, None], [120, 170, 205], [205, 200, 190])
        out[on] = np.clip(colour * (0.18 + 0.82 * lit)[:, None], 0, 255)
    return out.reshape(h, w, 3)
