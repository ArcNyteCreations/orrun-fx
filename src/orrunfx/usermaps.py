# SPDX-License-Identifier: GPL-3.0-or-later
"""Maps the user makes: a value from 0 up at every place of the land, under a name of the user's own (docs/plans/vegetation.md).

A scene has none until one is added in the settings. A map is a plain dict, so it saves with the scene:

``{"name", "join": "add" | "strongest", "most": 1.0, "marks": [...]}``

and its marks are laid down in order:

* ``brush``: ``points`` [[x, y], ...], ``size`` (radius, m), ``strength``, ``soft`` (0 hard .. 1), ``erase``.
* ``line``: ``points`` [[x, y, width, strength, soft], ...], a smooth line through movable points; the last three may be
  left out (``width``, ``strength`` and ``soft`` of the mark are used). ``closed`` joins its ends.
* ``spot``: ``at`` [x, y], ``size``, ``strength``, ``soft``, ``erase``.
* ``area``: ``rings`` [[[x, y], ...], ...], outlines drawn by hand or traced from a picture; a ring inside another is a hole.
  ``soft`` is in metres here, from the outline inwards. ``strength``, ``erase``.
* ``fill``: ``of`` one of :data:`FILLS`, ``low`` and ``high`` (what counts as none and as full), ``strength``, ``invert``.

Any number of a mark may be ``{"keys": [[frame, value], ...]}`` instead, and then it changes over time.
"""

from __future__ import annotations

import functools
import json
import threading
from collections import OrderedDict

import numpy as np

JOINS = ("add", "strongest")
MARKS = ("brush", "line", "spot", "area", "fill")
FILLS = ("hollow", "flow", "trees", "height", "slope", "water")
KEEP = 4096  # samples of one line at most
OUTLINE = 400_000  # samples of one area's outlines at most


class MapError(ValueError):
    """A map that cannot be used (the message says why)."""


def at_frame(v, frame: float) -> float:
    """A number, or what its keys say at ``frame``."""
    if isinstance(v, dict):
        keys = sorted((float(f), float(x)) for f, x in v.get("keys") or [])
        if not keys:
            raise MapError("a value that changes needs at least one key: [frame, value]")
        return float(np.interp(frame, [k[0] for k in keys], [k[1] for k in keys]))
    return float(v)


def new(name: str, join: str = "add") -> dict:
    """An empty map."""
    return check({"name": name, "join": join, "most": 1.0, "marks": []})


def _finite(v) -> bool:
    if isinstance(v, dict):
        return all(map(_finite, v.values()))
    if isinstance(v, list | tuple):
        return all(map(_finite, v))
    return not isinstance(v, float) or np.isfinite(v)


def check(m: dict) -> dict:
    """``m`` if it is a map that can be used, or a :class:`MapError` that says what is wrong with it."""
    name = str(m.get("name", "")).strip()
    if not name:
        raise MapError("a map needs a name")
    if m.get("join", "add") not in JOINS:
        raise MapError(f"{name}: join must be one of {', '.join(JOINS)}")
    for i, k in enumerate(m.get("marks") or []):
        if not isinstance(k, dict) or not _finite(k):
            raise MapError(f"{name}, mark {i + 1}: a mark is made of plain numbers, none of them endless or missing")
        if k.get("kind") not in MARKS:
            raise MapError(f"{name}, mark {i + 1}: kind must be one of {', '.join(MARKS)}")
        if k["kind"] == "fill" and k.get("of") not in FILLS:
            raise MapError(f"{name}, mark {i + 1}: a fill is of one of {', '.join(FILLS)}")
        if k["kind"] in ("brush", "line"):
            pts = k.get("points") or []
            if len(pts) < (2 if k["kind"] == "line" else 1) or any(len(p) < 2 for p in pts):
                raise MapError(f"{name}, mark {i + 1}: a {k['kind']} needs points [x, y]")
        if k["kind"] == "area":
            rings = k.get("rings") or []
            if not rings or any(not isinstance(r, list | tuple) or len(r) < 3 or any(not isinstance(p, list | tuple) or len(p) < 2 for p in r) for r in rings):
                raise MapError(f"{name}, mark {i + 1}: an area needs rings, each of three points [x, y] or more")
        if k["kind"] == "spot" and len(k.get("at") or []) < 2:
            raise MapError(f"{name}, mark {i + 1}: a spot needs a place: at [x, y]")
    return m


def _ease(d, r, soft):
    """1 in the middle, 0 past the radius ``r``; ``soft`` of the radius is the edge."""
    inner = r * (1.0 - np.clip(soft, 0.0, 1.0))
    t = np.clip((r - d) / np.maximum(r - inner, 1e-9), 0.0, 1.0)
    return np.where(d <= inner, 1.0, t * t * (3.0 - 2.0 * t)) * (d < np.maximum(r, 1e-9))


def curve(points: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    """A smooth line through ``points`` (n, k), sampled about every ``step`` metres; every column is carried along."""
    P = np.asarray(points, float)
    if closed and len(P) > 2:
        P = np.vstack([P[-1:], P, P[:2]])
    elif len(P) > 1:
        P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    else:
        return P
    P[:, 2:] = np.where(P[:, 2:] < 0, 0, P[:, 2:])
    out = [P[1:2]]
    long = np.linalg.norm(np.diff(P[1:-1, :2], axis=0), axis=1)
    step = max(step, long.sum() / KEEP)
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1 : i + 3]
        n = max(1, int(np.ceil(long[i - 1] / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        p = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
        p[:, 2:] = b[2:] + t * (c[2:] - b[2:])  # the width never swings past its points
        out.append(p)
    return np.vstack(out)


def _close(line: np.ndarray, x, y, reach: float) -> np.ndarray:
    """The places a line of this reach can touch at all: a stroke covers little of a land that is asked about tile by tile."""
    lo, hi = line[:, :2].min(0) - reach, line[:, :2].max(0) + reach
    return np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]))


def nearest(line: np.ndarray, x, y, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far each place is from the line, which piece of it is nearest, and how far along that piece (0..1).

    Places further than ``reach`` come back as infinitely far."""
    from scipy.spatial import KDTree

    q = np.stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()], 1)
    p = line[:, :2]
    if len(p) == 1:
        d = np.linalg.norm(q - p[0], axis=1)
        return np.where(d <= reach, d, np.inf), np.zeros(len(q), int), np.zeros(len(q))
    gap = np.linalg.norm(np.diff(p, axis=0), axis=1).max()
    _d, i = KDTree(p).query(q, distance_upper_bound=reach + gap)
    best, piece, along = np.full(len(q), np.inf), np.zeros(len(q), int), np.zeros(len(q))
    for back in (0, 1):  # the piece before the nearest sample and the one after
        ok = np.flatnonzero((i < len(p)) & (i - back >= 0) & (i - back < len(p) - 1))
        k = i[ok] - back
        e = p[k + 1] - p[k]
        t = np.clip(((q[ok] - p[k]) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(q[ok] - p[k] - e * t[:, None], axis=1)
        w = d < best[ok]
        best[ok[w]], piece[ok[w]], along[ok[w]] = d[w], k[w], t[w]
    return np.where(best <= reach, best, np.inf), piece, along


def inside(outline: np.ndarray, x, y) -> np.ndarray:
    """Which places lie within the closed outline (n, 2)."""
    a, b = outline, np.roll(outline, -1, 0)
    out = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(a, b, strict=True):
        if ay != by:
            out ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return out


class Area:
    """Closed outlines, ready to be asked about many places."""

    def __init__(self, rings):
        R = [np.asarray([p[:2] for p in r], float) for r in rings]
        self.a = np.concatenate(R)
        self.b = np.concatenate([np.roll(r, -1, 0) for r in R])
        ends = np.cumsum([len(r) for r in R])
        i = np.arange(len(self.a))
        first = np.repeat(ends - [len(r) for r in R], [len(r) for r in R])
        many = np.repeat([len(r) for r in R], [len(r) for r in R])
        self.before, self.after = first + (i - first - 1) % many, first + (i - first + 1) % many
        self.lo, self.hi = self.a.min(0), self.a.max(0)
        self._tree, self._lock = None, threading.Lock()

    def inside(self, x, y) -> np.ndarray:
        """Even-odd: in an outline, not in the hole inside it."""
        out = np.zeros(len(x), np.int64)
        on = np.flatnonzero((x >= self.lo[0]) & (x <= self.hi[0]) & (y >= self.lo[1]) & (y <= self.hi[1]))
        if not len(on):
            return out > 0
        on = on[np.argsort(y[on], kind="stable")]
        X, Y = x[on], y[on]
        low, high = np.minimum(self.a[:, 1], self.b[:, 1]), np.maximum(self.a[:, 1], self.b[:, 1])
        s, e = np.searchsorted(Y, low, side="left"), np.searchsorted(Y, high, side="left")
        s = np.where(np.maximum(self.a[:, 0], self.b[:, 0]) < X.min(), e, s)  # wholly to the left: crosses no ray going right
        n = e - s
        edges = np.flatnonzero(n > 0)
        cut = np.cumsum(n[edges])
        for g in np.split(edges, np.searchsorted(cut, np.arange(4_000_000, cut[-1] if len(cut) else 0, 4_000_000))):
            if not len(g):
                continue
            k = np.repeat(g, n[g])
            at = s[k] + np.arange(len(k)) - np.repeat(np.cumsum(n[g]) - n[g], n[g])
            a, b = self.a[k], self.b[k]
            right = X[at] < (b[:, 0] - a[:, 0]) * (Y[at] - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
            out[on] += np.bincount(at[right], minlength=len(on))
        return out % 2 > 0

    def away(self, x, y, reach: float) -> np.ndarray:
        """Metres to the nearest outline where that is under ``reach``, else infinite."""
        from scipy.spatial import KDTree

        with self._lock:
            if self._tree is None:
                long = np.linalg.norm(self.b - self.a, axis=1)
                step = max(float(np.median(long)), long.sum() / OUTLINE, 1e-6)
                n = np.maximum(np.ceil(long / step).astype(int), 1)
                k = np.repeat(np.arange(len(n)), n)
                t = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)) / n[k]
                self._tree = KDTree(self.a[k] + t[:, None] * (self.b - self.a)[k]), k, float((long / n).max())
        tree, edge, gap = self._tree
        q = np.stack([x, y], 1)
        out = np.full(len(q), np.inf)
        if not len(q):
            return out
        d, i = tree.query(q, k=min(4, len(edge)), distance_upper_bound=reach + gap)
        d, i = d.reshape(len(q), -1), i.reshape(len(q), -1)
        for c in range(d.shape[1]):
            ok = np.flatnonzero(np.isfinite(d[:, c]))
            if not len(ok):
                break
            at = edge[i[ok, c]]
            for k in (at, self.before[at]) if c else (at, self.before[at], self.after[at]):
                a, e = self.a[k], self.b[k] - self.a[k]
                t = np.clip(((q[ok] - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0.0, 1.0)
                out[ok] = np.minimum(out[ok], np.linalg.norm(q[ok] - a - t[:, None] * e, axis=1))
        return np.where(out <= reach, out, np.inf)


_AREAS: OrderedDict[int, tuple] = OrderedDict()
_AREAS_LOCK = threading.Lock()


def area(rings) -> Area:
    """The outlines ready for use; kept while the same list is asked about again (a terrain does for every tile)."""
    with _AREAS_LOCK:
        got = _AREAS.get(id(rings))
        if got is not None and got[0] is rings:
            _AREAS.move_to_end(id(rings))
            return got[1]
    made = Area(rings)
    with _AREAS_LOCK:
        _AREAS[id(rings)] = (rings, made)
        while len(_AREAS) > 16:
            _AREAS.popitem(last=False)
    return made


@functools.lru_cache(maxsize=32)
def loaded(text: str) -> dict:
    """The map that ``text`` holds as JSON. Shared by all who ask: don't change it."""
    return check(json.loads(text))


def _mark(k: dict, x, y, land, frame):
    g = lambda name, d: at_frame(k.get(name, d), frame)  # noqa: E731
    kind = k["kind"]
    if kind == "spot":
        return g("strength", 1.0) * _ease(np.hypot(x - k["at"][0], y - k["at"][1]), g("size", 10.0), g("soft", 0.5))
    if kind == "area":
        A, soft = area(k["rings"]), g("soft", 0.0)
        v = A.inside(x, y).astype(float)
        if soft > 0:
            on = np.flatnonzero(v)
            t = np.minimum(A.away(x[on], y[on], soft) / soft, 1.0)
            v[on] = t * t * (3.0 - 2.0 * t)
        return g("strength", 1.0) * v
    if kind == "brush":
        r = g("size", 5.0)
        p = np.asarray(k["points"], float)[:, :2]
        out, on = np.zeros(len(x)), _close(p, x, y, r)
        if len(on):
            d, _i, _t = nearest(p, x[on], y[on], r)
            out[on] = g("strength", 1.0) * _ease(d, r, g("soft", 0.5))
        return out
    if kind == "line":
        rest = [g("width", 8.0), g("strength", 1.0), g("soft", 0.5)]
        rows = np.array([[at_frame(v, frame) for v in p] + rest[len(p) - 2 :] for p in k["points"]], float)
        line = curve(rows, max(rows[:, 2].min() * 0.25, 0.25), bool(k.get("closed")))
        reach = line[:, 2].max() * 0.5
        out, on = np.zeros(len(x)), _close(line, x, y, reach)
        if not len(on):
            return out
        d, i, t = nearest(line, x[on], y[on], reach)
        j = np.minimum(i + 1, len(line) - 1)
        w, s, soft = (line[i, 2:] * (1 - t[:, None]) + line[j, 2:] * t[:, None]).T
        out[on] = s * _ease(d, w * 0.5, soft)
        return out
    v = land(k["of"], x, y) if land is not None else None
    if v is None:
        raise MapError(f"nothing here knows {k['of']!r} to fill from: give the map a terrain")
    lo, hi = g("low", 0.0), g("high", 1.0)
    f = np.clip((v - lo) / (hi - lo if abs(hi - lo) > 1e-9 else 1e-9), 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    return g("strength", 1.0) * (1.0 - f if k.get("invert") else f)


def reach(m: dict | str) -> tuple[float, float, float, float] | None:
    """The box (x0, y0, x1, y1) outside which the map is 0 at every frame, or None where a mark may lie anywhere."""
    m = loaded(m) if isinstance(m, str) else check(m)
    boxes = [(np.inf, np.inf, -np.inf, -np.inf)]  # nothing yet: an empty map reaches nowhere
    for k in m.get("marks") or []:
        if k.get("off") or k.get("erase"):
            continue
        kind, more = k["kind"], 0.0
        if kind == "area":
            p = np.concatenate([np.asarray([q[:2] for q in r], float) for r in k["rings"]])
        elif kind in ("spot", "brush") and isinstance(k.get("size", 10.0), int | float):
            p, more = np.asarray([k["at"]] if kind == "spot" else k["points"], float)[:, :2], float(k.get("size", 10.0))
        else:  # a fill, a line that swings past its points, or a size that changes with time
            return None
        boxes.append((*(p.min(0) - more), *(p.max(0) + more)))
    b = np.array(boxes)
    (x0, y0), (x1, y1) = b[:, :2].min(0), b[:, 2:].max(0)
    return float(x0), float(y0), float(x1), float(y1)


def value(m: dict | str, x, y, land=None, frame: float = 1.0) -> np.ndarray:
    """The map at the places (x, y). ``land(name, x, y)`` answers what a fill asks of the ground. ``m`` as JSON text is read and
    checked once, however often it is asked."""
    m = loaded(m) if isinstance(m, str) else check(m)
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    shape, x, y = x.shape, x.ravel(), y.ravel()
    out = np.zeros(len(x))
    add = m.get("join", "add") == "add"
    for k in m.get("marks") or []:
        if k.get("off"):
            continue
        v = _mark(k, x, y, land, frame)
        if k.get("erase"):
            out = out * (1.0 - np.clip(v, 0.0, 1.0))
        else:
            out = out + v if add else np.maximum(out, v)
    return np.clip(out, 0.0, float(m.get("most", 1.0))).reshape(shape)
