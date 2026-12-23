# SPDX-License-Identifier: GPL-3.0-or-later
"""Maps the user makes: a value from 0 up at every place of the land, under a name of the user's own (docs/plans/vegetation.md).

A scene has none until one is added in the settings. A map is a plain dict, so it saves with the scene:

``{"name", "join": "add" | "strongest", "most": 1.0, "marks": [...]}``

and its marks are laid down in order:

* ``brush``: ``points`` [[x, y], ...], ``size`` (radius, m), ``strength``, ``soft`` (0 hard .. 1), ``erase``.
* ``line``: ``points`` [[x, y, width, strength, soft], ...], a smooth line through movable points; the last three may be
  left out (``width``, ``strength`` and ``soft`` of the mark are used). ``closed`` joins its ends.
* ``spot``: ``at`` [x, y], ``size``, ``strength``, ``soft``, ``erase``.
* ``fill``: ``of`` one of :data:`FILLS`, ``low`` and ``high`` (what counts as none and as full), ``strength``, ``invert``.

Any number of a mark may be ``{"keys": [[frame, value], ...]}`` instead, and then it changes over time.
"""

from __future__ import annotations

import numpy as np

JOINS = ("add", "strongest")
MARKS = ("brush", "line", "spot", "fill")
FILLS = ("hollow", "flow", "trees", "height", "slope", "water")
KEEP = 4096  # samples of one line at most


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


def nearest(line: np.ndarray, x, y, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far each place is from the line, which piece of it is nearest, and how far along that piece (0..1).

    Places further than ``reach`` come back as infinitely far."""
    from scipy.spatial import cKDTree

    q = np.stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()], 1)
    p = line[:, :2]
    if len(p) == 1:
        d = np.linalg.norm(q - p[0], axis=1)
        return np.where(d <= reach, d, np.inf), np.zeros(len(q), int), np.zeros(len(q))
    gap = np.linalg.norm(np.diff(p, axis=0), axis=1).max()
    _d, i = cKDTree(p).query(q, distance_upper_bound=reach + gap)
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


def _mark(k: dict, x, y, land, frame):
    g = lambda name, d: at_frame(k.get(name, d), frame)  # noqa: E731
    kind = k["kind"]
    if kind == "spot":
        return g("strength", 1.0) * _ease(np.hypot(x - k["at"][0], y - k["at"][1]), g("size", 10.0), g("soft", 0.5))
    if kind == "brush":
        r = g("size", 5.0)
        d, _i, _t = nearest(np.asarray(k["points"], float)[:, :2], x, y, r)
        return g("strength", 1.0) * _ease(d, r, g("soft", 0.5))
    if kind == "line":
        rest = [g("width", 8.0), g("strength", 1.0), g("soft", 0.5)]
        rows = np.array([[at_frame(v, frame) for v in p] + rest[len(p) - 2 :] for p in k["points"]], float)
        line = curve(rows, max(rows[:, 2].min() * 0.25, 0.25), bool(k.get("closed")))
        d, i, t = nearest(line, x, y, line[:, 2].max() * 0.5)
        j = np.minimum(i + 1, len(line) - 1)
        w, s, soft = (line[i, 2:] * (1 - t[:, None]) + line[j, 2:] * t[:, None]).T
        return s * _ease(d, w * 0.5, soft)
    v = land(k["of"], x, y) if land is not None else None
    if v is None:
        raise MapError(f"nothing here knows {k['of']!r} to fill from: give the map a terrain")
    lo, hi = g("low", 0.0), g("high", 1.0)
    f = np.clip((v - lo) / (hi - lo if abs(hi - lo) > 1e-9 else 1e-9), 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    return g("strength", 1.0) * (1.0 - f if k.get("invert") else f)


def value(m: dict, x, y, land=None, frame: float = 1.0) -> np.ndarray:
    """The map at the places (x, y). ``land(name, x, y)`` answers what a fill asks of the ground."""
    check(m)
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
