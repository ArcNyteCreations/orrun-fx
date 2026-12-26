# SPDX-License-Identifier: GPL-3.0-or-later
"""A curve read by distance: where something is after so many metres along it, which way it goes there and how far it
leans. Follow Path (any object) and vehicles (docs/VEHICLES.md) read their curves through this.

Plain numpy, no scene and no graph. ``Path.of(points, closed, tilt=..., radius=...)`` takes the points of one curve in
order; everything after that is asked in metres along it, one number or an array.

- The place is exactly on the drawn line. Past the ends of an open curve it goes straight on; a closed one wraps.
- The direction turns evenly from point to point, so a line of many sides gives no jerk at its corners.
- Points on top of each other are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-300, n, 1.0)


@dataclass(frozen=True)
class Spot:
    """Where a path is after some metres: arrays with one row per distance asked (or plain vectors for one)."""

    place: np.ndarray
    direction: np.ndarray  # unit, the way the path goes
    lean: np.ndarray  # degrees the curve is tilted there about its direction (its points' tilt)


class Path:
    """One curve by distance. Make it with :meth:`of`."""

    def __init__(self, points: np.ndarray, closed: bool, values: dict[str, np.ndarray]):
        self.points = points  # (N, 3), without doubles; a closed one does not repeat its first point
        self.closed = closed
        self._values = values
        ends = np.vstack([points, points[:1]]) if closed else points
        self._ends = ends
        d = np.diff(ends, axis=0)
        lengths = np.linalg.norm(d, axis=1)
        self.at_point = np.concatenate([[0.0], np.cumsum(lengths)])  # metres at each point (and at the closing end)
        self.length = float(self.at_point[-1])
        self._side = d / lengths[:, None]
        self._turn = self._directions(lengths)

    @staticmethod
    def of(points, closed: bool = False, **per_point) -> Path:
        """The path through ``points`` (N, 3). ``per_point``: numbers per point to read between them by name with
        :meth:`value`, such as ``radius`` or ``tilt`` (degrees)."""
        p = np.asarray(points, np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
            raise ValueError("a path needs at least two points of x, y, z")
        if not np.all(np.isfinite(p)):
            raise ValueError("a path's points must be finite numbers")
        vals = {k: np.asarray(v, np.float64).reshape(-1) for k, v in per_point.items() if v is not None}
        for k, v in vals.items():
            if len(v) != len(p):
                raise ValueError(f"a path of {len(p)} points needs {len(p)} values of {k}, got {len(v)}")
        near = 1e-9 * max(float(np.ptp(p, axis=0).max()), 1e-6)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > near])
        if closed and keep.sum() > 1 and np.linalg.norm(p[np.flatnonzero(keep)[-1]] - p[0]) <= near:
            keep[np.flatnonzero(keep)[-1]] = False  # closed by repeating its first point
        p = p[keep]
        if len(p) < 2:
            raise ValueError("a path's points are all in one place")
        return Path(p, bool(closed) and len(p) > 2, {k: v[keep] for k, v in vals.items()})

    def _directions(self, lengths: np.ndarray) -> np.ndarray:
        """The direction at every point: between its two sides, nearer that of the shorter one."""
        s = self._side
        if self.closed:
            before, after = np.roll(s, 1, axis=0), s
            lb, la = np.roll(lengths, 1), lengths
        else:
            before, after = np.vstack([s[:1], s]), np.vstack([s, s[-1:]])
            lb, la = np.concatenate([lengths[:1], lengths]), np.concatenate([lengths, lengths[-1:]])
        t = before * la[:, None] + after * lb[:, None]
        back = np.linalg.norm(t, axis=1) < 1e-6 * (la + lb)  # it turns straight back there
        t[back] = after[back]
        t = _unit(t)
        return np.vstack([t, t[:1]]) if self.closed else t

    def _find(self, metres) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(which side, the share along it from 0 to 1, metres past the ends)."""
        m = np.asarray(metres, np.float64)
        if self.closed:
            m = np.mod(m, self.length)
        on = np.clip(m, 0.0, self.length)
        k = np.clip(np.searchsorted(self.at_point, on, side="right") - 1, 0, len(self._side) - 1)
        t = (on - self.at_point[k]) / (self.at_point[k + 1] - self.at_point[k])
        return k, np.clip(t, 0.0, 1.0), m - on

    def at(self, metres) -> Spot:
        """Place, direction and lean after ``metres`` along the path (a number or an array of them)."""
        k, t, past = self._find(metres)
        t3 = np.asarray(t)[..., None]
        a, b = self._turn[k], self._turn[k + 1]
        way = a * (1.0 - t3) + b * t3
        flat = np.linalg.norm(way, axis=-1, keepdims=True) < 1e-6
        way = _unit(np.where(flat, self._side[k], way))
        place = self._ends[k] * (1.0 - t3) + self._ends[k + 1] * t3 + way * np.asarray(past)[..., None]
        return Spot(place, way, self.value("tilt", metres, 0.0))

    def value(self, name: str, metres, default: float = 1.0) -> np.ndarray:
        """The number ``name`` given per point, read between the points (``default`` if the curve has none)."""
        k, t, _ = self._find(metres)
        v = self._values.get(name)
        if v is None:
            return np.full(np.shape(metres), float(default))
        v = np.append(v, v[0]) if self.closed else v
        return v[k] * (1.0 - t) + v[k + 1] * t

    def curvature(self, metres, over: float = 1.0) -> np.ndarray:
        """How sharply it turns seen from above, 1/m: + to the left. Measured across ``over`` metres round the spot."""
        h = 0.5 * max(float(over), 1e-6)
        m = np.asarray(metres, np.float64)
        a, b = self.at(m - h).direction, self.at(m + h).direction
        turn = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1])
        return turn / (2.0 * h)

    def nearest(self, place, around: float | None = None, reach: float = 0.0) -> float:
        """Metres along the path of the spot nearest ``place``. ``around`` and ``reach``: look only that near to a
        distance already known, so a path that crosses itself is not left for its other branch."""
        p = np.asarray(place, np.float64).reshape(3)
        a, d = self._ends[:-1], np.diff(self._ends, axis=0)
        size = np.einsum("ij,ij->i", d, d)
        t = np.clip(np.einsum("ij,ij->i", p - a, d) / size, 0.0, 1.0)
        m = self.at_point[:-1] + t * np.sqrt(size)
        if around is not None:
            c = np.mod(around, self.length) if self.closed else float(np.clip(around, 0.0, self.length))
            lo, hi = c - reach, c + reach
            turns = np.round((c - m) / self.length) * self.length if self.closed else 0.0
            near = np.clip(m + turns, lo, hi)
            k = int(np.argmin(np.linalg.norm(self.at(near).place - p, axis=1)))
            return float(near[k] + (around - c if self.closed else 0.0))
        k = int(np.argmin(np.linalg.norm(a + t[:, None] * d - p, axis=1)))
        return float(m[k])


def frames(spot: Spot, up=UP, lean: bool = True) -> np.ndarray:
    """Rotation matrices (..., 3, 3) of a thing going along the path: X the way it goes, Y to its left, Z up (as near
    ``up`` as X allows), tilted by the curve's lean."""
    x = np.asarray(spot.direction, np.float64)
    u = np.broadcast_to(_unit(np.asarray(up, np.float64)), x.shape)
    y = np.cross(u, x)
    steep = np.linalg.norm(y, axis=-1, keepdims=True) < 1e-6
    y = _unit(np.where(steep, np.cross(np.broadcast_to([0.0, 1.0, 0.0], x.shape), x), y))
    y = _unit(np.where(np.linalg.norm(y, axis=-1, keepdims=True) < 0.5, [0.0, 1.0, 0.0], y))
    z = np.cross(x, y)
    if lean:
        r = np.radians(np.asarray(spot.lean, np.float64))[..., None]
        y, z = y * np.cos(r) + z * np.sin(r), z * np.cos(r) - y * np.sin(r)
    return np.stack([x, y, z], axis=-1)
