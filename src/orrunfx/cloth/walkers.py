# SPDX-License-Identifier: GPL-3.0-or-later
"""A mesh body that changes shape through the shot (an imported character's skin, posed ahead of time), and cloth points
that ride on it."""

from __future__ import annotations

import numpy as np


class _Way:
    """The whole body's way from frame ``k`` to the next and its speed, the same for every substep between them. Slots keep it out of
    checkpoints (core/checkpoint.py walks what has a ``__dict__``): it follows from the frames."""

    __slots__ = ("k", "speed", "way")

    def __init__(self, k: int, way: np.ndarray, speed: np.ndarray):
        self.k, self.way, self.speed = k, way, speed


class Walker:
    """The body's points at any time, straight between its frames and still before the first and after the last."""

    def __init__(self, times, frames, triangles, friction: float):
        self.times = np.asarray(times, float)
        self.frames = np.asarray(frames, float)
        self.triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
        self.friction = float(friction)
        self._way: _Way | None = None

    def moves(self, t: float, dt: float) -> bool:
        return t < self.times[-1] and t + dt > self.times[0]

    def at(self, t: float, ids=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """Where the points ``ids`` are at ``t``, and how fast they move."""
        if t < self.times[0] or t >= self.times[-1]:
            x = self.frames[0 if t < self.times[0] else -1][ids]
            return x.copy(), np.zeros_like(x)
        k = int(np.searchsorted(self.times, t, side="right")) - 1
        span = self.times[k + 1] - self.times[k]
        if not (isinstance(ids, slice) and ids == slice(None)):
            a, b = self.frames[k][ids], self.frames[k + 1][ids]
            return a + (t - self.times[k]) / span * (b - a), (b - a) / span
        if self._way is None or self._way.k != k:
            way = self.frames[k + 1] - self.frames[k]
            self._way = _Way(k, way, way / span)
        x = (t - self.times[k]) / span * self._way.way
        x += self.frames[k]
        return x, self._way.speed.copy()


def _frames(p: np.ndarray) -> np.ndarray:
    """An axis frame (columns) for each triangle (N, 3, 3)."""
    e = p[:, 1] - p[:, 0]
    n = np.cross(e, p[:, 2] - p[:, 0])
    e = e / np.maximum(np.linalg.norm(e, axis=1), 1e-30)[:, None]
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    return np.stack([e, np.cross(n, e), n], axis=2)


def nearest_on_triangles(p: np.ndarray, tri: np.ndarray) -> tuple[int, np.ndarray]:
    """The triangle of ``tri`` (T, 3, 3) nearest to ``p``, and the weights of its corners at the nearest point."""
    ab, ac, ap = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], p - tri[:, 0]
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    inside = np.stack([1.0 - v - w, v, w], 1)
    best = inside.copy()
    dist = np.where((inside >= 0).all(1), np.linalg.norm(ap - v[:, None] * ab - w[:, None] * ac, axis=1), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = tri[:, j] - tri[:, i]
        s = np.clip(((p - tri[:, i]) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0.0, 1.0)
        d = np.linalg.norm(p - tri[:, i] - s[:, None] * e, axis=1)
        edge = np.zeros_like(best)
        edge[:, i], edge[:, j] = 1.0 - s, s
        nearer = d < dist
        best[nearer], dist = edge[nearer], np.minimum(d, dist)
    k = int(np.argmin(dist))
    return k, best[k]


class Flesh:
    """Soft skin of a walker: where cloth presses on it, it gives way as flesh does, and comes back when the cloth lets go. It
    follows the push it felt a moment ago (cloth is far lighter than a body), slowly enough to stay calm between two sleeves."""

    TAU = 0.04  # [s] in which it goes most of the way
    DEEPEST = 0.03  # [m] it gives at most
    ROUNDS = 4  # of sharing a push with the skin around it

    def __init__(self, body: Walker, gives: np.ndarray, hardness: float):
        from scipy.sparse import coo_matrix

        self.ids = np.flatnonzero(gives)
        x, t, n = body.frames[0], body.triangles, len(gives)
        twice = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
        area = np.maximum(np.bincount(t.ravel(), np.repeat(twice / 6.0, 3), n), 5.0e-6)
        i, j = t[:, [0, 1, 2, 1, 2, 0]].ravel(), t[:, [1, 2, 0, 0, 1, 2]].ravel()
        web = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
        web.data[:] = 1.0
        web = web[self.ids][:, self.ids]
        self.web, self.many = web, np.asarray(web.sum(axis=1)).ravel()
        self.area, self.hardness = area[self.ids], float(hardness)
        self.at = np.zeros((len(self.ids), 3))
        self.v = np.zeros_like(self.at)

    def reset(self) -> None:
        self.at[:] = self.v[:] = 0.0

    def press(self, impulse: np.ndarray, felt: float, dt: float) -> None:
        """``impulse`` (N, 3) [N s] the cloth gave the body's points in the last ``felt`` seconds; moves ``dt`` on."""
        f = impulse[self.ids] / max(felt, 1e-9)
        area = self.area
        for _ in range(self.ROUNDS):  # force and skin spread alike, so the pressure is evened out and none is lost
            share = 0.5 / np.maximum(self.many, 1.0)
            f = f - (0.5 * (self.many > 0))[:, None] * f + self.web @ (f * share[:, None])
            area = area - 0.5 * (self.many > 0) * area + self.web @ (area * share)
        goal = f / (self.hardness * area)[:, None]
        goal *= np.minimum(1.0, self.DEEPEST / np.maximum(np.linalg.norm(goal, axis=1), 1e-12))[:, None]
        step = (goal - self.at) * (1.0 - np.exp(-dt / self.TAU))
        self.at += step
        self.v = step / dt


class Riders:
    """Points held to a walker's skin: each keeps its place against the triangle it was nearest to at the start, and turns
    with it."""

    def __init__(self, body: Walker, points: np.ndarray):
        self.body = body
        x0 = body.frames[0]
        got = [nearest_on_triangles(p, x0[body.triangles]) for p in np.asarray(points, float)]
        self.corners = body.triangles[[k for k, _ in got]]
        self.weights = np.array([w for _, w in got])
        p = x0[self.corners]
        off = np.asarray(points, float) - np.einsum("nk,nkd->nd", self.weights, p)
        self.off = np.einsum("nji,nj->ni", _frames(p), off)

    def at(self, t: float) -> np.ndarray:
        p = self.body.at(t, self.corners.ravel())[0].reshape(-1, 3, 3)
        return np.einsum("nk,nkd->nd", self.weights, p) + np.einsum("nij,nj->ni", _frames(p), self.off)
