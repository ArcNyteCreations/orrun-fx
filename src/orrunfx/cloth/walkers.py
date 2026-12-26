# SPDX-License-Identifier: GPL-3.0-or-later
"""A mesh body that changes shape through the shot (an imported character's skin, posed ahead of time), and cloth points
that ride on it."""

from __future__ import annotations

import numpy as np


class Walker:
    """The body's points at any time, straight between its frames and still before the first and after the last."""

    def __init__(self, times, frames, triangles, friction: float):
        self.times = np.asarray(times, float)
        self.frames = np.asarray(frames, float)
        self.triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
        self.friction = float(friction)

    def moves(self, t: float, dt: float) -> bool:
        return t < self.times[-1] and t + dt > self.times[0]

    def at(self, t: float, ids=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """Where the points ``ids`` are at ``t``, and how fast they move."""
        if t <= self.times[0] or t >= self.times[-1]:
            x = self.frames[0 if t <= self.times[0] else -1][ids]
            return x.copy(), np.zeros_like(x)
        k = int(np.searchsorted(self.times, t, side="right")) - 1
        span = self.times[k + 1] - self.times[k]
        a, b = self.frames[k][ids], self.frames[k + 1][ids]
        return a + (t - self.times[k]) / span * (b - a), (b - a) / span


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
