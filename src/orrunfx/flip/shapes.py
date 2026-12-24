# SPDX-License-Identifier: GPL-3.0-or-later
"""The shapes water starts in, comes in through and goes out through: a box, a ball, a cylinder along Z or a field model
stretched to its box. Everything is in the shape's own frame: metres, from the box's middle, before it is turned."""

from __future__ import annotations

import math

import numpy as np

KINDS = ("box", "sphere", "cylinder", "model")
GRID = 48  # samples along a model's longest side in the grid the GPU tests against
SKIN_LATTICE = 72  # and in the lattice its surface is found on


class Shape:
    """``half``: the box's half extents. ``distance`` and ``bounds``: a model's own (its own frame). ``skin`` [m]: only a
    layer that thick inside the surface counts (0: all of it)."""

    def __init__(self, kind: str, half, distance=None, bounds=None, grow: float = 0.0, skin: float = 0.0):
        if kind not in KINDS:
            raise ValueError(f"shape {kind!r} (one of {', '.join(KINDS)})")
        self.kind, self.skin, self.grow = kind, float(skin), float(grow)
        self.box = np.maximum(np.asarray(half, np.float64), 1e-9)
        self.half = self.box + self.grow  # of the box round all of it
        self._distance = distance
        if kind == "model":
            if distance is None or bounds is None:
                raise ValueError("a model's shape needs its field")
            lo, hi = (np.asarray(v, np.float64) for v in bounds)
            if not (np.isfinite(lo) & np.isfinite(hi)).all() or not (hi > lo).all():
                raise ValueError("the model has no size, or no end; cut it with a box first")
            self._mid, self._per = 0.5 * (lo + hi), 0.5 * (hi - lo) / self.box
        self._grid: tuple[np.ndarray, np.ndarray, float] | None = None

    def sdf(self, p) -> np.ndarray:
        """Distance [m] to the surface, negative inside (near it exact enough to push a point onto it)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        h = self.half
        if self.kind == "model":
            assert self._distance is not None
            d = np.asarray(self._distance(self._mid + p * self._per), np.float64) / float(self._per.max()) - self.grow
        elif self.kind == "sphere":
            d = (np.linalg.norm(p / h, axis=1) - 1.0) * float(h.min())
        elif self.kind == "cylinder":
            side = (np.linalg.norm(p[:, :2] / h[:2], axis=1) - 1.0) * float(h[:2].min())
            d = np.maximum(side, np.abs(p[:, 2]) - h[2])
        else:
            d = (np.abs(p) - h).max(1)
        return d

    def inside(self, p) -> np.ndarray:
        d = self.sdf(p)
        return (d <= 0.0) & (d >= -self.skin) if self.skin > 0 else d <= 0.0

    # -- its surface ------------------------------------------------------------------------------------------------
    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, outward normals, the area each stands for): points spread evenly over the surface."""
        if self.kind == "box":
            return self._box_surface()
        if self.kind == "model":
            return self._model_surface()
        h = self.half
        if self.kind == "sphere":
            n = 4096
            k = np.arange(n) + 0.5
            z, a = 1.0 - 2.0 * k / n, k * math.pi * (3.0 - math.sqrt(5.0))
            u = np.column_stack([np.sqrt(1.0 - z * z) * np.cos(a), np.sqrt(1.0 - z * z) * np.sin(a), z])
            g = u / h  # the ellipsoid's normal; its area per unit of the ball's is h1 h2 h3 |u / h|
            size = np.linalg.norm(g, axis=1)
            return u * h, g / size[:, None], 4.0 * math.pi / n * float(np.prod(h)) * size
        P, N, A = [], [], []
        n = 2048
        k = np.arange(n) + 0.5
        r, a = np.sqrt(k / n), k * math.pi * (3.0 - math.sqrt(5.0))
        disc = np.column_stack([r * np.cos(a) * h[0], r * np.sin(a) * h[1]])
        for s in (-1.0, 1.0):
            P.append(np.column_stack([disc, np.full(n, s * h[2])]))
            N.append(np.tile([0.0, 0.0, s], (n, 1)))
            A.append(np.full(n, math.pi * h[0] * h[1] / n))
        t, z = np.meshgrid((np.arange(96) + 0.5) / 96 * 2.0 * math.pi, (np.arange(24) + 0.5) / 12 - 1.0, indexing="ij")
        c, s_ = np.cos(t.ravel()), np.sin(t.ravel())
        P.append(np.column_stack([c * h[0], s_ * h[1], z.ravel() * h[2]]))
        g = np.column_stack([c / h[0], s_ / h[1], np.zeros(len(c))])
        N.append(g / np.linalg.norm(g, axis=1)[:, None])
        A.append(np.hypot(s_ * h[0], c * h[1]) * (2.0 * math.pi / 96) * (2.0 * h[2] / 24))
        return np.concatenate(P), np.concatenate(N), np.concatenate(A)

    def _box_surface(self):
        h, n = self.half, 40
        u, v = (g.ravel() for g in np.meshgrid((np.arange(n) + 0.5) / (n / 2) - 1.0, (np.arange(n) + 0.5) / (n / 2) - 1.0, indexing="ij"))
        P, N, A = [], [], []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for s in (-1.0, 1.0):
                p, m = np.zeros((n * n, 3)), np.zeros((n * n, 3))
                p[:, a], p[:, b], p[:, c], m[:, a] = s * h[a], u * h[b], v * h[c], s
                P.append(p)
                N.append(m)
                A.append(np.full(n * n, 4.0 * h[b] * h[c] / (n * n)))
        return np.concatenate(P), np.concatenate(N), np.concatenate(A)

    def _model_surface(self):
        step = 2.0 * float(self.half.max()) / SKIN_LATTICE
        n = np.ceil(2.0 * self.half / step).astype(int) + 2
        g = np.stack(np.meshgrid(*[(np.arange(k) - 0.5 * (k - 1)) * step for k in n], indexing="ij"), -1).reshape(-1, 3)
        d = self.sdf(g)
        # places by the surface, with the slope there: the distance is stretched where the model is
        near = np.abs(d) < 3.0 * step
        g, d = g[near], d[near]
        if not len(g):
            raise ValueError("the model is too thin for its box")
        e = 0.25 * step
        grad = np.stack([(self.sdf(g + e * a) - self.sdf(g - e * a)) / (2.0 * e) for a in np.eye(3)], 1)
        size = np.maximum(np.linalg.norm(grad, axis=1), 1e-6)
        off = d / size
        on = np.abs(off) <= step
        m = grad[on] / size[on, None]
        return g[on] - off[on, None] * m, m, np.full(int(on.sum()), step**3 / (2.0 * step))

    # -- filling it -------------------------------------------------------------------------------------------------
    def seeds(self, spacing: float, most: int) -> np.ndarray:
        """(m, 3) the corners of the cells of a lattice ``spacing`` apart, laid so that whole ones fill the box best, whose
        centres are inside."""
        shift = 0.5 * (np.round(2.0 * self.half / spacing) % 2)  # an odd number across: one in the middle
        return self.lattice(spacing, most, shift) - shift

    def lattice(self, spacing: float, most: int, shift=0.0) -> np.ndarray:
        """(m, 3) whole numbers: the cells of a lattice ``spacing`` apart, one corner at the middle (less ``shift``), whose
        centres are inside."""
        n = np.ceil(self.half / spacing + shift).astype(np.int64)
        if int(np.prod(2 * n)) > most:
            raise ValueError(f"{int(np.prod(2 * n)):,} particles; use a bigger cell")
        out = []
        xy = np.stack(np.meshgrid(np.arange(-n[0], n[0]), np.arange(-n[1], n[1]), indexing="ij"), -1).reshape(-1, 2)
        for a in range(-int(n[2]), int(n[2]), 32):  # (in slabs: a model asks its field at every place)
            z = np.arange(a, min(a + 32, int(n[2])))
            c = np.column_stack([np.tile(xy, (len(z), 1)), np.repeat(z, len(xy))]).astype(np.int64)
            out.append(c[self.inside((c + 0.5 - shift) * spacing)])
        return np.concatenate(out) if out else np.zeros((0, 3), np.int64)

    def grid(self) -> tuple[np.ndarray, np.ndarray, float]:
        """A model's distance at the points of a grid over its box and a little round it, x fastest: (values, points along
        each axis, their spacing); the grid's middle is the box's."""
        if self._grid is None:
            step = 2.0 * float(self.half.max()) / GRID
            n = np.ceil(2.0 * self.half / step).astype(np.int64) + 3
            z, y, x = np.meshgrid(*[(np.arange(k) - 0.5 * (k - 1)) * step for k in n[::-1]], indexing="ij")
            self._grid = (self.sdf(np.column_stack([x.ravel(), y.ravel(), z.ravel()])).astype(np.float32), n, step)
        return self._grid


def of_body(b, field=None, dx: float = 0.0, half=None) -> Shape:
    """The shape of a ``LiquidBody``; ``field``: its model."""
    h = 0.5 * (np.asarray(b.hi, np.float64) - np.asarray(b.lo, np.float64)) if half is None else half
    return Shape(b.shape, h, *((field.distance, field.bounds()) if field is not None else ()), grow=float(b.grow),
                 skin=dx if b.skin else 0.0)
