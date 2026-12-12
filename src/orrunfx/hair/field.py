# SPDX-License-Identifier: GPL-3.0-or-later
"""The groom field: which way fibres grow at any point around a body.

A groom is fields, not stored curves (docs/HAIR.md): a flow (the way hair falls, e.g. down and back),
comb strokes that bend the flow near them, partings that push fibres away from a line, a lift (how
steeply fibres leave the skin) and a volume (how far they stand off it once they lie down). Fibres
grow by following the field from their roots, so the same groom fits any body without UVs.

Surfaces answer one question: for points x, the signed distance to the skin, the skin normal and
the closest skin point. ``MeshSurface`` answers it from a triangle mesh (dense samples in a k-d
tree, refined by the sample's tangent plane); ``SdfSurface`` from a signed distance function such
as an anatomical body field.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-12


def _workers(n: int) -> int:
    """k-d tree threads: all cores for big queries; one for small ones (starting threads costs more)."""
    return -1 if n > 20_000 else 1


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = np.asarray(points, np.float64)
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])  # area weighted
    vn = np.zeros_like(p)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return _unit(vn)


class MeshSurface:
    """Skin from a closed triangle mesh (outward winding)."""

    def __init__(self, points, tris, spacing: float | None = None, max_samples: int = 400_000, seed: int = 0):
        self.points = np.asarray(points, np.float64)
        self.tris = np.asarray(tris, np.int64)
        a, b, c = (self.points[self.tris[:, k]] for k in range(3))
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1) / 2
        total = float(area.sum())
        if total <= 0:
            raise ValueError("the skin mesh has no area")
        if spacing is None:
            edges = np.linalg.norm(b - a, axis=1)
            spacing = float(np.median(edges)) / 3
        n = int(min(max_samples, max(2000, total / spacing**2)))
        # stratified: every face gets its share (at least its corners' centroid), so small faces are not missed
        share = area / total * n
        per = np.floor(share).astype(np.int64)
        rng = np.random.Generator(np.random.PCG64(seed))
        per += rng.random(len(per)) < (share - per)
        per = np.maximum(per, 1)
        face = np.repeat(np.arange(len(self.tris)), per)
        r1, r2 = rng.random(len(face)), rng.random(len(face))
        s = np.sqrt(r1)
        w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
        self.sample_face, self.sample_w = face, w
        self.samples = np.einsum("nk,nkd->nd", w, self.points[self.tris[face]])
        vn = vertex_normals(self.points, self.tris)
        self.vertex_normal = vn
        self.sample_n = _unit(np.einsum("nk,nkd->nd", w, vn[self.tris[face]]))
        self.tree = cKDTree(self.samples)
        # a coarse tree first: points far off the skin (long hair) are slow to look up among dense samples
        # and do not need them
        step = max(1, len(self.samples) // 4000)
        self.coarse = np.arange(0, len(self.samples), step)
        self.coarse_tree = cKDTree(self.samples[self.coarse])
        self.coarse_spacing = (total / len(self.coarse)) ** 0.5

    def query(self, x: np.ndarray):
        """(signed distance (n,), normal (n, 3), closest point (n, 3)) for points x (n, 3)."""
        x = np.asarray(x, np.float64)
        dc, ic = self.coarse_tree.query(x, k=1, workers=_workers(len(x)))
        i = self.coarse[ic]
        near = np.nonzero(dc < 6 * self.coarse_spacing)[0]
        if len(near):
            _, i[near] = self.tree.query(x[near], k=1, workers=_workers(len(near)))
        p, n = self.samples[i], self.sample_n[i]
        d = np.einsum("nd,nd->n", x - p, n)
        return d, n, x - d[:, None] * n

    def face_of(self, x: np.ndarray) -> np.ndarray:
        _, i = self.tree.query(np.asarray(x, np.float64), k=1, workers=_workers(len(x)))
        return self.sample_face[i]


class SdfSurface:
    """Skin as the zero set of a signed distance function f(points (n, 3)) -> (n,)."""

    def __init__(self, sdf, grad=None, h: float = 1e-4):
        self.sdf, self.grad, self.h = sdf, grad, h

    def query(self, x: np.ndarray):
        x = np.asarray(x, np.float64)
        d = np.asarray(self.sdf(x), np.float64)
        if self.grad is not None:
            g = np.asarray(self.grad(x), np.float64)
        else:
            e = np.eye(3) * self.h
            g = np.stack([(self.sdf(x + e[k]) - self.sdf(x - e[k])) / (2 * self.h) for k in range(3)], 1)
        gn = np.linalg.norm(g, axis=1)
        d = d / np.clip(gn, 0.2, 5.0)  # first-order fix for fields that are not exact distances
        n = g / np.maximum(gn, EPS)[:, None]
        return d, n, x - d[:, None] * n


def wendland(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, 0.0, 1.0)
    return (1 - q) ** 4 * (4 * q + 1)


def _closest_on_polylines(x: np.ndarray, segs_a: np.ndarray, segs_b: np.ndarray):
    """Distance from each x to the nearest segment, the segment index and the closest point."""
    n = len(x)
    best_d = np.full(n, np.inf)
    best_i = np.zeros(n, np.int64)
    best_p = np.zeros((n, 3))
    ab = segs_b - segs_a
    ll = np.maximum(np.einsum("sd,sd->s", ab, ab), EPS)
    chunk = max(256, 2_000_000 // max(len(segs_a), 1))  # bounded memory for long strokes
    for s in range(0, n, chunk):
        xs = x[s:s + chunk]
        t = np.clip(np.einsum("nsd,sd->ns", xs[:, None, :] - segs_a[None], ab) / ll, 0.0, 1.0)
        c = segs_a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(xs[:, None, :] - c, axis=2)
        i = np.argmin(d, axis=1)
        r = np.arange(len(xs))
        best_d[s:s + chunk], best_i[s:s + chunk], best_p[s:s + chunk] = d[r, i], i, c[r, i]
    return best_d, best_i, best_p


@dataclass
class Stroke:
    """A comb stroke (the fibres near it point along it) or a parting (they point away from it)."""

    points: np.ndarray  # (k, 3) along the skin
    radius: float = 0.03  # m, how far it reaches
    strength: float = 1.0  # 0..1 (-1..1 for a length brush)
    parting: bool = False
    brush: str = "comb"  # comb | part | length | density | puff (the last three change roots, not the field)

    def near(self, x: np.ndarray) -> np.ndarray:
        """Indices of the points of x within reach: a box test first (cheap, so thousands of strokes stay fast),
        then a k-d tree over the stroke resampled finely."""
        reach = 1.15 * self.radius
        pts = np.asarray(self.points, np.float64)
        lo, hi = pts.min(0) - reach, pts.max(0) + reach
        x = np.asarray(x, np.float64)
        box = np.flatnonzero(((x >= lo) & (x <= hi)).all(1))
        if not len(box):
            return box
        if not hasattr(self, "_tree"):
            dense = [pts[:1]]
            for a, b in itertools.pairwise(pts):
                k = max(1, int(np.ceil(np.linalg.norm(b - a) / (0.25 * self.radius))))
                dense.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
            self._tree = cKDTree(np.concatenate(dense))
        d, _ = self._tree.query(x[box], k=1, distance_upper_bound=reach, workers=_workers(len(box)))
        return box[np.isfinite(d)]


@dataclass
class GroomField:
    surface: object  # MeshSurface | SdfSurface
    flow: tuple = (0.0, 0.0, -1.0)  # the way fibres fall when nothing else says (projected on the skin)
    flow2: tuple = (0.0, 1.0, 0.0)  # used where the flow points straight into or out of the skin (crowns)
    lift: float = 20.0  # degrees above the skin at the root
    volume: float = 0.01  # m: fibres rise until they are this far off the skin, then lie along it
    gravity: float = 1.0  # 0..1: how much fibres hang once they are past the body (long hair)
    strokes: list[Stroke] = field(default_factory=list)

    def tangent_flow(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Unit direction along the skin at x (skin normal n): flow, bent by comb strokes, split by partings."""
        def proj(v):
            v = np.broadcast_to(np.asarray(v, np.float64), x.shape)
            return v - np.einsum("nd,nd->n", v, n)[:, None] * n

        t = proj(self.flow)
        m = np.linalg.norm(t, axis=1, keepdims=True)
        t2 = _unit(proj(self.flow2))
        a = np.clip(m / 0.35, 0.0, 1.0)  # blend to flow2 smoothly near a crown
        t = _unit(a * _unit(t) + (1 - a) * t2)
        for s in self.strokes:
            pts = np.asarray(s.points, np.float64)
            if len(pts) < 2:
                continue
            sel = s.near(x)
            if not len(sel):
                continue
            xs, ns = x[sel], n[sel]
            d, i, c = _closest_on_polylines(xs, pts[:-1], pts[1:])

            def proj_s(v, ns=ns):
                return v - np.einsum("nd,nd->n", v, ns)[:, None] * ns

            if s.parting:
                away = _unit(proj_s(xs - c))
                w = np.clip(2.0 - 2.0 * d / s.radius, 0.0, 1.0)  # full strength in the inner half
                w = s.strength * w * w * (3 - 2 * w)
                t[sel] = _unit((1 - w)[:, None] * t[sel] + w[:, None] * away)
            else:
                along = _unit(proj_s(pts[1:][i] - pts[:-1][i]))
                w = s.strength * wendland(d / s.radius)
                t[sel] = _unit((1 - w)[:, None] * t[sel] + w[:, None] * along)
        return t

    def direction(self, x: np.ndarray, lift: float | None = None, volume: float | None = None,
                  query=None) -> np.ndarray:
        """Unit growth direction at points x (n, 3)."""
        x = np.asarray(x, np.float64)
        d, n, _ = self.surface.query(x) if query is None else query
        t = self.tangent_flow(x, n)
        lift = np.asarray(self.lift if lift is None else lift, np.float64)  # a number, or one per point
        vol = np.broadcast_to(np.asarray(self.volume if volume is None else volume, np.float64), d.shape)
        has = vol > 0
        safe = np.where(has, vol, 1.0)
        rise = np.where(has, np.clip(1.0 - np.maximum(d, 0.0) / safe, 0.0, 1.0), (d <= 0).astype(float))
        ang = np.radians(lift) * rise
        out = np.cos(ang)[:, None] * t + np.sin(ang)[:, None] * n
        if self.gravity > 0:
            # hang: where the skin turns away underneath (its normal points with the flow, an overhang)
            # or the fibre is far past the body, it leaves the skin and falls along the flow
            g = _unit(np.asarray(self.flow, np.float64))
            over = np.clip(n @ g / 0.25, 0.0, 1.0)
            far = np.clip((d - 1.5 * safe) / (1.5 * safe), 0.0, 1.0)
            hang = np.where(has, self.gravity * np.maximum(over, far), 0.0)
            out = (1 - hang)[:, None] * out + hang[:, None] * g[None]
        return _unit(out)
