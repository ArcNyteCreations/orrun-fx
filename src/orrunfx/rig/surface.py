# SPDX-License-Identifier: GPL-3.0-or-later
"""A bone put on the surface of a mesh: the Shrinkwrap constraint (rig/bone_constraints.py)."""

from __future__ import annotations

import numpy as np


class Surface:
    """A mesh in the world to look things up on: triangles, their normals, and the smooth ones of its points."""

    def __init__(self, points, tris):
        self.p, self.t = np.asarray(points, float), np.asarray(tris, int)
        a, b, c = (self.p[self.t[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        corner = np.zeros_like(self.p)
        for k in range(3):
            u, v = (
                self.p[self.t[:, (k + 1) % 3]] - self.p[self.t[:, k]],
                self.p[self.t[:, (k + 2) % 3]] - self.p[self.t[:, k]],
            )
            cos = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-20)
            np.add.at(corner, self.t[:, k], self.n * np.arccos(np.clip(cos, -1, 1))[:, None])
        self.smooth = corner / np.maximum(np.linalg.norm(corner, axis=1, keepdims=True), 1e-20)

    def closest(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(place, the triangle's normal, the smooth normal) nearest to a point."""
        a, b, c = (self.p[self.t[:, k]] for k in range(3))
        q, w = _on_triangles(x, a, b, c)
        i = int(np.argmin(np.einsum("ij,ij->i", q - x, q - x)))
        s = w[i] @ self.smooth[self.t[i]]
        return q[i], self.n[i], s / max(np.linalg.norm(s), 1e-20)

    def facing(self, x: np.ndarray, near: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Like ``closest``, but the place whose smooth normal points straight at ``x``, which does not jump at edges."""
        a, b, c = (self.p[self.t[:, k]] for k in range(3))
        q, W = _on_triangles(x, a, b, c)
        far = np.einsum("ij,ij->i", q - x, q - x)
        pick = np.argsort(far)[:near]
        P, N = self.p[self.t[pick]], self.smooth[self.t[pick]]
        u = np.full((len(pick), 2), 1 / 3)
        s = np.einsum("ij,ij->i", x - P.mean(1), N.mean(1))
        for _ in range(20):  # place + s * normal = x
            w = np.concatenate([1 - u.sum(1, keepdims=True), u], 1)
            at, n = np.einsum("nk,nkc->nc", w, P), np.einsum("nk,nkc->nc", w, N)
            J = np.stack([P[:, k] - P[:, 0] + s[:, None] * (N[:, k] - N[:, 0]) for k in (1, 2)] + [n], 2)
            ok = np.abs(np.linalg.det(J)) > 1e-14
            J[~ok] = np.eye(3)
            d = np.linalg.solve(J, (x - at - s[:, None] * n)[..., None])[..., 0]
            d[~ok] = 0.0
            u, s = np.clip(u + d[:, :2], -2, 3), s + d[:, 2]
        w = np.concatenate([1 - u.sum(1, keepdims=True), u], 1)
        at, n = np.einsum("nk,nkc->nc", w, P), np.einsum("nk,nkc->nc", w, N)
        good = (w > -1e-6).all(1) & (np.linalg.norm(at + s[:, None] * n - x, axis=1) < 1e-6)
        if not good.any():
            return self.closest(x)
        i = int(np.argmin(np.where(good, np.linalg.norm(at - x, axis=1), np.inf)))
        return at[i], self.n[pick[i]], n[i] / np.linalg.norm(n[i])

    def hit(
        self, x: np.ndarray, d: np.ndarray, cull: str = "off"
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
        """(metres, place, normal, smooth normal) of the first triangle a ray meets."""
        a, b, c = (self.p[self.t[:, k]] for k in range(3))
        e1, e2 = b - a, c - a
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-20
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = x - a
        u = np.einsum("ij,ij->i", s, h) * inv
        q = np.cross(s, e1)
        v, t = (q @ d) * inv, np.einsum("ij,ij->i", e2, q) * inv
        ok &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= 0.0)
        if cull != "off":
            ok &= (self.n @ d > 0) if cull == "front" else (self.n @ d < 0)
        if not ok.any():
            return None
        i = int(np.argmin(np.where(ok, t, np.inf)))
        n = np.array([1 - u[i] - v[i], u[i], v[i]]) @ self.smooth[self.t[i]]
        return float(t[i]), x + d * t[i], self.n[i], n / max(np.linalg.norm(n), 1e-20)


def _on_triangles(x, a, b, c):
    """(nearest places, their shares of the corners) on each triangle."""
    ab, ac, ap = b - a, c - a, x - a
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)  # noqa: E731
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, x - b), dot(ac, x - b), dot(ab, x - c), dot(ac, x - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = lambda n, m: n / np.where(np.abs(m) > 1e-30, m, 1.0)  # noqa: E731
    total = va + vb + vc
    v, w = safe(vb, total), safe(vc, total)
    W = np.stack([1 - v - w, v, w], 1)
    for where, share in (
        (
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
            lambda: (lambda t: np.stack([0 * t, 1 - t, t], 1))(safe(d4 - d3, (d4 - d3) + (d5 - d6))),
        ),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), lambda: (lambda t: np.stack([1 - t, 0 * t, t], 1))(safe(d2, d2 - d6))),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), lambda: (lambda t: np.stack([1 - t, t, 0 * t], 1))(safe(d1, d1 - d3))),
        ((d6 >= 0) & (d5 <= d6), lambda: np.array([0.0, 0.0, 1.0])),
        ((d3 >= 0) & (d4 <= d3), lambda: np.array([0.0, 1.0, 0.0])),
        ((d1 <= 0) & (d2 <= 0), lambda: np.array([1.0, 0.0, 0.0])),
    ):
        W = np.where(where[:, None], share(), W)
    return W[:, :1] * a + W[:, 1:2] * b + W[:, 2:] * c, W


def wrap(got, x: np.ndarray, c: dict, of, ray, gap: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(where it goes, the surface's normal there), or None when it stays."""
    s = got if isinstance(got, Surface) else Surface(*got)
    how, side = of(c, "how"), of(c, "side")
    if how == "vertex":
        i = int(np.argmin(np.einsum("ij,ij->i", s.p - x, s.p - x)))
        away = x - s.p[i]
        d = np.linalg.norm(away)
        return s.p[i] + (away / d * gap if d > 1e-12 else 0.0), s.smooth[i]
    if how == "project":
        limit, tries = (
            float(of(c, "limit")),
            [(ray, of(c, "cull"))] + ([(-ray, of(c, "cull"))] if of(c, "both_ways") else []),
        )
        hits = [(h, d) for d, cull in tries if (h := s.hit(x, d, cull)) is not None and (limit <= 0.0 or h[0] <= limit)]
        if not hits:
            return None
        (_t, at, n, smooth), _way = min(hits, key=lambda h: h[0][0])
        return _beside(x, at, n, smooth, side, gap)
    at, n, smooth = s.facing(x) if how == "smooth" else s.closest(x)
    return _beside(x, at, n, smooth, side, gap)


def _beside(x, at, n, face, side: str, gap: float):
    """Which side of the surface to stop on, ``gap`` away from it."""
    off = x - at
    outside = float(off @ n) >= 0.0
    back = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-12 else n
    if side == "on":
        return at + back * gap, face
    if side == "above":
        return at + face * gap, face
    if side in ("inside", "outside"):
        good = outside == (side == "outside")
        out = back if good else -back
        if good and np.linalg.norm(off) >= gap:
            return x, face
        return at + out * gap, face
    return at + (back if outside else -back) * gap, face
