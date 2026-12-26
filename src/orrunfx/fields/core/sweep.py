# SPDX-License-Identifier: GPL-3.0-or-later
"""Sweep: a 2D profile carried along a curve (recipe kind ``sweep``), the field side of Bezier curves.

Keys: ``points`` (the curve sampled densely, M x 3), ``radii`` (M scale factors, default 1), ``tilts`` (M degrees,
default 0), ``profile`` circle | rect | custom, ``radius`` (circle), ``width`` and ``height`` (rect, with
``round`` corners), ``shape`` (custom: a closed 2D polygon [[u, v], ...] in metres), ``caps`` round | flat,
``cyclic``. Profile size at a sample is its size x ``radii``; tilt turns it about the curve. The frame is
parallel-transported along the curve (no flips at inflections).

The distance is measured in the profile's plane at the curve point nearest to p and divided by
sqrt(1 + radius slope^2 + (twist rate x profile reach)^2), so it stays a distance bound.
"""

from __future__ import annotations

import numpy as np

PROFILES = ("circle", "rect", "custom")
MAX_SAMPLES = 20_000


def check(n: dict) -> None:
    from .recipe import RecipeError

    P = np.asarray(n.get("points", ()), np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or not 2 <= len(P) <= MAX_SAMPLES or not np.all(np.isfinite(P)):
        raise RecipeError(f"sweep needs 2..{MAX_SAMPLES} points of [x, y, z]")
    for k in ("radii", "tilts"):
        if k in n and len(n[k]) != len(P):
            raise RecipeError(f"sweep {k} needs one value per point")
    if "radii" in n and np.min(n["radii"]) < 0:
        raise RecipeError("sweep radii must not be negative")
    if n.get("profile", "circle") not in PROFILES:
        raise RecipeError(f"sweep profile must be one of {PROFILES}")
    if n.get("caps", "round") not in ("round", "flat"):
        raise RecipeError("sweep caps must be round or flat")
    if n.get("profile") == "custom":
        S = np.asarray(n.get("shape", ()), np.float64)
        if S.ndim != 2 or S.shape[1] != 2 or len(S) < 3:
            raise RecipeError("a custom sweep profile needs 3+ points [u, v]")


class Sweep:
    """Precomputed segments, frames and a k-d tree of segment middles for one sweep node."""

    def __init__(self, n: dict):
        from scipy.spatial import cKDTree

        P = np.asarray(n["points"], np.float64)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-12])
        self.cyclic = bool(n.get("cyclic", False))
        idx = np.flatnonzero(keep)
        self.P = P[idx]
        M = len(self.P)
        self.R = np.asarray(n.get("radii", np.ones(len(P))), np.float64)[idx]
        self.tilt = np.radians(np.asarray(n.get("tilts", np.zeros(len(P))), np.float64)[idx])
        if M < 2:
            self.P = np.vstack([self.P, self.P + [1e-9, 0, 0]])
            self.R, self.tilt = np.repeat(self.R, 2), np.repeat(self.tilt, 2)
        seg = np.diff(self.P, axis=0)
        self.L = np.linalg.norm(seg, axis=1)
        self.T = seg / self.L[:, None]
        self.s0 = np.concatenate([[0.0], np.cumsum(self.L)])
        self.N, self.B = _transport(self.T)
        self.profile = n.get("profile", "circle")
        self.caps = n.get("caps", "round") if self.profile == "circle" else "flat"
        self.radius = float(n.get("radius", 0.01))
        self.size = 0.5 * np.array([float(n.get("width", 0.02)), float(n.get("height", 0.02))])
        self.round = float(n.get("round", 0.0))
        self.shape = np.asarray(n.get("shape", [[0, 0], [1, 0], [0, 1]]), np.float64)
        # the tree holds even pieces of every segment (a long segment beside short ones would hide from a search by
        # segment middles), each piece naming its segment
        h = self.h = max(float(np.median(self.L)), 1e-9)
        cnt = np.maximum(np.ceil(self.L / h).astype(np.int64), 1)
        self.piece_seg = np.repeat(np.arange(len(self.L)), cnt)
        frac = (np.concatenate([np.arange(c) for c in cnt]) + 0.5) / np.repeat(cnt, cnt)
        self.tree = cKDTree(
            self.P[self.piece_seg] + frac[:, None] * (self.P[self.piece_seg + 1] - self.P[self.piece_seg])
        )
        reach = self.reach()
        dr = np.abs(np.diff(self.R)) / self.L * self._base()
        dw = np.abs(np.diff(self.tilt)) / self.L * reach if self.profile != "circle" else np.zeros(1)
        self.lip = float(np.sqrt(1.0 + dr.max(initial=0.0) ** 2 + dw.max(initial=0.0) ** 2))
        # enough pieces that the k-th one lies past the sweep's reach along the curve (pieces are h/2 .. h long)
        self.k = min(8 + 4 * int(np.ceil(reach / (0.5 * h))), len(self.piece_seg))

    def _base(self) -> float:
        if self.profile == "circle":
            return self.radius
        if self.profile == "rect":
            return float(np.linalg.norm(self.size)) + self.round
        return float(np.linalg.norm(self.shape, axis=1).max())

    def reach(self) -> float:
        return self._base() * float(self.R.max())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.reach()
        return self.P.min(0) - r, self.P.max(0) + r

    def _profile(self, u: np.ndarray, v: np.ndarray, r: np.ndarray) -> np.ndarray:
        if self.profile == "circle":
            return np.hypot(u, v) - self.radius * r
        if self.profile == "rect":
            h = self.size[None, :] * r[:, None] - self.round
            q = np.abs(np.stack([u, v], 1)) - h
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - self.round
        return _polygon(np.stack([u, v], 1) / np.maximum(r, 1e-12)[:, None], self.shape) * r

    def distance(self, p: np.ndarray) -> np.ndarray:
        N = len(p)
        if N == 0:
            return np.zeros(0)
        dk, cand = self.tree.query(p, k=self.k, workers=-1)
        dk = dk.reshape(N, -1)[:, -1] if self.k < len(self.piece_seg) else np.full(N, np.inf)
        cand = self.piece_seg[cand.reshape(N, -1)]
        nseg = len(self.L)  # the nearest middles can miss a long segment beside short ones: add each one's neighbours
        cand = np.concatenate([cand, np.clip(cand[:, :2] - 1, 0, nseg - 1), np.clip(cand[:, :2] + 1, 0, nseg - 1)], 1)
        best = np.full(N, np.inf)
        last = len(self.L) - 1
        flat_ends = self.caps == "flat" and not self.cyclic
        round_tube = self.profile == "circle" and not flat_ends
        for c in range(cand.shape[1]):  # the union of every candidate segment's piece of the sweep
            j = cand[:, c]
            rel = p - self.P[j]
            t = np.einsum("ij,ij->i", rel, self.T[j])
            open_lo, open_hi = (j == 0) & flat_ends, (j == last) & flat_ends
            tc = np.clip(t, np.where(open_lo, -np.inf, 0.0), np.where(open_hi, np.inf, self.L[j]))
            f = np.clip(tc / self.L[j], 0.0, 1.0)
            r = self.R[j] + (self.R[j + 1] - self.R[j]) * f
            off = rel - tc[:, None] * self.T[j]
            if round_tube:
                d = np.linalg.norm(off, axis=1) - self.radius * r
            else:
                ang = self.tilt[j] + (self.tilt[j + 1] - self.tilt[j]) * f
                a, b = np.einsum("ij,ij->i", off, self.N[j]), np.einsum("ij,ij->i", off, self.B[j])
                cs, sn = np.cos(ang), np.sin(ang)
                d = self._profile(cs * a + sn * b, -sn * a + cs * b, r)
                # past a segment's ends: the axial overshoot (a joint's neighbour covers it; an open flat end caps)
                lo_t = np.where(open_lo | (t < 0), -t, -np.inf)  # an open flat end: signed; a joint: overshoot only
                hi_t = np.where(open_hi | (t > self.L[j]), t - self.L[j], -np.inf)
                ax = np.maximum(lo_t, hi_t)
                use = np.isfinite(ax)
                both = np.stack([d, ax], 1)
                d = np.where(use, np.linalg.norm(np.maximum(both, 0), axis=1) + np.minimum(both.max(1), 0), d)
            best = np.minimum(best, d)
        # a segment outside the candidates is at least the k-th piece's distance (less half a piece) away, so this
        # floor keeps the result a bound, and continuous where the candidate set changes
        d = np.minimum(best, dk - 0.5 * self.h - self.reach())
        return d / self.lip


def _transport(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(T[0], ref)
    N[0] = v / np.linalg.norm(v)
    for i in range(1, len(T)):
        v = N[i - 1] - (N[i - 1] @ T[i]) * T[i]
        nv = np.linalg.norm(v)
        N[i] = v / nv if nv > 1e-12 else N[i - 1]
    return N, np.cross(T, N)


def _polygon(q: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed distance to a closed 2D polygon (negative inside), Inigo Quilez's winding formulation."""
    d = np.full(len(q), np.inf)
    s = np.ones(len(q))
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[i - 1]
        e = b - a
        w = q - a
        t = np.clip((w @ e) / max(e @ e, 1e-24), 0, 1)
        dv = w - t[:, None] * e
        d = np.minimum(d, np.einsum("ij,ij->i", dv, dv))
        c1 = q[:, 1] >= a[1]
        c2 = q[:, 1] < b[1]
        c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)
