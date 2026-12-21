# SPDX-License-Identifier: GPL-3.0-or-later
"""Weld bead (recipe kind ``weld``): a fillet weld laid in the seam where two parts meet.

Keys: ``children`` [a, b] (the two parts), ``seam`` (the root line, M x 3, from ``orrunfx.fields.weld``), ``leg``
(fillet leg, m), ``convexity`` (crown above the flat 45 degree face, m), ``pitch`` and ``ripple`` (the solidification
ripples' spacing and height: "stacked dimes", crescent shaped), ``crater`` (the end crater's depth), ``ramp``
(how long the bead takes to reach full size at the start, m).

Near the seam, with a and b the parts' distances, the flat fillet face is a + b = leg (each leg on the other part's
face, throat 0.707 x leg for a right-angle joint, TWI). The face is lifted by the convexity times 4 x(1 - x) across
the bead (x = a / (a + b)) plus the ripples, and the bead is cut off at the seam's ends. The face term is divided by
|grad a + grad b| (measured), so for any joint angle the field stays a distance bound. Away from the seam (past
its tube) the bead's distance is the tube's.
"""

from __future__ import annotations

import numpy as np

SQRT2 = np.sqrt(2.0)


def check(n: dict) -> None:
    from .recipe import RecipeError

    S = np.asarray(n.get("seam", ()), np.float64)
    if S.ndim != 2 or S.shape[1] != 3 or not 2 <= len(S) <= 20_000:
        raise RecipeError("weld needs a seam of 2..20000 points")
    if len(n.get("children", ())) != 2:
        raise RecipeError("weld needs two children (the parts it joins)")
    if not float(n.get("leg", 0.0)) > 0:
        raise RecipeError("weld leg must be > 0")
    for k in ("convexity", "pitch", "ripple", "crater", "ramp"):
        if float(n.get(k, 0.0)) < 0:
            raise RecipeError(f"weld {k} must not be negative")


class Seam:
    def __init__(self, n: dict):
        from scipy.spatial import cKDTree

        S = np.asarray(n["seam"], np.float64)
        self.S = S
        seg = np.diff(S, axis=0)
        self.L = np.linalg.norm(seg, axis=1)
        self.T = seg / np.maximum(self.L, 1e-12)[:, None]
        self.s0 = np.concatenate([[0.0], np.cumsum(self.L)])
        self.length = float(self.s0[-1])
        self.tree = cKDTree(S)
        self.leg = float(n["leg"])
        self.conv = float(n.get("convexity", 0.0))
        self.pitch = float(n.get("pitch", 0.0))
        self.ripple = float(n.get("ripple", 0.0)) if self.pitch > 0 else 0.0
        self.crater = float(n.get("crater", 0.0))
        self.ramp = float(n.get("ramp", 0.0))
        self.reach = self.leg + self.conv + self.ripple + 2 * self.leg * 0.25  # the bead lies inside this tube

    def param(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(arc length s along the seam, unclamped past its ends; distance from the seam line)."""
        _, i = self.tree.query(p, workers=-1)
        best = np.full(len(p), np.inf)
        s = np.zeros(len(p))
        nseg = len(self.L)
        for j in (np.clip(i - 1, 0, nseg - 1), np.clip(i, 0, nseg - 1)):
            rel = p - self.S[j]
            t = np.einsum("ij,ij->i", rel, self.T[j])
            lo = np.where(j == 0, -np.inf, 0.0)
            hi = np.where(j == nseg - 1, np.inf, self.L[j])
            tc = np.clip(t, lo, hi)
            dd = np.linalg.norm(rel - tc[:, None] * self.T[j], axis=1)
            m = dd < best
            best[m], s[m] = dd[m], (self.s0[j] + tc)[m]
        return s, best

    def size(self, s: np.ndarray) -> np.ndarray:
        """Leg scale along the seam: ramps up from the start over ``ramp``."""
        if self.ramp <= 0:
            return np.ones_like(s)
        x = np.clip(s / self.ramp, 0.0, 1.0)
        return 0.35 + 0.65 * x * x * (3 - 2 * x)

    def lift(self, s: np.ndarray, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Height of the face above the flat 45 degree face: convexity across, ripples along, the end crater."""
        h = self.conv * 4 * x * (1 - x)
        if self.ripple > 0:
            # crescent ripples: the ripple front trails at the bead's sides (the pool's back edge is round)
            phase = (s + 0.6 * w * w / max(self.leg, 1e-9)) / self.pitch
            h = h + self.ripple * (0.5 + 0.5 * np.cos(2 * np.pi * phase)) * 4 * x * (1 - x)
        if self.crater > 0:
            e = np.clip(1 - (self.length - s) / max(self.leg, 1e-9), 0.0, 1.0)
            h = h - self.crater * e * e * 4 * x * (1 - x)
        return h


def distance(seam: Seam, p: np.ndarray, a_fn, b_fn) -> np.ndarray:
    """The bead's distance at p. ``a_fn`` and ``b_fn`` give the parts' distances at points."""
    N = len(p)
    s, rho = seam.param(p)
    out = rho - seam.reach  # the tube: a bound everywhere
    near = np.flatnonzero(out < 0.25 * seam.leg)
    if len(near) == 0:
        return out
    q = p[near]
    h = 1e-5 * max(seam.leg, 1e-3) * 10
    offs = np.concatenate([q] + [q + e for e in np.eye(3) * h] + [q - e for e in np.eye(3) * h])
    A, B = a_fn(offs).reshape(7, -1), b_fn(offs).reshape(7, -1)
    a, b = A[0], B[0]
    ga = np.stack([(A[1 + k] - A[4 + k]) / (2 * h) for k in range(3)], 1)
    gb = np.stack([(B[1 + k] - B[4 + k]) / (2 * h) for k in range(3)], 1)
    norm = np.maximum(np.linalg.norm(ga + gb, axis=1), 1.0)
    sq = s[near]
    leg = seam.leg * seam.size(sq)
    ap, bp = np.maximum(a, 0), np.maximum(b, 0)
    x = np.clip(ap / np.maximum(ap + bp, 1e-12), 0.0, 1.0)
    w = (ap - bp) / SQRT2
    lift = seam.lift(sq, x, w) * SQRT2  # a lift normal to a 45 degree face is a + b grown by sqrt(2) x lift
    face = (a + b - leg - lift) / (norm * (1.0 + _lift_slope(seam)))
    ends = np.maximum(-sq, sq - seam.length)
    d = np.max(np.stack([-a, -b, face, ends]), axis=0)
    # inside the tube's skin the bead's own distance, clamped so it meets the tube's at the skin (continuous)
    out[near] = np.maximum(out[near], np.minimum(d, 0.25 * seam.leg))
    return out[:N]


def _lift_slope(seam: Seam) -> float:
    """Bound on the lift's slope (in units of the face distance): convexity and ripple across x, ripples along s."""
    g = 4 * (seam.conv + seam.ripple + seam.crater) / max(seam.leg, 1e-9)
    if seam.ripple > 0:
        g += np.pi * seam.ripple / seam.pitch * (1 + 1.2)
    return float(g)


def bounds(n: dict) -> tuple[np.ndarray, np.ndarray]:
    sm = Seam(n)
    return sm.S.min(0) - sm.reach, sm.S.max(0) + sm.reach
