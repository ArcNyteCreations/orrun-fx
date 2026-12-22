# SPDX-License-Identifier: GPL-3.0-or-later
"""Breasts, found from a body's own shape: where they are, the flat chest muscle under them, and which tissue is theirs.
Nothing is placed by hand. A chest whose skin does not fall back below its foremost point has none.

The atlas' chest muscle is a trained man's, 20 to 30 mm thick, and the fit lays it right under whatever skin is there. Under
a breast it is thinned to ``MUSCLE``, so what the skin holds in front of it is breast tissue, not muscle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geom import sample

MUSCLE = 0.010  # [m] of chest muscle in front of the ribs under a breast
DROP = (0.006, 0.014)  # [m] how far the skin falls back below the foremost point: none of it is breast, all of it is
RADIUS = 0.085  # [m] of a breast's base on a rib cage 0.24 m wide
CELL = 0.012


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def over(p, apex, radius) -> np.ndarray:
    """0..1: how much points lie over a round base, on its own side of the body, seen from the front."""
    r = np.hypot(p[:, 0] - apex[0], p[:, 2] - apex[2])
    return _smooth((np.sign(apex[0]) * p[:, 0] - 0.002) / 0.012) * _smooth((radius - r) / (0.4 * radius))


@dataclass
class Breast:
    side: str
    apex: np.ndarray  # the skin's foremost point, at rest
    radius: float  # of its base [m]
    sure: float  # 0..1: how much its shape is a breast's

    def near(self, p) -> np.ndarray:
        """0..1: how much a point lies over the breast's base, seen from the front."""
        return self.sure * over(p, self.apex, self.radius)


class Chest:
    """``shapes``: fitted bones and muscles; ``skin`` (n, 3), ``faces``: the character's own, facing -Y."""

    def __init__(self, shapes: dict, skin, faces):
        from scipy.interpolate import RBFInterpolator

        self.breasts: list[Breast] = []
        self.shapes = shapes
        ribs = np.concatenate([sample(m, 12000) for k, m in shapes.items() if k.lower().endswith(" rib") or "sternum" in k.lower()])
        pec = np.concatenate([np.asarray(m[0]) for k, m in shapes.items() if "pectoralis major" in k.lower()])
        lo, hi = np.quantile(pec[:, 2], [0.05, 0.95])
        wide = np.ptp(np.quantile(ribs[:, 0], [0.01, 0.99]))
        c, front = self._front(ribs, 0.5 * wide, lo - 0.06, hi)
        keep = front < np.median(front) + 0.03
        for _ in range(5):  # a smooth sheet over the ribs' fronts; what shows between them is the back of the cage
            self._wall = RBFInterpolator(c[keep], front[keep], smoothing=1e-5, kernel="thin_plate_spline")
            keep &= front - self._wall(c) < 0.006
        self.reach = (0.5 * wide, lo - 0.06, hi)
        q, y = self._front(sample((np.asarray(skin, float), np.asarray(faces)), 400000), 0.6 * wide, lo - 0.14, hi)
        for side, s in (("left", 1), ("right", -1)):
            x = s * q[:, 0]
            w = np.nonzero((x > 0.03) & (x < 0.5 * wide) & (q[:, 1] > lo - 0.03) & (q[:, 1] < hi - 0.05))[0]
            if not len(w):
                continue
            i = w[y[w].argmin()]
            under = (np.abs(q[:, 0] - q[i, 0]) < 0.02) & (q[:, 1] < q[i, 1] - 0.03) & (q[:, 1] > q[i, 1] - 0.10)
            sure = float(_smooth((y[under].max() - y[i] - DROP[0]) / (DROP[1] - DROP[0]))) if under.any() else 0.0
            if sure > 0:
                self.breasts.append(Breast(side, np.array([q[i, 0], y[i], q[i, 1]]), RADIUS * wide / 0.24, sure))

    @staticmethod
    def _front(p, half, lo, hi):
        """The foremost point of each small square seen from the front: ((x, z), y)."""
        p = p[(np.abs(p[:, 0]) < half) & (p[:, 2] > lo) & (p[:, 2] < hi)]
        key, of = np.unique(np.floor(p[:, [0, 2]] / CELL).astype(int), axis=0, return_inverse=True)
        y = np.full(len(key), np.inf)
        np.minimum.at(y, of.ravel(), p[:, 1])
        return (key + 0.5) * CELL, y

    def height(self, p) -> np.ndarray:
        """[m] how far points stand in front of the rib cage."""
        half, lo, hi = self.reach
        at = np.c_[np.clip(p[:, 0], -half, half), np.clip(p[:, 2], lo, hi)]
        return self._wall(at) - p[:, 1]

    def flatten(self) -> dict:
        """The big chest muscles thinned under the breasts: name -> new points. Everything else stays."""
        out, shapes = {}, self.shapes
        for k in shapes if self.breasts else ():
            if "pectoralis major" in k.lower():
                p = np.asarray(shapes[k][0], float).copy()
                w = np.max([b.near(p) for b in self.breasts], 0)
                if w.any():
                    h, soft = self.height(p), 0.6 * MUSCLE
                    flat = np.where(h > soft, soft + (MUSCLE - soft) * np.tanh((h - soft) / (3 * MUSCLE)), h)
                    p[:, 1] += w * (h - flat)
                    out[k] = p
        return out

    def tissue(self, t: dict) -> dict:
        """More arrays for tissue.build's ``t``: "breast" (pieces, 2), how much of each piece is the left and the right breast,
        0..1; "breast_at" (2, 4), the foremost point and the radius of each;
        "breast_deep" (nodes,), how far each node stands in front of the chest muscle [m]."""
        at = np.zeros((2, 4), np.float32)
        p, out = t["x"][t["tet"]].mean(1).astype(float), np.zeros((len(t["tet"]), 2), np.float32)
        front = _smooth((self.height(p) - 0.5 * MUSCLE) / (0.5 * MUSCLE)) * (np.asarray(t["muscle"]) < 0) if self.breasts else 0
        for b in self.breasts:
            i = ("left", "right").index(b.side)
            out[:, i], at[i] = b.near(p) * front, [*b.apex, b.radius]
        return {"breast": out, "breast_at": at,
                "breast_deep": np.maximum(self.height(t["x"].astype(float)) - MUSCLE, 0).astype(np.float32) if self.breasts else np.zeros(len(t["x"]), np.float32)}
