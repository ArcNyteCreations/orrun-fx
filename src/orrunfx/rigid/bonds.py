# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakable bonds for the Slang rigid solver: the same ``Bond`` list the Newton one takes (destruction/glue.py),
as the arrays shaders/rigid.slang reads."""

from __future__ import annotations

import numpy as np

RHO = 10.0  # multiplier stiffness, in units of the two ends' reduced mass / h^2


def _rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)


class BondTable:
    def __init__(self, bonds: list, x: np.ndarray, q: np.ndarray, stiffness: np.ndarray):
        """``x``, ``q``: rest poses (centre of mass) of every body; ``stiffness`` [N/m] per bond (0 = rigid)."""
        self.bonds = bonds
        self.a = np.array([b.a for b in bonds], np.int32)
        self.b = np.array([b.b for b in bonds], np.int32)
        self.kind = np.array([b.kind for b in bonds], np.int32)
        self.stiffness = np.asarray(stiffness, float)
        x = np.concatenate([np.asarray(x, float).reshape(-1, 3), np.zeros((1, 3))])  # -1: the world
        q = np.concatenate([np.asarray(q, float).reshape(-1, 4), [[0.0, 0.0, 0.0, 1.0]]])
        inv = q * np.array([-1.0, -1.0, -1.0, 1.0])
        point, normal, axis = (np.array([getattr(b, k) for b in bonds], float).reshape(-1, 3) for k in ("point", "normal", "axis"))
        qa, qb = inv[self.a], q[self.b]
        self.anchor_a = _rot(inv[self.a], point - x[self.a])
        self.anchor_b = _rot(inv[self.b], point - x[self.b])
        self.rest = np.concatenate([qa[:, 3:] * qb[:, :3] + qb[:, 3:] * qa[:, :3] + np.cross(qa[:, :3], qb[:, :3]),
                                    qa[:, 3:] * qb[:, 3:] - (qa[:, :3] * qb[:, :3]).sum(1, keepdims=True)], 1)  # fmt: skip
        self.axis_a, self.axis_b = _rot(inv[self.a], axis), _rot(inv[self.b], axis)
        self.normal_a = _rot(inv[self.a], normal)
        self.strength = np.array([[b.tension, b.compression, b.shear, b.torque] for b in bonds], float).reshape(-1, 4)
        self.area = np.array([b.area for b in bonds], float)
        self.give = np.array([[b.give, 0.0, b.lever, b.softens] for b in bonds], float).reshape(-1, 4)

        # seen from b in the scene, from a in the shader: both ends swap and the signs turn
        free = (0.0, 0.0)
        self.run = np.array([[*(-x for x in reversed(b.limits or free)), -(b.motor or free)[0], (b.motor or free)[1], b.damping,
                              (b.limits is not None) + 2 * (b.motor is not None)] for b in bonds], float).reshape(-1, 6)

    def __len__(self) -> int:
        return len(self.bonds)

    def rows(self, mass: np.ndarray, inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(bdata, blam) as rigid.slang reads them."""
        n = len(self)
        d = np.zeros((n, 36), np.float32)
        d[:, 0:3], d[:, 3:6], d[:, 6:10] = self.anchor_a, self.anchor_b, self.rest
        d[:, 10:13], d[:, 13:16], d[:, 16:19] = self.axis_a, self.axis_b, self.normal_a
        d[:, 19:23] = np.minimum(self.strength, 1.0e30)
        d[:, 23] = self.stiffness
        d[:, 25:29] = self.give
        d[:, 29:35] = self.run
        d[:, 24] = np.where((self.stiffness > 0) & (self.area > 0), self.stiffness * self.area / 6.0, 0.0)
        w = np.concatenate([1.0 / mass, [0.0]])
        iw = np.concatenate([3.0 / np.trace(inertia, axis1=1, axis2=2), [0.0]])
        # what the pair of anchors weighs: turning counts as well as moving
        arm = lambda end, r: w[end] + iw[end] * (r**2).sum(1) * (2.0 / 3.0)  # noqa: E731
        meff = 1.0 / np.maximum(arm(self.a, self.anchor_a) + arm(self.b, self.anchor_b), 1e-30)
        ieff = 1.0 / np.maximum(iw[self.a] + iw[self.b], 1e-30)
        lam = np.zeros((n, 8), np.float32)
        lam[:, 6], lam[:, 7] = RHO * meff, RHO * ieff
        return d, lam
