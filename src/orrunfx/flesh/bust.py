# SPDX-License-Identifier: GPL-3.0-or-later
"""How breasts, and male genitals where a mesh has them, move: soft tissue under soft skin, held to the body
by ligaments that stiffen as they stretch.

The numbers start from measured tissue (0.2 to 0.3 kPa) and are checked against how far breasts really travel in walking and
running (Norris 2020; experimental/flesh-body/bust_check.py). Every setting has limits, so none of them can look absurd."""

from __future__ import annotations

import numpy as np

from .breast import over

NAMES = ("Left breast", "Right breast")
GROIN = "Male genitals"
SOFT = (*NAMES, GROIN)  # the columns of tissue's "breast"
LIMITS = {"size": (0.7, 1.3), "firmness": (0.4, 4.0), "support": (0.0, 1.0), "bounce": (0.0, 1.3)}
USUAL = {"size": 1.0, "firmness": 1.0, "support": 0.0, "bounce": 1.0}  # a part that says nothing
GROIN_LIMITS, GROIN_USUAL = ({k: v for k, v in q.items() if k != "size"} for q in (LIMITS, USUAL))
LARGEST = 1.1e-3  # [m^3] a breast is never made larger than this
TISSUE = 150.0  # [Pa] shear stiffness
VOLUME = 9.0e3  # [Pa] how strongly volume is kept: soft pieces kept harder than this lock up and stop swinging
SKIN = 8.0  # [N/m]
HOLD = (0.5, 2.4)  # [Hz] how fast the ligaments alone would swing it: bare, and in firm support
LOSS = 10.0  # [1/s] how fast a swing dies away: near half of critical damping
TRAVEL = (0.017, 0.006)  # [m] where the ligaments go tight: bare, and in firm support


class Bust:
    """The soft parts of one TissueModel (``model``), whose pieces are ``d``'s where ``live``."""

    def __init__(self, d: dict, live, model, parts: dict):
        self.share = np.asarray(d["breast"], float)[live]  # (pieces, soft parts)
        self.tet, x = model.tet, model.x
        self.of = [{**USUAL, **parts.get(n, {})} for n in SOFT[: self.share.shape[1]]]
        free = model.hold == 0
        self.near = np.zeros((len(x), len(self.of)))
        for k in range(4):
            np.maximum.at(self.near, self.tet[:, k], self.share)
        self.near *= free[:, None]
        self.sized, self.base = x, np.asarray(d["breast_at"], float)
        self.deep = np.asarray(d["breast_deep"], float) * free
        self.volume = [0.0, 0.0]
        for i in range(2):
            if self.near[:, i].any():
                self._size(i)

    def _size(self, i: int) -> None:
        """Grows it out of the chest muscle: forward by how far each spot stands out already, and a little to the sides."""
        x, at = self.sized, self.base[i]
        w = over(x, at[:3], at[3])
        way = np.stack([0.3 * (x[:, 0] - at[0]) * np.minimum(self.deep / 0.03, 1), -1.5 * self.deep, 0.3 * (x[:, 2] - at[2]) * np.minimum(self.deep / 0.03, 1)], 1) * w[:, None]
        s = self.of[i]["size"] - 1
        for _ in range(20):
            y = x + s * way
            self.volume[i] = float(self._volumes(y) @ self.share[:, i])
            if s <= 0 or self.volume[i] <= LARGEST:
                break
            s *= 0.8
        self.sized = y

    def _volumes(self, x) -> np.ndarray:
        a = x[self.tet]
        return np.linalg.det(np.stack([a[:, k] - a[:, 0] for k in (1, 2, 3)], 2)) / 6

    def _mix(self, fn) -> np.ndarray:
        """Per piece: the share-weighted value of the soft parts."""
        return sum(self.share[:, i] * fn(self.of[i]) for i in range(len(self.of)))

    def soften(self, mu, volume: float):
        """(stiffness, volume stiffness) of the pieces."""
        rest = 1 - np.minimum(self.share.sum(1), 1)
        return rest * mu + self._mix(lambda p: TISSUE * p["firmness"]), rest * volume + self._mix(lambda p: min(VOLUME * p["firmness"], volume))

    def hang(self, m, tri) -> None:
        """The skin over it, and its ligaments."""
        w = self.near[tri].mean(1)
        skin = (1 - np.minimum(w.sum(1), 1)) * m.tri_p[:, 5] + sum(w[:, i] * SKIN * self.of[i]["firmness"] for i in range(len(self.of)))
        m.tri_p[:, 5] = m.tri_p[:, 6] = skin
        self.at = np.nonzero(self.near.any(1) & (m.mass > 0))[0]
        n = self.near[self.at]
        n = n / n.sum(1, keepdims=True)
        mix = lambda ab, k: sum(n[:, i] * (ab[0] + (ab[1] - ab[0]) * self.of[i][k]) for i in range(len(self.of)))  # noqa: E731
        self.amount = np.minimum(self.near[self.at].sum(1), 1)
        self.k = m.mass[self.at] * (2 * np.pi * mix(HOLD, "support")) ** 2 * np.maximum(self.amount, 0.05)
        self.travel, self.bounce = mix(TRAVEL, "support"), mix((0, 1), "bounce")
        self.mass = m.mass[self.at].astype(float)
        for v, k in zip(self.at, self.k, strict=True):
            m.add_pin(int(v), None, float(k))
        self.n = len(m.x)

    def start(self) -> None:
        self.v = None

    def carry(self, core, nodes, a, b, dt: float) -> np.ndarray:
        """Moves the ligaments' hold from the chest at ``a`` to ``b``; returns the forces on all nodes [N]: the loss of
        the swing, and what ``bounce`` takes from it. The loss is a force
        and not the tissue's own damping, which breaks down in soft pieces that move fast."""
        at = self.at
        far = np.linalg.norm(nodes[at] - a[at], axis=1) / self.travel
        core.pin_p[:, 3] = self.k * (1 + np.minimum(far, 2.5) ** 4)
        core.set_pin_targets(0.5 * (a[at] + b[at]))
        v = (b[at] - a[at]) / dt
        push = np.zeros_like(v) if self.v is None else (v - self.v) / dt
        swing = np.zeros_like(v) if self.v is None else core.velocities().astype(float)[at] - self.v
        self.v = v
        f = np.zeros((self.n, 3))
        f[at] = (self.mass * self.amount)[:, None] * ((1 - self.bounce)[:, None] * push - 2 * LOSS * swing)
        return f
