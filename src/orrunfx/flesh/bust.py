# SPDX-License-Identifier: GPL-3.0-or-later
"""How breasts move: soft tissue under soft skin, held to the chest by ligaments that stiffen as they stretch.

The numbers start from measured tissue (0.2 to 0.3 kPa) and are checked against how far breasts really travel in walking and
running (Norris 2020; experimental/flesh-body/bust_check.py). Every setting has limits, so none of them can look absurd."""

from __future__ import annotations

import numpy as np

NAMES = ("Left breast", "Right breast")
LIMITS = {"size": (0.7, 1.3), "firmness": (0.4, 4.0), "support": (0.0, 1.0), "bounce": (0.0, 1.3)}
USUAL = {"size": 1.0, "firmness": 1.0, "support": 0.0, "bounce": 1.0}
LARGEST = 1.1e-3  # [m^3] a breast is never made larger than this
TISSUE = 250.0  # [Pa] shear stiffness
VOLUME = 2.0e4  # [Pa] how strongly volume is kept: soft pieces kept harder than this lock up and stop swinging
SKIN = 25.0  # [N/m]
HOLD = (1.0, 3.7)  # [Hz] how fast the ligaments alone would swing it: bare, and in firm support
LOSS = 0.15  # share of critical damping at the swing below
SWING = 25.0  # [rad/s]
TRAVEL = (0.035, 0.010)  # [m] where the ligaments go tight: bare, and in firm support
GRAVITY = np.array([0.0, 0.0, -9.81])


def part_of(name: str, values: dict) -> dict:
    """A part's own settings, checked."""
    if name not in NAMES:
        raise ValueError(f"no part named {name!r} has settings of its own (there are {', '.join(NAMES)})")
    for k, v in values.items():
        if k not in LIMITS:
            raise ValueError(f"{name} has no setting {k!r} (it has {', '.join(LIMITS)})")
        lo, hi = LIMITS[k]
        if not lo <= v <= hi:
            raise ValueError(f"{name}: {k} must be between {lo:g} and {hi:g}, not {v!r}")
    return {k: float(v) for k, v in values.items()}


class Bust:
    """The breast tissue of one TissueModel (``model``), whose pieces are ``d``'s where ``live``."""

    def __init__(self, d: dict, live, model, parts: dict):
        self.share = np.asarray(d["breast"], float)[live]  # (pieces, 2)
        self.tet, x = model.tet, model.x
        self.of = [{**USUAL, **parts.get(n, {})} for n in NAMES]
        free = model.hold == 0
        self.near = np.zeros((len(x), 2))
        for k in range(4):
            np.maximum.at(self.near, self.tet[:, k], self.share)
        self.near *= free[:, None]
        self.sized = x
        self.volume = [0.0, 0.0]
        for i in range(2):
            if self.near[:, i].any():
                self._size(i)

    def _size(self, i: int) -> None:
        w, x = self.near[:, i], self.sized
        c = np.average(x, axis=0, weights=w)
        c[1] = np.quantile(x[w > 0.3, 1], 0.98)  # the back of it, on the chest
        s = self.of[i]["size"] - 1
        for _ in range(20):
            y = x + w[:, None] * s * np.array([0.3, 1.5, 0.3]) * np.minimum(x - c, [np.inf, 0, np.inf])
            self.volume[i] = float(self._volumes(y) @ self.share[:, i])
            if s <= 0 or self.volume[i] <= LARGEST:
                break
            s *= 0.8
        self.sized = y

    def _volumes(self, x) -> np.ndarray:
        a = x[self.tet]
        return np.linalg.det(np.stack([a[:, k] - a[:, 0] for k in (1, 2, 3)], 2)) / 6

    def _mix(self, fn) -> np.ndarray:
        """Per piece: the share-weighted value of the two breasts."""
        return sum(self.share[:, i] * fn(self.of[i]) for i in range(2))

    def soften(self, mu, volume: float):
        """(stiffness, volume stiffness, damping) of the pieces."""
        rest = 1 - np.minimum(self.share.sum(1), 1)
        return rest * mu + self._mix(lambda p: TISSUE * p["firmness"]), rest * volume + self._mix(lambda p: min(VOLUME * p["firmness"], volume)), self._mix(lambda p: LOSS * TISSUE * p["firmness"] / SWING)

    def hang(self, m, tri) -> None:
        """The skin over it, and its ligaments."""
        w = self.near[tri].mean(1)
        skin = (1 - np.minimum(w.sum(1), 1)) * m.tri_p[:, 5] + sum(w[:, i] * SKIN * self.of[i]["firmness"] for i in range(2))
        m.tri_p[:, 5] = m.tri_p[:, 6] = skin
        self.at = np.nonzero(self.near.any(1) & (m.mass > 0))[0]
        n = self.near[self.at]
        n = n / n.sum(1, keepdims=True)
        mix = lambda ab, k: sum(n[:, i] * (ab[0] + (ab[1] - ab[0]) * self.of[i][k]) for i in range(2))  # noqa: E731
        self.amount = np.minimum(self.near[self.at].sum(1), 1)
        self.k = m.mass[self.at] * (2 * np.pi * mix(HOLD, "support")) ** 2 * np.maximum(self.amount, 0.05)
        self.travel, self.bounce = mix(TRAVEL, "support"), mix((0, 1), "bounce")
        self.mass = m.mass[self.at].astype(float)
        for v, k in zip(self.at, self.k, strict=True):
            m.add_pin(int(v), None, float(k))
        self.n = len(m.x)

    def start(self) -> None:
        self.v = None

    def carry(self, core, nodes, a, b, dt: float, root, chest) -> np.ndarray:
        """Moves the ligaments' hold from the chest at ``a`` to ``b``; returns the forces on all nodes [N]: gravity where the
        chest leans away from how it hung at rest, and what ``bounce`` takes from the swing."""
        at = self.at
        far = np.linalg.norm(nodes[at] - a[at], axis=1) / self.travel
        core.pin_p[:, 3] = self.k * (1 + np.minimum(far, 2.5) ** 4)
        core.set_pin_targets(0.5 * (a[at] + b[at]))
        v = (b[at] - a[at]) / dt
        push = np.zeros_like(v) if self.v is None else (v - self.v) / dt
        self.v = v
        lean = root.T @ GRAVITY - chest @ GRAVITY
        f = np.zeros((self.n, 3))
        f[at] = (self.mass * self.amount)[:, None] * (lean + (1 - self.bounce)[:, None] * push)
        return f
