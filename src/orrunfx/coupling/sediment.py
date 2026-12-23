# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM material in water, both ways (docs/plans/sims-together.md, design 1): the exchange between an ``MpmCore`` and
a ``FlipCore``, on the water's grid.

The water's call reads the material's particles in place, solves drag and one pressure for both, and says what
velocity it gave each particle. ``Sediment.step`` runs the water that way and hands the change to the material. So
that a grain hanging in water does not fall for a step and get pulled back the next, the material feels the last
exchange's acceleration during its own calls (at most ``PUSH_CAP``), and that share is taken off again before the next
exchange, which then says what it should have been.
"""

from __future__ import annotations

import numpy as np

from ..mpm.materials import Material

# of gravity: the most given in advance. A grain hitting the water is not a steady state: its change comes as a
# velocity, once
PUSH_CAP = 2.0
# solid share of a particle's volume (sand at rest: 0.6 of it quartz, 2650 kg/m^3), grain size [m]. Snow: ice's
# share follows from its density. Mud and jelly have no pores the water flows through.
ICE = 917.0
QUARTZ = 2650.0
GRAIN = {"sand": 5.0e-4, "snow": 1.0e-3, "cam_clay": 1.0e-3}


def solid_record(m: Material, spacing: float) -> tuple[float, float, float, float]:
    """The water's four floats of a material (flip.slang ``SMAT``)."""
    if m.kind == "sand":
        return min(m.density / QUARTZ, 0.74), 1.0 / GRAIN["sand"], 1.0, 0.0
    if m.kind in GRAIN:
        return min(m.density / ICE, 0.9), 1.0 / GRAIN[m.kind], 1.0, 0.0
    return 1.0, 1.0 / spacing, 0.0, 0.0


class Sediment:
    """The exchange between one MPM core and one water core. State (checkpointed): the acceleration given in
    advance and how long the material has felt it."""

    def __init__(self, materials: list[Material], spacing: float, gravity: float = 9.81):
        self.smats = np.array([solid_record(m, spacing) for m in materials] or [(1.0, 1.0, 0.0, 0.0)], np.float32)
        self.cap = PUSH_CAP * max(float(gravity), 1.0)
        self.acc = np.zeros((0, 3), np.float32)
        self.felt = 0.0  # seconds of the material's calls since the last exchange
        self.exchanged = 0.0  # N s, size of the last exchange (stats)
        self.active = False

    def reset(self) -> None:
        self.acc = np.zeros((0, 3), np.float32)
        self.felt = self.exchanged = 0.0
        self.active = False

    def release(self, mpm, water) -> None:
        """Nothing is given in advance any more: the material left the water, or the water stands still off screen."""
        if self.active:
            water.set_sediment(None)
            mpm.set_push(None)
            self.reset()

    def material_ran(self, dt: float) -> None:
        self.felt += float(dt)

    @staticmethod
    def near(mpm, water, reach: float) -> bool:
        """Whether the material could touch the water within ``reach`` metres."""
        b = water.block_bounds()
        if not mpm.n or not water.n:
            return False
        x = mpm.read("x")[~mpm.gone()]
        if not len(x):
            return False
        if b is None:  # before the water's first call: its particles
            w = water.read("x")
            b = (w.min(0) - 3 * water.dx, w.max(0) + 3 * water.dx)
        return bool((x.min(0) <= b[1] + reach).all() and (x.max(0) >= b[0] - reach).all())

    def step(self, mpm, water, h: float) -> int:
        """Run the water ``h`` seconds with the material in it, and give the material what it got."""
        reach = 2.0 * mpm.dx + (mpm.max_speed + water.max_speed) * h
        if not self.near(mpm, water, reach):
            self.release(mpm, water)
            self.felt = 0.0
            return water.run(h)
        self.active = True
        self.felt = min(self.felt, h)  # (sleeping water skips calls; the push it left was then a steady one)
        ahead = self.acc * self.felt if len(self.acc) == mpm.n else np.zeros((mpm.n, 3), np.float32)
        water.set_sediment(mpm, self.smats, -ahead)
        k = water.run(h)
        dv = water.sediment_dv()  # the change against what the material has now
        mpm.add_velocity(dv)
        a = (dv + ahead) / h
        size = np.sqrt((a.astype(np.float64) ** 2).sum(1))
        self.acc = (a * np.minimum(1.0, self.cap / np.maximum(size, 1e-9))[:, None]).astype(np.float32)
        self.felt = 0.0
        mpm.set_push(self.acc)
        mass = mpm.mats[mpm.read_mat() & 0x7FFFFFFF, 3]
        self.exchanged = float((mass * size * h).sum())
        return k
