# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects blowing smoke (docs/FORCES.md): inside a wind or vortex the gas is brought to its speed in about a tenth
of a second. The pressure solve that follows turns the push into a flow round walls and through its surroundings."""

from __future__ import annotations

import numpy as np

from ..coupling.forces import FEELS, ForceField

RATE = 10.0  # 1/s, times the force's grip
WHO = FEELS["smoke"]


class Blow:
    """A gas force (``VkGasSolver.forces``)."""

    ckpt_borrowed = ("field",)

    def __init__(self, field: ForceField, row: int = 0, frame: float = 1.0 / 24.0):
        self.field, self.row, self.frame = field, row, frame

    def speed(self, grid) -> float:
        """The fastest wind in the tiles simulated now [m/s]."""
        air, pull = self.field.has_air(WHO), self.field.has_pull(WHO, self.row)
        if not grid.n_active or not (air or pull):
            return 0.0
        side = 8.0 * grid.dx
        x = np.asarray(grid.origin, float) + (np.asarray(grid.active_tiles(), float) + 0.5) * side
        x = np.concatenate([x + side * np.array(o) for o in ((0, 0, 0), (0.4, 0.4, 0.4), (-0.4, -0.4, -0.4))])
        fast = np.linalg.norm(self.field.air(x, WHO, self.row)[0], axis=1).max() if air else 0.0
        if pull:  # what a push adds in a frame
            fast += self.frame * np.linalg.norm(self.field.pull(x, WHO, self.row), axis=1).max()
        return float(fast)

    def __call__(self, solver, pl, dt) -> None:
        g = solver.grid
        pull = self.field.has_pull(WHO, self.row)
        if not g.n_active or not (self.field.has_air(WHO) or pull):
            return
        from ..simkit.prims import Kernels

        r = solver.r
        r.k.update(Kernels.get(r.rp, "gas_blow.slang", ("gas_blow", "gas_blow_speed")))
        mass = pull and "density" in solver.channels
        p = (g["u"], g["v"], g["w"], self.field.buffer(r.dev), g["density" if mass else "u"], g["tmp_a"])
        if mass:
            pl.add("gas_blow_speed", g.threads, g.addr, p=p)
        pl.add("gas_blow", g.threads, g.addr, p=p, s=(dt, RATE), i=(WHO, self.row, int(mass)))
