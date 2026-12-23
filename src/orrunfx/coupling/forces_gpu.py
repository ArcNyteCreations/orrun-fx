# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects evaluated on a simulation's own GPU device (kernels in simkit/shaders/forces_points.slang)."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from ..simkit.prims import HashGrid, Kernels, buffer
from ..simkit.readback import fetch
from ..simkit.vkreplay import Replay
from .forces import ForceField

ENTRIES = ("fp_air", "fp_wind", "fp_kick", "fp_water", "fp_under")
PUSH = struct.Struct("<7Q4i2f2i")
FEW = 1500  # points below which numpy is quicker than a round trip to the GPU


class PointForces:
    """One simulation's reader: its device, its kernels and the scratch buffers they need."""

    def __init__(self, dev, field: ForceField, who: int, rp=None):
        self.dev, self.field, self.who = dev, field, who
        self.rp = rp if rp is not None else Replay(dev)
        self.k = Kernels.get(self.rp, "forces_points.slang", ENTRIES)
        self.dummy = buffer(dev, 256)
        self.moved = buffer(dev, 16)
        self.x = self.out = None

    def run(self, kernel: str, n: int, *, x, v=None, flag=None, out=None, iron=None, rows: int = 0, air: int = 1,
            dt: float = 0.0, drag: float = 0.0, row: int = 0) -> None:
        at = lambda b: int((b if b is not None else self.dummy).device_address)  # noqa: E731
        rec = self.rp.record()
        try:
            rec.dispatch(self.k[kernel], n, PUSH.pack(at(self.field.buffer(self.dev)), at(x), at(v), at(flag), at(out), at(iron),
                                                      at(self.moved), n, self.who, rows, int(air), dt, drag, int(row), 0))
            rec.end()
            rec.submit()
        finally:
            rec.free()

    def air(self, x: np.ndarray, row: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``ForceField.air`` at points of one row, held in numpy."""
        n = len(x)
        if n < FEW:
            return self.field.air(x, self.who, row)
        if self.x is None or self.x.size < 12 * n:
            self.x, self.out = buffer(self.dev, 12 * n), buffer(self.dev, 20 * n)
        self.x.copy_from_numpy(np.ascontiguousarray(x, np.float32).view(np.uint8).ravel())
        self.run("fp_air", n, x=self.x, out=self.out, row=row)
        a = fetch(self.dev, self.out).view(np.float32)[: 5 * n].reshape(n, 5)
        return a[:, :3].astype(float), a[:, 3].astype(float), a[:, 4].astype(float)

    def water(self, core, dt: float, iron, rows: int, air: int) -> tuple[bool, float]:
        """Push a water core's particles for ``dt`` (``air``: 0 no wind on its spray, 1 all, 2 what no gas brings it); returns whether any was pushed and the fastest one's speed."""
        self.moved.copy_from_numpy(np.zeros(16, np.uint8))
        self.run("fp_water", core.n, x=core.bufs["x"], v=core.bufs["v"], flag=core.bufs["flag"], iron=iron, rows=rows, air=air,
                 dt=dt, drag=core.still_drag)
        m = fetch(self.dev, self.moved)
        return bool(m.view(np.uint32)[1]), float(m.view(np.float32)[0])


class Water:
    """Where a liquid solver's water is, for what the wind must leave alone under it."""

    def __init__(self, liquid):
        self.liquid = liquid  # solvers.liquid.LiquidSolver
        self.points: Any = None
        self.grid: Any = None
        self.x: Any = None
        self.out: Any = None
        self.built = -1  # the water's step the grid was made at

    def forget(self) -> None:
        self.built = -1

    def share(self, x: np.ndarray) -> np.ndarray:
        """How much (0 to 1) of what surrounds each point is water: 1 from its surface down."""
        c, n = self.liquid.c, len(x)
        if c is None or not c.n or not n:
            return np.zeros(n)
        if self.points is None or self.points.dev is not c.dev:
            self.points, self.built = PointForces(c.dev, ForceField([]), 0, rp=c.rp), -1
            self.grid = None
        if self.grid is None or c.n > self.grid.capacity:  # (open water grows as its patches do)
            self.grid, self.built = HashGrid(c.rp, 64, 64, 64, max(c.n, c.cap)), -1
        if self.built != c.calls:
            rec = c.rp.record()
            try:
                self.grid.record_build(rec, c.bufs["x"], c.n, float(c.dx))
                rec.end()
                rec.submit()
            finally:
                rec.free()
            self.built = c.calls
        if self.x is None or self.x.size < 12 * n:
            self.x, self.out = buffer(c.dev, 12 * n), buffer(c.dev, 4 * n)
        self.x.copy_from_numpy(np.ascontiguousarray(x, np.float32).view(np.uint8).ravel())
        self.points.run("fp_under", n, x=self.x, v=c.bufs["x"], flag=c.bufs["flag"], iron=self.grid.info, out=self.out, drag=float(c.dx))
        return fetch(c.dev, self.out).view(np.float32)[:n].astype(float)
