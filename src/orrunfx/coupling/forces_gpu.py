# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects evaluated on a simulation's own GPU device (kernels in simkit/shaders/forces_points.slang)."""

from __future__ import annotations

import struct

import numpy as np

from ..simkit.prims import Kernels, buffer
from ..simkit.readback import fetch
from ..simkit.vkreplay import Replay
from .forces import ForceField

ENTRIES = ("fp_air", "fp_wind", "fp_water")
PUSH = struct.Struct("<7Q4i4f")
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

    def run(self, kernel: str, n: int, *, x, v=None, flag=None, out=None, iron=None, rows: int = 0, air: bool = True,
            dt: float = 0.0, drag: float = 0.0) -> None:
        at = lambda b: int((b if b is not None else self.dummy).device_address)  # noqa: E731
        rec = self.rp.record()
        try:
            rec.dispatch(self.k[kernel], n, PUSH.pack(at(self.field.buffer(self.dev)), at(x), at(v), at(flag), at(out), at(iron),
                                                      at(self.moved), n, self.who, rows, int(air), dt, drag, 0.0, 0.0))
            rec.end()
            rec.submit()
        finally:
            rec.free()

    def air(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``ForceField.air`` at points held in numpy."""
        n = len(x)
        if n < FEW:
            return self.field.air(x, self.who)
        if self.x is None or self.x.size < 12 * n:
            self.x, self.out = buffer(self.dev, 12 * n), buffer(self.dev, 20 * n)
        self.x.copy_from_numpy(np.ascontiguousarray(x, np.float32).view(np.uint8).ravel())
        self.run("fp_air", n, x=self.x, out=self.out)
        a = fetch(self.dev, self.out).view(np.float32)[: 5 * n].reshape(n, 5)
        return a[:, :3].astype(float), a[:, 3].astype(float), a[:, 4].astype(float)

    def water(self, core, dt: float, iron, rows: int, air: bool) -> tuple[bool, float]:
        """Push a water core's particles for ``dt``; returns whether any was pushed and the fastest one's speed."""
        self.moved.copy_from_numpy(np.zeros(16, np.uint8))
        self.run("fp_water", core.n, x=core.bufs["x"], v=core.bufs["v"], flag=core.bufs["flag"], iron=iron, rows=rows, air=air,
                 dt=dt, drag=core.still_drag)
        m = fetch(self.dev, self.moved)
        return bool(m.view(np.uint32)[1]), float(m.view(np.float32)[0])
