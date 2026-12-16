# SPDX-License-Identifier: GPL-3.0-or-later
"""Render grains of MPM sand (docs/MPM.md, "Look"): ``k`` small visible grains per simulated particle, carried
with it on the sims' GPU (``simkit/shaders/mpm_grains.slang``), as Newton's implicit MPM does for its granular
examples. A pile of grains reads as sand where a smooth skin reads as clay; the viewport and Lit draw them as lit
spheres, each grain's colour between the material's two by a per-grain random shade."""

from __future__ import annotations

import struct

import numpy as np

from ..simkit.prims import Kernels, buffer
from .core import CHUNK

ENTRIES = ("grain_seed", "grain_update", "grain_keep")


class RenderGrains:
    """The grains of one MpmCore's particles ``first`` .. ``first + count``: ``k`` per particle, seeded in a ball
    of radius ``r`` round it and kept within its ellipsoid of radius ``r``."""

    def __init__(self, core, first: int, count: int, k: int, r: float, seed: int = 0):
        self.core, self.first, self.n, self.k, self.r = core, int(first), int(count), int(k), float(r)
        dev = core.dev
        self.kern = Kernels.get(core.rp, "mpm_grains.slang", ENTRIES)
        m = max(self.n * self.k, 1)
        self.x_prev = buffer(dev, 12 * max(self.n, 1))
        self.g = buffer(dev, 12 * m)
        self.shade = buffer(dev, 4 * m)
        self.args = buffer(dev, 80)
        self.seed = int(seed)
        self._run(("grain_seed", "grain_keep"), 0.0)

    def _addr(self, name: str, width: int) -> int:
        return self.core.bufs[name].device_address + 4 * width * self.first

    def _run(self, kernels, dt: float) -> None:
        raw = struct.pack("<6Q 2i 2f I i", self.x_prev.device_address, self._addr("x", 3), self._addr("C", 9),
                          self._addr("F", 9), self.g.device_address, self.shade.device_address, self.n, self.k,
                          float(dt), self.r, self.seed & 0xFFFFFFFF, 0)
        self.args.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())
        rec = self.core.rp.record()
        for name in kernels:
            count = self.n if name == "grain_keep" else self.n * self.k
            for off in range(0, max(count, 1), CHUNK):
                rec.dispatch(self.kern[name], min(CHUNK, count - off), struct.pack("<Q2i", self.args.device_address,
                                                                                    off, 0))
        rec.end()
        rec.submit()
        rec.free()

    def update(self, dt: float) -> None:
        """Carry the grains over the last ``dt`` seconds of the particles' motion."""
        if self.n:
            self._run(("grain_update", "grain_keep"), dt)

    def read(self, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Every ``step``-th grain's position (m, 3) and shade (m,)."""
        m = self.n * self.k
        pos = self.g.to_numpy().view(np.float32)[:3 * m].reshape(m, 3)[::step].copy()
        shade = self.shade.to_numpy().view(np.float32)[:m][::step].copy()
        return pos, shade
