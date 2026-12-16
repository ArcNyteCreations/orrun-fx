# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM material as a brick store (unified/bricks.py): its surface rendered directly, like any field object, with
no mesh in between (docs/MPM.md, "Surfaces").

The distance is Zhu and Bridson's particle surface, sampled on the sims' GPU (``shaders/mpm_surface.slang``,
neighbours through simkit's hash grid) wherever ``BrickStore.from_distance`` asks for it, so the store is built by
the same code, with the same level and keep rules, as every other store. Every frame of one solver uses the same
grid (origin and levels fixed by the domain), so stores of successive frames line up brick for brick.
"""

from __future__ import annotations

import math
import struct

import numpy as np

from ..simkit.prims import HashGrid, Kernels, buffer
from .core import CHUNK

KERNEL_RADIUS = 2.0  # spacings
PARTICLE_RADIUS = 0.6  # spacings: the surface sits this far out from the outer particles' centres
LIPSCHITZ = 1.5
FAR = 8.0  # spacings out to which the nearest particle is looked for (past R)  # the particle distance is not exactly 1-Lipschitz: tracers step this much shorter


class ParticleSurface:
    """Surfaces of one MpmCore's particles. ``cell``: the store's finest cell (default half a particle spacing)."""

    def __init__(self, core, domain_lo, domain_hi, spacing: float, cell: float | None = None):
        from ..unified.bricks import BAND, BRICK

        self.core = core
        self.spacing = float(spacing)
        self.cell = float(cell) if cell else 0.5 * self.spacing
        self.R = KERNEL_RADIUS * self.spacing
        self.r = PARTICLE_RADIUS * self.spacing
        self.rho0 = 4.0 * math.pi * self.R ** 3 * 16.0 / 315.0 / self.spacing ** 3
        lo, hi = np.asarray(domain_lo, np.float64), np.asarray(domain_hi, np.float64)
        ext = float((hi - lo).max())
        self.levels = max(1, int(math.ceil(math.log2(max(ext / (BRICK * self.cell), 1.0)))))
        ctop = self.cell * (1 << (self.levels - 1))
        self.origin = lo - (BAND + 1) * ctop - BRICK * ctop
        self.bounds = (lo, hi)
        self.deep = 2.0 * BAND * self.cell
        self.far = FAR * self.spacing
        dims = np.clip(np.ceil((hi - lo) / self.R).astype(int) + 2, 1, 128)
        self.grid = HashGrid(core.rp, *[int(d) for d in dims], max(core.n, 1))
        self.k = Kernels.get(core.rp, "mpm_surface.slang", ("surf_eval",))
        self.args = buffer(core.dev, 64)
        self._pts = None
        self._out = None
        self.evaluated = 0

    def _ensure(self, m: int) -> None:
        if self._pts is None or self._pts.size < 12 * m:
            cap = max(m, 1 << 16)
            self._pts = buffer(self.core.dev, 12 * cap)
            self._out = buffer(self.core.dev, 4 * cap)

    def distance(self, p: np.ndarray) -> np.ndarray:
        """phi at points (m, 3) [m] (the grid must have been built for the current particles)."""
        p = np.ascontiguousarray(p, np.float32).reshape(-1, 3)
        m = len(p)
        if not m:
            return np.zeros(0)
        self._ensure(m)
        pts, out = self._pts, self._out
        assert pts is not None and out is not None  # sized by _ensure
        pts.copy_from_numpy(p.view(np.uint8).ravel())
        raw = struct.pack("<4Q i 5f", self.core.bufs["x"].device_address, self.grid.info.device_address,
                          pts.device_address, out.device_address, m, self.R, self.r, self.rho0,
                          self.deep, self.far)
        self.args.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())
        rec = self.core.rp.record()
        for off in range(0, m, CHUNK):
            rec.dispatch(self.k["surf_eval"], min(CHUNK, m - off), struct.pack("<Q2i", self.args.device_address, off, 0))
        rec.end()
        rec.submit()
        rec.free()
        self.evaluated += m
        return out.to_numpy().view(np.float32)[:m].astype(np.float64)

    def build_grid(self) -> None:
        rec = self.core.rp.record()
        self.grid.record_build(rec, self.core.bufs["x"], max(self.core.n, 1), self.R)
        rec.end()
        rec.submit()
        rec.free()

    def store(self, name: str = "", x: np.ndarray | None = None):
        """The particles' surface now, as a sparse brick store (None when there are no particles)."""
        from ..unified.bricks import BrickStore

        if self.core.n == 0:
            return None
        x = self.core.read("x") if x is None else x
        lo = np.maximum(x.min(0) - 2 * self.R, self.bounds[0])
        hi = np.minimum(x.max(0) + 2 * self.R, self.bounds[1])
        self.build_grid()
        return BrickStore.from_distance(self.distance, (lo, hi), self.cell, levels=self.levels,
                                        lipschitz=LIPSCHITZ, origin=self.origin, dense_top=False, name=name,
                                        edges=None)
