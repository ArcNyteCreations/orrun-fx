# SPDX-License-Identifier: GPL-3.0-or-later
"""Hot liquid that cools and hardens (docs/LIQUID.md "Liquids that harden"): heat on a ``FlipCore``'s particles.

Each particle carries its enthalpy, so the latent heat holds it at the melting point while it sets (the enthalpy method,
Voller and Prakash 1987). Particles trade heat through the cells they share, by their temperatures, so none
is lost or made and a front between solid and liquid stays as sharp as the particles. It leaves by contact with walls and
moulds, and from the free surface to the air by convection and radiation.

Half its latent heat gone, a particle is set. It stays where it is once it is slow, and cells it fills are walls for what
still flows. Before that the liquid thickens with its solid share (Krieger and Dougherty 1959, no flow left at one half).
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np

ENTRIES = ("fl_heat_p2g", "fl_heat_cells", "fl_heat_area", "fl_heat_zero", "fl_heat_g2p", "fl_heat_save", "fl_heat_load")
HACC, HF = 5, 6  # flip.slang: int64 and floats per cell
SET = 0.5  # the share of its latent heat a particle has left when it sets
NOT_SET = -1.0


class Heat:
    """Joins ``core`` to the heat of ``material`` (a structural material that melts), all of it ``start`` kelvin at first.
    ``ambient`` [K], ``convection`` and ``contact`` [W/(m^2 K)] and ``emissivity`` say how it leaves."""

    def __init__(self, core, material, start: float, ambient: float = 293.15, convection: float = 10.0, emissivity: float = 0.3,
                 contact: float = 2000.0):
        from ..simkit.prims import Kernels, buffer

        m = material
        if m.melting_point <= 0 or m.specific_heat <= 0 or m.latent_heat <= 0 or m.conductivity <= 0:
            raise ValueError(f"{m.name} has no melting point or heat values: it cannot pour and harden")
        self.core, self.material = core, m
        self.c_solid, self.c_liquid = m.specific_heat, m.liquid_specific_heat or m.specific_heat
        self.k_solid, self.k_liquid = m.conductivity, m.liquid_conductivity or m.conductivity
        self.ambient, self.convection, self.emissivity, self.contact = (
            float(ambient), float(convection), float(emissivity), float(contact))
        self.start = self.enthalpy(float(start))
        self.time = 0.0
        self.ckpt = np.zeros((core.n, 2), np.float32)
        self.k = Kernels.get(core.rp, "flip.slang", ENTRIES)
        self._buffer = buffer
        self._now = SimpleNamespace(b={}, n=0, cap=0)  # made again, so not checkpointed
        core.bufs["heat_info"] = buffer(core.dev, 160)
        core.heat = self
        self.fit()
        self.reset()
        core._drop_recordings()
        core._write_info()

    def enthalpy(self, kelvin: float) -> float:
        """J/kg, 0 for the solid at its melting point."""
        d = kelvin - self.material.melting_point
        return self.material.latent_heat + self.c_liquid * d if d >= 0 else self.c_solid * d

    def reset(self) -> None:
        self.time = 0.0
        self._put(self._fresh(self.core.n))

    def _fresh(self, n: int) -> np.ndarray:
        return np.tile(np.array([self.start, NOT_SET], np.float32), (max(n, 1), 1))

    def _put(self, state: np.ndarray) -> None:
        self._now.b["p"].copy_from_numpy(np.ascontiguousarray(state, np.float32).view(np.uint8).ravel())

    def state(self) -> np.ndarray:
        """(n, 2): each particle's enthalpy [J/kg], and when it set [s] or -1."""
        from ..simkit.readback import fetch

        return fetch(self.core.dev, self._now.b["p"]).view(np.float32)[: 2 * self.core.n].reshape(-1, 2).copy()

    def temperatures(self) -> np.ndarray:
        e, m = self.state()[:, 0].astype(np.float64), self.material
        return m.melting_point + np.where(e < 0, e / self.c_solid, np.maximum(e - m.latent_heat, 0.0) / self.c_liquid)

    def set_times(self) -> np.ndarray:
        """When each particle set [s] (inf: it has not)."""
        t = self.state()[:, 1].astype(np.float64)
        return np.where(t < 0, np.inf, t)

    # -- buffers ----------------------------------------------------------------------------------------------------
    def fit(self) -> None:
        """Buffers at the core's sizes; new particles come in as hot as the liquid started."""
        c, now = self.core, self._now
        if c.n != now.n or "p" not in now.b:
            old = self.state()[: now.n] if now.n and "p" in now.b and now.n < c.n else None
            for name in ("p", "saved"):
                now.b[name] = self._buffer(c.dev, 8 * max(c.n, 1))
            fresh = self._fresh(c.n)
            if old is not None:
                fresh[: len(old)] = old
            self._put(fresh)
            now.n = c.n
        if c.cap != now.cap:
            now.cap = c.cap
            now.b["acc"] = self._buffer(c.dev, 8 * HACC * 64 * max(c.cap, 1))
            now.b["f"] = self._buffer(c.dev, 4 * HF * 64 * max(c.cap, 1))
        self.write()

    def write(self) -> None:
        c, m, b = self.core, self.material, self._now.b
        raw = struct.pack("<4Q14f", *[c._addr(b.get(k)) for k in ("p", "saved", "acc", "f")], m.melting_point, m.latent_heat,
                          self.c_solid, self.c_liquid, self.k_solid, self.k_liquid, self.ambient, self.convection, self.emissivity,
                          self.contact, SET * m.latent_heat, self.start, self.time, 0.25 * math.sqrt(9.81 * c.dx))
        c.bufs["heat_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    # -- the substep ------------------------------------------------------------------------------------------------
    def passes(self, h: float) -> int:
        """Rounds of trading that keep it stable in ``h`` seconds: none gives over half its difference in one."""
        c = self.core
        a = max(self.k_solid, self.k_liquid) / min(self.c_solid, self.c_liquid) / c.density
        return max(1, math.ceil(h * 4.0 * a / c.dx**2 / 0.5))

    def _go(self, rec, kernel: str, h: float) -> None:
        from .core import CHUNK

        n = max(self.core.n, 1)
        for off in range(0, n, CHUNK):
            rec.dispatch(self.k[kernel], min(CHUNK, n - off), self.core._push(h, off), barrier=off + CHUNK >= n)

    def record_in(self, rec, h: float) -> None:
        self._go(rec, "fl_heat_p2g", h)

    def record_flow(self, rec, h: float) -> None:
        """After the faces know the walls: heat moves, and particles set or melt."""
        n = self.passes(h)
        for i in range(n):
            if i:
                self._cells(rec, "fl_heat_zero", h, 0)
                self._go(rec, "fl_heat_p2g", h)
            self._cells(rec, "fl_heat_cells", h, min(i, 1))
            if i == 0:
                self._cells(rec, "fl_heat_area", h, 0)
            self._go(rec, "fl_heat_g2p", h / n)

    def _cells(self, rec, kernel: str, h: float, off: int) -> None:
        from .core import C_GRID

        rec.dispatch_indirect(self.k[kernel], self.core.bufs["counts"], 4 * C_GRID, self.core._push(h, off))

    def record_save(self, rec) -> None:
        self._go(rec, "fl_heat_save", 0.0)

    def record_load(self, rec) -> None:
        self._go(rec, "fl_heat_load", 0.0)

    # -- checkpoints ------------------------------------------------------------------------------------------------
    def before_checkpoint(self) -> None:
        self.ckpt = self.state()

    def after_restore(self) -> None:
        self._now.n = self._now.cap = 0
        self._now.b.pop("p", None)
        self.fit()
        if len(self.ckpt):
            self._put(self.ckpt)
