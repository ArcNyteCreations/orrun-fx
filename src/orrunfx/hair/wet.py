# SPDX-License-Identifier: GPL-3.0-or-later
"""Wet hair (docs/HAIR.md, H7d): fibres in a liquid get wet, are carried and buoyed by it, come out heavy and
clumped, and let go again as they dry.

Read only on the liquid side (``coupling.liquid.LiquidField``: the particle solver's positions, velocities and
neighbour grid). Per fibre point and substep:

- *Immersion* phi, the liquid's SPH density there over its rest density (0 dry air .. 1 under water), and the
  liquid's velocity there (the same kernel's weighted mean).
- *Drag and buoyancy* under water: the thin-cylinder drag of hair/solver.py's air with water's density and
  viscosity (White's Cd = 1 + 10 Re^-2/3, implicit), and Archimedes' lift rho_w / rho_f of gravity, both times phi.
- *Wetness* w: soaks to 1 within ``WET_TIME`` under water and dries linearly over ``dry_time`` in air. Wet hair
  carries water: its mass grows by ``HOLD`` times its own at w = 1 (hair holds about its own weight of water
  between its fibres), so it hangs heavier with the same stiffness.
- *Clumping* (in air only: under water there is no meniscus, so hair floats loose): water bridges between wet neighbours pull them together (capillary force per unit length 2 gamma
  w, tens of thousands of g on a hair: far stronger than bending, so the pull is a fast relaxation toward the
  wet neighbours' centre rather than a force). A guide stands for a wisp, so "neighbours" are other guides within
  ``reach`` (1.5 times the typical root spacing). The pull moves positions only; the next substep's velocity
  comes from the solve, so clumping never adds energy.
"""

from __future__ import annotations

import numpy as np

WATER_DENSITY = 1000.0
WATER_VISCOSITY = 1.0e-6  # m^2/s
WET_TIME = 0.05  # s to soak through under water
HOLD = 1.0  # water carried at w = 1, times the fibre's own mass
CLUMP_TIME = 0.005  # s, how fast wet neighbours close up (capillary pull beats bending and hold)
WET_LIMIT = 0.02  # below this wetness a point neither clumps nor is clumped


class Wet:
    """Per point wetness of one ``FibreSolver`` and the water it carries."""

    def __init__(self, solver, density: np.ndarray, roots: np.ndarray, dry_time: float = 1200.0):
        S, n = solver.S, solver.n
        self.dry_time = float(dry_time)
        self.wet = solver._zeros(S * n, 1)
        self.phi = solver._zeros(S * n, 1)
        self._rho_f = solver._arr(np.broadcast_to(np.asarray(density, np.float64)[:, None], (S, n)).ravel(), 1)
        self._m0 = solver.mass.numpy().copy()
        self._applied = None
        if S > 1:
            from scipy.spatial import cKDTree

            dd = cKDTree(roots).query(roots, k=2, workers=1)[0][:, 1]
            spacing = float(np.median(dd))
        else:
            spacing = 0.0
        self.reach = max(1.5 * spacing, 4.0 * float(solver.radius.numpy().max(initial=0.0)), 1e-4)

    def wetness(self, S: int, n: int) -> np.ndarray:
        return self.wet.numpy().reshape(S, n).astype(np.float64)

    def carry(self, solver) -> None:
        """Wet points carry water: the mass grows by HOLD times the dry mass at full wetness (per frame)."""
        w = self.wet.numpy().copy()  # Warp gives a view on the CPU: kept as it is, it would never differ from itself
        if self._applied is not None and np.abs(w - self._applied).max(initial=0.0) < 0.01:
            return
        self._applied = w
        solver.mass.assign((self._m0 * (1.0 + HOLD * w)).astype(np.float32))

    def dry(self) -> bool:
        return float(self.wet.numpy().max(initial=0.0)) < WET_LIMIT
