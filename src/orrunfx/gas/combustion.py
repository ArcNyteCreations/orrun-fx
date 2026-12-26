# SPDX-License-Identifier: GPL-3.0-or-later
"""Combustion: fuel burns where it is hot enough, releasing heat, flame, soot and expansion.

Per voxel and step, with T the temperature above ambient [K]:

* burning starts at ``ignition`` and reaches full rate ``ignition_range`` kelvin above it;
* ``burn = fuel * (1 - exp(-burn_rate * ramp * dt))`` (exact for a first-order reaction, so no step size
  can burn more fuel than there is);
* the temperature rises by ``heat`` kelvin per unit fuel burned, up to ``max_temperature``;
* soot (density) grows by ``soot`` per unit burned, flame by ``flame`` per unit burned (flame then fades
  with its own lifetime: the visible fire);
* the gas expands at ``expansion * burn / dt`` [1/s]: the pressure solve pushes the surroundings away, which
  is what makes fireballs billow and explosions blast.

``gas.vk.VkCombustion`` runs it (gas_combust in gas.slang). Turbulence (``gas.vk.VkTurbulence``) adds moving
divergence-free swirl where it is hot, the flicker and break-up real flames have below the grid's own resolution.
"""

from __future__ import annotations

import math


def flame_decay(lifetime: float) -> float:
    """Decay rate [1/s] of the flame channel for a visible flame ``lifetime`` [s]."""
    return 1.0 / max(lifetime, 1e-3) if math.isfinite(lifetime) else 0.0
