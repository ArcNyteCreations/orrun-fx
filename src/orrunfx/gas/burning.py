# SPDX-License-Identifier: GPL-3.0-or-later
"""Burning solids: wood pieces that catch from hot gas, char inwards and feed the fire (docs/FIELD_MODELING.md, F3c-3).

A solid that can burn (``BoxColliders.burn``: char rate, ignition temperature, heat per volume charred,
depth to burn through) watches the gas in the layer of voxels round its surface. Once that gas is as hot as
its ignition temperature it is alight, until its char front has eaten through to its middle:

* its char front moves in at the material's charring rate (wood: EN 1995-1-2, 0.5 to 0.65 mm/min);
* the wood it chars leaves as burnable gas through its surface: fuel enters the surface voxels at the
  rate that, burned, gives the heat ``rho * H_c * char_rate`` per square metre of surface, in the gas
  solver's units (one unit of fuel heats its voxel of air by ``heat`` K);
* the glowing char keeps the surface voxels at ember heat, so its gases light there (a pilot flame).

The combustion reaction then burns that fuel like any other: flame, soot, heat and swelling, and the heat
lights the neighbouring pieces. Pieces are rigid bodies (their solver hands its colliders over), so a
burning plank that breaks keeps burning where its pieces fly. ``gas.vk.VkBurning`` does it.
"""

from __future__ import annotations

AIR_HEAT_CAPACITY = 1.2 * 1005.0  # J / (m^3 K): air at ambient, rho * c_p
EMBER = 950.0  # K: glowing char under a flame (about 680 C)
