# SPDX-License-Identifier: GPL-3.0-or-later
"""A liquid other solvers can read (coupling rule mode "field"): the particle solver's positions, velocities and
neighbour grid, as Warp arrays on its device. Read only; the liquid does not feel the reader (hair gets wet in
it, the water is not pushed aside)."""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp


@dataclass
class LiquidField:
    grid: int  # wp.HashGrid id, built over ``x`` with cell size >= h at the liquid's last step
    x: wp.array  # particle positions (vec3)
    v: wp.array  # particle velocities (vec3)
    h: float  # smoothing radius (m)
    mass: float  # per particle (kg)
    density: float  # rest density (kg/m^3)
