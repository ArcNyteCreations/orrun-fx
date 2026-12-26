# SPDX-License-Identifier: GPL-3.0-or-later
"""A liquid other solvers can read (coupling rule mode "field"): the water's positions and
velocities, on the sims' own device. Read only; the liquid does not feel the reader (hair gets wet in
it, the water is not pushed aside)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CoreLiquid:
    """The FLIP water (``flip.core.FlipCore``) for a reader on the sims' own device: it reads the core's buffers in
    place. Each particle stands for an eighth of a cell; ``h`` is a cell, so it sees about 34 of them under water."""

    core: object
    h: float
    mass: float
    density: float
