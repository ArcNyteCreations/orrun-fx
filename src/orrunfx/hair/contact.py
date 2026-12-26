# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair touching hair (hair H7a): volume and friction on a grid, between solver substeps.

Fibres are too many and too thin to collide pair by pair. Hair-on-hair contact is a crowd effect, so it is
done on a grid laid over the groom (the classic volumetric approach of Petrovic et al. 2005 and McAdams et al.
2009, used here as background; nothing is copied):

1. every point spreads its mass, momentum and hair volume onto the eight cells around it (trilinear);
2. **friction**: each point's velocity moves toward the grid's local velocity by ``friction`` (0..1). Fibres
   moving together stay together, so clumps keep together and a mane swings as a mass. Grid friction
   conserves momentum exactly: what one point loses, its neighbours gain;
3. **volume**: each point remembers how packed hair was around it in the groom. Where hair is now packed more
   than that, by more than ``squash`` (0.25 = a quarter denser), points are pushed down the gradient of the
   excess. Hair keeps its body and does not collapse into a sheet on the skin. Packing is measured against the
   groom, not as an absolute fill, because guides stand for many render hairs each.

The pass changes velocities only; the next substep's solve moves the points, so lengths, bending and body
contact stay exact.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ContactParams:
    friction: float = 0.0  # 0..1 per substep, toward the grid velocity (0 = off)
    volume: float = 0.0  # 1/s^2 push per unit of excess fill (0 = off)
    squash: float = 0.25  # how much denser than groomed hair may pack before it pushes back
    cell: float = 0.0  # m; 0 = four times the mean segment length

    @property
    def on(self) -> bool:
        return self.friction > 0.0 or self.volume > 0.0
