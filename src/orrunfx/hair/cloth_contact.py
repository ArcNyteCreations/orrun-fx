# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth over hair (docs/HAIR.md, H7c): fibres stay on their side of a garment and slide under it.

The cloth solver hands over its garments and straps as one mesh at each handover (``surface()``: points,
velocities, triangles, thickness). Between handovers the mesh moves on with those velocities, so a hood pulled
down in one handover sweeps the hair in every hair substep. After each fibre substep every free point is checked
against a tree (BVH) of the mesh: a point closer than half the cloth's thickness plus its own radius is put back
on the side of the cloth it started the substep on (the cloth is open and two-sided, so "inside" is only where
it came from), and its velocity takes the cloth's along the normal and loses ``friction`` of the rest.

Two-way (H7c-2, coupling rule cloth <-> hair "lagged"): every push also records the momentum the fibre lost
against the cloth, spread on the triangle's corners, and ``forces()`` hands its mean over the handover back to the
cloth, which adds it as an outside force until the next handover. So a hood rests on the hair instead of pressing
through it to the scalp. Only the VBD cloth takes it; ZOZO stays one way (a second pass against the hair's volume
is the plan there).
"""

from __future__ import annotations

import numpy as np

GAP = 0.3e-3  # m kept between a fibre and the cloth, on top of both their thicknesses
FRICTION = 0.3  # fibre against cloth (and the cloth against the hair's volume, two way)


class ClothBase:
    """A cloth mesh fibres collide with, moved on between handovers by its velocities."""

    def set_surface(self, points, velocities, triangles, thickness) -> None:
        raise NotImplementedError

    def forces(self) -> np.ndarray | None:
        """The mean force (N) the fibres pressed on each cloth point since the last handover, indexed like the
        points given to ``set_surface`` (two-way: handed to the cloth, which feels it one handover late)."""
        raise NotImplementedError

    @property
    def hits(self) -> int:
        """Fibre point pushes since the last handover (for stats and tests; reads back from the device)."""
        raise NotImplementedError


def ClothContact(friction: float = FRICTION) -> ClothBase:  # noqa: N802
    """The cloth contact of a ``FibreSolver``."""
    from .solver_slang import SlangClothContact

    return SlangClothContact(friction)
