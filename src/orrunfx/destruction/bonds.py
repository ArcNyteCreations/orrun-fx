# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakable constraints between rigid pieces as plain data: ``rigid/bonds.py`` builds them into device arrays and
``simkit/shaders/rigid.slang`` solves them. Every one ties a point on body ``a`` to a point on body ``b`` (-1: the world).

* ``glue`` (also weld, bolt, nail): locks position and rotation.
* ``hinge``: locks position and the two directions across its axis; free about the axis.
* ``ball``: locks position only.
* ``spring``: position held by a spring of ``stiffness`` N/m, rotation free.
* ``slider`` and ``piston``: free along the axis; a piston may turn about it too."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KIND_GLUE, KIND_HINGE, KIND_BALL, KIND_SPRING, KIND_SLIDER, KIND_PISTON = 0, 1, 2, 3, 4, 5
KINDS = {"glue": KIND_GLUE, "weld": KIND_GLUE, "bolt": KIND_GLUE, "nail": KIND_GLUE, "fixed": KIND_GLUE,
         "hinge": KIND_HINGE, "ball": KIND_BALL, "spring": KIND_SPRING, "slider": KIND_SLIDER, "piston": KIND_PISTON}
UNBREAKABLE = 1.0e30


@dataclass
class Bond:
    """One constraint, in world coordinates at rest (built into device arrays by rigid/bonds.py)."""

    a: int
    b: int  # -1: the world
    point: np.ndarray  # world anchor at rest
    normal: np.ndarray  # unit, from a towards b (for tension and shear); any unit vector for joints
    tension: float = UNBREAKABLE  # N: pulled apart along the normal
    compression: float = UNBREAKABLE  # N: crushed along the normal
    shear: float = UNBREAKABLE  # N: slid across the normal
    torque: float = UNBREAKABLE  # N m: bent or twisted
    kind: int = KIND_GLUE
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # hinge axis (world, at rest)
    stiffness: float = 0.0  # N/m; 0 = rigid
    group: str = ""  # the object or network it belongs to (reports)
    # glue: the bond's real stiffness (E A / L). Bonds of one group are softened together just enough to
    # converge, so loads still split between them in proportion to their real stiffness (a big facet
    # carries more than a sliver; with rigid bonds the split would follow the solve order instead).
    material_stiffness: float = 0.0
    area: float = 0.0  # bonded area [m^2]: sets the bending stiffness, k * area / 6 (0: rigid in rotation)
    # a bond that yields (Slang rigid solver): past its strength it stretches and bends for good, holding on, until the
    # way it has gone, plus ``lever`` times the angle, reaches ``give`` [m]. 0: it breaks at its strength
    give: float = 0.0
    lever: float = 0.0  # m
    # hinge (about ``axis``, rad) and slider or piston (along it, m), of a seen from b, 0 where they start: how far it goes,
    # and a motor's (speed [per s], most force [N or N m]); speed 0 is a brake. Slang rigid solver
    limits: tuple[float, float] | None = None
    motor: tuple[float, float] | None = None
    damping: float = 0.0  # N s/m, springs
    softens: bool = False  # its strength falls to nothing on the way (a tearing crack); else it stays (a steel bar)


FAILURES = {1: "tension", 2: "compression", 3: "shear", 4: "torque", 5: "cue"}
STIFFNESS_CAP = 30.0  # bonds may be this many times stiffer than their bodies' mass over dt^2


def solver_stiffness(bonds: list[Bond], inv_mass: np.ndarray, dt: float) -> np.ndarray:
    """Stiffness each bond is solved with [N/m]: its own ``stiffness`` if set, else its material
    stiffness, scaled down per group (and capped per bond) so that bonds stay within STIFFNESS_CAP times
    their bodies' mass over dt^2."""
    k = np.array([bd.stiffness if bd.stiffness > 0 else bd.material_stiffness for bd in bonds], dtype=float)
    groups: dict[str, list[int]] = {}
    for i, bd in enumerate(bonds):
        if bd.stiffness <= 0 and bd.material_stiffness > 0:
            groups.setdefault(bd.group, []).append(i)
    for idx in groups.values():
        cap = []
        for i in idx:
            bd = bonds[i]
            w = (inv_mass[bd.a] if bd.a >= 0 else 0.0) + (inv_mass[bd.b] if bd.b >= 0 else 0.0)
            cap.append(STIFFNESS_CAP / (max(w, 1e-12) * dt * dt))
        cap = np.array(cap)
        # one scale for the group keeps its loads split by real stiffness; it is set by the typical bond, not
        # the smallest piece (a few tiny shards round an impact made a whole pane as soft as a spring), and
        # each bond is still held to its own cap
        scale = min(1.0, float(np.percentile(cap / k[idx], 25)))
        k[idx] = np.minimum(k[idx] * scale, cap)
    return k
