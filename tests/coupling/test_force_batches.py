# SPDX-License-Identifier: GPL-3.0-or-later
"""Reaction forces from several solvers, summed for the bodies that feel them."""

import numpy as np

from orrunfx.coupling.coupler import Coupler, CouplingRule, sum_batches
from orrunfx.coupling.interfaces import ForceBatch


def test_the_coupler_gives_a_body_the_sum_of_what_pushes_it():
    got = []

    class Src:
        name, substeps = "rigid", 2

        def colliders(self): ...

        def apply_forces(self, b):
            got.append(b)

    class Dst:
        substeps = 2

        def __init__(self, v):
            self.batch = ForceBatch(np.array([v], np.float32), np.array([v], np.float32))

        def set_colliders(self, s, c): ...

        def reaction_forces(self, s):
            return self.batch

    solvers = {"rigid": Src(), "liquid": Dst((1, 0, 0)), "cloth": Dst((0, 0, 3))}
    c = Coupler(solvers, [CouplingRule("rigid", "liquid"), CouplingRule("rigid", "cloth")])
    c.pull_forces()
    c.pull_forces()
    for b in got:  # the solvers' own numbers stay as they are, so a second push gives the same
        np.testing.assert_allclose(b.force, [[1, 0, 3]])


def test_a_shorter_batch_is_added_to_the_first_bodies():
    """Cloth knows only the first pieces of what broke again; the others still get all that water or air gives them."""
    def batch(n, v):
        a = np.tile(np.float32(v), (n, 1))
        return ForceBatch(a, a.copy())

    for batches in ([batch(1, (1, 0, 0)), batch(3, (0, 2, 0))], [batch(3, (0, 2, 0)), batch(1, (1, 0, 0))]):
        np.testing.assert_allclose(sum_batches(batches).force, [[1, 2, 0], [0, 2, 0], [0, 2, 0]])


def test_the_inertia_water_gives_a_body_survives_a_second_push():
    """Foam in water with the wind on it: only the water gives added mass, for the bodies it knows."""
    def batch(n, added=None):
        a = np.tile(np.float32([1, 0, 0]), (n, 1))
        return ForceBatch(a, a.copy(), np.array(added, np.float32) if added is not None else None)

    out = sum_batches([batch(3), batch(2, [4.0, 5.0]), batch(1, [1.0])])
    np.testing.assert_allclose(out.added_mass, [5, 5, 0])
    assert sum_batches([batch(3), batch(3)]).added_mass is None
