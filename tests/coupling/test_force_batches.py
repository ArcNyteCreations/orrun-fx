# SPDX-License-Identifier: GPL-3.0-or-later
"""Reaction forces from several solvers, summed for the bodies that feel them."""

import numpy as np
import warp as wp

from orrunfx.coupling.coupler import Coupler, CouplingRule, sum_batches
from orrunfx.coupling.interfaces import ForceBatch


def test_sum_batches_writes_into_given_buffers():
    def batch(v):
        a = wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a))

    out = batch((0, 0, 0))
    got = sum_batches([batch((1, 0, 0)), batch((0, 2, 0))], out)
    assert got is out
    np.testing.assert_allclose(out.force.numpy(), [[1, 2, 0]])


def test_coupler_reuses_its_sum_buffers():
    def batch(v):
        a = wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a))

    got = []

    class Src:
        name, substeps = "rigid", 2

        def colliders(self): ...

        def apply_forces(self, b):
            got.append(b)

    class Dst:
        substeps = 2

        def __init__(self, v):
            self.v = v

        def set_colliders(self, s, c): ...

        def reaction_forces(self, s):
            return batch(self.v)

    solvers = {"rigid": Src(), "liquid": Dst((1, 0, 0)), "cloth": Dst((0, 0, 3))}
    c = Coupler(solvers, [CouplingRule("rigid", "liquid"), CouplingRule("rigid", "cloth")])
    c.pull_forces()
    c.pull_forces()
    assert got[0] is got[1]
    np.testing.assert_allclose(got[1].force.numpy(), [[1, 0, 3]])


def test_a_shorter_batch_is_added_to_the_first_bodies():
    """Cloth knows only the first pieces of what broke again; the others still get all that water or air gives them."""
    def batch(n, v):
        a = wp.full(n, wp.vec3(*v), dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a))

    for batches in ([batch(1, (1, 0, 0)), batch(3, (0, 2, 0))], [batch(3, (0, 2, 0)), batch(1, (1, 0, 0))]):
        np.testing.assert_allclose(sum_batches(batches).force.numpy(), [[1, 2, 0], [0, 2, 0], [0, 2, 0]])


def test_the_inertia_water_gives_a_body_survives_a_second_push():
    """Foam in water with the wind on it: only the water gives added mass, for the bodies it knows."""
    def batch(n, added=None):
        a = wp.full(n, wp.vec3(1, 0, 0), dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a), wp.array(added, dtype=float, device="cpu") if added is not None else None)

    out = sum_batches([batch(3), batch(2, [4.0, 5.0]), batch(1, [1.0])])
    np.testing.assert_allclose(out.added_mass.numpy(), [5, 5, 0])
    assert sum_batches([batch(3), batch(3)], out).added_mass is None  # nothing of an earlier step stays
