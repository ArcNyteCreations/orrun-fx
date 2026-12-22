# SPDX-License-Identifier: GPL-3.0-or-later
"""A checkpoint written while a body stood frozen off screen (core/activity.py) lets it go again after a resume."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


def test_a_body_frozen_at_the_checkpoint_falls_on_after_a_resume():
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import RigidBox, Scene, Settings

    def sim():
        s = Scene(settings=Settings(device="cpu"))
        s.rigid_boxes.append(RigidBox("crate", (0.0, 0.0, 5.0), (0.1, 0.1, 0.1)))
        out = Simulation(s)
        if type(out.solvers["rigid"]).__name__ != "SlangRigidSolver":
            pytest.skip("no Vulkan device for the Slang rigid solver")
        return out

    a = sim()
    a.step(4)
    r = a.solvers["rigid"]
    r.regions()
    r.set_relevance(np.zeros(1))
    v = r._frozen_qd.copy()
    a.step(2)
    z = r.body_transforms()[0, 2]
    b = sim()
    checkpoint.restore(b, *checkpoint.snapshot(a))
    r = b.solvers["rigid"]
    assert r.frozen_mask().all() and np.array_equal(r._frozen_qd, v)
    r.regions()
    r.set_relevance(np.ones(1))
    b.step(2)
    assert r.body_transforms()[0, 2] < z - 0.1  # at the speed it had, not from rest
