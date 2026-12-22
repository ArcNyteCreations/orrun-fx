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


def test_many_substeps_in_one_submit_equal_single_ones(vulkan):
    """Batches, the recorded number of colours and one dispatch for a whole solve (rb_sweep) change what the GPU is sent,
    not what comes out."""
    from orrunfx.rigid.core import LATE, Part, Plane, RigidCore
    from orrunfx.rigid.hull import box

    def core():
        return RigidCore([Part(box((0.1, 0.1, 0.1)), [0.12 * (k % 2), 0.0, 0.12 + 0.21 * k]) for k in range(6)], [Plane()])

    a, b, c = core(), core(), core()
    assert c.sweeps
    for x in (a, b):
        x.sweeps = False
    for _ in range(3):
        a.step(1 / 576, 17)
        a.fit_colours()
        c.step(1 / 576, 17)
        for _ in range(17):
            b.step(1 / 576)
    assert a.colours < LATE == b.colours
    for name in ("x", "q", "v"):
        assert np.array_equal(a.read(name), b.read(name)), name
        assert np.array_equal(a.read(name), c.read(name)), name
