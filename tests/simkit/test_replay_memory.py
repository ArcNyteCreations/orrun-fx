# SPDX-License-Identifier: GPL-3.0-or-later
"""A sim that is thrown away gives its GPU memory back (an edited scene is built again, many times in a session)."""

import gc
import weakref

import pytest

pytest.importorskip("slangpy")


@pytest.mark.parametrize("what", ["rigid", "liquid"])
def test_a_dropped_sim_frees_its_replay(vulkan, what):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.set_tank([0, 0, 0], [0.8, 0.4, 0.8])
    if what == "rigid":
        e.create_object("rigid_box", "crate", position=[0.4, 0.2, 0.3], half_extents=[0.05, 0.05, 0.05])
    else:
        e.create_object("liquid_body", "water", lo=[0, 0, 0], hi=[0.4, 0.4, 0.2], cell=0.1)
    e.step(1)
    core = weakref.ref(e.sim.solvers[what].core)
    rp = weakref.ref(core().rp)
    assert rp().modules
    del e
    gc.collect()
    assert core() is None and rp() is None
