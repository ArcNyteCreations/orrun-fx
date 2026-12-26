# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakable glue: carries the real loads, holds a standing wall, breaks under impacts, and reports breaks."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, RigidBox, Scene

pytestmark = pytest.mark.usefixtures("vulkan")  # the rigid solver runs on the sims' Vulkan device


def _wall_scene(ram_speed=0.0, strength=1.0, glue=True, pieces=30):
    s = Scene()
    s.breakables.append(Breakable("wall", position=(0, 0, 0.5), half_extents=(0.6, 0.1, 0.5), material="concrete",
                                  pieces=pieces, impact=(0, -0.1, 0.6), strength=strength, glue=glue))
    s.rigid_boxes.append(RigidBox("ram", (0, -0.5, 0.6), (0.15, 0.15, 0.15), density=7800, velocity=(0, ram_speed, 0)))
    return s


def _broken(sim):
    return sim.stats()["rigid"]["breakables"]["wall"]["broken"]


def test_a_glued_wall_stands_still():
    sim = Simulation(_wall_scene())
    q0 = sim.solvers["rigid"].state_0.body_q.numpy()[1:, :3].copy()
    sim.step(24)
    q = sim.solvers["rigid"].state_0.body_q.numpy()[1:, :3]
    assert _broken(sim) == 0
    assert np.abs(q - q0).max() < 5e-3


def test_without_glue_the_wall_falls_apart():
    sim = Simulation(_wall_scene(glue=False))
    sim.step(24)
    st = sim.stats()["rigid"]["breakables"]["wall"]
    assert st["bonds"] == 0
    q = sim.solvers["rigid"].state_0.body_q.numpy()[1:]
    assert q[:, 2].max() < 0.95  # the top pieces dropped


@pytest.mark.slow
def test_harder_hits_break_more():
    broken = []
    for v in (3.0, 14.0):
        sim = Simulation(_wall_scene(ram_speed=v))
        sim.step(18)
        broken.append(_broken(sim))
    assert 0 < broken[0] < broken[1]
    weak = Simulation(_wall_scene(ram_speed=3.0, strength=0.05))
    weak.step(18)
    assert _broken(weak) > broken[0]


def test_break_events_come_in_time_order_with_their_failure():
    sim = Simulation(_wall_scene(ram_speed=14.0))
    sim.step(8)
    ev = sim.solvers["rigid"].glue.break_events()
    assert ev
    steps = [e[1] for e in ev]
    assert steps == sorted(steps)
    assert {e[2] for e in ev} <= {"tension", "compression", "shear", "torque"}
    sim.reset()
    assert sim.solvers["rigid"].glue.break_events() == []
    assert _broken(sim) == 0
