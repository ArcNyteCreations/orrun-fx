# SPDX-License-Identifier: GPL-3.0-or-later
"""A machine with no working Vulkan driver: the sims that need one say what to do, instead of running some other way."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import GasDomain, RigidBox, Scene
from orrunfx.simkit import device


@pytest.fixture
def no_driver(monkeypatch):
    def none(*a, **k):
        raise RuntimeError("no Vulkan device for the sims")

    monkeypatch.setattr(device, "sim_device", none)


@pytest.mark.parametrize(("thing", "what"), [
    (RigidBox("crate", position=(0, 0, 1), half_extents=(0.1, 0.1, 0.1)), "Rigid bodies and breakables"),
    (GasDomain("air", lo=(0, 0, 0), hi=(1, 1, 1)), "Smoke and fire")], ids=["rigid", "smoke"])
def test_a_scene_says_it_needs_a_driver(no_driver, thing, what):
    sc = Scene()
    sc.add(thing)
    with pytest.raises(RuntimeError, match=f"{what} need a Vulkan graphics driver.*Update the graphics driver"):
        Simulation(sc)


def test_hair_says_it_needs_a_driver(no_driver):
    from orrunfx.hair import Strands
    from orrunfx.hair.solver import FibreParams, FibreSolver

    n = 4
    line = np.stack([np.zeros(n), np.zeros(n), -np.linspace(0, 0.05, n)], 1).astype(np.float32)
    st = Strands(line, np.array([n], np.int32), np.full(n, 4e-5, np.float32), np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                 np.array(["hair"], object), np.full((1, 3), -1, np.int64), np.zeros((1, 3), np.float32), np.arange(1))
    with pytest.raises(RuntimeError, match="Simulated hair and fur need a Vulkan graphics driver"):
        FibreSolver(st, FibreParams())
