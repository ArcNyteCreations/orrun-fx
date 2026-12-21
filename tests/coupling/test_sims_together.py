# SPDX-License-Identifier: GPL-3.0-or-later
"""Sims in one scene act on each other with no wiring (docs/COUPLING_SIMS.md), and scenes saved before they did keep
their old results."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("slangpy")

SCENES = Path(__file__).parent.parent / "data" / "scenes"


@pytest.fixture
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def load(together: bool):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.load_scene(str(SCENES / "format20-sand-and-water.orrun"))
    assert e.scene.settings.sims_together is False  # an older file: as saved
    e.scene.settings.sims_together = together
    return e


def state(e):
    s = e.sim.solvers
    return [s["mpm"].c.read("x"), s["mpm"].c.read("v"), s["liquid"].c.read("x"), s["liquid"].c.read("v")]


def test_sand_and_water_meet_only_in_new_scenes(vulkan):
    old, new = load(False), load(True)
    for e in (old, new):
        e.step(6)
    assert old.sim.solvers["liquid"].mixture is None
    exchange, _ = new.sim.solvers["liquid"].mixture
    assert exchange.active and exchange.exchanged > 0.0
    sand, wet = (e.sim.solvers["mpm"].c for e in (old, new))
    # the water slows the falling sand (2.45 m/s without it) and holds it up
    assert sand.read("v")[:, 2].mean() < -2.0 < -1.2 < wet.read("v")[:, 2].mean()
    assert wet.read("x")[:, 2].mean() > sand.read("x")[:, 2].mean() + 0.05


def test_a_resumed_run_equals_a_straight_one(vulkan):
    from orrunfx.core import checkpoint

    a = load(True)
    a.step(7)
    saved = checkpoint.snapshot(a.sim)
    a.step(3)
    b = load(True)
    b.build()
    checkpoint.restore(b.sim, *saved)
    b.step(3)
    for x, y in zip(state(a), state(b), strict=True):
        assert np.array_equal(x, y)
