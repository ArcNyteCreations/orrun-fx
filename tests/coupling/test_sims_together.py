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


def test_a_shot_from_before_keeps_its_solvers(vulkan):
    """Format 21 (water, a crate and air, saved by the version before this one): the crate stays on Newton, the water
    is plain, and air and water pass through each other."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.load_scene(str(SCENES / "format21-water-crate-air.orrun"))
    st, water = e.scene.settings, e.scene.liquid_bodies[0]
    assert (st.sims_together, st.rigid_engine) == (False, "newton")
    assert (water.viscosity, water.tension, water.foam, water.ocean_wind) == (0, 0, 0, 0)
    e.step(2)
    assert type(e.sim.solvers["rigid"]).__name__ == "NewtonRigidSolver"
    assert e.sim.solvers["liquid"].foam is None and e.sim.solvers["liquid"].c.ocean is None
    assert not getattr(e.sim.solvers["gas"], "mixes", False)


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


def test_five_sims_in_one_scene_all_act_on_each_other(vulkan):
    """Gate S1: sand, water, smoke, a crate and a cloth sheet, nothing wired: 48 frames, and every pair that meets
    shows an exchange."""
    pytest.importorskip("newton")
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Strap

    e = Engine()
    e.set_tank([0, 0, 0], [0.8, 0.4, 0.8])
    e.create_object("liquid_body", "water", lo=[0, 0, 0], hi=[0.8, 0.4, 0.2], cell=0.05)
    e.create_object("mpm_body", "sand", lo=[0.1, 0.1, 0.3], hi=[0.2, 0.3, 0.38])
    e.create_object("rigid_box", "crate", position=[0.6, 0.2, 0.3], half_extents=[0.05, 0.05, 0.05], density=500.0)
    e.create_object("gas_domain", "air", lo=[0, 0, 0], hi=[0.8, 0.4, 0.8], voxel_size=0.05)
    e.create_object("gas_source", "smoke", center=[0.4, 0.2, 0.35], size=[0.06, 0.06, 0.06], velocity=[0, 0, -1.0])
    e.scene.straps.append(Strap("sheet", (0.32, 0.2, 0.3), (0.48, 0.2, 0.3), width=0.16, across=(0, 1, 0),
                                resolution=0.04, material="cotton"))  # fmt: skip
    seen: dict = {}
    for _ in range(12):
        e.step(4)
        for p in e.sim_report()["pairs"]:
            size = sum(p["last"].values())
            seen[p["source"], p["target"]] = max(seen.get((p["source"], p["target"]), 0.0), size)
    assert not e.sim.unstable_solvers()
    want = {("mpm", "liquid"), ("mpm", "gas"), ("liquid", "gas"), ("rigid", "liquid"), ("rigid", "gas"),
            ("rigid", "mpm"), ("cloth", "liquid"), ("cloth", "mpm"), ("gas", "cloth")}
    assert want <= set(seen), want - set(seen)
    met = {("mpm", "liquid"), ("mpm", "gas"), ("liquid", "gas"), ("rigid", "liquid"), ("rigid", "gas")}
    assert all(seen[k] > 0 for k in met), seen
    x = e.sim.solvers["cloth"].positions("sheet")
    assert 0.1 < x[:, 2].mean() < 0.3  # on the water, not through it
    z = e.sim.solvers["rigid"].body_transforms()[0][2]
    assert 0.12 < z < 0.28  # the crate floats
