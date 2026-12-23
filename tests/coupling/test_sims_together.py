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
    """Format 23 (water, a crate and air, saved by the version before this one): the crate stays on Newton, the water
    is plain, and air and water pass through each other."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.load_scene(str(SCENES / "format23-water-crate-air.orrun"))
    st, water = e.scene.settings, e.scene.liquid_bodies[0]
    assert (st.sims_together, st.rigid_engine) == (False, "newton")
    assert st.hair_engine == "warp"
    assert (water.viscosity, water.tension, water.foam, water.ocean_wind) == (0, 0, 0, 0)
    e.step(2)
    assert type(e.sim.solvers["rigid"]).__name__ == "NewtonRigidSolver"
    assert e.sim.solvers["liquid"].foam is None and e.sim.solvers["liquid"].c.ocean is None
    assert not getattr(e.sim.solvers["gas"], "mixes", False)


def test_sand_in_an_old_shot_lies_as_it_was_saved(vulkan):
    """The tank's walls are sealed for the sand of new scenes only. The numbers are those of the version before format
    22 (its positions after 12 frames were the same bit for bit when this was written)."""
    e = load(False)
    e.step(12)
    x, w = (e.sim.solvers[k].c.read("x") for k in ("mpm", "liquid"))
    # Rounding decides which side of the leaking wall a grain lands on, so the sand has two answers: the software
    # driver's and an NVIDIA card's (the same twice on a 4080).
    sand = (([0.30166, 0.18454, -0.00472], [0.16438, 0.14911, 0.01294]),
            ([0.30155, 0.19948, -0.00353], [0.16353, 0.14026, 0.01151]))
    assert any(np.allclose(x.mean(0), m, atol=1e-3) and np.allclose(x.std(0), s, atol=1e-3) for m, s in sand)
    assert np.allclose(w.mean(0), [0.30131, 0.19975, 0.11842], atol=1e-3)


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


@pytest.mark.slow
@pytest.mark.timeout(1500)  # (minutes on a CPU driver; CI's 600 s is for ordinary tests)
def test_five_sims_in_one_scene_all_act_on_each_other(vulkan):
    """Gate S1: sand, water, smoke, a crate and a cloth sheet, nothing wired: 48 frames, and every pair that meets
    shows an exchange."""
    pytest.importorskip("newton")
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Strap

    e = Engine()
    e.set_tank([0, 0, 0], [0.8, 0.4, 0.8])
    e.create_object("liquid_body", "water", lo=[0, 0, 0], hi=[0.8, 0.4, 0.2], cell=0.05)
    e.create_object("liquid_body", "drip", lo=[0.68, 0.28, 0.6], hi=[0.72, 0.32, 0.64], cell=0.05)  # spray, for the air
    e.create_object("mpm_body", "sand", lo=[0.2, 0.1, 0.34], hi=[0.4, 0.3, 0.42])  # half over the cloth, half past it
    e.create_object("rigid_box", "brick", position=[0.26, 0.2, 0.48], half_extents=[0.04, 0.04, 0.04], density=1500.0)
    e.create_object("rigid_box", "crate", position=[0.6, 0.2, 0.3], half_extents=[0.05, 0.05, 0.05], density=500.0)
    e.create_object("gas_domain", "air", lo=[0, 0, 0], hi=[0.8, 0.4, 0.8], voxel_size=0.05)
    e.create_object("gas_source", "smoke", center=[0.4, 0.2, 0.35], size=[0.06, 0.06, 0.06], velocity=[0, 0, -1.0])
    e.scene.straps.append(Strap("sheet", (0.32, 0.2, 0.3), (0.48, 0.2, 0.3), width=0.16, across=(0, 1, 0),
                                resolution=0.04, material="cotton"))  # fmt: skip
    seen: dict = {}
    for _ in range(12):
        e.step(4)
        for k in ("liquid", "mpm"):  # nothing here falls more than 0.5 m (3.1 m/s): a splash is quicker, not 50 m/s
            v = np.linalg.norm(e.sim.solvers[k].c.read("v").reshape(-1, 3), axis=1).max()
            assert v < 10.0, (k, e.frame if hasattr(e, "frame") else "", v)
        for p in e.sim_report()["pairs"]:
            size = p["last"].get("force", 0.0) + p["last"].get("impulse", 0.0)
            seen[p["source"], p["target"]] = max(seen.get((p["source"], p["target"]), 0.0), size)
    assert not e.sim.unstable_solvers()
    want = {("mpm", "liquid"), ("mpm", "gas"), ("liquid", "gas"), ("rigid", "liquid"), ("rigid", "gas"),
            ("rigid", "mpm"), ("cloth", "liquid"), ("cloth", "mpm"), ("gas", "cloth")}
    assert want <= set(seen), want - set(seen)
    assert all(seen[k] > 0 for k in want), seen
    x = e.sim.solvers["cloth"].positions("sheet")
    assert 0.05 < x[:, 2].mean() < 0.3  # pressed under by the sand on it, but held off the floor
    r = e.sim.solvers["rigid"]
    z = r.body_transforms()[r.names.index("crate")][2]
    assert 0.12 < z < 0.28, dict(zip(r.names, r.body_transforms()[:, 2], strict=True))  # the crate floats


def smoky(**source):
    """A crate, a field part and foaming water in smoke, nothing wired."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("gas_domain", "air", lo=[-0.5, -0.5, 0], hi=[0.5, 0.5, 0.8], voxel_size=0.1)
    e.create_object("gas_source", "smoke", center=[0, 0, 0.3], size=[0.1, 0.1, 0.1], **source)
    return e


def test_a_field_part_does_not_keep_the_crate_out_of_the_smoke():
    from orrunfx.solvers.gas import default_rules

    class Together:
        together = True

    class Rule:
        source, target = "field", "gas"

    solvers = {"gas": Together(), "rigid": object(), "field": object()}
    assert [r["source"] for r in default_rules(solvers, [Rule()])] == ["rigid"]
    assert default_rules(solvers, [Rule()], named=True) == []  # the scene says what goes into its gas


def test_more_handovers_leave_the_gas_on_the_shots_clock(vulkan):
    e = smoky(start=2)
    e.create_object("rigid_box", "crate", position=[0.3, 0, 0.5], half_extents=[0.05, 0.05, 0.05])
    e.scene.sim_scene = {"handovers": 60}
    e.build()
    e.step(4)
    assert e.sim.scheduler.frame_splits() > 1
    assert e.sim.solvers["gas"].frame == e.sim.scheduler.frame == 4


def test_spray_falls_through_still_air_until_there_is_a_gas(vulkan):
    e = smoky(start=3)
    e.create_object("liquid_body", "water", lo=[-0.2, -0.2, 0], hi=[0.2, 0.2, 0.2], cell=0.05, foam=1.0)
    e.step(1)
    c = e.sim.solvers["liquid"].c
    assert c.drag == c.still_drag > 0  # nothing simulates its air yet
    e.step(5)
    assert e.sim.solvers["gas"].gas.grid.n_active and c.drag == 0 < c.still_drag  # (fine foam spray keeps the latter)


def test_water_frozen_off_screen_lets_go_of_the_sand(vulkan):
    e = load(True)
    e.step(8)
    mpm, water = e.sim.solvers["mpm"].c, e.sim.solvers["liquid"]
    assert mpm.pushed
    water.frozen = True
    water.step(1 / 24)
    assert not mpm.pushed and not water.mixture[0].active


def test_a_loose_sim_scene_node_swallows_no_solver():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("sim_scene", "scene", {})
    e.create_object("liquid_body", "water", lo=[0, 0, 0], hi=[0.2, 0.2, 0.2], cell=0.05)
    assert [b.name for b in e.scene.liquid_bodies] == ["water"]


def test_a_water_may_be_called_a_sea():
    from orrunfx.solvers.liquid import FOAM, SEA, SPRAY, body_of

    for name in ("North sea", "sea foam", "salt spray"):
        assert {body_of(name + s) for s in ("", SPRAY, FOAM, SEA)} == {name}


def test_hair_meets_water_smoke_and_cloth_with_no_wiring():
    from orrunfx.solvers.hair import default_rules

    class Slang:
        sim = None

    class Hair:
        together, solvers = True, {"mane": Slang()}  # noqa: RUF012

    class Cloth:
        surface = None

    solvers = {"hair": Hair(), "gas": object(), "liquid": object(), "cloth": Cloth()}
    assert {(r["source"], r["mode"]) for r in default_rules(solvers, [])} == {
        ("gas", "field"), ("liquid", "field"), ("cloth", "lagged")}
    Hair.together = False  # an older file
    assert default_rules(solvers, []) == []


def test_hair_gets_wet_in_the_simulated_water(vulkan):
    """A tuft hanging into a pool: the ends under water soak it up and float, the roots above stay dry."""
    from types import SimpleNamespace

    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box, tank_boxes
    from orrunfx.hair.solver import FibreParams, FibreSolver
    from orrunfx.hair.strands import Strands
    from orrunfx.solvers.liquid import LiquidSolver

    n, S, dx = 12, 9, 0.02
    z = np.linspace(0.16, 0.04, n)
    P = np.array([[[0.08 + 0.02 * (k % 3), 0.08 + 0.02 * (k // 3), h] for h in z] for k in range(S)], np.float32)
    m = S * n
    st = Strands(P.reshape(-1, 3), np.full(S, n, np.int32), np.full(m, 40e-6, np.float32),
                 np.tile([1.0, 0.0, 0.0], (m, 1)).astype(np.float32), np.array(["hair"] * S, object),
                 np.full((S, 3), -1, np.int64), np.zeros((S, 3), np.float32), np.arange(S))
    x = seed_box((0, 0, 0), (0.2, 0.2, 0.1), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x))
    c.set_boxes(tank_boxes((0, 0, 0), (0.2, 0.2, 0.3)))
    hair = FibreSolver(st, FibreParams(substeps=8, hold=0.2), device="cpu", engine="slang")
    for _ in range(4):
        c.run(1 / 48)
        hair.set_liquid_field(LiquidSolver.liquid_field(SimpleNamespace(c=c)))
        hair.step(1 / 48)
    wet = hair.wet.wet.numpy().reshape(S, n)
    assert (wet[:, z < 0.07] > 0.1).all() and (wet[:, z > 0.13] == 0).all()
    assert np.isfinite(hair.points()).all()
