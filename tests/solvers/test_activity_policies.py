# SPDX-License-Identifier: GPL-3.0-or-later
"""Off-screen policies (core/activity.py, docs/SPARSE_SOLVERS.md): freeze, catch_up, proxy, always; and the
liquid, cloth, hair and characters as activity regions."""

import time

import numpy as np
import pytest
import warp as wp
from orrunfx_testing import check_speed
from test_activity import AT_A, AT_B, fire_far_away, villages

from orrunfx.core.activity import Activity
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, LiquidBody, Garment, Panel, Scene, Settings, Tank

wp.config.quiet = True


@pytest.mark.usefixtures("vulkan")
def test_policy_falls_back_to_freeze_and_rejects_unknown_names():
    sim = Simulation(fire_far_away())
    sim.set_views([AT_A], policies={"rigid": "catch_up", "gas": "proxy"})
    assert sim.activity.policy("rigid") == "freeze"  # rigid islands can only freeze so far
    assert sim.activity.policy("gas") == "proxy"
    sim.set_views([AT_A], always=("gas",))
    assert sim.activity.policy("gas") == "always" and sim.activity.always == {"gas"}
    sim.set_views([AT_A])
    assert sim.activity.policy("gas") == "proxy"  # policies stay; ``always`` is per call
    with pytest.raises(ValueError, match="unknown off-screen policy"):
        sim.set_views([AT_A], policies={"gas": "sometimes"})
    assert Activity({}).policy.__doc__


@pytest.mark.usefixtures("vulkan")
def test_policies_without_views_change_nothing():
    a, b = Simulation(fire_far_away()), Simulation(fire_far_away())
    b.set_views([AT_A], policies={"gas": "proxy"})
    b.set_views([])
    for s in (a, b):
        s.step(6)
    assert a.solvers["gas"].gas.total("temperature") == b.solvers["gas"].gas.total("temperature")
    np.testing.assert_array_equal(a.solvers["rigid"].body_transforms(), b.solvers["rigid"].body_transforms())


@pytest.mark.usefixtures("vulkan")
def test_a_fire_out_of_view_runs_as_a_cheap_proxy():
    sim, ref = Simulation(fire_far_away()), Simulation(fire_far_away())
    for s in (sim, ref):
        s.step(4)  # the fire starts
    sim.set_views([AT_A], policies={"gas": "proxy"})
    sim.step(1)
    ref.step(1)
    g = sim.solvers["gas"]
    assert g.proxy and not g.frozen
    t0, steps0 = time.perf_counter(), g.gas.steps
    sim.step(8)
    proxy_t, proxy_steps = time.perf_counter() - t0, g.gas.steps - steps0
    t0, steps0 = time.perf_counter(), ref.solvers["gas"].gas.steps
    ref.step(8)
    full_t, full_steps = time.perf_counter() - t0, ref.solvers["gas"].gas.steps - steps0
    assert 0 < proxy_steps < full_steps
    assert abs(g.gas.time - ref.solvers["gas"].gas.time) < 1e-6  # the proxy keeps the fire's clock
    heat, ref_heat = g.gas.total("temperature"), ref.solvers["gas"].gas.total("temperature")
    assert np.isfinite(heat) and 0.5 * ref_heat < heat < 2.0 * ref_heat  # still a fire of about that size
    check_speed(proxy_t * 1.5 < full_t, f"proxy fire {proxy_t * 125:.0f} ms a frame vs {full_t * 125:.0f} ms")
    sim.set_views([AT_B])
    sim.step(2)
    ref.step(2)
    assert not g.proxy and sim.stats()["gas"]["proxy_steps"] == g.proxy_steps and g.missed == 0.0
    assert abs(g.gas.time - ref.solvers["gas"].gas.time) < 1e-6  # time of skipped proxy frames caught up


@pytest.mark.usefixtures("vulkan")
def test_a_fire_out_of_view_catches_up_once_seen():
    sim = Simulation(fire_far_away())
    sim.step(4)
    sim.set_views([AT_A], policies={"gas": "catch_up"})
    sim.step(9)
    g = sim.solvers["gas"]
    assert g.frozen and g.missed == pytest.approx(8 / 24)  # frozen between frames 5 and 13
    assert sim.stats()["activity"]["gas"]["catching_up"] > 0
    t_frozen = g.gas.time
    sim.set_views([AT_B])
    sim.step(1)  # still frozen in this frame; thawed after it, and 4 missed frames caught up
    assert g.catch_up_steps > 0 and g.missed == pytest.approx(5 / 24)
    sim.step(2)
    assert g.missed == 0.0
    assert g.gas.time == pytest.approx(t_frozen + 11 / 24, abs=1e-6)  # nothing of the fire's time was lost


def pond_far_away() -> Scene:
    """Falling boxes in village A, a block of water in a tank in village B."""
    s = villages()
    s.tank = Tank((99.5, -0.5, 0.0), (100.5, 0.5, 1.0))
    s.liquid_bodies.append(LiquidBody("water", lo=(99.5, -0.5, 0.0), hi=(99.9, 0.5, 0.4), cell=0.05))
    return s


@pytest.mark.usefixtures("vulkan")
def test_liquid_out_of_view_freezes_and_catches_up():
    sim = Simulation(pond_far_away())
    f = sim.solvers["liquid"]
    sim.step(1)
    sim.set_views([AT_A], policies={"liquid": "catch_up"})
    sim.step(1)
    x0 = f.positions().copy()
    sim.step(3)
    np.testing.assert_array_equal(f.positions(), x0)  # the dam waits
    assert f.frozen and f.missed == pytest.approx(3 / 24) and sim.stats()["liquid"]["frozen"]
    sim.set_views([AT_B])
    sim.step(1)
    assert not f.frozen and f.missed == 0.0 and f.catch_up_steps > 0
    assert np.isfinite(f.positions()).all() and f.positions()[:, 0].max() > x0[:, 0].max() + 0.02  # it broke


def two_curtains() -> Scene:
    s = Scene(settings=Settings(device="cpu"), tank=Tank((-2, -2, 0), (102, 2, 4)))
    for name, x in (("a", 0.0), ("b", 100.0)):
        outline = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)]
        s.garments.append(Garment(name, [Panel("p", outline, position=(x, 0.0, 1.0), rotation=(30.0, 0.0, 0.0),
                                               material="cotton")], resolution=0.05, sew_time=0.0))
        s.attachments.append(Attachment(name, "p:2"))
    return s


@pytest.mark.usefixtures("vulkan")
def test_cloth_out_of_view_freezes_per_piece():
    sim, ref = Simulation(two_curtains()), Simulation(two_curtains())
    c = sim.solvers["cloth"]
    rng = {n: slice(o["start"], o["start"] + o["count"]) for n, o in c.objects.items()}
    for s in (sim, ref):
        s.step(1)
    sim.set_views([AT_A])
    sim.step(1)
    ref.step(1)
    assert set(c.frozen) == {"b"}
    x0 = c.state_0.particle_q.numpy().copy()
    b0 = x0[rng["b"]]
    for s in (sim, ref):
        s.step(3)
    x, xr = c.state_0.particle_q.numpy(), ref.solvers["cloth"].state_0.particle_q.numpy()
    np.testing.assert_array_equal(x[rng["b"]], b0)  # curtain B hangs where it was
    # curtain A swings as without views (a nudge of a micrometre moves its folds by millimetres four frames on)
    np.testing.assert_allclose(x[rng["a"]], xr[rng["a"]], atol=0.01)
    assert np.abs(x[rng["a"]] - x0[rng["a"]]).max() > 0.03
    sim.set_views([])
    sim.step(2)
    assert not c.frozen and np.abs(c.state_0.particle_q.numpy()[rng["b"]] - b0).max() > 1e-3
    assert sim.stats()["cloth"]["frozen"]["frames"] >= 3


def hair_far_away(x: float):
    from orrunfx.core.commands import Engine
    from orrunfx.core.nodegraph import Graph

    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 16, "columns": 32, "center": [x, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 40, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.15})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("mane", "objects", Graph(e.scene.graph).solver_node("hair"), "objects")
    return e


@pytest.mark.usefixtures("vulkan")
def test_hair_out_of_view_freezes_and_catches_up():
    e, ref = hair_far_away(100.0), hair_far_away(100.0)
    e.step(1)
    ref.step(1)
    h = e.sim.solvers["hair"]
    e.sim.set_views([AT_A], policies={"hair": "catch_up"})
    e.step(1)
    ref.step(1)
    p0 = h.points("mane").copy()
    e.step(3)
    ref.step(3)
    assert h.frozen == {"mane"} and h.missed == pytest.approx(3 / 24)
    np.testing.assert_array_equal(h.points("mane"), p0)
    e.sim.set_views([AT_B])
    e.step(1)
    ref.step(1)
    assert not h.frozen and h.missed == 0.0 and h.catch_up_steps > 0
    # caught up: hanging where the hair that ran all along hangs
    np.testing.assert_allclose(h.points("mane"), ref.sim.solvers["hair"].points("mane"), atol=5e-3)


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    pytest.importorskip("pxr")
    from orrunfx_stub_arm import stub_arm_package

    return stub_arm_package(tmp_path_factory.mktemp("arm"))


@pytest.mark.parametrize("policy", ["freeze", "catch_up"])
def test_a_character_out_of_view_waits_then_jumps_or_catches_up(arm, policy):
    from orrunfx.scene.scene import Character, PoseKey

    s = Scene(settings=Settings(device="cpu"))
    s.characters.append(Character("arm", arm, position=(100.0, 0.0, 0.0),
                                  keys=[PoseKey(0.0, {}), PoseKey(0.5, {"upperarm01.L": (0.0, -45.0, 0.0)})]))
    sim = Simulation(s)
    c = sim.solvers["character"]
    sim.step(1)
    sim.set_views([AT_A], policies={"character": policy})
    sim.step(6)
    assert c.frozen == {"arm"} and c.runs[0].frame == 2
    sim.set_views([AT_B])
    sim.step(1)
    if policy == "freeze":  # jumped to the pose of now and settled in one frame
        assert c.runs[0].frame == 8 and c.missed == 0.0
    else:  # four missed frames a frame
        assert c.runs[0].frame == 6 and c.missed == pytest.approx(2 / 24)
        sim.step(1)
        assert c.runs[0].frame == 9 and c.missed == 0.0
    assert np.isfinite(c.skin_mesh("arm")[0]).all()
