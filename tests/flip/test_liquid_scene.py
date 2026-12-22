# SPDX-License-Identifier: GPL-3.0-or-later
"""Water in the app's engine: a Water node made with create_object is wired to a Liquid Solver, cooks back to the
same object, saves and reloads (format 14), simulates, and its surface comes out as a brick store the viewport and
film trace (water inside, air above)."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def test_water_is_a_graph_node_and_round_trips(tmp_path):
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Scene

    e = Engine()
    e.create_object("liquid_body", "pond", lo=[-0.3, -0.3, 0.0], hi=[0.3, 0.3, 0.2], cell=0.05)
    nodes = e.scene.graph["nodes"]
    assert nodes["pond"]["type"] == "liquid_body"
    assert any(n["type"] == "liquid_solver" for n in nodes.values())
    assert [b.name for b in e.scene.liquid_bodies] == ["pond"]
    path = tmp_path / "pond.orrun"
    e.scene.save(path)
    assert Scene.load(path).liquid_bodies == e.scene.liquid_bodies


def test_water_surface_is_a_brick_store(vulkan):
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot

    e = Engine()
    e.create_object("liquid_body", "pond", lo=[-0.3, -0.3, 0.0], hi=[0.0, 0.3, 0.3], cell=0.04)
    e.set_tank([-0.3, -0.3, 0.0], [0.3, 0.3, 0.5])
    e.step(6)
    s = snapshot(e)
    assert set(s.liquid_surfaces) <= {"pond", "pond::spray"}  # the water, and its spray as droplets of its own
    st = s.liquid_surfaces["pond"]
    assert len(st.levels[0]) > 0
    d = st.sample_sdf(np.array([[-0.15, 0.0, 0.03], [0.0, 0.0, 0.45]]))
    assert d[0] < 0 < d[1], d
    assert e.sim.solvers["liquid"].stats()["particles"] > 0


def test_add_water_in_the_tank_holds_to_it(vulkan):
    """The app's Add > Water: a column against the tank's -x wall, wired to the tank the scene already has."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.set_tank([0.0, 0.0, 0.0], [1.2, 0.3, 0.6])
    e.create_object("liquid_body", "water", lo=[0.0, 0.0, 0.0], hi=[0.4, 0.3, 0.3], cell=0.04)
    e.set_tank([0.0, 0.0, 0.0], [1.2, 0.3, 0.6])
    assert e.scene.tank is not None and e.scene.liquid_bodies
    e.step(12)
    x = e.sim.solvers["liquid"].positions()
    assert (x[:, 0] > -0.01).all() and (x[:, 0] < 1.21).all() and (x[:, 2] > -0.01).all()  # held in the tank
