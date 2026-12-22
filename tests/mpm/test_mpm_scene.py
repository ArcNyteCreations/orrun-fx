# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM in the app's engine: MPM Domain and MPM Body made with create_object become graph nodes wired to an MPM
Solver, cook back to the same objects, save and reload (format 10), and simulate; a crate dropped on sand comes
to rest on it (two-way) instead of falling through."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture
def vulkan():
    """The sims' Vulkan device, or a skip where there is none (a hosted Windows runner has no lavapipe)."""
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def _engine_with_sand():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("mpm_domain", "sandbox", lo=[-0.4, -0.4, 0.0], hi=[0.4, 0.4, 0.6], cell=0.05)
    e.create_object("mpm_body", "dune", material="sand", lo=[-0.2, -0.2, 0.0], hi=[0.2, 0.2, 0.2])
    return e


def test_mpm_objects_are_graph_nodes_and_round_trip(tmp_path):
    from orrunfx.scene.scene import Scene

    e = _engine_with_sand()
    nodes = e.scene.graph["nodes"]
    assert nodes["dune"]["type"] == "mpm_body" and nodes["sandbox"]["type"] == "mpm_domain"
    assert any(n["type"] == "mpm_solver" for n in nodes.values())
    assert [b.name for b in e.scene.mpm_bodies] == ["dune"] and e.scene.mpm_bodies[0].material == "sand"
    path = tmp_path / "sand.orrun"
    e.scene.save(path)
    s = Scene.load(path)
    assert s.mpm_bodies == e.scene.mpm_bodies and s.mpm_domains == e.scene.mpm_domains


def test_crate_rests_on_sand(vulkan):
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import MpmBody, MpmDomain, RigidBox, Scene

    s = Scene()
    s.mpm_domains.append(MpmDomain("dom", (-0.4, -0.4, 0.0), (0.4, 0.4, 0.8), cell=0.05))
    s.mpm_bodies.append(MpmBody("sand", "sand", "box", (-0.25, -0.25, 0.0), (0.25, 0.25, 0.25)))
    s.rigid_boxes.append(RigidBox("crate", (0.0, 0.0, 0.5), (0.06, 0.06, 0.06), 600.0))
    sim = Simulation(s)
    assert any(r.source == "rigid" and r.target == "mpm" for r in sim.coupler.rules)
    sim.step(24)
    z = sim.solvers["rigid"].body_transforms()[0][2]
    top = np.percentile(sim.solvers["mpm"].positions()[:, 2], 99)
    assert z > top - 0.06, (z, top)  # on the sand (sunk in less than its half height), not through it
    assert sim.stats()["mpm"]["particles"] > 0 and not sim.unstable_solvers()
    st = sim.solvers["mpm"].surface_stores()["sand"]  # the sand's surface as bricks, under the crate
    assert len(st.levels[0]) > 0 and st.sample_sdf(np.array([[0.0, 0.0, top + 0.2]]))[0] > 0
    assert st.sample_sdf(np.array([[0.15, 0.15, 0.08]]))[0] < 0
    sim.close()


def test_mpm_resumes_bit_identical_from_a_checkpoint(vulkan):
    """The particles live in Vulkan buffers: before_checkpoint copies them out, after_restore writes them back
    (with the block pool the checkpoint had), and the sim carries on bit for bit."""
    from orrunfx.core import checkpoint as K
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import MpmBody, MpmDomain, RigidBox, Scene

    def make():
        s = Scene()
        s.mpm_domains.append(MpmDomain("dom", (-0.3, -0.3, 0.0), (0.3, 0.3, 0.6), cell=0.05))
        s.mpm_bodies.append(MpmBody("snow", "snow", "box", (-0.2, -0.2, 0.0), (0.2, 0.2, 0.15)))
        s.mpm_bodies.append(MpmBody("mud", "mud", "sphere", (-0.1, -0.1, 0.25), (0.1, 0.1, 0.45)))
        s.rigid_boxes.append(RigidBox("crate", (0.15, 0.1, 0.35), (0.05, 0.05, 0.05), 500.0))
        return Simulation(s)

    a = make()
    a.step(3)
    arrays, scalars = K.snapshot(a)
    a.step(3)
    ref = a.solvers["mpm"].core
    want = {n: ref.read(n) for n in ("x", "v", "F", "plast")}
    b = make()
    K.resume(b, arrays, scalars)
    b.step(3)
    got = b.solvers["mpm"].core
    for n, w in want.items():
        assert np.array_equal(got.read(n), w), n
    a.close()
    b.close()


def test_transform_and_array_carry_mpm_bodies():
    """Transform moves and scales MPM domains and bodies with the rest of the wire; Array copies bodies and
    refuses to copy a domain."""
    from types import SimpleNamespace

    from orrunfx.core import nodegraph as NG
    from orrunfx.scene.scene import MpmBody, MpmDomain

    body = MpmBody("dune", "sand", "box", (0.0, 0.0, 0.0), (0.2, 0.2, 0.1))
    dom = MpmDomain("box", (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0), cell=0.04)
    ctx = SimpleNamespace(node_id="n")
    out = NG._transform(ctx, {"objects": NG.Bundle(mpm_domains=(dom,), mpm_bodies=(body,))},
                        {"translate": (0.0, 0.0, 1.0), "scale": 2.0})["objects"]
    assert out.mpm_bodies[0].lo == (0.0, 0.0, 1.0) and out.mpm_bodies[0].hi == (0.4, 0.4, 1.2)
    assert out.mpm_domains[0].cell == 0.08 and out.mpm_domains[0].hi == (2.0, 2.0, 3.0)
    arr = NG._array(ctx, {"objects": NG.Bundle(mpm_bodies=(body,))}, {"count": 3, "offset": (0.5, 0.0, 0.0)})
    assert [b.name for b in arr["objects"].mpm_bodies] == ["dune", "dune.001", "dune.002"]
    assert arr["objects"].mpm_bodies[2].lo == (1.0, 0.0, 0.0)
    with pytest.raises(NG.GraphError):
        NG._array(ctx, {"objects": NG.Bundle(mpm_domains=(dom,))}, {"count": 2, "offset": (0.5, 0.0, 0.0)})


def test_too_many_particles_is_refused_before_seeding():
    from orrunfx.core.validate import validate_scene
    from orrunfx.scene.scene import MpmBody, MpmDomain, Scene

    s = Scene()
    s.mpm_domains.append(MpmDomain("dom", (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0), cell=0.002))
    s.mpm_bodies.append(MpmBody("dune", "sand", "box", (-0.5, -0.5, 0.0), (0.5, 0.5, 0.5)))
    with pytest.raises(ValueError, match="particles"):
        validate_scene(s)


@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_sand_stays_in_its_tank(vulkan, offset):
    """Sand dropped into a tank stays in it wherever the walls fall between the grid's nodes. With the floor on a
    plane of nodes a cell's depth of sand stood in the floor, crept out under the walls and drained away."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import MpmBody, Scene, Tank

    s = Scene()
    o = 0.02 * offset  # the sand's own cell is 2 cm
    s.tank = Tank((o, o, o), (0.6 - o, 0.4 - o, 0.6 - o))
    s.mpm_bodies.append(MpmBody("sand", "sand", "box", (0.2, 0.1, 0.3), (0.4, 0.3, 0.45)))
    sim = Simulation(s)
    sim.step(20)
    x = sim.solvers["mpm"].c.read("x")
    out = np.maximum(np.array(s.tank.lo) - x, x - np.array(s.tank.hi)).max()
    assert out < 0.005, out
    sim.close()
