# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM in the app's engine: MPM Domain and MPM Body made with create_object become graph nodes wired to an MPM
Solver, cook back to the same objects, save and reload (format 10), and simulate; a crate dropped on sand comes
to rest on it (two-way) instead of falling through."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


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


def test_crate_rests_on_sand():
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
    sim.close()
