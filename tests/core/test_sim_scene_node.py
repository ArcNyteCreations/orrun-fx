# SPDX-License-Identifier: GPL-3.0-or-later
"""The Sim Scene node: which sims act on each other and how often they hand over (docs/COUPLING_SIMS.md)."""

import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import Engine
from orrunfx.coupling import sim_scene as S
from orrunfx.coupling.coupler import CouplingRule
from orrunfx.scene.scene import Scene


def engine():
    e = Engine()
    e.create_object("rigid_box", "crate", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    e.create_object("liquid_body", "water", lo=[-0.4, -0.4, 0], hi=[0.4, 0.4, 0.4], cell=0.1)
    return e


def test_every_pair_names_two_sides():
    assert S.pair_of("mpm", "liquid") == S.pair_of("liquid", "mpm") == "sand_water"
    assert S.pair_of("rigid", "gas") == "solids_air" and S.pair_of("rigid", "cloth") is None
    assert set(S.PAIRS) | {"handovers"} == set(G.NODE_TYPES["sim_scene"].params)


def test_a_switched_off_pair_loses_its_rules_even_the_scenes_own():
    s = Scene()
    rules = [CouplingRule("rigid", "liquid"), CouplingRule("mpm", "gas"), CouplingRule("rigid", "cloth")]
    assert S.allowed(s, rules) == rules
    s.sim_scene = {"off": ["solids_water"], "handovers": 0}
    assert S.allowed(s, rules) == rules[1:]


def test_the_node_goes_between_the_solvers_and_the_output(tmp_path):
    e = engine()
    assert e.scene.sim_scene is None
    e.create_node("sim_scene", "sims")
    for solver in ("rigid_solver", "liquid_solver"):
        e.disconnect(solver, "state", "output", "solvers")
        e.connect(solver, "state", "sims", "solvers")
    e.connect("sims", "state", "output", "solvers")
    assert [b.name for b in e.scene.liquid_bodies] == ["water"] and e.scene.sim_scene is None  # all on: nothing to say
    e.set_node_param("sims", "solids_water", False)
    e.set_node_param("sims", "handovers", 12)
    assert e.scene.sim_scene == {"off": ["solids_water"], "handovers": 12}
    e.create_object("mpm_body", "sand", lo=[0, 0, 0.5], hi=[0.1, 0.1, 0.6])  # its new solver joins the Sim Scene
    assert any(x["from"] == "mpm_solver" and x["to"] == "sims" for x in e.scene.graph["links"])
    e.scene.save(tmp_path / "s.orrun")
    assert Scene.load(tmp_path / "s.orrun").sim_scene == e.scene.sim_scene
    assert e.sim_report() == {"built": False, "handovers": 0, "pairs": [],
                              "scene": {"sand_water": True, "solids_water": False, "solids_sand": True}}
    e.undo()
    e.undo()
    e.undo()
    assert e.scene.sim_scene is None


def test_two_sim_scenes_are_refused():
    g = G.Graph()
    g.add_node("output", "output")
    for k in ("a", "b"):
        g.add_node("sim_scene", k)
        g.connect(k, "state", "output", "solvers")
    with pytest.raises(G.GraphError, match="two Sim Scene"):
        g.cook()


def test_handovers_split_the_frame():
    from orrunfx.coupling.scheduler import Scheduler

    class Still:
        name, substeps = "still", 4

        def step(self, dt):
            self.n = getattr(self, "n", 0) + 1

    class Quiet:
        pushes = 0
        rules = ()

        def push_colliders(self):
            self.pushes += 1

        def pull_forces(self):
            pass

    for asked, want in ((0, 4), (3, 4), (10, 12)):
        c = Quiet()
        Scheduler({"still": Still()}, c, 24.0, handovers=asked).step_frame()
        assert c.pushes == want
