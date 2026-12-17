# SPDX-License-Identifier: GPL-3.0-or-later
"""Which gas engine a domain runs on: new domains run on the Slang simkit, files saved before format 11 keep the
Warp engine they were made with until their Gas Domain node is upgraded (docs/SCENE_FORMAT.md)."""

from __future__ import annotations

from pathlib import Path

import pytest

from orrunfx.core.commands import Engine

OLD = Path(__file__).parent.parent / "data" / "scenes" / "format10-gas-domain-v2.orrun"


def _vulkan_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def test_old_files_keep_warp_until_upgraded():
    e = Engine()
    out = e.load_scene(str(OLD))
    assert "box" in out["outdated_nodes"]
    assert [d.engine for d in e.scene.gas_domains] == ["warp"]
    e.upgrade_node("box")
    assert [d.engine for d in e.scene.gas_domains] == ["simkit"]
    assert e.get_node("box")["version"] == 4
    assert [d.velocity_advection for d in e.scene.gas_domains] == ["maccormack"]  # flow maps are opt-in


def test_new_domains_run_on_simkit():
    e = Engine()
    e.create_object(kind="gas_domain", name="air", lo=[0, 0, 0], hi=[1, 1, 1])
    assert [d.engine for d in e.scene.gas_domains] == ["simkit"]


def test_old_file_bakes_the_same_on_either_engine():
    """The same scene stepped on Warp (as saved) and on simkit (upgraded, subgrid model and flow maps off: Warp has
    neither) keeps the same smoke to float rounding."""
    _vulkan_or_skip()
    totals = {}
    for upgrade in (False, True):
        e = Engine()
        e.load_scene(str(OLD))
        if upgrade:
            e.upgrade_node("box")
            e.set_node_param("box", "subgrid", "none")
            e.set_node_param("box", "velocity_advection", "maccormack")
        e.step(frames=4)
        solver = e.sim.solvers["gas"]
        assert solver.vk == upgrade
        totals[upgrade] = solver.gas.total("density")
    assert totals[True] == pytest.approx(totals[False], rel=1e-4)


def test_a_scene_without_a_graph_keeps_its_warp_domain():
    """Old files with no node graph get one built from their objects: a Warp domain becomes a version 2 node."""
    from orrunfx.core.nodegraph import Graph, graph_from_scene
    from orrunfx.scene.scene import GasDomain, Scene

    for engine, version, advection in (("warp", 2, "maccormack"), ("simkit", 4, "conservative")):
        sc = Scene()
        sc.add(GasDomain("air", lo=(0, 0, 0), hi=(1, 1, 1), engine=engine, advection=advection))
        data = graph_from_scene(sc)
        assert data["nodes"]["air"]["version"] == version
        out = Scene()
        Graph(data).cook().apply(out)
        assert [(d.engine, d.advection) for d in out.gas_domains] == [(engine, advection)]


def test_flow_map_domains_fall_back_to_maccormack_without_vulkan(monkeypatch, capsys):
    """A version 4 domain set to flow maps on a machine with no Vulkan device runs on the Warp twin with MacCormack
    velocity and says so."""
    from orrunfx.solvers import gas as gas_solver

    monkeypatch.setattr(gas_solver, "_sims_vulkan", lambda: False)
    e = Engine()
    e.create_object(kind="gas_domain", name="air", lo=[0, 0, 0], hi=[1, 1, 1], velocity_advection="flow_map")
    assert [d.velocity_advection for d in e.scene.gas_domains] == ["flow_map"]
    e.step(frames=1)
    solver = e.sim.solvers["gas"]
    assert not solver.vk
    assert solver.gas.s.velocity_advection == "maccormack"
    assert "flow-map air motion" in solver.note
