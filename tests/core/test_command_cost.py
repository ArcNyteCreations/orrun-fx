# SPDX-License-Identifier: GPL-3.0-or-later
"""B47: a command costs what it changes, not what the scene holds.

Graph edits fork the graph copy-on-write (Graph.fork), get_node describes one node, and undo steps share the
nodes they did not change. These tests pin the speed (through check_speed) and prove undo/redo still restore
exactly what was there.
"""

import json
import time

import pytest
from orrunfx_testing import assert_fast, check_speed

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine


def _build(n: int) -> Engine:
    e = Engine()
    for i in range(n):
        e.create_node("grid", f"g{i}", {"rows": 3, "columns": 3}, [0.0, 60.0 * i])
    return e


def _param_edit_seconds(e: Engine, node: str, edits: int = 40) -> float:
    t = time.perf_counter()
    for k in range(edits):
        e.set_node_param(node, "rows", 3 + k % 4)
    return (time.perf_counter() - t) / edits


def _plain(e: Engine) -> str:
    return json.dumps(e.scene.to_dict(), sort_keys=True)


def test_a_500_node_build_and_param_edits_do_not_grow_with_the_graph(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECK_FORKS", "0")  # the tests' sharing check walks the whole graph per edit
    t = time.perf_counter()
    big = _build(500)
    assert_fast(time.perf_counter() - t, 1.0, "building 500 nodes one command at a time")  # was ~2-3 s, now ~0.1 s
    small = _build(50)
    _param_edit_seconds(small, "g25", 5)  # warm the cook cache
    one_small = _param_edit_seconds(small, "g25")
    one_big = _param_edit_seconds(big, "g250")
    assert_fast(one_big, 0.01, "set_node_param on a 500-node graph")  # was ~10 ms, now ~0.15 ms
    # a 10x bigger graph may cost a little more (dict copies at C speed), never 10x
    check_speed(one_big < 3 * one_small + 0.001,
                f"set_node_param took {one_big * 1e3:.2f} ms at 500 nodes, {one_small * 1e3:.2f} ms at 50")


def test_undo_and_redo_restore_every_step_exactly():
    e = _build(30)
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 1]})
    states = [_plain(e)]
    steps = [lambda: e.set_node_param("g3", "rows", 5),
             lambda: e.connect("g3", "geometry", "lift", "geometry"),
             lambda: e.set_node_flag("lift", "bypass"),
             lambda: e.set_keyframe("lift", "translate", 10, 2.0, component="z"),
             lambda: e.set_expression("g7", "rows", "3 + 1"),
             lambda: e.set_node_layout({"g1": [5, 5]}),
             lambda: e.delete_node("g3"),
             lambda: e.create_node("grid", "late")]
    for step in steps:
        step()
        states.append(_plain(e))
    for want in reversed(states[:-1]):
        e.undo()
        assert _plain(e) == want
    for want in states[1:]:
        e.redo()
        assert _plain(e) == want


def test_a_refused_edit_changes_nothing():
    e = _build(5)
    before = _plain(e)
    with pytest.raises(CommandError):
        e.set_node_param("g2", "rows", -7)
    with pytest.raises(CommandError):
        e.connect("g1", "geometry", "g2", "nope")
    assert _plain(e) == before


def test_undo_steps_share_the_nodes_an_edit_did_not_touch():
    e = _build(20)
    e.set_node_param("g5", "rows", 6)
    held = e._undo[-1][1].graph["nodes"]
    live = e.scene.graph["nodes"]
    assert held["g6"] is live["g6"]  # untouched: one dict for both
    assert held["g5"] is not live["g5"] and held["g5"]["params"]["rows"] == 3 and live["g5"]["params"]["rows"] == 6


def test_a_fork_never_writes_into_the_graph_it_came_from():
    g0 = G.Graph()
    for i in range(4):
        g0.add_node("grid", f"g{i}")
    g0.add_node("transform_geometry", "t")
    g0.connect("g0", "geometry", "t", "geometry")
    data = g0.data
    text = json.dumps(data, sort_keys=True)
    g = G.Graph.fork(data)
    g.set_param("g1", "rows", 7)
    g.set_flag("t", "bypass")
    g.set_flag("g2", "display")
    g.set_keyframe("t", "translate.z", 4.0, 1.5)
    g.set_expression("g3", "rows", "2 + 2")
    g.connect("g1", "geometry", "t", "geometry")
    g.edit_node("g0")["pos"] = [9.0, 9.0]
    g.remove_node("g2")
    g.add_node("grid", "new")
    assert json.dumps(data, sort_keys=True) == text
    assert g.nodes["g1"]["params"]["rows"] == 7 and "g2" not in g.nodes and g.nodes["g0"]["pos"] == [9.0, 9.0]


def test_get_node_matches_describe_graph():
    e = _build(6)
    e.set_node_flag("g2", "display")
    for n in G.Graph(e.scene.graph).describe()["nodes"]:
        assert e.get_node(n["id"]) == n


def test_the_undo_memory_limit_counts_the_graph_data_each_step_holds(tmp_path):
    e = _build(20)
    e.set_node_param("g5", "rows", 6)
    step = e._undo[-1][1]
    node = len(json.dumps(step.graph["nodes"]["g5"], separators=(",", ":")))
    assert step.graph_bytes == node  # the old copy of the one node it replaced, not the 20 it shares
    e.undo()  # the restored graph is the step's own, still shared: the next step holds only what it replaced
    e.set_node_param("g6", "rows", 7)
    assert e._undo[-1][1].graph_bytes == len(json.dumps(e._undo[-1][1].graph["nodes"]["g6"], separators=(",", ":")))
    e.save_scene(str(tmp_path / "s.orrun"))
    e.load_scene(str(tmp_path / "s.orrun"))  # a graph no edit forked (a loaded one) is charged whole, once
    e.set_node_param("g6", "rows", 5)
    assert e._undo[-1][1].graph_bytes >= len(json.dumps(e._undo[-1][1].graph, separators=(",", ":")))
    e.set_undo_limits(memory_mb=len(e._undo[-1][1]) / 2**20)  # room for the newest step alone
    assert len(e._undo) == 1


def test_undo_and_redo_reuse_the_step_graph_without_copying_or_rechecking_it(monkeypatch):
    e = _build(20)
    e.set_node_param("g5", "rows", 6)
    held = e._undo[-1][1].graph

    def no_validate(self):
        raise AssertionError("undo re-validated a graph that was live before")

    monkeypatch.setattr(G.Graph, "validate", no_validate)
    e.undo()
    assert e.scene.graph is held and e.get_node("g5")["params"]["rows"] == 3
    e.redo()
    assert e.get_node("g5")["params"]["rows"] == 6
    e.set_node_param("g6", "rows", 4)  # an edit after an undo forks the restored graph, sharing its nodes
    assert e._undo[-1][1].graph["nodes"]["g1"] is e.scene.graph["nodes"]["g1"]


def test_undo_on_a_500_node_graph_does_not_recheck_it(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECK_FORKS", "0")
    e = _build(500)
    for k in range(10):
        e.set_node_param("g250", "rows", 3 + k % 4)
    t = time.perf_counter()
    for _ in range(10):
        e.undo()
    for _ in range(10):
        e.redo()
    # was ~15 ms a step (whole-graph copy, validate and freeze); now the scene it returns is most of it
    assert_fast((time.perf_counter() - t) / 20, 0.01, "undo/redo on a 500-node graph")
