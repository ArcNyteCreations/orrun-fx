# SPDX-License-Identifier: GPL-3.0-or-later
"""Modeling gestures on fields (F4): pull, bevel, slot and loop cut aimed by a ray, changing graph nodes."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("splatchar.model.gesture")

from orrunfx.core.commands import CommandError, Engine

DOWN = [0.0, 0.0, -1.0]


def engine() -> Engine:
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "center": [0, 0, 0.5]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract"})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    e.create_node("field_to_mesh", "mesh", {"resolution": 32})
    e.connect("cut", "field", "mesh", "field")
    e.set_node_flag("cut", "display")
    return e


def test_pull_moves_one_face_and_keeps_the_opposite_one():
    e = engine()
    out = e.field_pull("cut", [0.4, 0.0, 3.0], DOWN, 0.1)
    assert out["node"] == "hull" and out["face"] == "+z"
    p = e.get_node("hull")["params"]
    assert np.allclose(p["size"], [1.2, 0.6, 0.5]) and np.allclose(p["center"], [0, 0, 0.55])
    d = e.field("cut").distance(np.array([[0.4, 0.0, 0.8], [0.4, 0.0, 0.3]]))
    assert np.allclose(d, 0.0, atol=1e-6)  # top moved up 0.1, bottom stayed
    # inside the bore, down onto its floor: the cutter's wall moves in, so pulling it out shrinks the hole
    out = e.field_pull("cut", [0.0, 0.0, 0.55], DOWN, 0.02)
    assert out["node"] == "port" and out["face"] == "wall"
    assert e.get_node("port")["params"]["radius"] == pytest.approx(0.10)
    e.undo()
    assert e.get_node("port")["params"]["radius"] == pytest.approx(0.12)
    with pytest.raises(CommandError, match="misses"):
        e.field_pull("cut", [5.0, 5.0, 3.0], DOWN, 0.1)
    with pytest.raises(CommandError, match="close"):
        e.field_pull("cut", [0.4, 0.0, 3.0], DOWN, -1.0)


def test_bevel_sets_the_seam_of_the_boolean_or_the_boxs_own_corners():
    e = engine()
    # just beside the hole's rim on the front face (y = -0.3): the seam between hull and port
    out = e.field_bevel("cut", [0.0, -3.0, 0.5 + 0.125], [0, 1.0, 0], 0.02)
    assert out["node"] == "cut"
    assert e.get_node("cut")["params"]["seam"] == "round" and e.get_node("cut")["params"]["radius"] == 0.02
    # next to the box's top front edge, far from the hole
    out = e.field_bevel("cut", [0.5, -3.0, 0.69], [0, 1.0, 0], 0.03)
    assert out["node"] == "hull" and e.get_node("hull")["params"]["corner_radius"] == pytest.approx(0.03)
    e.undo()
    # a chamfer there is a real 45° cut of just that edge (a box's own corners only round), not a fillet: a
    # point 1 cm in from both faces is 7.1 mm outside the chamfer's plane, but 1.7 mm inside a fillet of 3 cm
    out = e.field_bevel("cut", [0.5, -3.0, 0.69], [0, 1.0, 0], 0.03, mode="chamfer")
    assert out["bevelled"] == "one edge (chamfer)" and e.get_node(out["node"])["type"] == "field_edge_bevel"
    assert e.get_node("hull")["params"]["corner_radius"] == 0.0
    d = e.field(out["node"]).distance(np.array([[0.5, -0.29, 0.69], [0.5, -0.3, 0.6], [0.5, -0.2, 0.7]]))
    assert d[0] == pytest.approx(0.01 / np.sqrt(2), abs=1e-4)
    assert np.allclose(d[1:], 0.0, atol=1e-6)  # both faces stay where they were away from the edge
    with pytest.raises(CommandError, match="mode"):
        e.field_bevel("cut", [0.5, -3.0, 0.69], [0, 1.0, 0], 0.03, mode="wavy")


def test_a_slot_adds_a_cutter_to_the_subtract_or_a_new_one_after_the_part():
    e = engine()
    out = e.field_slot("cut", [-0.4, 0.1, 3.0], DOWN, [-0.1, 0.1, 3.0], DOWN, width=0.02, depth=0.03)
    assert out["boolean"] == "cut"
    cap = e.get_node(out["cutter"])["params"]
    assert np.allclose(cap["size"], [0.32, 0.02, 0.06]) and cap["corner_radius"] == pytest.approx(0.01)
    f = e.field("cut")
    d = f.distance(np.array([[-0.25, 0.1, 0.695], [-0.25, 0.1, 0.675], [-0.25, 0.1, 0.665], [-0.25, 0.12, 0.69]]))
    assert d[0] > 0 and d[1] > 0  # inside the slot, right up to the top: now empty
    assert d[2] < 0 and d[3] < 0  # below its 3 cm floor, and beside it: still solid
    e2 = engine()
    out = e2.field_slot("hull", [-0.4, 0.1, 3.0], DOWN, [-0.1, 0.1, 3.0], DOWN)
    assert out["boolean"] != "hull"
    links = e2.scene.graph["links"]
    assert {"from": "hull", "out": "field", "to": out["boolean"], "in": "a"} in links
    assert {"from": out["boolean"], "out": "field", "to": "cut", "in": "a"} in links


def test_loop_cut_splits_a_box_in_two_that_pull_apart():
    e = engine()
    out = e.field_loopcut("cut", [0.3, 0.2, 3.0], DOWN, [0.1, 1.0, 0.0])  # a line drawn across the top
    a, b = e.get_node(out["node"])["params"], e.get_node(out["new"])["params"]
    assert a["size"][0] + b["size"][0] == pytest.approx(1.2)
    assert a["size"][0] == pytest.approx(0.9)  # the cut is where the ray met the top, x = 0.3
    assert e.scene.graph.get("display") == "cut"
    before = e.field("cut").distance(np.array([[0.0, 0.2, 0.69], [0.45, 0.2, 0.69]]))
    assert (before < 0).all()  # the joined halves fill the same box
    e.field_pull("cut", [0.45, 0.2, 3.0], DOWN, 0.1)  # pull only the second half up
    assert e.get_node(out["new"])["params"]["size"][2] == pytest.approx(0.5)
    assert e.get_node(out["node"])["params"]["size"][2] == pytest.approx(0.4)


def test_the_shapes_list_names_every_shape_and_reorders_cutters():
    from orrunfx.fields import shapes as SH

    e = engine()
    e.create_node("field_sphere", "dimple", {"radius": 0.1, "center": [0.4, 0.0, 0.7]})
    e.connect("dimple", "field", "cut", "b")
    got = e.field_shapes("cut")["shapes"]
    assert [(r["name"], r["adds"], r["boolean"], r["input"]) for r in got] == [
        ("hull", True, "cut", "a"), ("port", False, "cut", "b"), ("dimple", False, "cut", "b")]
    assert got[0]["type"] == "field_box"
    e.field_reorder("cut", ["dimple", "port"])
    assert [r["name"] for r in e.field_shapes("cut")["shapes"]] == ["hull", "dimple", "port"]
    with pytest.raises(CommandError, match="once"):
        e.field_reorder("cut", ["port"])
    e.undo()
    assert [r["name"] for r in e.field_shapes("cut")["shapes"]] == ["hull", "port", "dimple"]
    # view only: hiding the port fills the hole; solo shows the cutter alone; hiding the body leaves nothing
    f = e.field("cut")
    bore = np.array([[0.0, -0.25, 0.5]])
    assert f.distance(bore)[0] > 0
    assert SH.view(f, hidden={"port"}).distance(bore)[0] < 0
    assert SH.view(f, solo="port").distance(bore)[0] < 0 and SH.view(f, solo="port").shapes() == ["port"]
    with pytest.raises(Exception, match="hidden"):
        SH.view(f, hidden={"hull"})
