# SPDX-License-Identifier: GPL-3.0-or-later
"""F4b draw-cut: shapes drawn on a face of a field (box, circle, n-gon, lasso), used to cut, join, slice, inset
or make a part, snapped to a grid on the face (docs/FIELD_MODELING.md, F4b)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("orrunfx.fields.core.gesture")

from orrunfx.core.commands import CommandError, Engine

DOWN = [0.0, 0.0, -1.0]
TOP = 0.7  # the plate's top face


def engine() -> Engine:
    e = Engine()
    e.create_node("field_box", "plate", {"size": [1.0, 0.6, 0.4], "center": [0, 0, 0.5]})
    e.create_node("field_to_mesh", "mesh", {"resolution": 32})
    e.connect("plate", "field", "mesh", "field")
    e.set_node_flag("plate", "display")
    return e


def d(e, node, *pts):
    return e.field(node).distance(np.array(pts, float))


def test_a_box_drawn_on_the_top_cuts_a_pocket_of_the_depth():
    e = engine()
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "box", [[-0.2, -0.1, TOP], [0.1, 0.15, TOP]], 0.05)
    assert out["width"] == pytest.approx(0.3) and out["height"] == pytest.approx(0.25)
    shown = e.scene.graph["display"]
    assert shown == out["boolean"]  # the display moved onto the new subtract
    inside, floor, beside = d(e, shown, [-0.05, 0.0, 0.68], [-0.05, 0.0, 0.64], [0.2, 0.0, 0.68])
    assert inside > 0 and floor < 0 and beside < 0
    assert d(e, shown, [-0.05, 0.0, 0.65])[0] == pytest.approx(0.0, abs=1e-6)  # exactly 5 cm deep
    # a second cut on the cut node goes into the same subtract
    out2 = e.field_draw_cut(shown, [0.3, 0.0, 3.0], DOWN, "circle", [[0.3, 0.0, TOP], [0.35, 0.0, TOP]], 0.02)
    assert out2["boolean"] == shown
    assert d(e, shown, [0.3, 0.0, 0.69])[0] > 0 and d(e, shown, [0.3, 0.06, 0.69])[0] < 0


def test_join_slice_inset_and_make():
    e = engine()
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "ngon", [[0.0, 0.0, TOP], [0.1, 0.0, TOP]], 0.08,
                           mode="join", sides=6)
    j = out["boolean"]
    assert e.get_node(j)["params"]["mode"] == "union"
    assert d(e, j, [0.0, 0.0, 0.77])[0] < 0 and d(e, j, [0.0, 0.0, 0.79])[0] > 0  # an 8 cm boss
    e = engine()
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "box", [[-0.1, -0.1, TOP], [0.1, 0.1, TOP]], 0.1,
                           mode="slice")
    assert d(e, out["boolean"], [0.0, 0.0, 0.65])[0] > 0
    assert d(e, out["piece"], [0.0, 0.0, 0.65])[0] < 0 and d(e, out["piece"], [0.0, 0.0, 0.55])[0] > 0
    e = engine()
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "box", [[-0.1, -0.1, TOP], [0.1, 0.1, TOP]], 0.004,
                           mode="inset", inset_width=0.004)
    g = out["groove"]
    on_line, middle = d(e, g, [0.1, 0.0, 0.699], [0.0, 0.0, 0.699])
    assert on_line > 0 and middle < 0  # a panel line along the outline, the panel itself untouched
    e = engine()
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "lasso",
                           [[0.0, 0.0, TOP], [0.2, 0.0, TOP], [0.1, 0.2, TOP]], 0.05, mode="make")
    assert set(out) >= {"outline"} and "boolean" not in out
    assert e.scene.graph["display"] == "plate"
    assert d(e, out["outline"], [0.1, 0.07, 0.72])[0] < 0


def test_grid_snapping_and_lining_up_with_a_turned_part():
    e = engine()
    e.set_node_param("plate", "rotation", [0.0, 0.0, 30.0])
    c, s_ = np.cos(np.radians(30)), np.sin(np.radians(30))
    world = [[u * c - v * s_, u * s_ + v * c, TOP] for u, v in ((-0.093, -0.041), (0.118, 0.087))]
    out = e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "box", world, 0.02, grid=0.05)
    p = e.get_node(out["outline"])["params"]
    assert out["width"] == pytest.approx(0.2) and out["height"] == pytest.approx(0.15)  # whole 5 cm steps
    assert p["rotation"][2] == pytest.approx(30.0) or p["rotation"][2] == pytest.approx(-150.0)
    with pytest.raises(CommandError, match="two points"):
        e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "box", [[0, 0, TOP]], 0.02)
    with pytest.raises(CommandError, match="shape"):
        e.field_draw_cut("plate", [0.0, 0.0, 3.0], DOWN, "star", [[0, 0, TOP], [0.1, 0.1, TOP]], 0.02)
    with pytest.raises(CommandError, match="misses"):
        e.field_draw_cut("plate", [5.0, 0.0, 3.0], DOWN, "box", [[0, 0, TOP], [0.1, 0.1, TOP]], 0.02)


def test_every_plug_drops_onto_a_face_and_changes_the_part_there():
    for name in e_plugs():
        e = engine()
        out = e.field_plug("plate", [0.1, 0.05, 3.0], DOWN, name, size=0.1)
        shown = e.scene.graph["display"]
        assert shown != "plate" and out["parts"]
        f = e.field(shown)
        before = engine().field("plate")
        probe = np.array([[0.1 + dx, 0.05 + dy, TOP + dz] for dx in np.linspace(-0.05, 0.05, 9)
                          for dy in np.linspace(-0.05, 0.05, 9) for dz in (-0.02, -0.005, 0.005, 0.02)])
        assert ((f.distance(probe) < 0) != (before.distance(probe) < 0)).any(), name  # something changed there
        far = np.array([[-0.4, -0.25, 0.69]])
        assert f.distance(far)[0] == pytest.approx(before.distance(far)[0], abs=1e-9), name  # nothing elsewhere


def e_plugs():
    return list(Engine().field_plugs()["plugs"])


def test_a_bolt_stands_on_the_face_and_a_hole_goes_through():
    e = engine()
    e.field_plug("plate", [0.1, 0.05, 3.0], DOWN, "bolt", size=0.1)
    f = e.field(e.scene.graph["display"])
    assert f.distance(np.array([[0.1, 0.05, TOP + 0.03]]))[0] < 0  # the hex head sits on the plate
    e = engine()
    e.field_plug("plate", [0.1, 0.05, 3.0], DOWN, "hole", size=0.1)
    f = e.field(e.scene.graph["display"])
    assert f.distance(np.array([[0.1, 0.05, 0.5]]))[0] > 0  # drilled right through the 40 cm plate
    with pytest.raises(CommandError, match="no plug"):
        e.field_plug("plate", [0.1, 0.05, 3.0], DOWN, "teapot")


def test_repeat_wraps_the_part_in_a_mirror_array_or_radial_node():
    e = engine()
    out = e.field_repeat("plate", "array", count=3, step=[1.2, 0.0, 0.0])
    assert e.get_node(out["node"])["type"] == "field_array" and e.scene.graph["display"] == out["node"]
    assert e.field(out["node"]).distance(np.array([[2.4, 0.0, 0.5]]))[0] < 0
    with pytest.raises(CommandError, match="kind"):
        e.field_repeat("plate", "spiral")


def test_bevel_one_edge_leaves_every_other_edge_sharp_and_follows_the_box():
    e = engine()
    # beside the top front edge (y = -0.3, z = 0.7), from the front
    out = e.field_bevel_edge("plate", [0.0, -3.0, 0.69], [0.0, 1.0, 0.0], 0.05)
    b = out["node"]
    assert e.get_node(b)["type"] == "field_edge_bevel" and e.scene.graph["display"] == b
    f = e.field(b)
    corner = 0.05 * (1 - 1 / np.sqrt(2))  # how far a 5 cm round sits inside the sharp corner, on the diagonal
    pt = np.array([[0.0, -0.3 + corner * 0.7, 0.7 - corner * 0.7]])
    assert f.distance(pt)[0] > 0  # the corner material is gone
    back = np.array([[0.0, 0.3 - 0.003, 0.7 - 0.003]])  # the back top edge: still sharp
    assert f.distance(back)[0] < 0
    second = e.field_bevel_edge(b, [0.49, 0.0, 3.0], DOWN, 0.02, mode="chamfer")  # the right top edge
    assert second["node"] == b and second["index"] == 1
    if out["follows_edits"]:  # a box-face edge follows the box when it grows
        e.set_node_param("plate", "size", [1.0, 0.8, 0.4])
        f = e.field(b)
        assert f.distance(np.array([[0.0, -0.4 + corner * 0.7, 0.7 - corner * 0.7]]))[0] > 0
    with pytest.raises(CommandError):
        e.field_bevel_edge(b, [0.0, 0.0, 3.0], DOWN, 0.02)  # the middle of the top: no edge there


def test_bevel_one_edge_of_a_turned_part_uses_the_frozen_form():
    e = engine()
    e.create_node("field_transform", "tilt", {"rotate": [0.0, 0.0, 20.0]})
    e.connect("plate", "field", "tilt", "field")
    e.set_node_flag("tilt", "display")
    R = np.array([[np.cos(np.radians(20)), -np.sin(np.radians(20)), 0], [np.sin(np.radians(20)),
                  np.cos(np.radians(20)), 0], [0, 0, 1.0]])
    o = R @ np.array([0.0, -3.0, 0.69])
    out = e.field_bevel_edge("tilt", o.tolist(), (R @ [0, 1.0, 0]).tolist(), 0.05)
    assert not out["follows_edits"]  # through a turned transform: the halfspace sliver, frozen in place
    corner = 0.05 * (1 - 1 / np.sqrt(2))
    pt = R @ np.array([0.0, -0.3 + corner * 0.7, 0.7 - corner * 0.7])
    assert e.field(out["node"]).distance(pt[None])[0] > 0


def test_panel_lines_follow_a_stroke_or_run_round_the_part():
    e = engine()
    rays = [[[x, y, 3.0], DOWN] for x, y in ((-0.3, -0.1), (0.0, 0.1), (0.3, 0.1))]
    out = e.field_panel_line("plate", rays, width=0.004, depth=0.003)
    f = e.field(out["groove"])
    on = np.array([[-0.15, 0.0, 0.699], [0.15, 0.1, 0.699]])
    off = np.array([[-0.15, 0.1, 0.699], [0.15, -0.1, 0.699]])
    assert (f.distance(on) > 0).all() and (f.distance(off) < 0).all()
    assert f.distance(np.array([[-0.15, 0.0, 0.695]]))[0] < 0  # only 3 mm deep
    e = engine()
    out = e.field_panel_line("plate", [[[0.2, -0.2, 3.0], DOWN], [[0.2, 0.2, 3.0], DOWN]], loop=True)
    f = e.field(out["groove"])
    # a stroke along y at x = 0.2: the line runs round the part in the plane y = -0.2 (square to the stroke)
    for p in ([0.0, -0.2, 0.699], [0.499, -0.2, 0.5], [0.0, -0.2, 0.301]):
        assert f.distance(np.array([p]))[0] > 0, p
    assert f.distance(np.array([[0.0, 0.0, 0.699]]))[0] < 0
