# SPDX-License-Identifier: GPL-3.0-or-later
"""The live cutter without a window: its keys, what it writes, reopening it, and Edit Bevel (docs/plans/live-cutter.md)."""

import copy
import json

import numpy as np
import pytest

pytest.importorskip("splatchar.model.gesture")

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import Graph
from orrunfx.fields import gestures as GS
from orrunfx.fields import live_cut as LC

DOWN = [0.0, 0.0, -1.0]
TOP = 0.02


def engine():
    e = Engine()
    e.create_node("field_box", "plate", {"size": [0.4, 0.3, 0.04]})
    e.set_node_flag("plate", "display")
    return e


def drawn(e, mode="cut", shape="box", pts=((-0.02, -0.01), (0.04, 0.03)), node="plate"):
    f = e.field(node)
    got = GS.draw_cut(f, e.scene.graph, [*pts[0], 1.0], DOWN, shape, [[*q, TOP] for q in pts], 0.01, mode)
    return LC.LiveCut.drawn(node, got), f


def at(f, *pts):
    return f.distance(np.array(pts, float))


def confirm(e, cut):
    if cut.cutter is None:
        return e.field_cut_live(cut.node, cut.params(), cut.mode, cut.depth, cut.inset_width)
    return e.field_cut_edit(cut.cutter, cut.depth, cut.mode)


def test_the_preview_and_the_command_make_the_same_part():
    e = engine()
    cut, _ = drawn(e)
    for k in "BCQT1":
        assert cut.key(k)
    before = copy.deepcopy(e.scene.graph)
    data = copy.deepcopy(e.scene.graph)
    cut.put(Graph(data))
    assert e.scene.graph == before  # the preview wrote on a copy
    shown = e.field(data["display"], graph=data)
    out = confirm(e, cut)
    q = np.random.default_rng(0).uniform([-0.2, -0.15, -0.02], [0.2, 0.15, 0.03], (4000, 3))
    np.testing.assert_array_equal(shown.distance(q), e.field(out["boolean"]).distance(q))
    e.undo()  # one step
    assert e.scene.graph["nodes"].keys() == before["nodes"].keys() and e.scene.graph["display"] == "plate"


def test_the_mouse_sets_depth_sizes_and_places():
    e = engine()
    cut, f = drawn(e)
    cut.grab("depth")
    cut.drag(0.0123, (0, 0))
    assert cut.depth == pytest.approx(0.0223)
    cut.drag(0.0123, (0, 0), snap=True)
    assert cut.depth == pytest.approx(0.022)
    cut.drag(0.01, (0, 0), fine=True)
    assert cut.depth == pytest.approx(0.011)
    cut.key("B")
    cut.drag(0.0, (0.004, 0.0))
    assert cut.p["corner"] == pytest.approx(0.004 + 0.002)  # a tenth of the short side, then half the mouse's way
    middle = cut.at + cut.R @ cut.p["mirror_at"]
    cut.key("G")
    cut.drag(0.0, (0.03, -0.02))
    assert cut.at[:2] == pytest.approx([0.04, -0.01])
    assert cut.at + cut.R @ cut.p["mirror_at"] == pytest.approx(middle)  # the mirror stays on the part
    cut.key("V")
    assert cut.p["copies"] == "line" and cut.wheel(2) and cut.p["count"] == 5
    cut.key("V")
    assert cut.p["copies"] == "ring"
    cut.key("B")
    cut.key("B")
    assert cut.p["corner"] == 0.0 and cut.drive == "depth"  # pressed again: off
    cut.through(f)
    out = confirm(e, cut)
    g = e.field(out["boolean"])
    assert (at(g, [0.04, -0.01, 0.0199], [0.04, -0.01, -0.0199]) > 0).all()  # right through


@pytest.mark.parametrize("mode", LC.MODES)
def test_reopened_it_is_what_was_drawn(mode):
    e = engine()
    cut, _ = drawn(e, mode)
    cut.key("B")
    cut.key("1")
    cut.p["turn"] = 12.0
    cut.grab("depth")
    cut.drag(0.005, (0, 0))
    name = confirm(e, cut)["outline"]
    again = e._live_cut(name)
    assert (again.mode, again.cutter) == (mode, name)
    assert again.depth == pytest.approx(cut.depth, abs=1e-9)
    np.testing.assert_allclose(again.at, cut.at, atol=1e-9)
    a, b = again.params(), cut.params()
    for k in b:
        assert a[k] == pytest.approx(b[k], abs=1e-9) if not isinstance(b[k], str) else a[k] == b[k], k
    if mode != "make":
        assert LC.last_cutter(e.scene.graph) == name


def test_editing_a_cutter_in_place():
    e = engine()
    cut, _ = drawn(e)
    name = confirm(e, cut)["outline"]
    out = e.field_cut_edit(name, depth=0.03, style={"corner": 0.005, "corner_style": "flat"}, move=[0.05, 0.0])
    f = e.field(out["boolean"])
    assert at(f, [0.06, 0.01, -0.009])[0] > 0 and at(f, [0.06, 0.01, -0.011])[0] < 0 and at(f, [-0.015, 0.01, 0.01])[0] < 0
    e.field_cut_edit(name, mode="join")
    assert e.get_node(out["boolean"])["params"]["mode"] == "union" and at(e.field(out["boolean"]), [0.06, 0.01, 0.049])[0] < 0
    with pytest.raises(CommandError, match="cut and join"):
        e.field_cut_edit(name, mode="make")
    assert e.field_cut_open()["cutter"] == name


def test_a_cutter_from_before_opens_and_keeps_its_face():
    e = engine()
    g = Graph(e.scene.graph)
    lift = 0.00408  # one hundredth of the part and its margin
    LC.insert(g, "plate", {"shape": "box", "size": [0.05, 0.04, 0.01 + lift], "center": [0, 0, TOP - 0.005 + lift / 2]}, "cut", 0.01)
    cut = e._live_cut()
    assert cut.depth == pytest.approx(0.01) and cut.at[2] == pytest.approx(TOP)


def test_a_cutters_outline_stretches_into_a_new_box():
    e = engine()
    cut, f = drawn(e, shape="ngon", pts=((0.0, 0.0), (0.0, 0.03)))
    unit = LC.unit_points(cut.p)
    got = GS.draw_cut(f, e.scene.graph, [0.1, 0.0, 1.0], DOWN, "custom", [[0.08, -0.03, TOP], [0.12, 0.03, TOP]], 0.01, custom=unit)
    pts = np.array(json.loads(got["params"]["points"]))
    assert np.ptp(pts, axis=0) == pytest.approx([0.04, 0.06]) and len(pts) == 6


def test_a_styled_draw_cut_in_one_call():
    e = engine()
    out = e.field_draw_cut("plate", [0.1, 0, 1.0], DOWN, "circle", [[0.1, 0, TOP], [0.11, 0, TOP]], 0.01, through=True,
                           style={"copies": "ring", "count": 4})
    f = e.field(out["boolean"])
    assert (at(f, [0.1, 0, 0], [0, 0.1, 0], [-0.1, 0, 0], [0, -0.1, 0]) > 0).all() and at(f, [0, 0, 0])[0] < 0
    with pytest.raises(CommandError, match="unknown style"):
        e.field_draw_cut("plate", [0.1, 0, 1.0], DOWN, "circle", [[0.1, 0, TOP], [0.11, 0, TOP]], 0.01, style={"cornr": 1})


# -- Edit Bevel ------------------------------------------------------------------------------------------------------


def _ray(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    return (p + 0.05 * n).tolist(), (-n).tolist()


def bevelled():
    e = engine()  # the plate's own edges flat, a post with a filleted seam and round rims, a styled pocket, one edge
    e.set_node_param("plate", "corner_radius", 0.004)
    e.set_node_param("plate", "corner_style", "flat")
    e.create_node("field_cylinder", "post", {"radius": 0.03, "height": 0.1, "center": [-0.1, 0, 0.05], "edge_radius": 0.005})
    e.create_node("field_boolean", "u", {"mode": "union", "seam": "round", "radius": 0.006})
    e.connect("plate", "field", "u", "a")
    e.connect("post", "field", "u", "b")
    e.create_node("field_box", "arm", {"size": [0.04, 0.04, 0.06], "center": [0.0, -0.1, 0.04]})
    e.create_node("field_boolean", "v", {"mode": "union"})
    e.connect("u", "field", "v", "a")
    e.connect("arm", "field", "v", "b")
    e.set_node_flag("v", "display")
    e.field_bevel_edge("v", *_ray([0.0199, -0.1, 0.0699], [1, 0, 1]), 0.004, "chamfer")
    n = e.scene.graph["display"]
    out = e.field_draw_cut(n, [0.1, 0.05, 1.0], DOWN, "box", [[0.06, 0.02, TOP], [0.14, 0.08, TOP]], 0.02,
                           style={"corner": 0.012, "cap": 0.005, "cap_style": "flat"})  # fmt: skip
    return e, out


S = np.sqrt(0.5)
SPOTS = {  # a point on each bevel, the way it faces, and what should answer
    "box": ([0.198, 0.0, 0.018], [1, 0, 1], "every edge of the box", "flat", 0.004),
    "rim": ([-0.1 + 0.025 + 0.005 * S, 0, 0.095 + 0.005 * S], [1, 0, 1], "both rims of the cylinder", "round", 0.005),
    "seam": ([-0.1 + 0.036 - 0.006 * S, 0, 0.026 - 0.006 * S], [1, 0, 1], "seam", "round", 0.006),
    "edge": ([0.018, -0.1, 0.068], [1, 0, 1], "one edge", "flat", 0.004),
    "corner": ([0.14 - 0.012 * (1 - S), 0.08 - 0.012 * (1 - S), 0.01], [-1, -1, 0], "the cutter's corners", "round", 0.012),
    "floor": ([0.1, 0.08 - 0.0025, 0.0025], [0, -1, 1], "the cutter's floor", "flat", 0.005),
}


@pytest.mark.parametrize("spot", SPOTS)
def test_edit_bevel_finds_the_one_under_the_mouse(spot):
    e, out = bevelled()
    p, n, what, style, width = SPOTS[spot]
    o, d = _ray(p, n)
    if spot in ("corner", "floor"):  # from inside the pocket
        o = (np.array(p) + 0.004 * np.array(n) / np.linalg.norm(n)).tolist()
    node = e.scene.graph["display"]
    assert abs(at(e.field(node), p)[0]) < 1e-5
    got = e.field_bevel_at(node, o, d)
    assert (got["what"], got["style"]) == (what, style) and got["width"] == pytest.approx(width)
    e.field_bevel_edit(node, o, d, width=0.5 * width)
    half = at(e.field(node), p)[0]
    assert abs(half) > 1e-4  # the surface moved off the point
    e.undo()
    e.field_bevel_edit(node, o, d, style="round" if style == "flat" else "flat")
    assert abs(at(e.field(node), p)[0]) > 1e-4
    e.undo()
    e.field_bevel_edit(node, o, d, width=0.0)
    assert abs(at(e.field(node), p)[0]) > abs(half) and len(_all(e, node)) == 5
    e.undo()
    assert len(_all(e, node)) == 6


def _all(e, node):
    from orrunfx.fields.bevel_edit import bevels_of

    return bevels_of(e.scene.graph, node)


def test_edit_bevel_finds_a_filter_and_says_no_on_a_plain_face():
    e = engine()
    e.create_node("field_filter", "all", {"filter": "chamfer", "radius": 0.01, "cell": 0.004})
    e.connect("plate", "field", "all", "field")
    e.set_node_flag("all", "display")
    o, d = _ray([0.195, 0.0, 0.015], [1, 0, 1])
    assert e.field_bevel_at("all", o, d)["what"] == "every outside edge"
    e.field_bevel_edit("all", o, d, style="round")
    assert e.get_node("all")["params"]["filter"] == "round"
    with pytest.raises(CommandError, match="no bevel there"):
        e.field_bevel_at("all", [0.0, 0.0, 1.0], DOWN)


# -- found by the independent check --------------------------------------------------------------------------------


def test_joining_one_cutter_leaves_the_others_in_its_boolean_alone():
    e = engine()
    first, _ = drawn(e, pts=((-0.15, -0.1), (-0.1, -0.05)))
    b = confirm(e, first)["boolean"]
    second, _ = drawn(e, pts=((0.05, 0.05), (0.1, 0.1)), node=b)
    assert confirm(e, second)["boolean"] == b
    e.field_cut_edit(LC.last_cutter(e.scene.graph), mode="join")
    f = e.field(e.scene.graph["display"])
    assert at(f, [-0.125, -0.075, 0.019])[0] > 0 and at(f, [0.075, 0.075, 0.029])[0] < 0


def test_a_version_one_cutter_can_be_changed():
    e = engine()
    out = e.field_draw_cut("plate", [0, 0, 1.0], DOWN, "box", [[-0.02, -0.01, TOP], [0.04, 0.03, TOP]], 0.01)
    n = e.scene.graph["nodes"][out["outline"]]
    n["version"] = 1
    n["params"] = {k: n["params"][k] for k in ("shape", "size", "sides", "points", "corner_radius", "center", "rotation")}
    n["params"]["corner_radius"] = 0.0
    out = e.field_cut_edit(out["outline"], depth=0.02, style={"corner": 0.005})
    f = e.field(e.scene.graph["display"])
    assert at(f, [0.01, 0.01, 0.001])[0] > 0 and at(f, [0.01, 0.01, -0.001])[0] < 0


def test_round_corners_never_open_a_thin_neck():
    h = [[-3, -3], [-1, -3], [-1, -0.2], [1, -0.2], [1, -3], [3, -3], [3, 3], [1, 3], [1, 0.2], [-1, 0.2], [-1, 3], [-3, 3]]
    p = {"shape": "lasso", "points": json.dumps([[0.01 * a, 0.01 * b] for a, b in h]), "size": [0.06, 0.06, 0.02], "corner": 0.02}
    e = Engine()
    e.create_node("field_outline", "o", p)
    f = e.field("o")
    q = np.random.default_rng(0).uniform([-0.035, -0.035, 0], [0.035, 0.035, 0], (20000, 3))
    x, y = np.abs(q[:, 0]), np.abs(q[:, 1])
    inside = (y < 0.03) & (x < 0.03) & ((x > 0.01) | (y < 0.002))
    assert not ((f.distance(q) < -1e-6) & ~inside).any()
    assert at(f, [0, 0, 0])[0] < 0


def test_a_lasso_closed_on_its_first_point():
    e = engine()
    loop = [[-0.02, -0.02, TOP], [0.02, -0.02, TOP], [0.02, 0.02, TOP], [-0.02, 0.02, TOP], [-0.02, -0.02, TOP]]
    e.field_draw_cut("plate", [0, 0, 1.0], DOWN, "lasso", loop, 0.01, grid=0.005, style={"corner": 0.004})
    d = at(e.field(e.scene.graph["display"]), [0, 0, 0.015], [0.03, 0, 0.015])
    assert d[0] > 0 and d[1] < 0


def test_a_floor_bevel_never_closes_the_pocket():
    e = engine()
    cut, _ = drawn(e, pts=((-0.1, -0.002), (0.1, 0.002)))
    cut.depth, cut.p["cap"] = 0.02, 0.02
    assert "Floor flat 2.0" in cut.text()
    f = e.field(confirm(e, cut)["boolean"])
    assert at(f, [0, 0, 0.0005])[0] > 0


@pytest.mark.parametrize("kind, size, style", [("field_box", "corner_radius", "corner_style"),
                                               ("field_cylinder", "edge_radius", "edge_style")])
def test_older_nodes_upgrade_to_the_same_shape(kind, size, style):
    e = Engine()
    e.create_node(kind, "n", {size: 0.02})
    n = e.scene.graph["nodes"]["n"]
    n["version"] = 1
    del n["params"][style]
    p = np.random.default_rng(1).uniform(-0.6, 0.6, (500, 3))
    was = e.field("n").distance(p)
    e.upgrade_node("n")
    assert e.get_node("n")["params"][style] == "round"
    np.testing.assert_array_equal(e.field("n").distance(p), was)


def test_a_bevel_from_an_older_scene_switches_to_flat():
    e = engine()
    e.set_node_param("plate", "corner_radius", 0.01)
    n = e.scene.graph["nodes"]["plate"]
    n["version"] = 1
    del n["params"]["corner_style"]
    s = 0.01 * (1 - np.sqrt(0.5))
    o, d = _ray([0.2 - s, 0, TOP - s], [1, 0, 1])
    e.field_bevel_edit("plate", o, d, style="switch")
    assert e.get_node("plate")["params"]["corner_style"] == "flat"
    e.undo()
    assert e.scene.graph["nodes"]["plate"]["version"] == 1


def _styled_pocket(e, **more):
    return e.field_draw_cut("plate", [0, 0, 1.0], DOWN, "box", [[-0.06, -0.05, TOP], [0.06, 0.05, TOP]], 0.02,
                            style={"corner": 0.01, **more})


def test_the_bevel_tool_reads_a_styled_pocket_as_one_cutter():
    e = engine()
    out = _styled_pocket(e)
    f, g = e.field(out["boolean"]), e.scene.graph
    o, d = _ray([-0.0605, 0.0, TOP], [0, 0, 1])  # the rim: the seam with the plate, not every edge of the plate
    assert GS.bevel(f, g, o, d, 0.003, "chamfer")[:2] == (out["boolean"], {"seam": "chamfer", "radius": 0.003})
    o, d = [-0.03, 0.0, 0.3], np.array([-0.0299, 0.0, -0.3])  # where the floor meets the wall
    node, new, _ = GS.bevel(f, g, o, (d / np.linalg.norm(d)).tolist(), 0.003, "chamfer")
    assert (node, new) == (out["outline"], {"cap": 0.003, "cap_style": "flat"})
    with pytest.raises(CommandError, match="drawn cutter"):
        e.field_pull(out["boolean"], [0.0, 0.0, 1.0], DOWN, 0.001)


def test_a_made_part_that_is_cut_itself_is_no_cutter():
    e = engine()
    part = e.field_draw_cut("plate", [0, 0, 1.0], DOWN, "box", [[-0.06, -0.05, TOP], [0.06, 0.05, TOP]], 0.02, "make")["outline"]
    hole = e.field_draw_cut(part, [0, 0, 1.0], DOWN, "circle", [[0, 0, 0.04], [0.02, 0, 0.04]], 0.01)
    got = e.field_cut_open(part)
    assert got["mode"] == "make" and got["node"] == part and got["depth"] == pytest.approx(0.02)
    e.field_cut_edit(part, depth=0.03)
    assert e.scene.graph["nodes"][hole["boolean"]]["params"]["mode"] == "subtract"
    d = at(e.field(part), [0.05, 0.04, 0.0499], [0.05, 0.04, 0.0501])
    assert d[0] < 0 < d[1]


@pytest.mark.parametrize("shape, pts", [("ngon", [[0, 0, TOP], [0.05, 0.01, TOP]]), ("box", [[-0.05, -0.05, TOP], [0.05, 0.05, TOP]])])
def test_one_corner_radius_rounds_a_styled_cutter_too(shape, pts):
    e = engine()
    style = {"turn": 10.0}
    sharp = e.field_draw_cut("plate", [0, 0, 1.0], DOWN, shape, pts, 0.01, style=style)
    a = e.field(sharp["boolean"])
    e.undo()
    b = e.field(e.field_draw_cut("plate", [0, 0, 1.0], DOWN, shape, pts, 0.01, corner_radius=0.004, style=style)["boolean"])
    q = np.random.default_rng(0).uniform([-0.06, -0.06, 0.009], [0.06, 0.06, 0.02], (60000, 3))
    filled = (a.distance(q) > 0) & (b.distance(q) < 0)
    assert filled.any() and not ((a.distance(q) < -1e-9) & (b.distance(q) > 1e-9)).any()
    # the same sizes set by hand on the node, as the Lens does
    e.create_node("field_outline", "o", {"shape": "box", "size": [0.1, 0.1, 0.02], "corner_radius": 0.01, "turn": 45.0})
    assert at(e.field("o"), [0, 0.0705, 0])[0] > 1e-3


def test_a_filter_from_an_older_scene_switches_to_flat():
    e = engine()
    n = e.field_bevel_all("plate", 0.006, "round")["node"]
    e.set_node_param(n, "cell", 0.003)
    e.scene.graph["nodes"][n]["version"] = 1
    s = 0.006 * (1 - np.sqrt(0.5))
    o, d = _ray([0.2 - s, 0, TOP - s], [1, 0, 1])
    e.field_bevel_edit(n, o, d, style="switch")
    assert e.get_node(n)["params"]["filter"] == "chamfer"


def test_edit_bevel_on_a_keyed_width():
    e = engine()
    e.set_node_param("plate", "corner_style", "flat")
    e.set_keyframe("plate", "corner_radius", 0, 0.004)
    e.set_keyframe("plate", "corner_radius", 10, 0.012)
    s = 0.5 * 0.012
    o, d = _ray([0.2 - s, 0, TOP - s], [1, 0, 1])
    b = e.field_bevel_at("plate", o, d, frame=10)
    assert b["node"] == "plate" and b["width"] == pytest.approx(0.012)
    e.field_bevel_edit("plate", o, d, width=0.008, frame=10)
    g = Graph(e.scene.graph)
    assert g.params_at("plate", 10)["corner_radius"] == pytest.approx(0.008)
    assert g.params_at("plate", 0)["corner_radius"] == pytest.approx(0.004)


def test_a_drag_can_change_a_choice():
    """What every live preview goes through: sizes and choices together."""
    e = engine()
    g = Graph(copy.deepcopy(e.scene.graph))
    assert g.set_values_at("plate", {"corner_radius": 0.01, "corner_style": "flat"}) == []
    assert g.nodes["plate"]["params"]["corner_style"] == "flat" and g.nodes["plate"]["params"]["corner_radius"] == 0.01


def test_the_shapes_list_shows_a_cutter_as_one_shape():
    from orrunfx.fields import shapes as SH

    e = engine()
    out = _styled_pocket(e, wall=0.004, copies="line", count=2, step=[0.13, 0, 0])
    f = e.field(out["boolean"])
    rows = {r["name"]: r for r in SH.rows(f, e.scene.graph)}
    assert set(rows) == {"plate", out["outline"]}
    assert rows[out["outline"]] == {"name": out["outline"], "type": "field_outline", "adds": False,
                                    "boolean": out["boolean"], "input": "b"}
    q = np.random.default_rng(0).uniform([-0.2, -0.15, -0.02], [0.2, 0.15, 0.03], (3000, 3))
    np.testing.assert_allclose(SH.view(f, {out["outline"]}).distance(q), e.field("plate").distance(q))
    np.testing.assert_allclose(SH.view(f, solo=out["outline"]).distance(q), e.field(out["outline"]).distance(q))


def test_a_box_pulled_up_past_the_face_is_a_block_and_goes_back_in():
    """Gate 12."""
    for start in ("cut", "join"):
        e = engine()
        cut, _ = drawn(e, start)
        cut.grab("depth")
        cut.drag(-cut.depth - 0.03 if start == "cut" else 0.03 - cut.depth, (0.0, 0.0))
        assert cut.mode == "join" and cut.depth == pytest.approx(0.03) and cut.chosen == start
        f = e.field(confirm(e, cut)["boolean"])
        assert abs(at(f, (0.01, 0.01, TOP + 0.03))[0]) < 1e-6
        again = e._live_cut()
        assert again.mode == "join" and again.depth == pytest.approx(0.03)
        again.grab("depth")
        again.drag(-0.045, (0.0, 0.0))  # 30 mm down to the face and 15 mm on into the part
        assert again.mode == "cut"
        out = confirm(e, again)
        assert abs(at(e.field(out["boolean"]), (0.01, 0.01, TOP - 0.015))[0]) < 1e-6


def test_a_reopened_slice_never_turns_into_a_block():
    e = engine()
    cut, _ = drawn(e, "slice")
    confirm(e, cut)
    again = e._live_cut()
    assert again.mode == "slice"
    again.drag(-0.05, (0.0, 0.0))
    assert again.mode == "slice" and again.depth == pytest.approx(1e-4)


def test_the_top_alone_and_the_whole_cutter_can_be_raised():
    """Gates 14 and 15."""
    e = engine()
    boss, _ = drawn(e, "join")
    boss.depth = 0.05
    node = confirm(e, boss)["boolean"]
    got = GS.draw_cut(e.field("plate"), e.scene.graph, [-0.01, 0.0, 1.0], DOWN, "box",
                      [[-0.01, 0.0, TOP], [0.02, 0.02, TOP]], 0.01, "cut")  # fmt: skip
    cut = LC.LiveCut.drawn(node, got)
    assert "Top" not in cut.text()
    low = cut.lift
    assert cut.key("E") and cut.drive == "top"  # E goes to the other end, as O does
    cut.drag(0.06, (0.0, 0.0))
    assert "Top" in cut.text()
    out = confirm(e, cut)
    f, mid = e.field(out["boolean"]), (0.005, 0.01)
    assert at(f, (*mid, TOP + 0.045))[0] > 0  # the boss is open there, up to its top
    assert abs(at(f, (*mid, TOP - 0.01))[0]) < 1e-6
    again = e._live_cut(out["outline"])
    assert again.lift == pytest.approx(low + 0.06) and again.depth == pytest.approx(0.01) and "Top" in again.text()
    here = again.at.copy()
    assert again.key("Z")
    again.drag(0.004, (0.0, 0.0))
    e.field_cut_edit(again.cutter, move=[0.0, 0.0, 0.004])
    np.testing.assert_allclose(e._live_cut(out["outline"]).at, here + [0, 0, 0.004], atol=1e-9)
    np.testing.assert_allclose(again.at, here + [0, 0, 0.004], atol=1e-9)
    e.field_cut_edit(again.cutter, top=0.0)
    assert e._live_cut(out["outline"]).lift == pytest.approx(low)
    again.key("J")
    with pytest.raises(LC.FieldError):
        again.key("O")


def test_a_slice_grabbed_again_above_the_face_goes_back_in_as_a_slice():
    e = engine()
    cut, _ = drawn(e, "slice")
    cut.grab("depth")
    cut.drag(-0.03, (0.0, 0.0))
    assert cut.mode == "join"
    cut.grab("depth")  # Shift, Tab or an orbit does this
    cut.drag(-0.03, (0.0, 0.0))
    assert cut.mode == "slice"


def test_join_while_the_top_is_grabbed_gives_the_mouse_the_height():
    cut, _ = drawn(engine())
    assert cut.key("O") and cut.key("J") and cut.drive == "depth"


def test_a_repeated_cut_stands_out_as_far_as_its_own_part_needs():
    e = engine()
    cut, f = drawn(e)
    cut.lift += 0.02  # its top raised
    cut.drag(-0.03, (0.0, 0.0))
    e.create_node("field_box", "chip", {"size": [0.05, 0.05, 0.02]})
    chip = e.field("chip")
    got = cut.again("chip", chip, GS.face_frame(chip, e.scene.graph, [0.0, 0.0, 1.0], DOWN))
    assert got.low == pytest.approx(0.0005, rel=0.05) and got.lift == pytest.approx(got.low + 0.02)
    assert got.mode == "join" and got.chosen == "cut" and got.depth == cut.depth
