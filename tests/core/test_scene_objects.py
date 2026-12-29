# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects in the scene (docs/SCENE_OBJECTS.md): several shapes at once, names that last, moving, copying and keying."""

import numpy as np
import pytest

from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine


def rows(e):
    return {o["id"]: o for o in e.list_objects()["objects"]}


def middle(e, node, frame=0.0):
    lo, hi = e.field(node, frame).bounds()
    return 0.5 * (lo + hi)


def test_a_second_shape_leaves_the_first_in_the_scene():
    e = Engine()
    a = e.add_shape("field_box", "Table top")
    b = e.add_shape("field_sphere", "Ball")
    r = rows(e)
    assert [r[k]["name"] for k in (a["id"], b["id"])] == ["Table top", "Ball"]
    g = e.scene.graph
    assert g["display"] == b["node"] and SO.shown(g) == [a["node"]] and SO.shown(g, "render") == [a["node"]]
    e.undo()
    assert len(rows(e)) == 1 and e.scene.graph["display"] == a["node"]


def test_an_old_scene_shows_its_one_node_and_adding_keeps_it():
    e = Engine()
    e.create_node("field_box", name="old")
    e.create_node("field_sphere", name="loose")
    e.set_node_flag("old", "display")
    assert SO.shown(e.scene.graph) == [] and SO.KEY not in e.scene.graph
    assert [o["id"] for o in e.list_objects()["objects"]] == ["old"]
    e.add_shape("field_torus")
    assert SO.shown(e.scene.graph) == ["old"]


def test_the_object_moves_along_when_its_chain_grows_and_shrinks():
    e = Engine()
    a = e.add_shape("field_box", "Crate")
    e.create_node("field_shell", name="hollow")
    e.connect(a["node"], "field", "hollow", "field")
    e.set_node_flag("hollow", "display")
    assert rows(e)[a["id"]]["node"] == "hollow" and rows(e)[a["id"]]["name"] == "Crate"
    e.set_node_flag(a["node"], "display")  # looking at an earlier step: it stands in, nothing is drawn twice
    assert rows(e)[a["id"]]["node"] == "hollow" and SO.shown(e.scene.graph) == []
    e.delete_node("hollow")
    assert rows(e)[a["id"]]["node"] == a["node"]


def test_a_cutter_is_a_part_of_what_it_cuts():
    e = Engine()
    a, b = e.add_shape("field_box", "Wall"), e.add_shape("field_sphere", "Hole")
    e.activate_object(a["id"])
    e.create_node("field_boolean", name="cut")
    types = {i.name for i in __import__("orrunfx.core.nodegraph", fromlist=["x"]).NODE_TYPES["field_boolean"].inputs}
    first, second = sorted(types)[:2]
    e.connect(a["node"], "field", "cut", first)
    e.connect(b["node"], "field", "cut", second)
    e.set_node_flag("cut", "display")
    r = rows(e)
    assert r[a["id"]]["node"] == "cut" and r[b["id"]]["inside"] == a["id"] and SO.shown(e.scene.graph) == []


def test_names_last_and_never_repeat():
    e = Engine()
    a, b = e.add_shape("field_box", "Leg"), e.add_shape("field_box", "Leg")
    assert b["name"] == "Leg.001"
    assert e.rename_object(b["id"], "Leg")["name"] == "Leg.001"
    assert e.rename_object(a["id"], "Front leg")["name"] == "Front leg"
    e.create_object("rigid_box", "box1", position=[0, 0, 1], half_extents=[0.1] * 3)
    e.rename_object("box1", "Parcel")
    assert rows(e)["box1"]["name"] == "Parcel" and "box1" in e.scene.object_names()
    with pytest.raises(CommandError):
        e.rename_object(a["id"], "  ")


def test_hidden_objects_leave_the_view_or_the_render():
    e = Engine()
    a, b = e.add_shape("field_box"), e.add_shape("field_sphere")
    e.show_object(a["id"], view=False)
    g = e.scene.graph
    assert SO.shown(g) == [] and SO.shown(g, "render") == [a["node"]]
    e.show_object(b["id"], render=False)
    assert SO.display_shown(e.scene.graph) and not SO.display_shown(e.scene.graph, "render")


def test_picking_is_not_an_undo_step():
    e = Engine()
    a, _b = e.add_shape("field_box"), e.add_shape("field_sphere")
    n = len(e._undo)
    e.activate_object(a["id"])
    assert e.scene.graph["display"] == a["node"] and len(e._undo) == n


def test_move_turn_and_scale_about_the_middle():
    e = Engine()
    a = e.add_shape("field_box", params={"center": [1.0, 0.0, 0.0], "size": [1.0, 0.2, 0.2]})
    out = e.transform_object(a["id"], turn=[0, 0, 90])
    lo, hi = e.field(out["node"]).bounds()
    assert np.allclose(0.5 * (lo + hi), [1, 0, 0], atol=0.05) and hi[1] - lo[1] > 0.95 and hi[0] - lo[0] < 0.6
    e.transform_object(a["id"], move=[0, 2, 0])
    e.transform_object(a["id"], scale=2.0)
    f = e.field(out["node"])
    assert rows(e)[a["id"]]["node"] == out["node"], "one transform step, used again"
    assert f.distance(np.array([[1.0, 2.99, 0.0]]))[0] < 0 < f.distance(np.array([[1.0, 3.05, 0.0]]))[0]


def test_a_turn_about_another_point():
    e = Engine()
    a = e.add_shape("field_sphere", params={"center": [1.0, 0.0, 0.0], "radius": 0.1})
    out = e.transform_object(a["id"], turn=[0, 0, 90], pivot=[0, 0, 0])
    assert np.allclose(middle(e, out["node"]), [0, 1, 0], atol=0.03)


def test_a_box_stretches_along_one_axis_and_a_ball_says_why_not():
    e = Engine()
    a = e.add_shape("field_box")
    e.transform_object(a["id"], scale=[3, 1, 1])
    assert np.allclose(e.scene.graph["nodes"][a["node"]]["params"]["size"], [3, 1, 1])
    b = e.add_shape("field_sphere")
    with pytest.raises(CommandError, match="evenly"):
        e.transform_object(b["id"], scale=[3, 1, 1])


def test_geometry_moves_too():
    e = Engine()
    a = e.add_shape("box_mesh")
    out = e.transform_object(a["id"], move=[0, 0, 1], turn=[0, 0, 30], scale=[2, 1, 1])
    p = np.asarray(e.geometry(out["node"]).P)
    assert np.allclose(0.5 * (p.min(0) + p.max(0)), [0, 0, 1], atol=1e-6)
    assert np.isclose(np.linalg.norm(p[0] - [0, 0, 1]), np.linalg.norm([1, 0.5, 0.5]))


def test_duplicate_copies_the_chain_and_undoes_in_one_step():
    e = Engine()
    a = e.add_shape("field_box", "Leg")
    e.transform_object(a["id"], move=[1, 0, 0])
    b = e.duplicate_object(a["id"], move=[0, 2, 0])
    assert b["name"] == "Leg.001" and np.allclose(middle(e, b["node"]), [1, 2, 0], atol=0.05)
    assert np.allclose(middle(e, rows(e)[a["id"]]["node"]), [1, 0, 0], atol=0.05)
    assert SO.shown(e.scene.graph) == [rows(e)[a["id"]]["node"]]
    e.undo()
    assert len(rows(e)) == 1


def test_a_rigid_box_is_copied_with_its_solver():
    e = Engine()
    e.create_object("rigid_box", "box1", position=[0, 0, 1], half_extents=[0.1] * 3)
    b = e.duplicate_object("box1", move=[1, 0, 0])
    assert {x.name for x in e.scene.rigid_boxes} == {"box1", b["id"]}
    assert np.allclose(next(x.position for x in e.scene.rigid_boxes if x.name == b["id"]), [1, 0, 1])


def test_keys_move_a_shape_over_time():
    e = Engine()
    a = e.add_shape("field_sphere")
    e.key_object(a["id"], 1)
    out = e.transform_object(a["id"], move=[2, 0, 0], frame=25)
    assert np.allclose(middle(e, out["node"], 1), 0, atol=0.05) and np.allclose(middle(e, out["node"], 25), [2, 0, 0], atol=0.05)
    assert 0.2 < middle(e, out["node"], 13)[0] < 1.8


def test_remove_takes_the_steps_but_not_shared_ones():
    e = Engine()
    a, b = e.add_shape("field_box"), e.add_shape("field_sphere")
    e.transform_object(b["id"], move=[1, 0, 0])
    e.remove_object(b["id"])
    assert set(e.scene.graph["nodes"]) & {b["node"], b["node"] + "_place"} == set()
    assert e.scene.graph["display"] == a["node"]


def test_records_are_saved_and_checked(tmp_path):
    e = Engine()
    a, _ = e.add_shape("field_box", "Crate"), e.add_shape("field_sphere")
    e.show_object(a["id"], render=False)
    p = str(tmp_path / "s.orrun")
    e.save_scene(p)
    f = Engine()
    f.load_scene(p)
    assert rows(f) == rows(e)


def test_a_keyed_turn_stays_on_the_spot_between_its_keys():
    """Bots, 2026-12-24: a cube away from the origin swung sideways halfway through a keyed quarter turn."""
    e = Engine()
    made = e.add_shape("field_box", "Cube")
    key = made["id"]
    e.set_node_param(made["node"], "center", [0.2, -0.3, 0.5])
    e.place_object(key, location=[2.0, -0.3, 0.5])
    e.key_object(key, 0.0)
    e.key_object(key, 24.0)
    e.place_object(key, rotation=[0.0, 0.0, 90.0], frame=24.0)
    node = SO.records(e.scene.graph)[key]["node"]
    for f in (0.0, 6.0, 12.0, 18.0, 24.0):
        assert e.object_place(key, f)["location"] == pytest.approx([2.0, -0.3, 0.5], abs=1e-6), f
        assert middle(e, node, f) == pytest.approx([2.0, -0.3, 0.5], abs=0.02), f
    assert 1.0 < e.object_place(key, 12.0)["rotation"][2] < 89.0


def test_a_simulated_object_has_one_show_switch_in_the_list_and_in_its_settings():
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 2.0], half_extents=[0.1, 0.2, 0.3])

    def row():
        return next(o for o in e.list_objects()["objects"] if o["id"] == "crate")

    assert e.show_object("crate", render=False) == {"id": "crate", "view": True, "render": False}
    assert e.get_object_props("crate")["changed"] == ["show_render"] and not row()["render"]
    e.set_object_props("crate", {"show_viewport": False, "show_render": True})
    assert row()["render"] and not row()["view"]
    e.show_object("crate", view=True)
    assert e.get_object_props("crate")["changed"] == []


def test_cutting_keeps_the_name_and_the_place_and_lists_the_cutter_under_it():
    e = Engine()
    a = e.add_shape("field_box", "Crate")["id"]
    e.place_object(a, location=[2.0, 0.0, 1.0])
    b = e.add_shape("field_cylinder", "Drill")["id"]
    e.place_object(b, location=[2.0, 0.0, 1.0])
    undo = len(e._undo)
    got = e.combine_objects(a, b)
    assert len(e._undo) == undo + 1 and got["id"] == a
    r = rows(e)
    assert r[a]["name"] == "Crate" and r[a]["node"] == got["node"] and r[b]["inside"] == a
    assert e.object_place(a)["location"] == pytest.approx([2.0, 0.0, 1.0])  # not where the box was before it was placed
    c = e.add_shape("field_sphere", "Ball")["id"]
    assert e.combine_objects(a, c)["node"] == got["node"], "the same cut takes several cutters"
    e.place_object(a, location=[3.0, 0.0, 1.0])
    assert e.object_place(a)["location"] == pytest.approx([3.0, 0.0, 1.0])
    for bad in ((a, a), (a, b)):
        with pytest.raises(CommandError):
            e.combine_objects(*bad)
    with pytest.raises(CommandError):
        e.combine_objects(a, b, how="glue")
    for _ in range(4):  # the move, the two cuts and the ball
        e.undo()
    assert e.combine_objects(a, b, how="join")["id"] == a


def test_the_land_is_not_moved_by_a_step_that_would_hide_it():
    e = Engine()
    e.create_node("terrain_macro", "hills")
    e.create_node("terrain_to_field", "land")
    e.connect("hills", "terrain", "land", "terrain")
    e.set_node_flag("land", "display")
    n = len(e.scene.graph["nodes"])
    for move in (lambda: e.place_object("land", location=[0, 0, -17]), lambda: e.transform_object("land", move=[0, 0, 1])):
        with pytest.raises(CommandError):
            move()
    assert len(e.scene.graph["nodes"]) == n and e.scene.graph["display"] == "land"


# -- what the review of the first version found (PR 697) ------------------------------------------------

def test_a_cutter_that_collides_is_not_left_solid_in_the_hole():
    e = Engine()
    box, ball = e.add_shape("field_box")["id"], e.add_shape("field_sphere")["id"]
    e.object_collides(box, True)
    e.object_collides(ball, True)
    e.combine_objects(box, ball, "cut")
    assert [c.name for c in e.scene.field_colliders] == [box + SO.COLLIDER]


def test_a_turned_water_box_keeps_its_size():
    e = Engine()
    e.create_node("liquid_body", name="tap", params={"lo": [-1.0, -0.5, 0.0], "hi": [1.0, 0.5, 1.0]})
    e._transform_simulated("tap", np.zeros(3), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.ones(3), None)
    p = e.scene.graph["nodes"]["tap"]["params"]
    assert np.allclose(np.subtract(p["hi"], p["lo"]), [2, 1, 1]) and np.allclose(p["rotation"], [0, 0, 90])


def rigid(e):
    e.create_node("rigid_box", name="crate", params={"position": [0.0, 0.0, 1.0]})
    e.create_node("transform", name="shift")
    e.create_node("rigid_solver", name="solver")
    e.create_node("output", name="out")
    e.connect("crate", "objects", "shift", "objects")
    e.connect("shift", "objects", "solver", "objects")
    e.connect("solver", "state", "out", "solvers")


def test_a_copy_of_a_simulated_box_leaves_the_first_one_wired():
    e = Engine()
    rigid(e)
    made = e.duplicate_object("crate", move=[2.0, 0.0, 0.0])["id"]
    assert {"crate", made} <= set(e.scene.object_names())


def test_a_deleted_box_takes_its_name_and_look_with_it():
    e = Engine()
    rigid(e)
    e.create_node("rigid_box", name="other", params={"position": [3.0, 0.0, 1.0]})
    e.connect("other", "objects", "shift", "objects")
    e.connect("crate", "objects", "solver", "objects")
    e.rename_object("crate", "Red one")
    e.object_look("crate", colour=[1.0, 0.0, 0.0])
    e.delete_object("crate")
    assert "crate" not in SO.records(e.scene.graph)


def test_a_small_move_far_away_counts():
    e = Engine()
    k = e.add_shape("field_sphere")["id"]
    e.transform_object(k, move=[100.0, 0, 0])
    at = e.object_place(k)["location"][0]
    e.transform_object(k, move=[0.0005, 0, 0])
    assert abs(e.object_place(k)["location"][0] - at - 0.0005) < 1e-7


def test_a_refused_copy_leaves_nothing_behind():
    e = Engine()
    k = e.add_shape("field_box")["id"]
    n = len(e.scene.graph["nodes"])
    with pytest.raises(CommandError):
        e.duplicate_object(k, move=[1e30, 0, 0])
    assert len(e.scene.graph["nodes"]) == n


def test_a_stretch_changes_a_keyed_size():
    from orrunfx.core import nodegraph as G
    from orrunfx.core.object_commands import STRETCH

    e = Engine()
    r = e.add_shape("field_box")
    base = next(k for k, v in e.scene.graph["nodes"].items() if v["type"] == "field_box")
    param = STRETCH["field_box"][0][0]
    x = e.scene.graph["nodes"][base]["params"][param][0]
    e.set_keyframe(base, f"{param}.x", 0, x)
    e.transform_object(r["id"], scale=[2, 1, 1], frame=0)
    assert np.isclose(G.Graph(e.scene.graph).channel_value(base, f"{param}.x", 0.0), 2 * x)


def test_the_land_and_what_was_shown_alone_stay_when_something_else_is_picked():
    """Terrain vanished when another object was clicked after opening a scene (judges, 2026-12-28)."""
    e = Engine()
    box = e.add_shape("field_box")["id"]
    e.terrain_start(preset="alpine", wide=500.0)
    e.activate_object(box)
    assert [o["id"] for o in e.list_objects()["objects"]] == [box, "terrain_build"]


def test_a_plain_shape_is_keyed_at_the_location_the_sidebar_shows():
    """The sidebar said Location Z 0.5 and the Graph Editor drew 0 (judges, 2026-12-28)."""
    e = Engine()
    key = e.add_shape("field_box", "Cube")["id"]
    e.place_object(key, location=[1.0, 2.0, 0.5])
    got = e.key_object(key, 0.0)
    keys = {c: a["keys"][0][1] for c, a in got["animation"]["channels"].items()} if "channels" in got["animation"] else got["animation"]
    assert [e.scene.graph["nodes"][got["node"]]["params"]["translate"], e.object_place(key)["location"]] == [[1.0, 2.0, 0.5]] * 2, keys


def test_a_node_that_waits_for_a_wire_does_not_take_the_object_out_of_the_view():
    """Panel lines on a cube made it vanish, and Scatter Plants the land (judges, 2026-12-28)."""
    e = Engine()
    node = e.add_shape("field_box", "Cube")["node"]
    made = e.create_wired_node("field_groove", source=node, output="field", show=True)
    assert made["waits"] == "guide" and e.scene.graph["display"] == node
    e.undo()
    assert list(e.scene.graph["nodes"]) == [node]
    made = e.create_wired_node("field_mirror", source=node, output="field", show=True)
    assert "waits" not in made and e.scene.graph["display"] == made["node"]["id"]


def _of_node_by_hand(g, node):
    """The definition: the object a node ends, else the smallest one it is a step of."""
    ends = {k: r["node"] for k, r in SO.records(g).items() if r.get("node") in g["nodes"]}
    for k, n in ends.items():
        if n == node:
            return k
    into = SO._feeds(g)
    inside = [(len(up), k) for k, n in ends.items() if node in (up := SO.upstream(g, n, into))]
    return min(inside)[1] if inside else None


def test_who_owns_each_node_and_what_uses_what():
    """Asked about a whole graph at once (a set of 2,400 objects), the answers are the ones asked one by one."""
    from orrunfx.core import attach as AT

    e = Engine()
    ids = [e.add_shape(k, n) for k, n in (("field_box", "Crate"), ("field_sphere", "Ball"), ("field_torus", "Ring"))]
    e.create_node("field_boolean", "join")
    for r, s in zip(ids[:2], ("a", "b"), strict=True):
        e.connect(r["node"], "field", "join", s)
    e.set_node_flag("join", "display")
    e.create_node("field_box", "loose")
    g = e.scene.graph
    owners = SO.Owners(g)
    assert [owners.of(k) for k in g["nodes"]] == [_of_node_by_hand(g, k) for k in g["nodes"]] == [SO.of_node(g, k) for k in g["nodes"]]
    assert owners.of(None) is None and owners.of("nothing") is None
    ends = {k: r["node"] for k, r in SO.records(g).items()}
    held = {k: SO.upstream(g, n, SO._feeds(g)) for k, n in ends.items()}
    want = {k: min(over, key=lambda o: len(held[o])) for k, n in ends.items() if (over := [o for o in ends if o != k and n in held[o]])}
    assert SO.parents(g) == want
    assert AT.starts(g, g["nodes"]) == {k: g["nodes"][AT.chain(g, k)[-1]]["type"] for k in g["nodes"]}


def test_the_window_is_told_only_about_the_nodes_that_changed():
    e = Engine()
    e.new_scene()
    for i in range(4):
        e.create_node("field_box", f"b{i}")
    was = e.graph_shown()
    assert was == e.describe_graph()

    def told_anew(change):
        nonlocal was
        change()
        now = e.graph_shown()
        assert now == e.describe_graph()
        before = {n["id"]: n for n in was["nodes"]}
        was = now
        return [n["id"] for n in now["nodes"] if before.get(n["id"]) is not n]

    assert told_anew(lambda: None) == []
    assert told_anew(lambda: e.set_node_param("b1", "size", [1.0, 2.0, 3.0])) == ["b1"]
    assert told_anew(lambda: e.set_node_flag("b2", "display")) in (["b2"], ["b2", "b3"], ["b0", "b2"])
    assert told_anew(lambda: e.delete_node("b0")) == [] and "b0" not in e._told
    assert told_anew(e.undo) == ["b0"]


def test_many_objects_asked_for_in_one_pass_look_through_the_graph_once(monkeypatch):
    from orrunfx.core import nodegraph as G

    e = Engine()
    ks = [e.add_shape("field_box", f"B{i}")["node"] for i in range(5)]
    alone = [e.field(k).bounds() for k in ks]
    e._geo_cache.clear()
    looks, was = [], G.Graph._data_links
    monkeypatch.setattr(G.Graph, "_data_links", lambda self: looks.append(1) or was(self))
    with e.one_pass(e.scene.graph, 0.0):
        together = [e.field(k).bounds() for k in ks]
    assert len(looks) == 1
    assert np.array_equal(alone, together)
    e.field(ks[0], 1.0)  # after it, and at another frame, each looks for itself again
    assert len(looks) == 2


def test_one_pass_goes_on_when_a_place_can_not_be_worked_out(monkeypatch):
    from orrunfx.core import nodegraph as G
    from orrunfx.core import scene_view

    e = Engine()
    k = e.add_shape("field_box", "B")["node"]
    was = scene_view.for_picture

    def broken(*a, **kw):
        raise G.GraphError("division by zero")

    monkeypatch.setattr(scene_view, "for_picture", broken)
    with e.one_pass(e.scene.graph, 0.0):
        assert e.field(k) is None
        monkeypatch.setattr(scene_view, "for_picture", was)
        assert e.field(k) is not None
