# SPDX-License-Identifier: GPL-3.0-or-later
"""Object > Apply, Set Origin and Snap: numbers change, the picture doesn't."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine

L, R = [1.0, -2.0, 0.7], [20.0, -35.0, 50.0]
PTS = np.random.default_rng(0).uniform(-1.5, 1.5, (3000, 3)) + L


def scene(kind="field_box"):
    """A placed shape (its center is off the origin) and a cup hung on it."""
    e = Engine()
    key = e.add_shape(kind)["id"]
    e.place_object(key, location=L, rotation=R, scale=2.0)
    cup = e.add_shape("field_sphere")["id"]
    e.place_object(cup, location=[1.5, 0.0, 3.0])
    e.attach_object(cup, key)
    return e, key, cup


def shape(e, key, frame=0.0):
    from orrunfx.core import scene_objects as SO

    return e.field(SO.end_of(e.scene.graph, key), frame=frame).distance(PTS)


def world(e, key):
    return e._places(0.0).place(key)  # noqa: SLF001


@pytest.mark.parametrize("what,reads", [
    ("location", ([0, 0, 0], R, 2.0)), ("rotation", (L, [0, 0, 0], 2.0)), ("scale", (L, R, 1.0)),
    (["rotation", "scale"], (L, [0, 0, 0], 1.0)), ("all", ([0, 0, 0], [0, 0, 0], 1.0)),
])  # fmt: skip
def test_apply_reads_zero_and_moves_nothing(what, reads):
    e, key, cup = scene()
    was, hung = shape(e, key), world(e, cup)
    e.apply_transforms([key], what)
    p = e.object_place(key)
    np.testing.assert_allclose(p["location"], reads[0], atol=1e-7)
    np.testing.assert_allclose(p["rotation"], reads[1], atol=1e-7)
    np.testing.assert_allclose(p["scale"], [reads[2]] * 3, atol=1e-9)
    np.testing.assert_allclose(shape(e, key), was, atol=1e-7)
    np.testing.assert_allclose(world(e, cup), hung, atol=1e-7)
    e.undo()
    np.testing.assert_allclose(e.object_place(key)["location"], L, atol=1e-9)
    np.testing.assert_allclose(world(e, cup), hung, atol=1e-7)


def test_an_applied_shape_is_placed_like_any_other_and_what_hangs_on_it_follows():
    e, key, cup = scene()
    e.apply_transforms([key])
    was, hung = shape(e, key), world(e, cup)
    e.place_object(key, location=[0.0, 0.0, 1.0])
    np.testing.assert_allclose(world(e, cup)[:3, 3] - hung[:3, 3], [0, 0, 1], atol=1e-7)
    e.place_object(key, location=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 90.0])  # about the world's origin, where its own is now
    np.testing.assert_allclose(e.object_middle(key), [0, 0, 0], atol=1e-7)
    turned = PTS @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    from orrunfx.core import scene_objects as SO

    np.testing.assert_allclose(e.field(SO.end_of(e.scene.graph, key)).distance(turned), was, atol=1e-7)


@pytest.mark.parametrize("to", ["geometry", "mass", "world", [0.5, 0.25, -1.0]])
def test_set_origin_moves_only_the_origin(to):
    e, key, cup = scene("field_cone")
    was, hung = shape(e, key), world(e, cup)
    for _ in range(2):  # a second time changes the same step
        e.set_origins([key], to)
        np.testing.assert_allclose(shape(e, key), was, atol=1e-7)
        np.testing.assert_allclose(world(e, cup), hung, atol=1e-6)
    p = e.object_place(key)
    np.testing.assert_allclose(p["rotation"], R, atol=1e-7)
    np.testing.assert_allclose(world(e, key)[:3, 3], p["location"], atol=1e-7)
    if not isinstance(to, str) or to == "world":
        np.testing.assert_allclose(p["location"], [0, 0, 0] if to == "world" else to, atol=1e-7)
    assert sum("applied" in n["params"] and n["params"]["applied"] for n in e.scene.graph["nodes"].values()) == 1
    before = np.array(p["location"])
    e.transform_object(key, turn=[0.0, 90.0, 0.0])  # it turns about its origin
    np.testing.assert_allclose(e.object_place(key)["location"], before, atol=1e-7)


def test_origin_and_apply_of_a_shape_that_hangs_on_another():
    e, key, cup = scene()
    e.place_object(cup, rotation=[0.0, 0.0, 30.0])
    e.transform_object(key, turn=[0.0, 0.0, 40.0])  # so the parent carries it by more than nothing
    was = shape(e, cup)
    e.set_origins([cup], [0.2, 0.3, 0.4])
    np.testing.assert_allclose(world(e, cup)[:3, 3], [0.2, 0.3, 0.4], atol=1e-7)
    np.testing.assert_allclose(shape(e, cup), was, atol=1e-7)
    e.apply_transforms([cup])
    np.testing.assert_allclose(shape(e, cup), was, atol=1e-7)


def test_a_mesh_stretched_along_one_axis():
    e = Engine()
    e.create_node("box_mesh", "crate", {})
    e.set_node_flag("crate", "display")
    e.place_object("crate", location=L, rotation=R, scale=[1.0, 2.0, 0.5])
    key = e.scene.graph["display"]
    P = np.array(e.geometry(key).P)
    with pytest.raises(CommandError, match="together"):
        e.apply_transforms([key], "rotation")
    e.apply_transforms([key], ["rotation", "scale"])
    np.testing.assert_allclose(e.geometry(e.scene.graph["display"]).P, P, atol=1e-5)
    np.testing.assert_allclose(e.object_place(key)["scale"], [1, 1, 1])
    e.set_origins([key], "world")
    np.testing.assert_allclose(e.geometry(e.scene.graph["display"]).P, P, atol=1e-5)


def test_keys_are_not_applied_and_turn_the_same_way_after_a_new_origin():
    e, key, _cup = scene()
    e.key_object(key, 0.0)
    e.place_object(key, rotation=[0.0, 0.0, 90.0], frame=10.0)
    e.key_object(key, 10.0)
    with pytest.raises(CommandError, match="keys"):
        e.apply_transforms([key])
    was = [shape(e, key, f) for f in (0.0, 5.0, 10.0)]
    e.set_origins([key], "world")
    for f, d in zip((0.0, 5.0, 10.0), was, strict=True):
        np.testing.assert_allclose(shape(e, key, f), d, atol=1e-6)


def test_edit_mode_and_apply_go_together():
    e, key, _cup = scene()
    from orrunfx.core import scene_objects as SO

    node = SO.end_of(e.scene.graph, key)
    e.apply_transforms([key], ["rotation", "scale"])
    node = SO.end_of(e.scene.graph, key)
    edge = e.field_features(node, "edge")["features"][0]["name"]
    r = e.field_edit_op(node, "bevel", edge, 0.02)
    assert r["rows"][0]["status"] == "ok"
    np.testing.assert_allclose(e.object_place(key)["location"], L, atol=1e-7)


def test_snap():
    e = Engine()
    a, b = e.add_shape("field_box")["id"], e.add_shape("field_sphere")["id"]
    e.place_object(a, location=[1.3, -0.6, 2.2])
    e.place_object(b, location=[4.0, 4.0, 4.0])
    e.snap_objects([a], "grid", step=0.5)
    np.testing.assert_allclose(e.object_place(a)["location"], [1.5, -0.5, 2.0])
    e.snap_objects([a, b], "active")
    np.testing.assert_allclose(e.object_place(a)["location"], [4.0, 4.0, 4.0])
    e.snap_objects([a, b], "world")
    np.testing.assert_allclose(e.object_place(b)["location"], [0.0, 0.0, 0.0])
    with pytest.raises(CommandError):
        e.snap_objects([a], "active")
    e.undo()
    np.testing.assert_allclose(e.object_place(b)["location"], [4.0, 4.0, 4.0])


def test_a_shape_with_a_set_origin_still_stretches_and_its_origin_stays():
    e = Engine()
    key = e.add_shape("field_box")["id"]
    e.place_object(key, location=[1.0, 0.0, 0.5], rotation=[0.0, 0.0, 90.0])
    e.set_origins([key], [1.0, 0.5, 0.5])  # the middle of a side
    e.apply_transforms([key], "rotation")
    lo, hi = e.object_box(key, 0.0)
    e.transform_object(key, scale=[1.0, 2.0, 1.0])
    new_lo, new_hi = e.object_box(key, 0.0)
    np.testing.assert_allclose(new_hi - new_lo, (hi - lo) * [1.0, 2.0, 1.0], atol=0.03)  # (a box is given with a margin)
    np.testing.assert_allclose((new_hi[1] - 0.5, 0.5 - new_lo[1]), (2 * (hi[1] - 0.5), 2 * (0.5 - lo[1])), atol=0.03)
    np.testing.assert_allclose(e.object_place(key)["location"], [1.0, 0.5, 0.5], atol=1e-7)


def test_an_expression_is_not_applied():
    e, key, _cup = scene()
    from orrunfx.core import scene_objects as SO

    e.set_expression(SO.end_of(e.scene.graph, key), "rotate.z", "30")
    for call in (lambda: e.apply_transforms([key], "rotation"), lambda: e.set_origins([key], "world")):
        with pytest.raises(CommandError, match="expression"):
            call()


def test_a_child_snapped_before_its_parent_lands_on_the_point_too():
    e, key, cup = scene()
    e.snap_objects([cup, key], "world")
    for k in (cup, key):
        np.testing.assert_allclose(world(e, k)[:3, 3], 0.0, atol=1e-7)


def test_the_center_of_mass_of_a_mesh_is_that_of_its_volume():
    e = Engine()
    e.create_node("box_mesh", "crate", {})
    e.set_node_flag("crate", "display")
    e.place_object("crate", location=L)
    key = e.scene.graph["display"]
    g = e.geometry(key)
    e.set_origins([key], "mass")
    np.testing.assert_allclose(world(e, key)[:3, 3], 0.5 * (g.P.min(0) + g.P.max(0)), atol=1e-5)


@pytest.mark.parametrize("what", ["location", "scale", "all"])
def test_a_shape_that_was_never_moved(what):
    """A new cube stands on the ground, not in the middle of its own space: Apply and Set Origin sank it by half (testers, round ten)."""
    pts = np.random.default_rng(1).uniform(-1.5, 1.5, (2000, 3))
    for do in (lambda e, k: e.apply_transforms([k], what), lambda e, k: e.set_origins([k], "geometry"), lambda e, k: e.set_origins([k], "world")):
        e = Engine()
        key = e.add_shape("field_box", params={"center": [0.0, 0.0, 0.5]})["id"]
        was = e.field(key).distance(pts)
        do(e, key)
        assert np.allclose(e.field(e.scene.graph["display"]).distance(pts), was, atol=1e-6)


@pytest.mark.parametrize(("kind", "param", "want"), [("field_box", "size", [2.0, 2.0, 2.0]), ("field_sphere", "radius", 1.0), ("field_cylinder", "height", 2.0)])
def test_an_applied_scale_is_in_the_shapes_own_size(kind, param, want):
    e = Engine()
    key = e.add_shape(kind, params={"center": [0.0, 0.0, 0.5]})["id"]
    e.place_object(key, location=[1.0, 0.0, 0.0], rotation=[0.0, 30.0, 0.0], scale=2.0)
    was = e.field(e.scene.graph["display"]).distance(PTS)
    e.apply_transforms([key], "all")
    assert e.scene.graph["nodes"][key]["params"][param] == want
    assert np.allclose(e.field(e.scene.graph["display"]).distance(PTS), was, atol=1e-6)


def test_a_cylinder_grows_across_without_getting_taller():
    e = Engine()
    key = e.add_shape("field_cylinder")["id"]
    assert e.stretch_axes(key, 0) == [0, 1] and e.stretch_axes(key, 2) == [2] and e.stretch_axes(e.add_shape("field_sphere")["id"], 0) == [0, 1, 2]
    e.transform_object(key, scale=[2.0, 2.0, 1.0])
    p = e.scene.graph["nodes"][key]["params"]
    assert (p["radius"], p["height"]) == (0.5, 1.0)


@pytest.mark.parametrize("what", ["location", "rotation", "scale", ["rotation", "scale"], "all", "geometry", "world", "mass"])
def test_a_crate_turned_before_a_hole_was_cut_in_it_stays_where_it_is(what):
    e = Engine()
    key, tool = e.add_shape("field_box")["id"], e.add_shape("field_cylinder")["id"]
    e.place_object(key, location=L, rotation=[0.0, 0.0, 30.0], scale=2.0)
    e.place_object(tool, location=[1.2, -2.0, 1.0], rotation=[10.0, 0.0, 0.0], scale=0.5)
    e.combine_objects(key, tool)
    e.place_object(key, rotation=[5.0, 0.0, 40.0])
    was, read = shape(e, key), e.object_place(key)
    if what in ("geometry", "world", "mass"):
        e.set_origins([key], what)
        np.testing.assert_allclose(e.object_place(key)["rotation"], read["rotation"], atol=1e-6)
        np.testing.assert_allclose(e.object_place(key)["scale"], read["scale"], atol=1e-6)
    else:
        e.apply_transforms([key], what)
        p, all_ = e.object_place(key), what == "all"
        np.testing.assert_allclose(p["rotation"], [0, 0, 0] if all_ or "rotation" in what else read["rotation"], atol=1e-6)
        np.testing.assert_allclose(p["scale"], [1, 1, 1] if all_ or "scale" in what else read["scale"], atol=1e-6)
    np.testing.assert_allclose(shape(e, key), was, atol=1e-6)


def test_applying_a_scale_leaves_another_object_that_uses_the_shape_alone():
    e = Engine()
    key = e.add_shape("field_box")["id"]
    other = e.create_node("field_offset", "Other")
    other = other["name"] if isinstance(other, dict) and "name" in other else "Other"
    e.connect(key, "field", other, "field")
    e.place_object(key, scale=2.0)
    was = e.field(other).distance(PTS)
    e.apply_transforms([key], "scale")
    np.testing.assert_allclose(e.field(other).distance(PTS), was, atol=1e-9)


@pytest.mark.parametrize("what", [[{}], [[]], {}, [], [None], "sideways", 3])
def test_apply_says_what_it_takes(what):
    e = Engine()
    key = e.add_shape("field_box")["id"]
    with pytest.raises(CommandError, match="what (is location|must be)"):
        e.apply_transforms([key], what=what)


def test_a_solver_is_no_object_to_apply_key_or_duplicate():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1)
    solver = e.create_node("rigid_solver")
    name = solver if isinstance(solver, str) else solver["id"]
    with pytest.raises(CommandError, match="has no transform of its own"):
        e.apply_transforms([name])
    with pytest.raises(CommandError, match="can't be keyed as a whole"):
        e.key_object(name, 1.0)
    with pytest.raises(CommandError, match="can't be duplicated"):
        e.duplicate_object(name)
    with pytest.raises(CommandError, match="has no place of its own"):
        e.place_object(name, location=[1.0, 0.0, 0.0])


def test_a_light_or_feathers_given_the_wrong_kind_of_value_say_so():
    e = Engine()
    key = e.add_shape("field_sphere")["id"]
    for place in ({"target": [1, 2]}, {"position": [1.0]}):
        with pytest.raises(CommandError, match=r"is \[x, y, z\]"):
            e.add_light("area", **place)
    with pytest.raises(CommandError, match="kinds is a list"):
        e.add_feathers(key, kinds=[{"a": 1}])
