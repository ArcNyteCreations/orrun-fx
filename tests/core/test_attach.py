# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects that move with another one, groups, and several at once (docs/ATTACH.md)."""

import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core import attach as AT
from orrunfx.core import scene_objects as SO
from orrunfx.core import scene_view
from orrunfx.core.commands import CommandError, Engine

BLENDER = Path(__file__).parents[1] / "data" / "blender" / "parenting.json"  # made by tests/data/blender/parenting.py in Blender 4.0.2


def mid(e, key, frame=0.0):
    lo, hi = e.object_box(key, frame)
    return 0.5 * (lo + hi)


def matrix(e, key, frame=0.0):
    return np.array(e.object_attachment(key, frame)["matrix"])


def two(kind="field_box"):
    e = Engine()
    a = e.add_shape(kind, "Hand", {"center": [0.0, 0.0, 1.0]})["id"]
    b = e.add_shape(kind, "Cup", {"center": [0.5, 0.0, 1.0], **({"size": [0.1, 0.1, 0.1]})})["id"]
    return e, a, b


def test_the_same_places_as_blender():
    want = json.loads(BLENDER.read_text())
    e = Engine()
    own = {"a": ((1, 2, 3), (20, -35, 50), 1), "b": ((-1, 0.5, 2), (10, 70, -20), 2), "c": ((0.3, 0.2, 0.1), (5, 15, 25), 1), "d": ((2, 0, 0), (0, 0, 40), 1)}
    k = {}
    for n, (at, turn, size) in own.items():
        k[n] = e.add_shape("box_mesh", n)["id"]
        e.place_object(k[n], list(at), list(turn), size)
    e.attach_object(k["b"], k["a"])
    e.attach_object(k["c"], k["b"])
    # Blender's "without inverse": the child's own place is read in the parent's space
    from orrunfx.scene import object_props as OP

    e._edit("without inverse", lambda g: OP.apply(g.data, k["d"], "shape", {"parent": k["b"]}))

    def same(when):
        for n in "abcd":
            assert np.allclose(matrix(e, k[n]), want[when][n], atol=2e-5), (when, n)

    same("attached")
    e.place_object(k["a"], [4, -1, 0], [0, 30, 110])
    same("parent moved")
    e.place_object(k["b"], scale=[1, 3, 0.5])  # uneven: what hangs on it is sheared, as there
    same("uneven")
    P = np.array([[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    M = np.array(want["uneven"]["c"])
    assert np.allclose(np.asarray(e.geometry(e._shape(k["c"])[1]).P), P @ M[:3, :3].T + M[:3, 3], atol=2e-5)  # and so are its points


@pytest.mark.parametrize("kind", ["field_box", "box_mesh"])
def test_a_child_stays_then_follows(kind):
    e, a, b = two(kind)
    at = mid(e, b)
    e.attach_object(b, a)
    assert np.allclose(mid(e, b), at)
    e.transform_object(a, move=[0, 0, 1])
    assert np.allclose(mid(e, b), at + [0, 0, 1])
    e.transform_object(a, turn=[0, 0, 90])  # about the hand
    assert np.allclose(mid(e, b), [0.0, 0.5, 2.0], atol=1e-5)
    e.transform_object(b, move=[1, 0, 0])  # moved in the world, whatever carries it
    assert np.allclose(mid(e, b), [1.0, 0.5, 2.0], atol=1e-5)
    e.undo(), e.undo(), e.undo(), e.undo()
    assert not AT.attached(e.scene.graph)


def test_jump_onto_it_and_let_go():
    e, a, b = two()
    e.attach_object(b, a, keep=False)
    assert np.allclose(mid(e, b), mid(e, a))
    e.transform_object(a, move=[0, 2, 0], turn=[0, 0, 30])
    was = matrix(e, b)
    e.detach_object(b)
    assert np.allclose(matrix(e, b), was, atol=1e-7) and "props" not in e.scene.graph  # it went into its own place
    e.undo()
    e.detach_object(b, keep=False)
    assert np.allclose(mid(e, b), [0.5, 0, 1])


def test_picked_up_handed_on_and_put_down():
    e = Engine()
    left, right, cup = (e.add_shape("field_sphere", n, {"center": c, "radius": 0.1})["id"] for n, c in (("L", [0, 0, 1]), ("R", [2, 0, 1]), ("Cup", [0, 1, 0])))
    for k, v in ((left, [0, 0, 1]), (right, [0, 3, 0])):
        e.key_object(k, 0, "location")
        e.transform_object(k, move=v, frame=48)
    e.attach_object(cup, left, frame=12, from_here=True)
    e.attach_object(cup, right, frame=24, from_here=True)
    e.detach_object(cup, frame=36, from_here=True)
    path = np.array([mid(e, cup, f) for f in np.arange(0, 60, 0.25)])
    assert np.allclose(path[:48], [0, 1, 0], atol=1e-5) and np.allclose(path[4 * 36:], path[-1])
    assert np.abs(np.diff(path, axis=0)).max() < 0.05  # no jump anywhere
    assert path[4 * 24][2] > 0.1 and path[-1][1] > 1.5  # up with the left, along with the right
    assert [c["frame"] for c in e.object_attachment(cup)["changes"]] == [None, 12, 24, 36]
    # another pick-up put in between: what comes later still takes over without a jump
    e.attach_object(cup, right, frame=6, from_here=True)
    path = np.array([mid(e, cup, f) for f in np.arange(0, 60, 0.25)])
    assert np.abs(np.diff(path, axis=0)).max() < 0.05


def test_only_its_place():
    e, a, b = two()
    e.attach_object(b, a, takes=[True, False, False])
    e.transform_object(a, move=[0, 0, 1], turn=[0, 0, 90])
    assert np.allclose(mid(e, b), [0.5, 0, 2]) and np.allclose(matrix(e, b)[:3, :3], np.eye(3))


def test_what_can_not_be_is_refused_and_changes_nothing():
    e, a, b = two()
    c = e.add_shape("field_box", "C")["id"]
    e.attach_object(b, a)
    e.attach_object(c, b)
    was = e.scene.graph
    for bad in (lambda: e.attach_object(a, c), lambda: e.attach_object(a, a), lambda: e.attach_object(a, "nobody"),
                lambda: e.attach_object(b, a, part="hand"), lambda: e.set_object_props(a, {"parent": c}),
                lambda: e.detach_object(a), lambda: e.attach_object(b, a, takes=[False] * 3)):  # fmt: skip
        with pytest.raises(CommandError):
            bad()
    assert e.scene.graph is was or e.scene.graph == was


def test_a_scene_that_attaches_nothing_cooks_as_before():
    e, a, b = two()
    g = e.scene.graph
    assert scene_view.for_picture(g, e.scene, 3.0) is g
    e.group_objects([a, b], "Props")
    g = e.scene.graph
    assert scene_view.for_picture(g, e.scene, 3.0) is g


def test_it_says_that_it_moves():
    from orrunfx.core import nodegraph as G

    e, a, b = two()
    e.attach_object(b, a)
    end = e._shape(b)[1]
    assert not G.Graph(e.scene.graph).time_dependent(end)
    k0 = e.node_key(end, 0, e.scene.graph)
    e.key_object(a, 0)
    e.transform_object(a, move=[1, 0, 0], frame=10)
    assert G.Graph(e.scene.graph).time_dependent(e._shape(b)[1]) and e.node_key(end, 5, e.scene.graph) != k0


def test_letting_go_of_a_keyed_child_keeps_its_whole_way():
    e, a, b = two()
    e.key_object(b, 0)
    e.transform_object(b, move=[0, 1, 0], turn=[0, 0, 40], frame=20)
    e.transform_object(a, move=[1, 2, 3], turn=[10, 20, 30])
    e.attach_object(b, a, keep=False)
    was = [matrix(e, b, f) for f in range(0, 21, 5)]
    e.detach_object(b)
    assert not AT.attached(e.scene.graph)
    assert np.allclose(was[0], matrix(e, b, 0), atol=1e-6) and np.allclose(was[-1], matrix(e, b, 20), atol=1e-6)
    assert np.allclose([m[:3, 3] for m in was], [matrix(e, b, f)[:3, 3] for f in range(0, 21, 5)], atol=1e-6)


def test_deleting_what_it_hangs_on_leaves_it_there():
    e, a, b = two()
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 1])
    at = mid(e, b)
    n = len(e._undo)
    e.remove_object(a)
    assert np.allclose(mid(e, b), at) and len(e._undo) == n + 1
    e.undo()
    assert AT.parents_of(e.scene.graph, b) == [a]


def test_on_points_of_a_mesh():
    e = Engine()
    a = e.add_shape("box_mesh", "Box")["id"]
    b = e.add_shape("field_sphere", "Bead", {"center": [0, 0, 0], "radius": 0.05})["id"]
    e.attach_object(b, a, part="7", keep=False)
    assert np.allclose(mid(e, b), [0.5, 0.5, 0.5])
    e.attach_object(b, a, part="4, 5, 6")
    e.transform_object(a, turn=[0, 90, 0])
    assert np.allclose(mid(e, b), [0.5, 0.5, -0.5], atol=1e-5)
    with pytest.raises(CommandError):
        e.attach_object(b, a, part="4, 5")


def test_an_empty_holds_several():
    e, a, b = two()
    h = e.add_empty("Both", holds=[a, b])
    assert np.allclose(mid(e, h["id"]), e._shared_middle([a, b], 0)) and set(AT.children(e.scene.graph, h["id"])) == {a, b}
    pa, pb = mid(e, a), mid(e, b)
    e.transform_object(h["id"], move=[0, 0, 5])
    assert np.allclose(mid(e, a), pa + [0, 0, 5]) and np.allclose(mid(e, b), pb + [0, 0, 5])
    assert not len(e.geometry(e._shape(h["id"])[1]).P)


# -- several at once ---------------------------------------------------------------------------------------------------
def test_several_turn_about_their_middle_each_or_the_last():
    e, a, b = two()
    n, c = len(e._undo), e._shared_middle([a, b], 0)[0]
    e.transform_objects([a, b], turn=[0, 0, 180])
    assert len(e._undo) == n + 1
    assert np.allclose(mid(e, a), [2 * c, 0, 1], atol=1e-5) and np.allclose(mid(e, b), [2 * c - 0.5, 0, 1], atol=1e-5)
    e.undo()
    e.transform_objects([a, b], scale=2, pivot="own")
    assert np.allclose(mid(e, b), [0.5, 0, 1])
    e.undo()
    e.transform_objects([b, a], turn=[0, 0, 90], pivot="active")
    assert np.allclose(mid(e, a), [0, 0, 1], atol=1e-6) and np.allclose(mid(e, b), [0, 0.5, 1], atol=1e-5)


def test_a_parent_and_its_child_move_once():
    e, a, b = two()
    e.attach_object(b, a)
    e.transform_objects([a, b], move=[1, 0, 0])
    assert np.allclose(mid(e, b), [1.5, 0, 1])


def test_simulated_and_shapes_together():
    e, a, _ = two()
    e.create_object("rigid_box", "crate", position=[0, 0, 3], half_extents=[0.2] * 3)
    n = len(e._undo)
    e.transform_objects([a, "crate"], move=[0, 1, 0])
    assert len(e._undo) == n + 1 and np.allclose(e.scene.find("crate").position, [0, 1, 3]) and np.allclose(mid(e, a), [0, 1, 1])
    e.undo()
    assert np.allclose(e.scene.find("crate").position, [0, 0, 3]) and np.allclose(mid(e, a), [0, 0, 1])


def test_copies_hang_on_each_other():
    e, a, b = two()
    e.attach_object(b, a)
    e.group_objects([a, b], "Set")
    n = len(e._undo)
    got = e.duplicate_objects([a, b], move=[3, 0, 0])["copies"]
    assert len(e._undo) == n + 1
    assert AT.parents_of(e.scene.graph, got[b]) == [got[a]] and np.allclose(mid(e, got[b]), [3.5, 0, 1])
    assert len(e.list_groups()["groups"][0]["objects"]) == 4
    e.remove_objects(list(got.values()))
    assert set(e.scene.graph["props"]) == {a, b}
    e.key_objects([a, b], 0)
    e.show_objects([a, b], view=False)
    assert not any(o["view"] for o in e.list_objects()["objects"])


# -- groups ------------------------------------------------------------------------------------------------------------------
def test_groups_hide_rename_nest_and_go():
    e, a, b = two()
    e.group_objects([a, b], "Kitchen")
    e.group_objects([b], "Cups", inside="Kitchen")
    data = lambda: e.scene.graph  # noqa: E731
    e.set_group("Kitchen", view=False)
    assert SO.shown(data()) == [] and not SO.display_shown(data())
    e.set_group("Kitchen", view=True, render=False, rename="Room")
    assert SO.display_shown(data()) and not SO.display_shown(data(), "render")
    rows = {r["name"]: r for r in e.list_groups()["groups"]}
    assert rows["Cups"]["inside"] == "Room" and set(rows["Room"]["objects"]) == {a, b}
    with pytest.raises(CommandError):
        e.set_group("Room", inside="Cups")
    e.ungroup_objects([b], "Room")
    assert not SO.display_shown(data(), "render")  # Cups lies in Room, which is off
    e.remove_group("Room")
    assert SO.display_shown(data(), "render") and e.list_groups()["groups"][0]["inside"] is None
    e.remove_group("Cups", objects=True)
    assert [o["id"] for o in e.list_objects()["objects"]] == [a]


def test_a_simulated_object_goes_by_its_group():
    from orrunfx.render.object_settings import gone

    e = Engine()
    e.create_object("rigid_box", "crate")
    e.group_objects(["crate"], "Boxes")
    e.set_group("Boxes", render=False)
    assert gone(e.scene, view=False) == {"crate"} and not gone(e.scene, view=True)


def test_find():
    e, a, b = two()
    e.attach_object(b, a)
    e.group_objects([b], "G")
    f = lambda *x, **k: e.find_objects(*x, **k)["objects"]  # noqa: E731
    assert f() == [a, b] and f("children", a) == [b] and f("parent", b) == [a] and f("group", "G") == [b] and f("name", pattern="c*") == [b]
    assert f("kind", a) == [a, b]


# -- cameras, lamps, simulations, files ------------------------------------------------------------------------------------------
def test_a_lamp_and_what_the_picture_gets():
    from orrunfx.core.lighting_commands import scene_look

    e, a, _ = two()
    e.add_light("point", "lantern", position=[0, 0, 2], target=[0, 0, 0])
    e.attach_object("lantern", a)
    e.key_object(a, 0)
    e.transform_object(a, move=[0, 4, 0], frame=10)
    look = scene_look(e.scene)
    assert AT.carry_look(look, e.scene, 0) == look
    li = next(x for x in AT.carry_look(look, e.scene, 10).lights if x.name == "lantern")
    assert np.allclose(li.position, [0, 4, 2])
    e.set_light("lantern", rename="torch")
    assert AT.lamps(e.scene) == ["light:torch"]
    e.detach_object("torch", frame=10)
    assert np.allclose(next(x for x in scene_look(e.scene).lights if x.name == "torch").position, [0, 4, 2])
    e.remove_light("torch")
    assert not AT.attached(e.scene.graph)


def test_a_carried_collider_is_where_the_picture_is():
    from orrunfx.solvers.animated import sample
    from orrunfx.scene.scene import AnimatedBox

    e, a, b = two()
    e.key_object(a, 0)
    e.transform_object(a, move=[0, 0, 1], turn=[0, 0, 90], frame=24)
    e.attach_object(b, a)
    e.object_collides(b)
    s = AT.for_sim(e.scene)
    c = s.field_colliders[0]
    for f in (0, 7, 24, 40):
        p, q = sample(AnimatedBox("c", (0, 0, 0), c.keys), f / 24.0)
        own = np.array([0.5, 0, 1.0])
        assert np.allclose(AT.quat_matrix(q) @ own + p, mid(e, b, f), atol=1e-4), f
    e.create_object("rigid_box", "crate")
    with pytest.raises(CommandError):
        e.attach_object(b, "crate")


def test_forces_and_boxes_ride():
    from orrunfx.coupling.forces import at_frame, pose

    e, a, _ = two()
    e.key_object(a, 0)
    e.transform_object(a, move=[2, 0, 0], frame=10)
    fan = e.create_force("fan")["name"] if "fan" in str(e.list_force_presets()) else e.create_force("wind")["name"]
    x0 = np.array(e.scene.find(fan).position)
    e.attach_object(fan, a)
    f = next(o for o in AT.for_sim(e.scene).forces if o.name == fan)
    assert np.allclose(pose(at_frame(f, 10))[0], x0 + [2, 0, 0], atol=1e-6)
    e.create_object("rigid_box", "crate", position=[0, 0, 3])
    e.attach_object(fan, "crate")
    f = next(o for o in AT.for_sim(e.scene).forces if o.name == fan)
    assert f.attach_to == "crate" and np.allclose(f.position, x0 - [0, 0, 3])
    e.create_object("rigid_box", "tilted", position=[0, 0, 3], rotation=[90, 0, 0])
    e.create_object("gas_source", "jet", center=[0, 0, 3], speed=10.0)
    e.attach_object("jet", "tilted")
    s = next(o for o in AT.for_sim(e.scene).gas_sources if o.name == "jet")
    assert np.allclose(s.rotation, [-90, 0, 0], atol=1e-4)  # in the tilted box's frame, so that it still blows up


@pytest.mark.usefixtures("vulkan")
def test_on_a_falling_box():
    e, _, b = two()
    e.create_object("rigid_box", "crate", position=[0.5, 0, 2], half_extents=[0.1] * 3)
    e.attach_object(b, "crate")
    with pytest.raises(CommandError):
        e.detach_object(b, frame=9, from_here=True)
    e.step(5) if hasattr(e, "step") else e.run_frames(5)
    fell = e.motion.at("crate", 5)[2] - 2.0
    assert fell < -0.1 and np.allclose(mid(e, b, 5)[2], 1.0 + fell, atol=1e-4)


def test_saved_and_read_back(tmp_path):
    e, a, b = two()
    e.attach_object(b, a, frame=5, from_here=True)
    e.group_objects([a], "G")
    e.set_group("G", colour=[1, 0, 0])
    e.save_scene(str(tmp_path / "x.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "x.orrun"))
    assert f.scene.graph["props"] == e.scene.graph["props"] and f.scene.graph["sets"] == e.scene.graph["sets"]


@pytest.fixture(scope="module")
def hero(tmp_path_factory):
    pytest.importorskip("splatchar")
    pytest.importorskip("pxr")
    from splatchar.package import publish
    from splatchar.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


def test_a_cup_follows_a_hand(hero):
    from orrunfx.character import motion as CM

    e = Engine()
    e.create_object("character", "hero", package=hero, tier="far", position=[1, 0, 0])
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 0.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 80.0}, "lowerarm.L": {"flex": 60.0}})
    joints = e.character_joints("hero")["joints"]
    hand = next(j for j in joints if j.lower().startswith("hand") and j.endswith("L"))
    cup = e.add_shape("field_cylinder", "Cup", {"radius": 0.04, "height": 0.1})["id"]
    e.attach_object(cup, "hero", part=hand, keep=False)
    c = e.scene.find("hero")
    tr = CM.sample(c, [0.0, 0.5 * c.fps, 1.0 * c.fps])
    want = tr.joints[:, joints.index(hand)] + np.array([1.0, 0, 0])
    got = [matrix(e, cup, f)[:3, 3] for f in (0, 12, 24)]
    assert np.allclose(got, want, atol=1e-6) and np.linalg.norm(want[2] - want[0]) > 0.2
    assert np.allclose(mid(e, cup, 24), want[2], atol=2e-3)
    with pytest.raises(CommandError, match="hand"):
        e.attach_object(cup, "hero", part="hand")


def test_a_camera_is_carried():
    from orrunfx.core.render_camera import camera_at

    e, a, _ = two()
    cam = e.create_camera()
    node = cam["camera"]
    was = camera_at(e.scene, 0, node)
    e.attach_object(node, a)
    assert np.allclose(camera_at(e.scene, 0, node)["eye"], was["eye"])
    e.transform_object(a, move=[0, 0, 2])
    now = camera_at(e.scene, 0, node)
    assert np.allclose(now["eye"], np.add(was["eye"], [0, 0, 2])) and np.allclose(now["target"], np.add(was["target"], [0, 0, 2]))


def test_what_acts_on_the_simulation_is_refused_through_a_chain():
    e, a, b = two()
    e.object_collides(b, True)
    e.attach_object(b, a)
    e.create_object("rigid_box", "crate", position=[0, 0, 3])
    with pytest.raises(CommandError, match="acts on the simulation"):
        e.attach_object(a, "crate")


@pytest.mark.parametrize("at", [0, 20, 40])
def test_moving_both_moves_the_whole_shot(at):
    """The cup is on its own, in the hand from 12, and put down at 30: moved with the hand, every part of the shot goes along."""
    e, hand, cup = two()
    e.key_object(hand, 0)
    e.transform_object(hand, move=[0, 2, 0], frame=36)
    e.key_object(hand, 36)
    e.attach_object(cup, hand, frame=12, from_here=True)
    e.detach_object(cup, frame=30, from_here=True)
    was = [mid(e, cup, f) for f in (0, 12, 20, 30, 40)]
    # keyed things move at the frame on show only: compare what is not keyed, the cup against the hand
    apart = [mid(e, cup, f) - mid(e, hand, f) for f in (12, 20, 29)]
    e.transform_objects([cup, hand], move=[3, 0, 0], frame=at)
    now = [mid(e, cup, f) for f in (0, 12, 20, 30, 40)]
    assert np.allclose([mid(e, cup, f) - mid(e, hand, f) for f in (12, 20, 29)], apart, atol=2e-3)
    assert np.allclose(np.array(now)[[0, 4]] - np.array(was)[[0, 4]], [3, 0, 0], atol=2e-3)


def test_changing_one_stretch_keeps_the_others():
    e, hand, cup = two()
    e.attach_object(cup, hand, frame=12, from_here=True)
    e.attach_object(cup, hand, frame=20, stretch=True, takes=[True, False, True])
    got = e.object_attachment(cup, 20)
    assert [c["frame"] for c in got["changes"]] == [None, 12.0] and got["takes"] == [True, False, True]
    assert e.object_attachment(cup, 0)["to"] is None


def test_on_a_camera():
    e, a, _ = two()
    cam = e.create_camera()["camera"]
    was = mid(e, a, 0)
    e.attach_object(a, cam)
    assert np.allclose(mid(e, a, 0), was, atol=2e-3)
    eye = e._places(0).place(cam)[:3, 3]
    e.attach_object(a, cam, keep=False)
    assert np.allclose(mid(e, a, 0), eye, atol=2e-3)


def test_deleting_a_node_lets_go():
    e, a, b = two()
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 2])
    was = mid(e, b, 0)
    e.delete_nodes([k for k in e.scene.graph["nodes"] if k.startswith(a)])
    assert np.allclose(mid(e, b, 0), was, atol=2e-3) and e.object_attachment(b)["to"] is None
    e.undo()
    assert e.object_attachment(b)["to"] == a, "one step"


def test_lamps_in_a_group():
    from orrunfx.core import attach as AT
    from orrunfx.core.lighting_commands import scene_look

    e, a, _ = two()
    e.add_light("point", name="bulb")
    e.group_objects([a, "bulb"], "Props")
    e.set_group("Props", render=False)
    names = lambda view: [li.name for li in AT.carry_look(scene_look(e.scene), e.scene, 0, view=view).lights]  # noqa: E731
    assert "bulb" in names(True) and "bulb" not in names(False)
    e.remove_group("Props", objects=True)
    assert "bulb" not in [li.name for li in scene_look(e.scene).lights] and not e.list_groups()["groups"]


def test_a_carried_path_ends_with_its_keys():
    from orrunfx.core import attach as AT

    e, a, b = two()
    e.key_object(a, 0)
    e.transform_object(a, move=[1, 0, 0], frame=24)
    e.key_object(a, 24)
    e.attach_object(b, a)
    assert AT.last_frame(e.scene, e.scene.graph, b) == 24


# -- found by a review ---------------------------------------------------------------------------------
def test_a_panning_camera_does_not_flip_what_it_carries():
    axes = [AT._facing([np.cos(a), np.sin(a), 0.0]) for a in np.radians(np.arange(0, 361, 5))]
    assert all(np.trace(a.T @ b) > 2.9 for a, b in zip(axes, axes[1:], strict=False))
    assert np.allclose(axes[0][:, 1], [0, 0, 1])


def later(e, key):
    return [c["frame"] for c in e.object_attachment(key)["changes"]]


def test_the_settings_keep_what_comes_later():
    e, a, b = two()
    e.attach_object(b, a)
    e.detach_object(b, frame=40, from_here=True)
    e.set_object_props(b, {"parent_takes": [True, False, True]})
    assert later(e, b) == [None, 40.0] and e.object_attachment(b)["takes"] == [True, False, True]
    e.set_object_props(b, {"parent": ""})
    assert later(e, b)[-1] == 40.0 and e.object_attachment(b)["to"] is None


def test_changing_a_stretch_goes_on_without_a_jump_but_keeps_a_wanted_one():
    e, a, b = two()
    c = e.add_shape("field_box", "Other", {"center": [0.0, 2.0, 1.0]})["id"]
    for k, by in ((a, [1, 0, 0]), (c, [0, 0, 3])):
        e.key_object(k, 0)
        e.transform_object(k, move=by, frame=60)
        e.key_object(k, 60)
    home = mid(e, b, 0)
    e.attach_object(b, a, frame=12, from_here=True)
    e.detach_object(b, frame=40, from_here=True)
    e.detach_object(b, keep=False, frame=60, from_here=True)
    assert np.allclose(mid(e, b, 60), home, atol=2e-3)
    e.attach_object(b, c, frame=20, stretch=True)
    assert np.allclose(mid(e, b, 39.999), mid(e, b, 40), atol=3e-3)
    assert np.allclose(mid(e, b, 60), home, atol=2e-3)
    e.attach_object(b, c, frame=6, from_here=True)
    assert np.allclose(mid(e, b, 60), home, atol=2e-3)


def test_moving_both_when_the_child_takes_only_the_turn():
    e, a, b = two()
    e.attach_object(b, a, takes=[False, True, True])
    was = mid(e, a), mid(e, b)
    e.transform_objects([b, a], move=[1, 0, 0])
    assert np.allclose(mid(e, a) - was[0], [1, 0, 0], atol=2e-3) and np.allclose(mid(e, b) - was[1], [1, 0, 0], atol=2e-3)


def test_an_expression_reads_an_attached_shape():
    e, a, b = two("box_mesh")
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 1])
    c = e.add_shape("box_mesh", "Copy")["id"]
    e.set_expression(c, "size.x", f'ch("{b}.size.x") * 3')
    lo, hi = e.object_box(c)
    assert np.isclose((hi - lo)[0], 0.3, atol=1e-6)


def windy():
    e, a, _ = two()
    e.create_object("rigid_box", "crate", position=[0, 0, 3])
    e.create_object("force", "wind", position=[0.0, 0.0, 1.0])
    e.key_object(a, 0)
    e.transform_object(a, move=[2, 0, 0], frame=30)
    e.key_object(a, 30)
    return e, a


def test_undo_and_the_cache_see_an_attached_force():
    import copy

    from orrunfx.core import simcache

    e, a = windy()
    was = copy.deepcopy(e.scene)
    e.attach_object("wind", a)
    assert simcache.sim_key(was) != simcache.sim_key(e.scene)
    assert simcache.first_changed_frame(was, e.scene, 24.0) is not None
    assert simcache.sim_dict(e.scene) == simcache.sim_dict(e.scene.to_dict())
    assert e.undo()["resimulate"] and e.redo()["resimulate"]


def test_a_force_is_drawn_where_it_blows():
    from orrunfx.app.force_view import places

    e, a = windy()
    e.attach_object("wind", a)
    x = {f: next(p[2] for p in places(e.scene, f) if p[0] == "wind") for f in (0, 30)}
    assert np.allclose(x[30] - x[0], [2, 0, 0], atol=2e-3)


def test_smoke_follows_a_changed_path():
    from orrunfx.core import commands as C

    e, a, _ = two()
    e.create_object("gas_source", "smoke", center=[0.0, 0.0, 1.0])
    e.key_object(a, 0)
    e.transform_object(a, move=[2, 0, 0], frame=30)
    e.key_object(a, 30)
    e.attach_object("smoke", a)
    import copy

    was = copy.deepcopy(e.scene)
    e.transform_object(a, move=[0, 1, 0], frame=30)
    e.key_object(a, 30)
    assert C._sim_changed(was, e.scene)


def test_what_stands_still_stays_a_still_collider():
    e, a, b = two()
    e.object_collides(b, True)
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 1])
    c = AT.for_sim(e.scene).field_colliders[0]
    assert not c.keys and np.allclose(c.position, [0, 0, 1], atol=1e-6)


def test_deleting_a_lamp_leaves_the_one_on_it():
    from orrunfx.core.lighting_commands import scene_look

    e, a, _ = two()
    e.add_light("point", name="A", position=[0, 0, 3])
    e.add_light("point", name="B", position=[1, 0, 3])
    e.attach_object("B", "A")
    e.attach_object("A", a)
    e.transform_object(a, move=[2, 0, 0])
    e.remove_light("A")
    look = AT.carry_look(scene_look(e.scene), e.scene, 0)
    assert np.allclose(next(li.position for li in look.lights if li.name == "B"), [3, 0, 3], atol=1e-6)


def test_a_turn_between_frames_takes_the_short_way():
    from orrunfx.camera.motion import TURN, Motion

    m = Motion.__new__(Motion)
    m.frames = {10: {"b" + TURN: np.array([0.71, -0.70, 0, 0])}, 11: {"b" + TURN: np.array([-0.70, 0.71, 0, 0])}}
    assert abs(m.turn_at("b", 10.5) @ (np.array([1, -1, 0, 0]) / np.sqrt(2))) > 0.999


def test_a_deleted_camera_leaves_nothing_behind():
    e, a, _ = two()
    cam = e.create_camera()["camera"]
    e.attach_object(cam, a)
    e.group_objects([cam, a], "Set")
    e.delete_nodes([cam])
    assert cam not in (e.scene.graph.get("props") or {})


def test_an_edited_object_is_carried_in_a_picture():
    from orrunfx.core import scene_view

    e, a, b = two()
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 1])
    e.own_space = frozenset([b])
    node = e._shape(b)[1]
    here = np.mean(e.field(node).bounds(), 0)
    with scene_view.carried():
        there = np.mean(e.field(node).bounds(), 0)
    assert np.allclose(there - here, [0, 0, 1], atol=1e-6)


def test_from_the_library_it_still_hangs(tmp_path):
    from orrunfx.library import objects as OB

    e, a, b = two()
    e.attach_object(b, a)
    e.transform_object(a, move=[0, 0, 1])
    apart = mid(e, b) - mid(e, a)
    data, _ = OB.capture(e, [a, b], tmp_path)
    data = json.loads(json.dumps(data))
    new = Engine()
    names = OB.put(new, data, [5.0, 0.0, 0.0], tmp_path, lambda g, n: None)["names"]
    na, nb = names[a], names[b]
    assert np.allclose(mid(new, nb) - mid(new, na), apart, atol=2e-3) and mid(new, na)[0] > 4
    was = mid(new, nb)
    new.transform_object(na, move=[0, 1, 0])
    assert np.allclose(mid(new, nb) - was, [0, 1, 0], atol=2e-3)


def test_clear_transforms_is_one_step_and_says_what_it_takes():
    e = Engine()
    e.new_scene()
    keys = [e.add_shape(k)["id"] for k in ("field_box", "field_sphere")]
    was = [e.object_place(k, 0.0) for k in keys]
    e.transform_objects(keys, move=[1.0, 2.0, 0.0], turn=[0.0, 0.0, 40.0])
    moved = [e.object_place(k, 0.0) for k in keys]
    e.clear_transforms(keys, "rotation")
    assert all(np.allclose(e.object_place(k, 0.0)["rotation"], 0) for k in keys)
    e.undo()
    assert [e.object_place(k, 0.0) for k in keys] == moved != was
    with pytest.raises(CommandError, match="location, rotation or scale"):
        e.clear_transforms(keys, "colour")
