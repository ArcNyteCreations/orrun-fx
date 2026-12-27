# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone constraints on a person in a scene: what they look at, keys, what is refused, and that body, clothes and copies have them."""

import numpy as np
import pytest

from orrunfx.character import constraints as CO
from orrunfx.character import person as P
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import load_character, root_at, root_matrix, worn_pose_at


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("cons"), look=False)[0]


@pytest.fixture
def e(body):
    e = Engine()
    e.create_object("character", "Ann", package=body, tier="far", position=[0.5, 0.0, 0.0])
    return e


def at(e, joint, f=0.0, who="Ann"):
    """A joint's matrix in the scene."""
    from orrunfx.character.core.skinning import world_from_spec

    c = e._find(who)
    ch, t = load_character(c), f / c.fps
    M = root_matrix(root_at(c, t))
    M[:3, 3] += c.position
    return M @ world_from_spec(ch, worn_pose_at(c, t))[list(ch.skeleton.joints).index(joint)]


def test_a_hand_copies_where_an_object_is(e):
    was = at(e, "l_wrist")
    goal = e.add_empty("Goal", at=[0.9, -0.3, 1.2])["id"]
    got = e.add_bone_constraint("Ann", "l_wrist", "copy_location", goal)
    assert got["problem"] == "" and np.allclose(at(e, "l_wrist")[:3, 3], [0.9, -0.3, 1.2], atol=1e-6)
    e.set_bone_constraint("Ann", got["id"], {"influence": 0.0}, frame=0)
    e.set_bone_constraint("Ann", got["id"], {"influence": 1.0}, frame=24)
    assert np.allclose(at(e, "l_wrist"), was, atol=1e-6) and np.allclose(at(e, "l_wrist", 24)[:3, 3], [0.9, -0.3, 1.2], atol=1e-6)
    e.remove_bone_constraint("Ann", got["id"])
    assert np.allclose(at(e, "l_wrist", 24), was, atol=1e-6) and not any(p.startswith(CO.CHANNEL) for p in e._find("Ann").channels)


def test_it_goes_with_a_moving_object(e):
    goal = e.add_empty("Goal", at=[0.9, -0.3, 1.2])["id"]
    e.key_object(goal, 0)
    e.place_object(goal, location=[1.1, -0.3, 1.4], frame=24)
    e.key_object(goal, 24)
    e.add_bone_constraint("Ann", "l_wrist", "copy_location", goal)
    assert np.allclose(at(e, "l_wrist", 24)[:3, 3], [1.1, -0.3, 1.4], atol=1e-5)
    assert e.bone_constraints("Ann")["constraints"][0]["problem"] == "" and np.allclose(at(e, "l_wrist", 24)[:3, 3], [1.1, -0.3, 1.4], atol=1e-5)
    e.remove_object(goal)
    assert e.bone_constraints("Ann")["constraints"][0]["problem"] and at(e, "l_wrist", 24)[2, 3] < 1.1


def test_blenders_axes_on_a_body(e):
    """Y along the bone, X what an elbow bends about: a limit about X stops the elbow, one about Y doesn't."""
    e.char_rig_key("Ann", 0.0, {"l_lowarm": {"flexion": 100}})
    B = CO.bones_of(_lim(e))
    i = B.at["l_lowarm"]
    assert np.allclose(B.rest[i, :3, 1], (B.rest[B.at["l_wrist"], :3, 3] - B.rest[i, :3, 3]) / B.lengths[i], atol=1e-6)
    bent = lambda: np.degrees(np.arccos(np.clip(_way(e, "l_uparm", "l_lowarm") @ _way(e, "l_lowarm", "l_wrist"), -1, 1)))  # noqa: E731
    was = bent()
    c = e.add_bone_constraint("Ann", "l_lowarm", "limit_rotation", values={"min": [-40, None, None], "max": [40, None, None], "owner_space": "local"})
    assert was > 90 and bent() < was - 50
    e.set_bone_constraint("Ann", c["id"], {"min": [None, -40, None], "max": [None, 40, None]})
    assert abs(bent() - was) < 1.0


def _way(e, a, b):
    d = at(e, b)[:3, 3] - at(e, a)[:3, 3]
    return d / np.linalg.norm(d)


def test_child_of_and_distance_start_where_the_bone_is(e):
    e.char_rig_key("Ann", 0.0, {"r_uparm": {"flexion": 40}, "r_lowarm": {"flexion": 50}})
    box = e.add_empty("Box", at=[0.2, -0.5, 1.0])["id"]
    was = at(e, "r_wrist")
    c = e.add_bone_constraint("Ann", "r_wrist", "child_of", box)
    assert np.allclose(at(e, "r_wrist"), was, atol=1e-6)
    e.place_object(box, location=[0.2, -0.5, 1.2])
    assert np.allclose(at(e, "r_wrist")[:3, 3], was[:3, 3] + [0, 0, 0.2], atol=1e-6)
    e.remove_bone_constraint("Ann", c["id"])
    c = e.add_bone_constraint("Ann", "r_wrist", "limit_distance", bone="c_head")
    assert np.allclose(at(e, "r_wrist"), was, atol=1e-6) and e.bone_constraints("Ann")["constraints"][0]["values"]["distance"] > 0.3


def test_curves_surfaces_and_ik(e):
    e.curve_new("Rail", [[0.0, -0.4, 1.0], [1.0, -0.4, 1.0]])
    rail = next(o["id"] for o in e.list_objects()["objects"] if o["id"] != "Ann")
    was = at(e, "l_wrist")[:3, 3]  # (as in Blender, its own place counts from the curve)
    e.add_bone_constraint("Ann", "l_wrist", "follow_path", rail, values={"offset_factor": 0.5})
    assert np.allclose(at(e, "l_wrist")[:3, 3], was + [0.5, -0.4, 1.0], atol=0.01)
    before = {o["id"] for o in e.list_objects()["objects"]}
    e.add_shape("box_mesh", name="Wall")
    wall = next(o["id"] for o in e.list_objects()["objects"] if o["id"] not in before)
    e.place_object(wall, location=[0.5, -1.2, 1.0])
    got = e.add_bone_constraint("Ann", "r_wrist", "shrinkwrap", wall)
    lo, hi = e.object_box(wall)
    p = at(e, "r_wrist")[:3, 3]
    assert got["problem"] == "" and (p > lo - 1e-3).all() and (p < hi + 1e-3).all()
    e.remove_bone_constraint("Ann", got["id"])
    there = at(e, "r_uparm")[:3, 3] + [-0.05, -0.35, 0.05]
    goal = e.add_empty("Goal", at=[float(x) for x in there])["id"]
    e.add_bone_constraint("Ann", "r_lowarm", "ik", goal)
    assert np.linalg.norm(at(e, "r_wrist")[:3, 3] - there) < 1e-3


def test_what_cannot_work_is_refused(e):
    goal = e.add_empty("Goal", at=[0.9, -0.3, 1.2])["id"]
    for args, word in ((("nose", "copy_location", goal), "no joint"), (("l_wrist", "glue", goal), "type is one of"),
                       (("l_wrist", "copy_location", "Nobody"), "no object"), (("l_wrist", "follow_path", goal), "curve")):  # fmt: skip
        with pytest.raises(CommandError, match=word):
            e.add_bone_constraint("Ann", *args)
    with pytest.raises(CommandError, match="no setting"):
        e.add_bone_constraint("Ann", "l_wrist", "copy_location", goal, values={"glue": 1})
    e.add_bone_constraint("Ann", "l_wrist", "copy_location", bone="r_wrist")
    with pytest.raises(CommandError, match="wait for each other"):
        e.add_bone_constraint("Ann", "r_wrist", "copy_location", bone="l_wrist")
    e.attach_object(goal, "Ann", "l_wrist")
    with pytest.raises(CommandError, match="hangs on"):
        e.add_bone_constraint("Ann", "r_wrist", "copy_location", goal)


def test_apply_keys_what_it_made(e):
    goal = e.add_empty("Goal", at=[0.9, -0.6, 1.2])["id"]
    c = e.add_bone_constraint("Ann", "l_uparm", "damped_track", goal)
    was = _way(e, "l_uparm", "l_lowarm")
    e.remove_bone_constraint("Ann", c["id"], keep=True)
    assert np.degrees(np.arccos(np.clip(was @ _way(e, "l_uparm", "l_lowarm"), -1, 1))) < 2.0


def test_two_people_and_a_saved_scene(e, body, tmp_path):
    e.create_object("character", "Bo", package=body, tier="far", position=[0.0, -0.5, 0.0])
    e.add_bone_constraint("Ann", "r_wrist", "copy_location", "Bo", "l_wrist")
    assert np.allclose(at(e, "r_wrist")[:3, 3], at(e, "l_wrist", who="Bo")[:3, 3], atol=1e-6)
    with pytest.raises(CommandError, match="both follow"):
        e.add_bone_constraint("Bo", "r_wrist", "copy_location", "Ann", "l_wrist")
    e.char_rig_key("Bo", 0.0, {"l_uparm": {"flexion": 60}})
    want = at(e, "l_wrist", who="Bo")[:3, 3]
    assert np.allclose(at(e, "r_wrist")[:3, 3], want, atol=1e-6)
    e.save_scene(str(tmp_path / "s.json"))
    new = Engine()
    new.load_scene(str(tmp_path / "s.json"))
    assert np.allclose(at(new, "r_wrist")[:3, 3], want, atol=1e-6)


def test_an_arm_that_may_stretch_reaches_and_one_that_may_not_does_not(e):
    e.char_rig_key("Ann", 0.0, {"l_uparm": {"flexion": 80}, "l_lowarm": {"flexion": 10}})
    e.limb_ik("Ann", "l_arm", led=1.0)
    e.pose_key("Ann", 24, root=[0.0, 1.0, 0.0, 0.0])
    e.pose_key("Ann", 48, root=[0.0, 0.0, 0.0, 0.0])
    short = [np.linalg.norm(at(e, "l_wrist", f)[:3, 3] - at(e, "l_uparm", f)[:3, 3]) for f in range(0, 49, 4)]
    e.limb_ik("Ann", "l_arm", stretch=3.0)
    long = [np.linalg.norm(at(e, "l_wrist", f)[:3, 3] - at(e, "l_uparm", f)[:3, 3]) for f in range(0, 49, 4)]
    assert max(long) > max(short) + 0.02 and min(np.array(long) - short) > -1e-6
    e.limb_ik("Ann", "l_arm", length=1.5)
    assert abs(np.linalg.norm(at(e, "l_lowarm")[:3, 3] - at(e, "l_uparm")[:3, 3]) / e_length(e) - 1.5) < 1e-6


def e_length(e):
    ch = load_character(e._find("Ann"))
    J = list(ch.skeleton.joints)
    return np.linalg.norm(ch.skeleton.bind[J.index("l_lowarm"), :3, 3] - ch.skeleton.bind[J.index("l_uparm"), :3, 3])


def test_the_skin_and_a_held_thing_go_along(e):
    from orrunfx.core.attach import Places

    goal = e.add_empty("Goal", at=[0.9, -0.3, 1.2])["id"]
    cup = e.add_empty("Cup", at=[0.0, 0.0, 0.0])["id"]
    e.attach_object(cup, "Ann", "l_wrist", keep=False)
    e.add_bone_constraint("Ann", "l_wrist", "copy_location", goal)
    assert np.allclose(Places(e.scene.graph, e.scene, 0.0).place(cup)[:3, 3], [0.9, -0.3, 1.2], atol=1e-5)


def test_a_head_looks_at_what_it_tracks(e):
    goal = e.add_empty("Goal", at=[1.2, -1.5, 1.4])["id"]
    e.add_bone_constraint("Ann", "c_head", "track_to", goal)
    M = at(e, "c_head")
    lim = CO.bones_of(_lim(e))
    face = M[:3, :3] @ np.asarray(load_character(e._find("Ann")).skeleton.bind)[lim.at["c_head"], :3, :3].T @ [0.0, -1.0, 0.0]
    to = np.array([1.2, -1.5, 1.4]) - M[:3, 3]
    assert np.degrees(np.arccos(face @ to / np.linalg.norm(to))) < 25.0  # (the head bone leans a little, so its front does)


def _lim(e):
    from orrunfx.solvers.character import rig_limits

    return rig_limits(e._find("Ann").package, "warn")


def test_child_of_a_hand_that_is_held_elsewhere_starts_where_it_is(e):
    box = e.add_empty("Box", at=[0.3, -0.4, 1.1])["id"]
    e.add_bone_constraint("Ann", "r_wrist", "copy_location", box)
    was = at(e, "l_wrist")
    c = e.add_bone_constraint("Ann", "l_wrist", "child_of", bone="r_wrist")
    assert np.allclose(at(e, "l_wrist"), was, atol=1e-6)
    e.place_object(box, location=[0.3, -0.4, 1.2])
    assert np.linalg.norm(at(e, "l_wrist")[:3, 3] - was[:3, 3]) == pytest.approx(0.1, abs=1e-5)
    e.set_bone_constraint("Ann", c["id"], fit=True)
    assert np.allclose(at(e, "l_wrist"), was, atol=1e-6)


def test_one_who_follows_one_who_follows_a_box(e, body):
    """Ann comes first in the scene, and the one she follows moves only once the box has."""
    e.create_object("character", "Bo", package=body, tier="far", position=[0.0, -0.5, 0.0])
    box = e.add_empty("Box", at=[0.1, -0.8, 1.1])["id"]
    e.add_bone_constraint("Bo", "l_wrist", "copy_location", box)
    e.add_bone_constraint("Ann", "r_wrist", "copy_location", "Bo", "l_wrist")
    e.place_object(box, location=[0.1, -0.8, 1.3])
    assert np.allclose(at(e, "r_wrist")[:3, 3], [0.1, -0.8, 1.3], atol=1e-5)


def test_a_bone_of_no_size_stops_nothing(e):
    e.add_bone_constraint("Ann", "l_lowarm", "limit_scale", values={"max": [0.0, 0.0, 0.0]})
    e.add_bone_constraint("Ann", "l_wrist", "copy_rotation", bone="r_wrist")
    e.add_bone_constraint("Ann", "l_wrist", "limit_rotation", values={"owner_space": "local"})
    assert np.isfinite(at(e, "l_wrist")).all()


def test_who_only_follows_something_moves_for_as_long_as_it_does(e):
    from orrunfx.core.attach import last_frame
    from orrunfx.solvers.character import moves_until, skin_moves

    assert moves_until(e._find("Ann")) == 0 and not skin_moves(e._find("Ann"))
    box = e.add_empty("Box", at=[0.2, -0.5, 1.0])["id"]
    e.add_bone_constraint("Ann", "r_wrist", "copy_location", box)
    e.key_object(box, 0)
    e.place_object(box, location=[0.2, -0.5, 1.4], frame=40)
    e.key_object(box, 40)
    c = e._find("Ann")
    assert moves_until(c) * c.fps == pytest.approx(40) and skin_moves(c) and last_frame(e.scene, e.scene.graph, "Ann") >= 40


def test_a_led_hand_keeps_its_keys_when_a_still_thing_it_follows_is_put_elsewhere(e):
    """Its keys say where it is in the scene; between them it must not go by the thing's old place."""
    box = e.add_empty("Table", at=[0.3, -0.4, 1.0])["id"]
    for f in (10, 30):
        e.pose_joint("Ann", "c_head", {"rotation": f}, frame=f)
        e.limb_ik("Ann", "r_arm", 1, frame=f, follows=f"object:{box}")
    was = at(e, "r_wrist", 20)[:3, 3]
    e.place_object(box, location=[0.3, -0.4, 1.05])
    assert np.allclose(at(e, "r_wrist", 20)[:3, 3], was, atol=1e-6)
