# SPDX-License-Identifier: GPL-3.0-or-later
"""Drivers and the skin's own shapes on a person (docs/POSING.md, "Shapes and drivers")."""

import numpy as np
import pytest

pytest.importorskip("pxr")
from orrunfx.character import drivers as DR  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.character import skin_shapes as SS  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.solvers.character import load_character, pose_dofs, rig_limits, worn_pose_at  # noqa: E402

ELBOW = {"kind": "turn", "joint": "l_lowarm", "dof": "flexion"}


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("drivers"), look=False)[0]


@pytest.fixture
def e(package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far", position=[0.5, 0.0, 0.0])
    e.pose_joint("Ann", "l_lowarm", {"flexion": 0.0}, frame=0)
    e.pose_joint("Ann", "l_lowarm", {"flexion": 90.0}, frame=24)
    return e


def turn(e, joint, dof, f):
    c = e._find("Ann")
    lim = rig_limits(c.package, c.limits)
    q = np.asarray(pose_dofs(lim, worn_pose_at(c, f / c.fps)), float).reshape(-1)
    return float(q[lim._index[joint, dof]])


def test_a_bent_elbow_shows_a_shape_of_the_skin(e):
    got = e.add_skin_shape("Ann", "biceps", "l_uparm", push=0.02, radius=0.08, side="front")
    assert got["points"] > 20 and 0.012 < got["most"] <= 0.0201 and got["value"] == 0
    d = e.add_driver("Ann", "shape:biceps", [ELBOW], map=[[0, 0], [90, 1]])
    assert d["problem"] == "" and e.skin_shapes("Ann", 0)["shapes"]["biceps"]["value"] == pytest.approx(0, abs=1e-3)
    half = e.list_drivers("Ann", 12)["drivers"][0]
    assert half["gives"] == pytest.approx(half["reads_now"] / 90, abs=1e-4) and 0.2 < half["gives"] < 0.8
    assert e.skin_shapes("Ann", 24)["shapes"]["biceps"]["value"] == pytest.approx(1, abs=1e-3)
    c = e._find("Ann")
    ch = load_character(c)
    rest = SS.rest_moves(c, len(ch.body.points), 1.0)
    assert np.abs(rest).max() > 0.01 and SS.rest_moves(c, len(ch.body.points), 0.0) is None
    with pytest.raises(CommandError, match="a driver moves"):
        e.key_skin_shape("Ann", "biceps", 1.0)
    e.set_driver("Ann", d["id"], mute=True)
    assert e.skin_shapes("Ann", 24)["shapes"]["biceps"]["value"] == 0
    e.undo()
    assert e.skin_shapes("Ann", 24)["shapes"]["biceps"]["value"] == pytest.approx(1, abs=1e-3)
    e.remove_skin_shape("Ann", "biceps")
    assert e.list_drivers("Ann")["drivers"] == [] and e.skin_shapes("Ann")["shapes"] == {}


def test_the_drawn_skin_has_the_shape(e):
    from orrunfx.solvers.character import live_head
    from orrunfx.character.core.skinning import world_from_spec

    c = e._find("Ann")
    ch = load_character(c)
    e.add_skin_shape("Ann", "bump", "l_lowarm", push=0.03)
    P0 = np.zeros((len(ch.body.points), 3))
    e.key_skin_shape("Ann", "bump", 0.5)
    c = e._find("Ann")
    pose = worn_pose_at(c, 1.0)
    got, _hair = live_head(c, 1.0, pose, P0)
    face = np.asarray(live_head(DR.without(c, "shape:bump"), 1.0, pose, P0)[0], float)
    moved = np.linalg.norm(np.asarray(got, float) - face, axis=1)
    assert 0.01 < moved.max() < 0.0155  # half of 3 cm
    # carried by the bones: the same as the rest shape, turned as the forearm turns
    at, d = SS.unpacked(c.rig[SS.KEY]["bump"])
    k = at[np.linalg.norm(d, axis=1).argmax()]
    R = SS.turns(ch, world_from_spec(ch, pose))[k]
    assert np.allclose(got[k] - face[k], 0.5 * R @ d[np.linalg.norm(d, axis=1).argmax()], atol=1e-5)


def test_a_joint_is_turned_and_others_are_left_alone(e):
    e.add_driver("Ann", "turn:r_lowarm.flexion", [ELBOW])
    assert turn(e, "r_lowarm", "flexion", 24) == pytest.approx(turn(e, "l_lowarm", "flexion", 24), abs=1e-4)
    assert turn(e, "r_lowarm", "flexion", 24) == pytest.approx(90, abs=0.01)
    c = e._find("Ann")
    bare, now = worn_pose_at(DR._plain(c), 1.0), worn_pose_at(c, 1.0)
    assert all(np.allclose(bare.get(j, 0), v, atol=1e-9) for j, v in now.items() if j != "r_lowarm")
    e.set_driver("Ann", "driver1", map=[[0, 0], [90, 10]], mix="add")
    assert turn(e, "r_lowarm", "flexion", 24) == pytest.approx(turn(e, "r_lowarm", "flexion", 0) + 10, abs=0.2)


def test_distance_expression_and_one_after_the_other(e):
    ball = e.add_empty("Ball", at=[0.9, -0.3, 1.2])["id"]
    e.add_skin_shape("Ann", "a", "l_uparm")
    e.add_skin_shape("Ann", "b", "l_lowarm")
    d = e.add_driver("Ann", "shape:a", [{"kind": "distance", "of": "l_wrist", "to": f"object:{ball}"}])
    far = d["reads_now"]
    assert 0.05 < far < 1.0
    e.place_object(ball, location=[0.9, -0.3, 2.2])
    assert e.list_drivers("Ann")["drivers"][0]["reads_now"] > far + 0.3  # it goes with the ball
    two = e.add_driver("Ann", "shape:b", [{"kind": "channel", "channel": "shape:a", "name": "first"}, ELBOW | {"name": "bend"}], how="expression",
                       expression="min(first, 1) * 0.5 + bend / 180")  # fmt: skip
    a, b = (e.list_drivers("Ann", 24)["drivers"][i]["gives"] for i in (0, 1))
    assert b == pytest.approx(min(a, 1) * 0.5 + 0.5, abs=1e-3) and two["problem"] == ""


def test_breath_limb_constraint_and_object_settings(e):
    from orrunfx.character import breath as B
    from orrunfx.character import travel as T

    e.character_breathing("Ann", on=True)
    e.add_driver("Ann", "breath:effort", [ELBOW], map=[[0, 0.25], [90, 1.0]])
    c = e._find("Ann")
    assert B.dial(c, "effort", 0.0) == pytest.approx(0.25, abs=1e-3) and B.dial(c, "effort", 1.0) == pytest.approx(1.0, abs=1e-3)
    assert B.track(c).effort(1.0) > 0.8
    e.add_driver("Ann", "ik:r_arm", [ELBOW], map=[[0, 0], [90, 1]])
    assert T.led_at(e._find("Ann"), "r_arm", 24 * c.fps / 24) == pytest.approx(1.0, abs=1e-3)
    con = e.add_bone_constraint("Ann", "c_head", "copy_rotation", bone="l_wrist", values={"influence": 0.0})
    was = np.asarray(worn_pose_at(e._find("Ann"), 1.0)["@world"])
    e.add_driver("Ann", f"constraint:{con['id']}.influence", [ELBOW], map=[[0, 0], [90, 1]])
    assert np.abs(np.asarray(worn_pose_at(e._find("Ann"), 1.0)["@world"]) - was).max() > 0.05


def test_a_setting_of_a_thing_in_the_scene(e):
    made = e.add_shape("box_mesh")
    node, chan = made["node"], "size.x"
    e.add_driver("Ann", f"object:{made['id']}.{chan}", [ELBOW], map=[[0, 0.5], [90, 1.5]])
    from orrunfx.core import nodegraph as G

    at = lambda f: G.Graph(e.scene.graph).channel_value(node, chan, f)  # noqa: E731
    assert at(0) == pytest.approx(0.5, abs=1e-3) and at(24) == pytest.approx(1.5, abs=1e-3)
    e.pose_joint("Ann", "l_lowarm", {"flexion": 45.0}, frame=24)
    assert at(24) == pytest.approx(1.0, abs=1e-2)  # kept up with the pose
    e.undo()
    assert at(24) == pytest.approx(1.5, abs=1e-3)
    e.remove_driver("Ann", "driver1")
    assert not e.scene.graph["nodes"][node].get("anim")


def test_a_shape_modelled_as_a_mesh_in_a_pose(e, tmp_path):
    from orrunfx.core.file_read import shape as read
    from orrunfx.flesh.setup import triangles

    c = e._find("Ann")
    ch = load_character(c)
    f = tmp_path / "pose.obj"
    e.save_body_mesh("Ann", str(f), frame=24)
    world, _skin = e._body_at(c, ch, 1.0)
    want = SS.bulge(ch, "l_lowarm", 0.02, 0.05)
    shown = np.asarray(read(str(f)).P, float) + np.einsum("nab,nb->na", SS.turns(ch, world), want)
    f.write_text("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in shown) + "".join(f"f {a} {b} {d}\n" for a, b, d in triangles(ch) + 1))
    mesh = e.add_shape("file_shape", params={"file": str(f)})["id"]
    e.add_skin_shape("Ann", "sculpted", mesh=mesh, frame=24)
    at, d = SS.unpacked(e._find("Ann").rig[SS.KEY]["sculpted"])
    got = np.zeros_like(want)
    got[at] = d
    assert np.abs(got - want).max() < 1e-4
    again = e.add_skin_shape("Ann", "from the file", mesh=str(f), frame=24)
    assert again["points"] == len(at) and again["most"] == pytest.approx(np.linalg.norm(want, axis=1).max(), abs=1e-4)


def test_what_cannot_work_is_refused(e):
    for to, reads, kw, why in (
        ("shape:none", [ELBOW], {}, "no skin shape"),
        ("turn:l_lowarm.sideways", [ELBOW], {}, "no joint turn"),
        ("breath:effort", [{"kind": "turn", "joint": "x", "dof": "y"}], {}, "no joint turn"),
        ("breath:effort", [], {}, "reads 1 to 16"),
        ("breath:effort", [ELBOW], {"how": "expression", "expression": "a + c"}, "c"),
        ("breath:effort", [ELBOW], {"how": "expression", "expression": "__import__('os')"}, "expression"),
        ("breath:effort", [ELBOW], {"map": [[0, 0], [0, 1]]}, "one place"),
        ("breath:effort", [{"kind": "distance", "of": "l_wrist", "to": "object:gone"}], {}, "no object"),
        ("object:gone.size", [ELBOW], {}, "gone"),
        ("wings:left", [ELBOW], {}, "it moves"),
    ):
        with pytest.raises(CommandError, match=why):
            e.add_driver("Ann", to, reads, **kw)
    assert not e._find("Ann").rig.get("drivers")


def test_saved_and_opened_again(e, tmp_path):
    e.add_skin_shape("Ann", "bump", "l_lowarm")
    e.add_driver("Ann", "shape:bump", [ELBOW], map=[[0, 0], [90, 1]])
    was = e.list_drivers("Ann", 24)
    e.save_scene(str(tmp_path / "s.orrun"))
    e.new_scene()
    e.load_scene(str(tmp_path / "s.orrun"))
    assert e.list_drivers("Ann", 24) == was


def test_stop_keeps_what_a_driver_turns_inside(e):
    from orrunfx.solvers.character import pose_at, pose_dofs, rig_limits, worn_pose

    lim = rig_limits(e._find("Ann").package, "stop")
    k = lim._index["l_lowarm", "flexion"]
    e.add_driver("Ann", "turn:l_lowarm.flexion", [], how="expression", expression="-160")
    for mode, free in (("warn", True), ("stop", False)):
        e.rig_setup("Ann", limits=mode)
        c = e._find("Ann")
        got = pose_dofs(lim, worn_pose(c, pose_at(c, 0.0), 0.0)).reshape(-1)[k]
        assert (got < lim.range_lo[k] - 1.0) == free


def test_keys_of_an_objects_own_are_not_replaced(e):
    made = e.add_shape("box_mesh")
    ref = f"object:{made['id']}.size.x"
    d = e.add_driver("Ann", ref, [ELBOW], map=[[0, 0.5], [90, 1.5]])["id"]
    e.set_driver("Ann", d, map=[[0, 0.5], [90, 2.0]])  # its own keys are no hindrance
    e.remove_driver("Ann", d)
    e.set_keyframe(made["node"], "size", 0.0, 0.7, component="x")
    was = e.scene.graph["nodes"][made["node"]]["anim"]
    with pytest.raises(CommandError, match="keys of its own"):
        e.add_driver("Ann", ref, [ELBOW], map=[[0, 0.5], [90, 1.5]])
    assert e.scene.graph["nodes"][made["node"]]["anim"] == was


def test_a_body_that_is_not_on_this_computer_waits(e):
    made = e.add_shape("box_mesh")
    e.add_driver("Ann", f"object:{made['id']}.size.x", [ELBOW], map=[[0, 0.5], [90, 1.5]])
    anim = e.scene.graph["nodes"][made["node"]]["anim"]
    e._find("Ann").package = "/nowhere/ann.usda"
    e.add_empty("Mark")
    assert DR.given(e._find("Ann"), 0.0) == {} and e.scene.graph["nodes"][made["node"]]["anim"] == anim
