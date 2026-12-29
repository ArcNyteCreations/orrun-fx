# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects that aim at, travel along or trail behind something (docs/CONSTRAINTS.md)."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from orrunfx.anim import store as AS
from orrunfx.core import attach as AT
from orrunfx.core import constraints as CN
from orrunfx.core.commands import CommandError, Engine

CORNERS = np.array([[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])


def matrix(e, key, frame=0.0):
    return np.array(e.object_attachment(key, frame)["matrix"])


def drawn(e, key, frame):
    """The frame of a box_mesh as its points are in the picture: (middle, 3 columns from the middle of a side to the other)."""
    P = np.asarray(e.geometry(e._shape(key)[1], frame=frame).P, float)
    A = np.linalg.lstsq(np.c_[CORNERS, np.ones(8)], P, rcond=None)[0]
    return A[3], A[:3].T


@pytest.fixture(scope="module")
def hero(tmp_path_factory):
    pytest.importorskip("pxr")
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def scene():
    """A box that is turned and unevenly scaled on a turned parent, and a target that moves by keys."""
    e = Engine()
    cart = e.add_shape("box_mesh", "Cart")["id"]
    e.place_object(cart, [1, 2, 0], [10, 20, 30])
    prop = e.add_shape("box_mesh", "Prop")["id"]
    e.place_object(prop, [2, 2, 1], [25, -40, 70], [1, 2, 0.5])
    e.attach_object(prop, cart)
    e.place_object(cart, [0, 1, 0.5], [0, 15, 80])
    aim = e.add_empty("Aim", [4, 0, 2])["id"]
    e.key_object(aim, 0)
    e.place_object(aim, [-3, 5, 1], frame=20)
    e.key_object(aim, 20)
    return e, cart, prop, aim


@pytest.mark.parametrize("axis", ["x", "-y", "-z"])
@pytest.mark.parametrize("kind", ["track_to", "damped_track"])
def test_an_axis_points_at_a_moving_target(kind, axis):
    e, cart, prop, aim = scene()
    up = {"up_axis": "y" if axis == "-z" else "z"} if kind == "track_to" else {}
    e.add_constraint(prop, kind, aim, values={"track_axis": axis, **up})
    was = AT.Places(e.scene.graph, e.scene, 7.5).hung(prop) @ AT.Places(e.scene.graph, e.scene, 7.5).own(prop)
    for f in (0.0, 7.5, 20.0):
        to = matrix(e, aim, f)[:3, 3]
        x, A = drawn(e, prop, f)
        a = unit(A[:, "xyz".index(axis[-1])]) * (-1 if axis[0] == "-" else 1)
        assert np.linalg.norm(np.cross(a, unit(to - x))) < 2e-6 and a @ (to - x) > 0
        assert np.allclose(np.sort(np.linalg.svd(A)[1]), np.sort(np.linalg.svd(was[:3, :3])[1]), atol=1e-6)  # turned, not bent
        if kind == "track_to":  # upright: its up axis has nothing sideways
            u = unit(A[:, "xyz".index(up["up_axis"])])
            side = np.cross(a, [0, 0, 1])
            if np.allclose(A[:, 0] @ A[:, 1], 0, atol=1e-6):
                assert abs(u @ unit(side)) < 1e-5
            assert u[2] > 0


def test_damped_track_takes_the_shortest_turn_and_can_look_back():
    e = Engine()
    prop = e.add_shape("box_mesh", "Prop")["id"]
    e.place_object(prop, [0, 0, 0], [12, 34, 56])
    R = matrix(e, prop)[:3, :3]
    to = np.array([1.0, 2.0, -0.7])
    aim = e.add_empty("Aim", to.tolist())["id"]
    e.add_constraint(prop, "damped_track", aim)
    turn = Rotation.from_matrix(matrix(e, prop)[:3, :3] @ R.T).magnitude()
    assert turn == pytest.approx(np.arccos(unit(-R[:, 1]) @ unit(to)), abs=1e-9)
    e.place_object(aim, (R[:, 1] * 3).tolist())  # exactly behind it
    M = matrix(e, prop)
    assert np.allclose(-M[:3, 1], R[:, 1], atol=1e-6) and np.linalg.det(M[:3, :3]) == pytest.approx(1.0)


def test_locked_track_turns_about_one_axis_only():
    e = Engine()
    turret = e.add_shape("box_mesh", "Turret")["id"]
    e.place_object(turret, [0, 0, 1], [15, 0, 40])
    R = matrix(e, turret)[:3, :3]
    aim = e.add_empty("Aim", [3, 1, 5])["id"]
    e.add_constraint(turret, "locked_track", aim, values={"track_axis": "x"})
    M = matrix(e, turret)[:3, :3]
    v = np.array([3.0, 1, 4])
    assert np.allclose(M[:, 2], R[:, 2], atol=1e-9)
    want = v - R[:, 2] * (v @ R[:, 2])
    assert np.allclose(M[:, 0], unit(want), atol=1e-9)
    e.place_object(aim, (np.array([0, 0, 1]) + 2 * R[:, 2]).tolist())  # along the locked axis: nothing to turn to
    assert np.allclose(matrix(e, turret)[:3, :3], R, atol=1e-6)


def test_straight_up_down_and_on_the_spot_are_finite():
    e = Engine()
    prop = e.add_shape("box_mesh", "Prop")["id"]
    aim = e.add_empty("Aim", [0, 0, 5])["id"]
    e.add_constraint(prop, "track_to", aim)
    for at in ([0, 0, 5], [0, 0, -5], [0, 0, 0]):
        e.place_object(aim, at)
        M = matrix(e, prop)[:3, :3]
        assert np.allclose(M.T @ M, np.eye(3), atol=1e-9)


def test_copies_and_limits():
    e = Engine()
    prop, aim = e.add_shape("box_mesh", "Prop")["id"], e.add_empty("Aim", [4, 5, 6])["id"]
    e.place_object(prop, [1, 2, 3], [10, 20, 30])
    e.place_object(aim, [4, 5, 6], [0, 0, 80])
    turned = lambda: Rotation.from_matrix(matrix(e, prop)[:3, :3]).as_euler("xyz", degrees=True)  # noqa: E731
    for type_, on, values, at, turn in (
        ("copy_location", aim, {"use_z": False, "invert_y": True}, [4, -5, 3], [10, 20, 30]),
        ("copy_location", aim, {"add_own": True}, [5, 7, 9], [10, 20, 30]),
        ("copy_rotation", aim, {"use_x": False}, [1, 2, 3], [10, 0, 80]),
        ("limit_distance", aim, {"distance": 27**0.5 / 3}, [3, 4, 5], [10, 20, 30]),
        ("limit_distance", aim, {"distance": 1.0, "clamp_region": "outside"}, [1, 2, 3], [10, 20, 30]),
        ("limit_location", "", {"use_max_x": True, "max_x": 0.5, "use_min_z": True, "min_z": 7}, [0.5, 2, 7], [10, 20, 30]),
        ("limit_rotation", "", {"use_max_z": True, "max_z": 25}, [1, 2, 3], [10, 20, 25]),
        ("floor", aim, {"gap": 0.5}, [1, 2, 6.5], [10, 20, 30]),
        ("floor", aim, {"side": "-z"}, [1, 2, 3], [10, 20, 30]),
    ):
        e.add_constraint(prop, type_, on, values=values)
        assert np.allclose(matrix(e, prop)[:3, 3], at, atol=1e-6) and np.allclose(turned(), turn, atol=1e-5), type_
        e.remove_constraint(prop)
    e.place_object(aim, [4, 5, 6], [0, 0, 80], scale=2.0)
    e.place_object(prop, scale=0.5)
    size = lambda: np.linalg.norm(matrix(e, prop)[:3, 0])  # noqa: E731
    for type_, on, values, at, k in (
        ("copy_scale", aim, {}, [1, 2, 3], 2.0),
        ("copy_scale", aim, {"power": 2.0, "add_own": True}, [1, 2, 3], 2.0),
        ("copy_scale", aim, {"influence": 0.5}, [1, 2, 3], 1.25),
        ("copy_transforms", aim, {}, [4, 5, 6], 2.0),
        ("limit_scale", "", {"use_min": True, "least": 0.75}, [1, 2, 3], 0.75),
        ("limit_scale", "", {"use_max": True, "most": 0.75}, [1, 2, 3], 0.5),
    ):
        e.add_constraint(prop, type_, on, values=values)
        assert np.allclose(matrix(e, prop)[:3, 3], at, atol=1e-6) and size() == pytest.approx(k), (type_, values)
        assert type_ != "copy_transforms" or np.allclose(turned(), [0, 0, 80], atol=1e-5)
        e.remove_constraint(prop)
    with pytest.raises(CommandError, match="can't be above"):
        e.add_constraint(prop, "limit_scale", values={"use_min": True, "least": 2, "use_max": True, "most": 1})
    with pytest.raises(CommandError, match="can't be above"):
        e.add_constraint(prop, "limit_location", values={"use_min_x": True, "min_x": 2, "use_max_x": True, "max_x": 1})


def bend(e, name="Road", cyclic=False):
    """A curve of points at uneven distances."""
    k = e.curve_new(name, [[0, 0, 0], [0.5, 0, 0], [4, 0, 0.5], [5, 4, 1], [5, 9, 1]])["node"]
    if cyclic:
        e.set_node_param(k, "cyclic", True)
    return k


def test_follow_path_goes_evenly_and_faces_along():
    e = Engine()
    road = bend(e)
    cart = e.add_shape("box_mesh", "Cart")["id"]
    e.place_object(cart, [7, 7, 7], scale=0.2)
    e.add_constraint(cart, "follow_path", road, frame=10, values={"frames": 50})
    line = CN.curve(AT.Places(e.scene.graph, e.scene, 0.0), road)
    assert np.allclose(matrix(e, cart, 0)[:3, 3], [0, 0, 0.1], atol=0.01)  # it waits at the start, standing on the curve
    assert np.allclose(matrix(e, cart, 200)[:3, 3], [5, 9, 1.1], atol=0.01)
    fine = np.arange(10, 60.01, 0.25)
    P = np.array([matrix(e, cart, f)[:3, 3] for f in fine])
    along = np.array([line.nearest(p) for p in P])
    assert np.allclose(np.diff(along), line.length / 200, rtol=0.03)  # a side of the road's line is one chord: its lift leans
    f = 33.0
    M, d = matrix(e, cart, f), line.at((f - 10) / 50 * line.length).direction
    assert np.allclose(unit(-M[:3, 1]), d, atol=1e-6) and M[2, 2] > 0
    x, A = drawn(e, cart, f)
    assert np.allclose(x, M[:3, 3], atol=1e-5) and np.allclose(unit(-A[:, 1]), d, atol=1e-5)


def test_the_curve_can_be_moved_closed_and_keyed():
    e = Engine()
    road = bend(e, cyclic=True)
    dot = e.add_empty("Dot")["id"]
    e.add_constraint(dot, "follow_path", road, values={"frames": 40, "place_offset": [0, 0, 0]})
    c = e.object_constraints(dot)["constraints"][0]
    assert c["values"]["clamp"] is False  # round and round
    assert np.allclose(matrix(e, dot, 7), matrix(e, dot, 47), atol=1e-9)
    before = matrix(e, dot, 7)[:3, 3]
    e.transform_object(road, move=[0, 0, 3])
    assert np.allclose(matrix(e, dot, 7)[:3, 3], before + [0, 0, 3], atol=1e-6)
    e.set_constraint(dot, c["id"], {"fixed_position": True})
    e.set_constraint(dot, c["id"], {"offset_factor": 0.0}, frame=0)
    e.set_constraint(dot, c["id"], {"offset_factor": 0.5}, frame=10)
    assert e.object_constraints(dot)["constraints"][0]["keyed"] == ["offset_factor"]
    line = CN.curve(AT.Places(e.scene.graph, e.scene, 0.0), road)
    assert np.allclose(matrix(e, dot, 10)[:3, 3], line.at(line.length / 2).place, atol=1e-6)
    with pytest.raises(CommandError, match="has keys"):
        e.set_constraint(dot, c["id"], {"offset_factor": 0.2})


def test_influence_goes_part_of_the_way_and_muted_does_nothing():
    e, cart, prop, aim = scene()
    free = [matrix(e, prop, f) for f in (0, 9.5)]
    e.add_constraint(prop, "damped_track", aim)
    D = matrix(e, prop, 9.5)[:3, :3] @ np.linalg.inv(free[1][:3, :3])
    e.set_constraint(prop, "damped_track", {"influence": 0.25})
    d = matrix(e, prop, 9.5)[:3, :3] @ np.linalg.inv(free[1][:3, :3])
    assert np.allclose(Rotation.from_matrix(d).as_rotvec(), 0.25 * Rotation.from_matrix(D).as_rotvec(), atol=1e-9)
    e.set_constraint(prop, "damped_track", {"influence": 1.0, "mute": True})
    assert np.array_equal(matrix(e, prop, 0), free[0])


@pytest.mark.parametrize(("kind", "values"), [("lag", {"frames": 8}), ("spring", {"frames": 10, "damping": 0.15})])
def test_a_trail_is_the_damped_spring_however_it_is_reached(kind, values):
    e = Engine()
    lamp = e.add_empty("Lamp", [0, 0, 0])["id"]
    for f, x in ((0, 0.0), (12, 3.0)):
        e.place_object(lamp, [x, 0, 0], frame=f)
        e.key_object(lamp, f)
    free = {f: matrix(e, lamp, f)[0, 3] for f in range(0, 41)}
    e.add_constraint(lamp, kind, values=values)
    w = 4.0 / values["frames"] if kind == "lag" else 2 * np.pi / values["frames"]
    z = 1.0 if kind == "lag" else values["damping"]
    goal = lambda t: np.interp(t, list(free), list(free.values()))  # noqa: E731
    want = solve_ivp(lambda t, y: [y[1], w * w * (goal(t) - y[0]) - 2 * z * w * y[1]], (0, 40), [0, 0], t_eval=np.arange(41), rtol=1e-9, atol=1e-10, max_step=0.5).y[0]
    fresh = matrix(e, lamp, 33)[0, 3]  # jumped to
    got = [matrix(e, lamp, f)[0, 3] for f in range(41)]  # played to
    assert np.allclose(got, want, atol=1e-6) and got[33] == fresh
    CN._trails.clear()
    assert matrix(e, lamp, 33)[0, 3] == fresh
    if kind == "spring":
        assert max(got) > 3.2  # it swings past
    a, b = matrix(e, lamp, 14)[0, 3], matrix(e, lamp, 15)[0, 3]
    assert min(a, b) - 1e-9 <= matrix(e, lamp, 14.5)[0, 3] <= max(a, b) + 0.05


def test_an_edit_is_seen_by_a_trail_and_a_long_time_forgets():
    e = Engine()
    cart = e.add_empty("Cart")["id"]
    lamp = e.add_empty("Lamp", [1, 0, 0])["id"]
    e.attach_object(lamp, cart)
    e.place_object(cart, [5, 0, 0], frame=10)
    e.key_object(cart, 10)
    e.key_object(cart, 0)
    e.add_constraint(lamp, "lag", values={"frames": 4})
    assert np.allclose(matrix(e, lamp, 2000)[:3, 3], [6, 0, 0], atol=1e-8)
    was = matrix(e, lamp, 6)[0, 3]
    e.transform_object(cart, move=[10, 0, 0], frame=10)
    assert abs(matrix(e, lamp, 6)[0, 3] - was) > 0.5


def test_a_turning_thing_trails_the_short_way():
    e = Engine()
    sign = e.add_shape("box_mesh", "Sign")["id"]
    e.place_object(sign, rotation=[0, 0, 170])
    e.key_object(sign, 0)
    e.place_object(sign, rotation=[0, 0, 190], frame=5)
    e.key_object(sign, 5)
    e.add_constraint(sign, "lag", values={"frames": 5})
    for f in range(30):
        a = np.degrees(np.arctan2(*matrix(e, sign, f)[[1, 0], 0])) % 360
        assert 169.9 < a < 190.1
    assert a == pytest.approx(190, abs=0.01)


def test_lamps_cameras_and_pictures_agree():
    e, cart, prop, aim = scene()
    e.add_light("spot", "Key", position=[0, -4, 3])
    cam = e.create_camera()["camera"]
    e.add_constraint(["light:Key", cam], "track_to", aim)
    from orrunfx.core.lighting_commands import scene_look
    from orrunfx.core.render_camera import camera_at

    for f in (0.0, 6.5, 20.0):
        to = matrix(e, aim, f)[:3, 3]
        li = next(x for x in AT.carry_look(scene_look(e.scene), e.scene, f).lights if x.name == "Key")
        assert np.allclose(unit(li.direction), unit(to - np.array(li.position)), atol=1e-9)
        assert np.allclose(li.position, [0, -4, 3])
        c = camera_at(e.scene, f, cam)
        assert np.allclose(unit(np.subtract(c["target"], c["eye"])), unit(to - np.array(c["eye"])), atol=1e-9)
        assert np.allclose(AT.Places(e.scene.graph, e.scene, f).place(cam)[:3, 3], c["eye"])


def test_a_collider_gets_the_path():
    e = Engine()
    road = bend(e)
    cart = e.add_shape("field_box", "Cart", {"size": [0.4, 0.4, 0.4]})["id"]
    e.object_collides(cart)
    e.add_constraint(cart, "follow_path", road, values={"frames": 20})
    e.add_constraint(cart, "lag", values={"frames": 3})
    got = AT.for_sim(e.scene).field_colliders[0]
    fps = e.scene.settings.fps
    assert got.keys[-1].time * fps >= 20
    for k in got.keys[::5]:
        F = AT.Places(e.scene.graph, e.scene, k.time * fps).carried(cart)
        assert np.allclose(k.position, F[:3, 3], atol=1e-9)
        assert np.allclose(AT.euler_matrix(k.rotation), F[:3, :3], atol=1e-6)
    from orrunfx.core import simcache

    before = simcache.sim_dict(e.scene)
    e.set_constraint(cart, "follow_path", {"frames": 30})
    assert simcache.sim_dict(e.scene) != before  # a cooked simulation is not kept for another path


def test_what_the_simulation_moves():
    e = Engine()
    prop = e.add_empty("Prop")["id"]
    e.create_object("rigid_box", "crate", position=[0, 0, 2])
    with pytest.raises(CommandError, match="moved by the simulation"):
        e.add_constraint("crate", "lag")
    wall = e.add_shape("field_box", "Wall")["id"]
    e.object_collides(wall)
    with pytest.raises(CommandError, match="acts on the simulation"):
        e.add_constraint(wall, "track_to", "crate")
    e.add_constraint(prop, "track_to", "crate")
    assert AT.needs_motion(e.scene)


def test_refusals_change_nothing():
    e, cart, prop, aim = scene()
    was = e.scene.graph
    for args, word in (((aim, "track_to", aim), "itself"), ((prop, "track_to"), "needs a target"), ((prop, "follow_path", aim), "not made from a curve"),
                       ((prop, "nope", aim), "type is one of"), ((prop, "lag", aim), "takes no target")):  # fmt: skip
        with pytest.raises(CommandError, match=word):
            e.add_constraint(*args)
    with pytest.raises(CommandError, match="already follows it"):
        e.add_constraint(cart, "track_to", prop)
    with pytest.raises(CommandError, match="same axis"):
        e.add_constraint(prop, "track_to", aim, values={"track_axis": "z"})
    with pytest.raises(CommandError, match="no setting"):
        e.add_constraint(prop, "track_to", aim, values={"speed": 1})
    e.add_constraint(aim, "lag")
    e.add_constraint(cart, "track_to", aim)
    with pytest.raises(CommandError, match="already"):
        e.attach_object(aim, prop)
    e.undo()
    e.undo()
    assert e.scene.graph == was


def test_order_removal_copies_undo_and_files(tmp_path):
    e, cart, prop, aim = scene()
    e.add_constraint(prop, "track_to", aim)
    e.add_constraint(prop, "spring")
    e.add_constraint(prop, "spring")
    ids = [c["id"] for c in e.object_constraints(prop)["constraints"]]
    assert ids == ["track_to", "spring", "spring_2"]
    e.set_constraint(prop, "spring_2", index=0)
    assert e.scene.graph["props"][prop]["constraints"][0]["id"] == "spring_2"
    e.set_constraint(prop, "track_to", {"influence": 0.0}, frame=0)
    e.set_constraint(prop, "track_to", {"influence": 1.0}, frame=10)
    made = e.duplicate_objects([prop, aim])["copies"]
    assert e.scene.graph["props"][made[prop]]["constraints"][1]["target"] == made[aim]
    assert e.object_constraints(made[prop])["constraints"][1]["keyed"] == ["influence"]
    e.save_scene(str(tmp_path / "a.orrun"))
    b = Engine()
    b.load_scene(str(tmp_path / "a.orrun"))
    for f in (0, 4.5, 30):
        assert np.allclose(matrix(b, prop, f), matrix(e, prop, f), atol=1e-12)
    was = matrix(e, prop, 10)
    n = len(e._undo)
    e.remove_constraint(prop, keep=True, frame=10)
    assert len(e._undo) == n + 1 and not e.object_constraints(prop)["constraints"]
    assert not [p for p in e.scene.anim["channels"] if p.startswith(f"constraint:{prop}/")]
    assert np.allclose(matrix(e, prop, 10), was, atol=1e-6)
    e.undo()
    assert e.object_constraints(prop)["constraints"][1]["keyed"] == ["influence"]
    e.remove_object(aim)
    assert "no target" in e.object_constraints(prop)["constraints"][1]["problem"]
    matrix(e, prop, 5)


def test_dragging_what_has_constraints():
    e, cart, prop, aim = scene()
    e.add_constraint(prop, "track_to", aim)
    was = matrix(e, prop)[:3, 3]
    e.transform_object(prop, move=[0.3, -0.2, 0.5])
    assert np.allclose(matrix(e, prop)[:3, 3], was + [0.3, -0.2, 0.5], atol=1e-6)
    e.detach_object(prop)
    assert np.allclose(matrix(e, prop)[:3, 3], was + [0.3, -0.2, 0.5], atol=1e-6)


def test_a_scene_without_any_cooks_as_before():
    e, cart, prop, aim = scene()
    e.detach_object(prop)
    assert AT.placed(e.scene.graph, e.scene, 5.0) is e.scene.graph and AT.for_sim(e.scene) is e.scene


def test_a_renamed_lamp_keeps_what_follows_it():
    e = Engine()
    e.add_light("point", "Sun", position=[3, 0, 2])
    e.add_light("spot", "Key", position=[0, -4, 3])
    e.add_constraint("Key", "damped_track", "Sun")
    e.set_constraint("Key", "damped_track", {"influence": 0.5}, frame=3)
    e.set_light("Sun", rename="Moon")
    e.set_light("Key", rename="Rim")
    got = e.object_constraints("Rim")["constraints"][0]
    assert got["values"]["target"] == "light:Moon" and got["keyed"] == ["influence"] and not got["problem"]
    e.remove_light("Rim")
    assert not [p for p in e.scene.anim["channels"] if p.startswith("constraint:")]


def test_from_the_library_it_still_looks(tmp_path):
    from orrunfx.library import objects as OB

    e, cart, prop, aim = scene()
    e.add_constraint(prop, "damped_track", aim)
    e.set_constraint(prop, "damped_track", {"influence": 0.7}, frame=4)
    for keep in ([cart, prop, aim], [cart, prop]):
        data = json.loads(json.dumps(OB.capture(e, keep, tmp_path)[0]))
        new = Engine()
        names = OB.put(new, data, [5.0, 0.0, 0.0], tmp_path, lambda g, n: None)["names"]
        got = new.object_constraints(names[prop])["constraints"][0]
        assert got["values"]["target"] == names.get(aim, "") and got["keyed"] == ["influence"] and bool(got["problem"]) == (aim not in names)
        assert np.isfinite(matrix(new, names[prop], 3)).all()


def test_a_lamp_keeps_a_character_lit(hero):
    e = Engine()
    e.create_object("character", "hero", package=hero, tier="far", position=[1, 0, 0])
    e.add_light("spot", "Key", position=[0, -4, 3])
    e.add_constraint("Key", "track_to", "hero")
    part = e.object_constraints("Key")["constraints"][0]["values"]["part"]
    assert part in e.character_joints("hero")["joints"]  # her chest, not the ground under her
    at = AT.Places(e.scene.graph, e.scene, 5.0).place("hero", "BONE", part)[:3, 3]
    from orrunfx.core.lighting_commands import scene_look

    li = next(x for x in AT.carry_look(scene_look(e.scene), e.scene, 5.0).lights if x.name == "Key")
    assert np.allclose(unit(li.direction), unit(at - np.array(li.position)), atol=1e-9) and at[2] > 0.9
    e.add_constraint("Key", "spring")
    assert np.isfinite(matrix(e, "Key", 9.5)).all()
    with pytest.raises(CommandError, match="character"):
        e.add_constraint("hero", "lag")


def test_the_path_ends_when_its_keyed_offset_lets_it():
    e = Engine()
    road = bend(e)
    dot = e.add_empty("Dot")["id"]
    e.add_constraint(dot, "follow_path", road, values={"frames": 100})
    c = e.object_constraints(dot)["constraints"][0]["id"]
    assert AT.last_frame(e.scene, e.scene.graph, dot) == 100
    e.set_constraint(dot, c, {"offset": 50.0}, frame=0)
    assert AT.last_frame(e.scene, e.scene.graph, dot) == 150
    assert not np.allclose(matrix(e, dot, 149), matrix(e, dot, 150)) and np.allclose(matrix(e, dot, 150), matrix(e, dot, 200))


def test_a_collider_can_follow_a_curve_just_drawn():
    e = Engine()
    cart = e.add_shape("field_box", "Cart")["id"]
    e.object_collides(cart, True)
    e.add_constraint(cart, "follow_path", bend(e))
    assert e.object_constraints(cart)["constraints"][0]["problem"] == ""


def test_the_next_of_a_deleted_targets_name_is_not_its_target():
    e, _cart, prop, aim = scene()
    e.add_constraint(prop, "track_to", aim)
    e.remove_object(aim)
    assert e.object_constraints(prop)["constraints"][0]["values"]["target"] == ""
    e.undo()
    assert e.object_constraints(prop)["constraints"][0]["values"]["target"] == aim
    with pytest.raises(CommandError, match="influence"):
        e.set_constraint(prop, "track_to", {"influence": None}, frame=0)


def test_keys_on_a_layer_count_like_the_scenes_own():
    e, cart, prop, aim = scene()
    e.add_constraint(prop, "track_to", aim)
    path = CN.channel(prop, "track_to", "influence")

    def layered(value, **more):
        layer = {"name": "fix", "mode": "replace", "weight": 1.0, "mute": False,
                 "channels": {path: {"keys": [[0, 0.0], [40, value]]}}, **more}
        e.scene.anim = AS.check({"channels": {}, "layers": [layer]})
        at = AT.Places(e.scene.graph, e.scene, 0.0)
        return CN.signature(at, prop), AT.last_frame(e.scene, e.scene.graph, prop)

    (one, end), (two, _) = layered(1.0), layered(0.5)
    assert end >= 40 and one != two and layered(1.0, weight=0.5)[0] != one and layered(1.0, mute=True)[1] < 40
    layered(1.0)
    moved = CN.renamed(e.scene.anim, prop, "Other")
    new = CN.channel("Other", "track_to", "influence")
    assert list(moved["layers"][0]["channels"]) == [new]
    assert set(CN.renamed(e.scene.anim, prop, "Other", copy=True)["layers"][0]["channels"]) == {path, new}
    assert not CN.renamed(e.scene.anim, prop, None)["layers"][0]["channels"]


def test_an_axis_taken_from_the_other_is_traded():
    """Track Z was refused while Up was Z, and Up Y while Track was -Y (testers, round ten)."""
    assert CN.trade("track_to", {"track_axis": "-y", "up_axis": "z"}, {"track_axis": "z"}) == {"track_axis": "z", "up_axis": "y"}
    assert CN.trade("track_to", {"track_axis": "-y", "up_axis": "z"}, {"up_axis": "y"}) == {"up_axis": "y", "track_axis": "-z"}
    assert CN.trade("track_to", {"track_axis": "-y", "up_axis": "z"}, {"track_axis": "x"}) == {"track_axis": "x"}
    assert CN.trade("copy_location", {}, {"influence": 0.5}) == {"influence": 0.5}
