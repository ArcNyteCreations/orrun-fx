# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera nodes: the path they make, frame by frame (docs/CAMERAS.md)."""

import math

import numpy as np
import pytest

from orrunfx.camera import motion as M
from orrunfx.camera import optics as O
from orrunfx.camera import rigs as R
from orrunfx.camera import solve as S
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import GraphError
from orrunfx.core.render_camera import camera_at, camera_of, cut_frames


def chain(e, *nodes, name="Camera", **body):
    """Camera Body, then ``nodes`` ((type, settings)), then a Camera; returns the ids."""
    ids = [e.create_node("camera_body", params=body)["id"]]
    for kind, p in nodes:
        ids.append(e.create_node(kind, params=p)["id"])
    ids.append(e.create_node("camera_output", params={"name": name})["id"])
    for a, b in zip(ids, ids[1:], strict=False):
        e.connect(a, "camera", b, "camera")
    return ids


def look(c):
    d = np.subtract(c["target"], c["eye"])
    return d / np.linalg.norm(d)


@pytest.fixture
def e():
    S.forget()
    M.use(None)
    return Engine()


def test_a_body_alone_is_a_plain_camera(e):
    chain(e, position=[0, -4, 1], target=[0, 0, 1])
    c = camera_at(e.scene, 0)
    assert c["eye"] == [0, -4, 1] and np.allclose(c["target"], [0, 0, 1]) and np.allclose(c["up"], [0, 0, 1])
    assert "lens" not in c and c["fov"] == pytest.approx(math.degrees(2 * math.atan(18 / 50 / (16 / 9))), abs=1e-4)


def test_a_camera_deleted_meanwhile_is_a_plain_error(e):
    """The view lists the cameras, the engine's thread deletes one, the view asks for its place: refused, not a KeyError."""
    out = chain(e)[-1]
    e.delete_node(out)
    with pytest.raises(GraphError, match="deleted"):
        camera_at(e.scene, 0, out)


@pytest.mark.usefixtures("vulkan")
def test_moving_a_camera_keeps_the_simulation(e):
    e.create_object("rigid_box", "crate", position=[0, 0, 1], half_extents=[0.2, 0.2, 0.2])
    ids = chain(e)
    e.step(1)
    sim = e.sim
    e.set_node_param(ids[0], "position", [1, -5, 2])
    assert e.sim is sim and camera_at(e.scene, 0)["eye"] == [1, -5, 2]


def test_a_path_does_not_depend_on_which_frame_is_asked_first(e):
    chain(e, ("camera_rig", {"rig": "crane", "swing": 0.0}), ("camera_operator", {"point": [2, 0, 1]}), ("camera_shake", {}), ("camera_impact", {"frames": "5 30:2"}))
    far = camera_at(e.scene, 200)
    near = [camera_at(e.scene, f) for f in (3, 40)]
    S.forget()
    assert [camera_at(e.scene, f) for f in (3, 40)] == near
    assert camera_at(e.scene, 200) == far


def test_a_push_in_by_nodes_is_eased(e):
    chain(e, ("camera_move", {"move": "push in", "amount": 2.0, "start": 10, "length": 20}), position=[0, -6, 1], target=[0, 0, 1])
    y = [camera_at(e.scene, f)["eye"][1] for f in (0, 10, 20, 30, 50)]
    assert y == pytest.approx([-6, -6, -5, -4, -4])


def test_a_dolly_zoom_keeps_the_subject_its_size(e):
    chain(e, ("camera_move", {"move": "dolly zoom", "amount": 2.5, "start": 0, "length": 24}), position=[0, -4, 1], target=[0, 0, 1])
    size = [1 / (math.tan(math.radians(c["fov"]) / 2) * math.dist(c["eye"], c["target"])) for c in (camera_at(e.scene, f) for f in (0, 9, 24))]
    assert size == pytest.approx([size[0]] * 3, rel=1e-6)
    assert math.dist(camera_at(e.scene, 24)["eye"], [0, 0, 1]) == pytest.approx(10.0)


def test_springs_match_a_fine_integration():
    """The exact step against a plain integration in tiny steps (a second method)."""
    t = np.arange(60) / 24.0
    goal = np.where(t < 0.5, 0.0, 1.0)[:, None] + 0.3 * t[:, None]
    for s, z in ((0.7, 1.0), (0.5, 0.3)):
        got = R.spring(goal, np.full(60, s), np.full(60, z), 24.0)[:, 0]
        w, x, v, fine = 4.0 / s, goal[0, 0], 0.0, [goal[0, 0]]
        for i in range(1, 60):
            for k in range(2000):
                g = goal[i - 1, 0] + (goal[i, 0] - goal[i - 1, 0]) * (k + 0.5) / 2000
                v += (w * w * (g - x) - 2 * z * w * v) / 48000
                x += v / 48000
            fine.append(x)
        assert np.abs(got - fine).max() < 2e-3
    jump = (t >= 0.5)[:, None] * 1.0
    assert R.spring(jump, np.full(60, 0.5), np.full(60, 0.3), 24.0).max() > 1.2
    assert R.spring(jump, np.full(60, 0.5), np.ones(60), 24.0).max() <= 1.0 + 1e-9


def test_the_operator_reacts_late_overshoots_and_settles(e):
    ids = chain(e, ("camera_operator", {"delay": 0.25, "speed": 0.5, "overshoot": 0.8, "dead": 0.0}), position=[0, -5, 1])
    for f, x in ((0, 0.0), (24, 0.0), (25, 3.0)):
        e.set_keyframe(ids[1], "point", f, x, "linear", "x")
    yaw = [math.degrees(math.atan2(look(camera_at(e.scene, f))[0], look(camera_at(e.scene, f))[1])) for f in range(100)]
    end = math.degrees(math.atan2(3, 5))
    assert max(np.abs(yaw[:30])) < 0.01  # 0.25 s is 6 frames
    assert max(yaw) > end * 1.05 and yaw[-1] == pytest.approx(end, abs=0.2)


def test_the_operator_puts_the_pick_where_it_was_asked(e):
    chain(e, ("camera_operator", {"point": [0.3, 0, 1.2], "at_x": 1 / 3, "at_y": 1 / 3, "dead": 0.0}), position=[0, -5, 1])
    c = camera_at(e.scene, 60)
    d, right = look(c), np.cross(look(c), c["up"])
    p = np.subtract([0.3, 0, 1.2], c["eye"])
    t = math.tan(math.radians(c["fov"]) / 2)
    assert p @ right / (p @ d) / (t * 16 / 9) == pytest.approx(1 / 3, abs=0.02)
    assert p @ np.asarray(c["up"]) / (p @ d) / t == pytest.approx(1 / 3, abs=0.02)


def test_focus_goes_from_one_object_to_another(e):
    e.create_object("rigid_box", "near", position=[0, -2, 1], half_extents=[0.1, 0.1, 0.1])
    e.create_object("rigid_box", "far", position=[0, 3, 1], half_extents=[0.1, 0.1, 0.1])
    chain(e, ("camera_focus", {"on": "object", "object": "near", "pull": True, "to_object": "far", "start": 10, "length": 10, "nearer": 0.1}), position=[0, -5, 1])
    got = [camera_at(e.scene, f)["lens"]["focus"] for f in (0, 10, 15, 20, 40)]
    assert got[0] == got[1] == pytest.approx(2.9) and got[3] == got[4] == pytest.approx(7.9)
    assert got[2] == pytest.approx(2 / (1 / 2.9 + 1 / 7.9))


def test_focus_breathing_widens_nothing_at_infinity():
    assert O.vertical_fov({"breathing": 1.0}, 1.5, 1e6) == pytest.approx(O.vertical_fov({}, 1.5), rel=1e-4)
    f = 0.5 * 24 / math.tan(math.radians(O.vertical_fov({"breathing": 1.0}, 1.5, 0.5)) / 2)
    assert 1 / f == pytest.approx(1 / 50 - 1 / 500 + 0, rel=1e-6)  # the thin lens: 1/v = 1/f - 1/d


def test_a_crash_shakes_later_and_softer_far_away(e):
    def jolt(y):
        S.forget()
        eng = Engine()
        chain(eng, ("camera_impact", {"frames": "10", "sound_speed": 100.0, "reach": 20.0}), position=[0, y, 1])
        p = S.path(eng.scene, camera_of(eng.scene, 0), 100)
        d = np.linalg.norm(p.eye - p.eye[0], axis=1)
        return int(np.flatnonzero(d > 1e-9)[0]) + S.FIRST, d.max()

    (a, big), (b, small) = jolt(-2.0), jolt(-52.0)
    assert 10 <= a <= 12 and b - a == pytest.approx(12, abs=1) and small == pytest.approx(big * 0.5 ** (50 / 20), rel=0.35)


@pytest.mark.usefixtures("vulkan")
def test_blows_come_from_the_simulation(e):
    e.create_object("rigid_box", "crate", position=[0, 0, 1.5], half_extents=[0.25, 0.25, 0.25])
    m = M.Motion(e.scene)
    from orrunfx.core.snapshot import snapshot

    for _ in range(30):
        e.step(1)
        m.note(e.scene, snapshot(e))
    got = M.hits(e.scene, m)
    fall = 24 * math.sqrt(2 * 1.25 / M.GRAVITY)
    assert got and abs(got[0].frame - fall) <= 1.5 and got[0].size == pytest.approx(125 * math.sqrt(2 * 9.81 * 1.25) / 1000, rel=0.35)
    assert all(ev.frame <= fall + 8 for ev in got)  # lying still is no blow
    assert m.at("crate", 5.5)[2] == pytest.approx(0.5 * (m.at("crate", 5)[2] + m.at("crate", 6)[2]))


def test_recorded_shakes_loop_without_a_seam_and_never_repeat():
    for kind in R.SHAKES:
        t = np.arange(0, 60, 1 / 48)
        a = R.shake(kind, t, 0)
        step = np.abs(np.diff(a, axis=0)).max(0)
        n = 48 * len(R.recorded()[R.SHAKES[kind]]) // 24
        one = R._cubic(R.recorded()[R.SHAKES[kind]], t[:n] * 24)
        inside = np.abs(np.diff(one, axis=0)).max(0)
        assert (step <= 2.5 * inside + 1e-6).all(), kind
        assert np.abs(a[: n - 40] - a[n : 2 * n - 40]).max() > 1e-4


def test_a_zoomed_lens_shakes_less(e):
    def turn(focal):
        S.forget()
        eng = Engine()
        chain(eng, ("camera_lens", {"focal": focal}), ("camera_shake", {"move": 0.0}))
        p = S.path(eng.scene, camera_of(eng.scene, 0), 90)
        return np.arccos(np.clip((p.turn[:, :, 2] * p.turn[0, :, 2]).sum(1), -1, 1)).max()

    assert turn(200.0) == pytest.approx(0.25 * turn(50.0), rel=0.02)


def test_cameras_cut_at_markers_named_after_them(e):
    a = chain(e, name="Wide", position=[0, -9, 2])
    b = chain(e, name="Close", position=[0, -2, 1])
    assert camera_of(e.scene, 0) == ""  # two cameras and none picked: nothing changes behind the artist's back
    e.set_render_settings(active_camera=a[-1])
    assert camera_of(e.scene, 90) == a[-1] and cut_frames(e.scene) == []
    e.add_marker(40, "Close")
    e.add_marker(60, "Wide")
    e.add_marker(70, "a note")
    assert [camera_of(e.scene, f) for f in (0, 39, 40, 59, 60, 80)] == [a[-1], a[-1], b[-1], b[-1], a[-1], a[-1]]
    assert cut_frames(e.scene) == [40, 60] and camera_at(e.scene, 40)["eye"] == [0, -2, 1]


def test_a_car_mount_rides_and_turns_with_its_object(e):
    e.create_object("rigid_box", "car", position=[0, 0, 0.5], half_extents=[0.5, 1, 0.4])
    ids = chain(e, ("camera_rig", {"rig": "car mount", "follow": "car", "turn": True}), position=[0, -4, 2], target=[0, 0, 0.5])
    m = M.Motion(e.scene)
    for f in range(100):  # half a circle of radius 10, starting along +Y
        a = math.pi * min(f, 80) / 80
        m.frames[f] = {"car": np.array([10 - 10 * math.cos(a), 10 * math.sin(a), 0.5])}
    c = camera_at(e.scene, 95, ids[-1], m)
    assert np.allclose(c["eye"], [20, 4, 2], atol=0.25) and np.allclose(c["target"], [20, 0, 0.5], atol=0.05)


def test_missing_wires_and_wrong_settings_say_why(e):
    lens = e.create_node("camera_lens")["id"]
    out = e.create_node("camera_output")["id"]
    e.connect(lens, "camera", out, "camera")
    with pytest.raises(ValueError, match="Camera Body"):
        S.path(e.scene, out, 0)
    with pytest.raises(CommandError):
        e.set_node_param(lens, "focal", -3.0)


def test_a_3d_pair_says_when_it_strains_eyes():
    lens = {"stereo": "off_axis", "eye_distance": 65.0, "converge": 5.0}
    far, = O.strain(lens, 0.5)  # the picture is 5 m wide where the eyes meet: 65 mm is 1.3 % of it
    assert "1.3 %" in far and "under 50 mm" in far
    assert O.strain({**lens, "converge": 20.0}, 0.5, 20.0) == []
    near, = O.strain({**lens, "converge": 20.0}, 0.5, 1.0)
    assert "(1.00 m) comes 6.2 %" in near  # 0.065 / 20 * (20 / 1 - 1)
    assert O.strain({**lens, "stereo": "off"}, 0.5, 0.1) == [] and "parallel" in O.strain({**lens, "stereo": "parallel"}, 0.5)[0]
    assert O.nearest((0, -5, 1), (0, 1, 0), (-1, -1, 0), (1, 1, 2)) == pytest.approx(4.0)


def test_the_guide_lists_every_setting():
    from pathlib import Path

    from orrunfx.core import render_options, view_options

    text = (Path(__file__).parents[2] / "docs" / "CAMERAS.md").read_text(encoding="utf-8")
    assert not [k for k in (*render_options.OPTIONS, *view_options.OPTIONS) if f"`{k}`" not in text]


def test_nodes_that_look_through_a_moving_camera_follow_it(e):
    from orrunfx.core import nodegraph as G

    e.create_node("scene_camera", "seen")
    e.create_node("box_mesh", "box", {})
    e.create_node("value_position_set", "at", {})
    e.connect("box", "geometry", "at", "geometry")
    e.connect("seen", "position", "at", "position")
    chain(e, ("camera_move", {"move": "push in", "amount": 2.0, "start": 0, "length": 10}), position=[0.0, -6.0, 1.0], target=[0.0, 0.0, 1.0])
    for f in (0, 5, 10):
        assert np.asarray(e.geometry("at", frame=f).P)[0] == pytest.approx(camera_at(e.scene, f)["eye"], abs=1e-4)
    assert camera_at(e.scene, 0)["eye"] != camera_at(e.scene, 10)["eye"] and G.Graph(e.scene.graph).time_dependent("seen")


def test_the_pixel_shape_and_own_size_reach_the_lens(e):
    ids = chain(e)
    wide = camera_at(e.scene, 0, ids[-1])["fov"]
    e.set_render_settings(pixel_aspect=2.0)
    S.forget()
    squeezed = camera_at(e.scene, 0, ids[-1])["fov"]  # the same width of film over twice the shape: half the height
    assert math.tan(math.radians(squeezed) / 2) == pytest.approx(0.5 * math.tan(math.radians(wide) / 2), rel=1e-3)
    e.set_node_param(ids[-1], "width", 400)
    assert camera_at(e.scene, 0, ids[-1]).get("size") is None  # half a size is none
    e.set_node_param(ids[-1], "height", 200)
    assert tuple(camera_at(e.scene, 0, ids[-1])["size"]) == (400, 200)


def test_an_impacts_settings_are_read_when_it_lands(e):
    def jolts(**keys):
        S.forget()
        eng = Engine()
        ids = chain(eng, ("camera_impact", {"frames": "10 60", "sound_speed": 0.0, "reach": 20.0}), position=[0, -6, 1])
        for k, (a, b) in keys.items():
            eng.set_keyframe(ids[1], k, 30, a)
            eng.set_keyframe(ids[1], k, 40, b)
        p = S.path(eng.scene, camera_of(eng.scene, 0), 100)
        d = np.linalg.norm(p.eye - p.eye[0], axis=1)
        return d[: 45 - S.FIRST].max(), d[50 - S.FIRST :].max()

    a, b = jolts()
    c, d = jolts(reach=(20.0, 1.0))
    assert c == pytest.approx(a, rel=0.01) and d < 0.2 * b


def test_a_blast_of_the_scene_shakes_the_camera(e):
    e.create_object("gas_source", "bang", center=[0, 0, 1], size=[1.0, 1.0, 1.0], fuel=2.0, start=20, end=24)
    ids = chain(e, ("camera_impact", {"sound_speed": 100.0}), position=[0, -20, 1])
    p = S.path(e.scene, ids[-1], 100)
    d = np.linalg.norm(p.eye - p.eye[0], axis=1)
    assert int(np.flatnonzero(d > 1e-9)[0]) + S.FIRST == pytest.approx(20 + 24 * 0.2, abs=2)  # 20 m at 100 m/s


def test_a_marker_may_hold_a_cameras_node(e):
    a, b = chain(e, name="Same", position=[0, -9, 2]), chain(e, name="Same", position=[0, -2, 1])
    e.set_render_settings(active_camera=a[-1])
    e.add_marker(40, b[-1])
    assert camera_of(e.scene, 39) == a[-1] and camera_of(e.scene, 40) == b[-1]
