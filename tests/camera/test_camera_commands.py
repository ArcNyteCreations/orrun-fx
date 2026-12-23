# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera commands: ready shots, use, aim, focus, direct, cuts, takes and view settings (docs/CAMERAS.md)."""

import math

import numpy as np
import pytest

from orrunfx.camera.shots import SHOTS
from orrunfx.core import view_options as VO
from orrunfx.core.camera_commands import take_output
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.render_camera import camera_at


@pytest.fixture
def e():
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "hero", position=[1.0, 2.0, 1.0], half_extents=[0.4, 0.3, 1.0])
    return e


@pytest.mark.parametrize("shot", sorted(SHOTS))
def test_every_ready_shot_holds_its_subject(e, shot):
    got = e.create_camera(shot, shot=shot, subject="hero")
    cam = camera_at(e.scene, 0.0, got["camera"])
    w, h = cam.get("size") or (e.scene.render.width, e.scene.render.height)
    fwd = np.subtract(cam["target"], cam["eye"])
    fwd /= np.linalg.norm(fwd)
    at = np.array([1.0, 2.0, 1.0]) - cam["eye"]
    depth = float(at @ fwd)
    off = math.degrees(math.atan2(float(np.linalg.norm(at - depth * fwd)), depth))
    if shot != "whip pan":  # it starts looking away
        assert off < 0.75 * cam["fov"] * max(1.0, w / h)
        assert 2.0 * math.degrees(math.atan(1.0 / depth)) < 2.1 * cam["fov"]  # not inside it
    if SHOTS[shot].size[0]:
        assert (w, h) == SHOTS[shot].size


def test_a_camera_is_one_undo_step_and_is_in_use(e):
    n = len(e._undo)
    got = e.create_camera("Wide")
    assert len(e._undo) == n + 1 and e.list_cameras()["in_use"] == got["camera"]
    assert e.create_camera("Wide")["name"] == "Wide 2"
    e.undo()
    e.undo()
    assert not e.list_cameras()["cameras"] and e.scene.render.active_camera == ""
    with pytest.raises(CommandError):
        e.create_camera("x", subject="nobody")
    with pytest.raises(CommandError):
        e.use_camera("nobody")


def test_aim_puts_the_camera_exactly_there(e):
    c = e.create_camera("A")["camera"]
    at = e.aim_camera("A", eye=[0, -5, 2], target=[0, 0, 1], fov=30.0)["at"]
    assert np.allclose(at["eye"], [0, -5, 2]) and at["fov"] == pytest.approx(30.0, abs=0.01)
    node = e.list_cameras()["cameras"][0]["nodes"][0]
    e.set_keyframe(node, "position.x", 0, 0.0)
    e.set_keyframe(node, "position.x", 10, 1.0)
    e.aim_camera(c, eye=[7, -5, 2], frame=10)  # a camera that moves gets a key, not a jump of the whole move
    assert camera_at(e.scene, 10, c)["eye"][0] == pytest.approx(7.0) and camera_at(e.scene, 0, c)["eye"][0] == pytest.approx(0.0)


def test_focus_adds_a_node_and_pulls(e):
    c = e.create_camera("A", eye=[1, -8, 1], target=[1, 2, 1])["camera"]
    e.focus_camera(c, "hero", fstop=2.0)
    lens = camera_at(e.scene, 0, c)["lens"]
    assert lens["fstop"] == 2.0 and lens["focus"] == pytest.approx(10.0, abs=0.01)
    e.focus_camera(c, [1.0, -5.0, 1.0], pull_from=10, pull_over=10)
    assert camera_at(e.scene, 9, c)["lens"]["focus"] == pytest.approx(10.0, abs=0.01)
    assert camera_at(e.scene, 30, c)["lens"]["focus"] == pytest.approx(3.0, abs=0.01)
    with pytest.raises(CommandError):
        e.focus_camera(c, -1.0)


def test_direct_makes_nodes_in_order(e):
    c = e.create_camera("A")["camera"]
    got = e.direct_camera("A", [{"do": "lens", "focal": 85.0}, {"do": "move", "move": "push in", "amount": 1.0, "length": 24.0}, {"do": "shake", "strength": 0.5}])
    kinds = [e.scene.graph["nodes"][k]["type"] for k in got["nodes"]]
    assert kinds == ["camera_body", "camera_lens", "camera_move", "camera_shake", "camera_output"] and got["camera"] == c
    assert e.scene.graph["nodes"][got["nodes"][1]]["params"]["focal"] == 85.0
    with pytest.raises(CommandError):
        e.direct_camera("A", [{"do": "fly"}])


def test_cuts_between_cameras(e):
    a = e.create_camera("A")["camera"]
    b = e.create_camera("B", use=False)["camera"]
    n = len(e._undo)
    assert e.cut_to_camera("B", 12) == {"cuts": [12]} and len(e._undo) == n + 1
    assert e.list_cameras(11)["in_use"] == a and e.list_cameras(12)["in_use"] == b


def test_view_settings(e):
    assert e.get_view_settings() == VO.DEFAULTS
    e.set_view_settings({"thirds": True, "crop": "2.39"})
    assert e.scene.render.viewing == {"thirds": True, "crop": "2.39"}
    with pytest.raises(CommandError):
        e.set_view_settings({"sharp": "very"})
    e.undo()
    assert e.scene.render.viewing == {}


def test_guides_cross_where_they_should():
    a = 2.0
    on = {**VO.DEFAULTS, "golden_a": True}
    (dx0, dy0, dx1, dy1), *legs = VO.guide_lines(on, a)
    for x0, y0, x1, y1 in legs:  # right angles on the screen, ending on the diagonal
        assert ((x1 - x0) * a) * ((dx1 - dx0) * a) + (y1 - y0) * (dy1 - dy0) == pytest.approx(0.0, abs=1e-9)
        assert x1 == pytest.approx(y1)
    x0, y0, x1, y1 = VO.crop_box({**VO.DEFAULTS, "crop": "2.39"}, 1.43)
    assert x0 == 0.0 and (x1 - x0) * 1.43 / (y1 - y0) == pytest.approx(2.39)
    x0, y0, x1, y1 = VO.crop_box({**VO.DEFAULTS, "crop": "9:16", "crop_y": 1.0}, 16 / 9)
    assert (y0, y1) == (0.0, 1.0) and (x1 - x0) * 16 / 9 == pytest.approx(9 / 16)


def test_take_names():
    assert take_output("renders/shot_####.exr", "Wide Low") == "renders/shot_Wide_Low_####.exr"
    assert take_output("a.mp4", "B") == "a_B.mp4"
