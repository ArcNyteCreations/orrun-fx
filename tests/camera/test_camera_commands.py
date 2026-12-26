# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera commands: ready shots, use, aim, focus, direct, cuts, takes and view settings (docs/CAMERAS.md)."""

import math
import os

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


def test_every_guide_and_safe_area_draws_its_own_lines():
    seen = {}
    for k in ("thirds", "centre", "golden", "diagonals", "golden_a", "golden_b", "harmony_a", "harmony_b"):
        lines = VO.guide_lines({**VO.DEFAULTS, k: True}, 16 / 9)
        assert lines and all(-1e-9 <= c <= 1.0 + 1e-9 for x in lines for c in x), k
        seen[k] = tuple(np.round(lines, 6).ravel())
    assert len(set(seen.values())) == len(seen)
    whole = {**VO.DEFAULTS, "safe": True, "safe_centre": True}
    base = VO.safe_boxes(whole)
    assert len(base) == 4 and len(VO.safe_boxes({**whole, "safe_centre": False})) == 2 and not VO.safe_boxes(VO.DEFAULTS)
    keys = [f"safe_{c}{w}_{a}" for c in ("", "centre_") for w in ("title", "action") for a in "xy"]
    for i, k in enumerate(keys):  # each margin moves its own box, on its own sides
        got = VO.safe_boxes({**whole, k: 0.2})
        moved = [j for j in range(4) if got[j] != base[j]]
        assert moved == [i // 2] and got[i // 2][i % 2] == pytest.approx(0.1), k
    assert VO.crop_ratio({**VO.DEFAULTS, "crop": "own", "crop_own": 1.9}) == 1.9


def test_the_background_picture_lies_where_it_is_told():
    from orrunfx.app.vk.camera_fx import picture_map

    base = picture_map(VO.DEFAULTS, (200, 100), (160.0, 90.0))
    for k, v in {"picture_fit": "stretch", "picture_x": 0.2, "picture_y": 0.2, "picture_turn": 30.0, "picture_scale": 2.0, "picture_flip_x": True,
                 "picture_flip_y": True}.items():  # fmt: skip
        assert picture_map({**VO.DEFAULTS, k: v}, (200, 100), (160.0, 90.0)) != base, k


def test_cameras_of_one_name_keep_their_own_files_and_cuts(e):
    from orrunfx.core.camera_commands import own_names

    a = e.create_camera("Same")["camera"]
    b = e.create_camera("same ", use=False)["camera"]
    c = e.create_camera("Other", use=False)["camera"]
    names = own_names(e.scene)
    assert names[c] == "Other" and len({take_output("a.png", n).lower() for n in names.values()}) == 3
    e.cut_to_camera(b, 12)
    assert e.list_cameras(11)["in_use"] == a and e.list_cameras(12)["in_use"] == b


def test_a_second_pull_starts_where_the_first_one_ended(e):
    c = e.create_camera("A", eye=[1, -8, 1], target=[1, 2, 1])["camera"]

    def focus(f):
        return camera_at(e.scene, f, c)["lens"]["focus"]

    e.focus_camera(c, "hero")
    e.focus_camera(c, [1.0, -5.0, 1.0], pull_from=10, pull_over=10)
    e.focus_camera(c, [1.0, -2.0, 1.0], pull_from=50, pull_over=10)
    assert focus(45) == pytest.approx(3.0, abs=0.01) and focus(80) == pytest.approx(6.0, abs=0.01)
    e.focus_camera(c, 4.0)  # a plain focus ends the pull
    assert focus(0) == focus(80) == pytest.approx(4.0, abs=0.01)


@pytest.mark.usefixtures("vulkan")
def test_takes_are_one_pass_over_the_simulation(e, monkeypatch, tmp_path):
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    e.create_camera("A")
    e.create_camera("B", eye=[3, -5, 2], target=[1, 2, 1], use=False)
    e.set_render_settings(output=str(tmp_path / "s_##.png"), time_old=100, time_new=200)
    steps, drawn = [], []
    step = e.step
    monkeypatch.setattr(e, "step", lambda n=1: (steps.append(n), step(n))[1])

    def draw(scene, settings, exr, png, **kw):
        drawn.append((os.path.basename(png), tuple(np.round(scene.camera.basis()[0], 3))))
        return {"seconds": 0.0, "spp": 1, "denoised": False, "notes": [], "png": png, "exr": exr}

    monkeypatch.setattr(O, "render_scene", draw)
    got = e.render_takes("1-3")["takes"]
    assert sum(steps) <= 4 and got["A"]["frames"] == got["B"]["frames"] == [2, 3, 4, 5, 6, 7]  # three frames played at half speed
    assert [n for n, _ in drawn if "_A_" in n] == [f"s_A_{k:02d}.png" for k in range(2, 8)]
    assert len({at for n, at in drawn if "_A_" in n}) == 1 != len({at for _, at in drawn})


def test_one_video_is_one_size(e):
    from orrunfx.core.render_commands import video_sizes

    a = e.create_camera("A")["camera"]
    b = e.create_camera("B", use=False)["camera"]
    e.cut_to_camera("B", 12)
    assert video_sizes(e.scene, e.scene.render, [10, 12]) == ""
    e.set_node_param(b, "width", 400)
    e.set_node_param(b, "height", 200)
    why = video_sizes(e.scene, e.scene.render, [10, 12])
    assert "400 × 200 from frame 12" in why and video_sizes(e.scene, e.scene.render, [10, 12], a) == ""
