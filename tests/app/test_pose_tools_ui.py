# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose tool's animation tools in the window (docs/plans/animation-tools.md): whole-body drags with pins through
real mouse events, filled in-betweens, the In-between slider, the physics ghost and its layer."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QSlider  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

G = 9.81


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=package)
    w = MainWindow(engine=e, end_frame=48)
    w.autocook_btn.setChecked(False)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    w.selected = w.viewport.selected = "hero"
    w.rig.flesh_on = False
    w.rig.set_on(True)
    refill(w)
    cam = w.viewport.camera  # look at the body from the front, all of it in view
    cam.target, cam.distance, cam.yaw, cam.pitch = np.array([0.0, 0.0, 0.9]), 4.0, -np.pi / 2, 0.0
    app.processEvents()
    yield w
    w.rig.set_on(False)
    w.cancel_cook()
    w.close()


def refill(w):
    w._fill_props()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    w._refresh_handles()


def find(w, kind, name):
    return w.findChild(kind, f"rig_{name}")


def at(w, joint):
    """The control's place on the viewport, in logical pixels."""
    vp = w.viewport
    pts, _ = vp.camera.project(np.array([w.rig.positions[joint]]), vp.width(), vp.height())
    return QPoint(round(pts[0][0]), round(pts[0][1]))


def hero(w):
    return w.engine.scene.find("hero")


def drag(w, joint, dx, dy):
    vp, p = w.viewport, at(w, joint)
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, p)
    for i in (1, 2, 3, 4):
        QTest.mouseMove(vp, p + QPoint(dx * i // 4, dy * i // 4))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, p + QPoint(dx, dy))


def test_dragging_a_hand_down_brings_the_body_and_leaves_the_feet(app, window):
    w = window
    feet = {j: w.rig.positions[j].copy() for j in ("foot.L", "foot.R")}
    hips, hand = w.rig.positions[w.rig.hips].copy(), w.rig.positions["hand.L"].copy()
    assert set(feet) <= w.rig.held()
    drag(w, "hand.L", 0, 120)
    wait(app, lambda: hero(w).keys)
    wait(app, lambda: not w.busy)
    w._refresh_handles()
    assert w.rig.positions["hand.L"][2] < hand[2] - 0.2
    assert w.rig.positions[w.rig.hips][2] < hips[2] - 0.03
    from orrunfx.character import motion as M

    tr = M.sample(hero(w), [0.0, 1.0], w.rig.lim)
    toes = [w.rig.lim.sk.index(j) for j in ("toe.L", "toe.R")]
    assert np.abs(tr.joints[0, toes] - w.rig.lim.bind[toes, :3, 3]).max() < 3e-3
    w.send("undo")
    wait(app, lambda: not hero(w).keys)


def test_a_click_pins_a_joint_and_a_second_lets_it_go(app, window):
    w = window
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "hand.R"))  # the first click picks it
    assert w.rig.part == "hand.R" and "hand.R" not in w.rig.held()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "hand.R"))
    assert "hand.R" in w.rig.held() and not hero(w).keys and w.viewport._handle_drag is None
    before = w.rig.positions["hand.R"].copy()
    g = w.viewport.handles[0]
    tokens = [s.token for s in g.shapes(w.viewport.camera, w.viewport.height())]
    assert tokens.count("rig.pin") == len(w.rig.held())
    w._on_handle(g, "hand.L", {"by": [0.0, -0.2, 0.1]}, False)
    assert np.linalg.norm(w.rig.positions["hand.R"] - before) < 3e-3
    w._cancel_handle(g)
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "hand.R"))  # the left hand was in use: pick this one again
    assert w.rig.part == "hand.R" and "hand.R" in w.rig.held()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "hand.R"))
    assert "hand.R" not in w.rig.held()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "foot.L"))
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, "foot.L"))  # a standing foot is let go
    assert "foot.L" not in w.rig.held() and w.rig.pins == {"foot.L": False}
    refill(w)
    find(w, QPushButton, "unpin").click()
    assert "foot.L" in w.rig.held()


def test_r_and_a_number_turn_the_picked_joint(app, window):
    w = window
    w.rig.pick(next(js[0] for js in w.rig.limbs.values() if js[-1] == "hand.L"))
    before = w.rig.positions["hand.L"].copy()
    for k in (Qt.Key_R, Qt.Key_Y, Qt.Key_3, Qt.Key_0):
        QTest.keyClick(w.viewport, k)
    moved = w.rig.positions["hand.L"].copy()
    assert np.linalg.norm(moved - before) > 0.15
    QTest.keyClick(w.viewport, Qt.Key_Escape)
    assert np.allclose(w.rig.positions["hand.L"], before, atol=1e-6) and not hero(w).keys
    for k in (Qt.Key_R, Qt.Key_Y, Qt.Key_3, Qt.Key_0, Qt.Key_Return):
        QTest.keyClick(w.viewport, k)
    wait(app, lambda: hero(w).keys and not w.busy)
    w._refresh_handles()
    assert np.allclose(w.rig.positions["hand.L"], moved, atol=2e-3)


def test_one_limb_only_when_whole_body_is_off(app, window):
    w = window
    find(w, QPushButton, "whole").click()
    assert not w.rig.whole and w.rig.hips is None
    g = w.viewport.handles[0]
    w._on_handle(g, "hand.L", {"by": [0.0, -0.1, -0.4]}, False)
    assert not w.rig.root4.any()
    w._cancel_handle(g)


def test_keying_fills_the_frames_and_the_slider_keys_a_breakdown(app, window):
    w = window
    w.rig.key()
    wait(app, lambda: len(hero(w).keys) == 1)
    w.slider.setValue(24)
    w._refresh_handles()
    drag(w, "hand.L", 10, 120)
    wait(app, lambda: len(hero(w).keys) == 2)
    assert [(x["start"], x["end"]) for x in hero(w).live] == [(0, 24)]
    w.slider.setValue(12)
    wait(app, lambda: not w.busy)
    refill(w)
    s = find(w, QSlider, "tween")
    s.setSliderDown(True)
    here = w.rig.positions["hand.L"].copy()
    s.setValue(100)
    end = w.rig.positions["hand.L"].copy()
    assert np.linalg.norm(end - here) > 0.03 and len(hero(w).keys) == 2  # shown, not keyed
    s.setValue(80)
    s.setSliderDown(False)
    s.sliderReleased.emit()
    wait(app, lambda: len(hero(w).keys) == 3 and not w.busy)  # the marks are written after the keys
    marks = {k["f"] for ch in hero(w).channels.values() for k in ch if isinstance(k, dict) and k.get("k")}
    assert marks == {12.0}
    refill(w)
    find(w, QPushButton, "unfill").click()
    wait(app, lambda: not hero(w).live)
    find(w, QPushButton, "fill_all").click()
    wait(app, lambda: len(hero(w).live) == 2)
    find(w, QPushButton, "bake").click()
    wait(app, lambda: len(hero(w).keys) == 25)


def test_hold_a_joint_between_its_keys(app, window):
    w = window
    w.engine.pose_key("hero", 0)
    w.engine.pose_key("hero", 24)
    w.slider.setValue(10)
    w.rig.click("hand.R")
    refill(w)
    box = find(w, QComboBox, "hold")
    assert box.isEnabled()
    box.setCurrentIndex(box.findData("hold"))
    box.activated.emit(box.currentIndex())
    wait(app, lambda: hero(w).contacts)
    assert hero(w).contacts == [{"joint": "hand.R", "start": 0.0, "end": 24.0, "state": "hold"}]
    w._refresh_handles()
    assert "hand.R" in w.rig.held() and w.rig.hold_state() == "hold"


def test_ghost_says_what_is_off_and_accept_puts_it_on_a_layer(app, window):
    w = window
    slow, T, d = 1.5, 10 / 24, 0.5  # a jump played too slowly
    keys = [{"time": 0.0, "pose": {}, "root": [0, 0, 0, 0]}]
    keys += [{"time": (0.25 + i / 24) * slow, "pose": {}, "root": [0, -d * i / 10, 0.5 * G * (i / 24) * (T - i / 24), 0]}
             for i in range(11)]
    keys.append({"time": (0.5 + T) * slow, "pose": {}, "root": [0, -d, 0, 0]})
    w.engine.set_param("hero", "keys", keys)
    w.slider.setValue(16)
    refill(w)
    find(w, QPushButton, "ghost").click()
    wait(app, lambda: w.rig.ghost_data is not None and not w.rig.ghost_note)
    says = find(w, QLabel, "ghost_says")
    assert "In the air" in says.text() and "cm off" in says.text()
    tokens = {s.token for s in w.viewport.handles[0].shapes(w.viewport.camera, w.viewport.height())}
    assert {"rig.ghost", "ghost.off"} <= tokens
    before = [k.time for k in hero(w).keys]
    accept = find(w, QPushButton, "ghost_accept")
    assert accept.isEnabled()
    accept.click()
    wait(app, lambda: hero(w).layers)
    wait(app, lambda: not w.busy)
    w._refresh_handles()
    wait(app, lambda: not w.rig.ghost_note)
    assert [k.time for k in hero(w).keys] == before
    assert all(x["state"] != "off" for x in w.rig.ghost_spans() if x["kind"] == "air")
    refill(w)
    find(w, QPushButton, "ghost_drop").click()
    wait(app, lambda: not hero(w).layers)
    w.rig.set_ghost(False)
    assert w.rig.ghost_text() == "" and w.rig.ghost_shapes() == []


def test_a_held_slider_never_leaves_the_pose_stuck(app, window):
    """The drag can be called off, or the tool put away, while the slider is down: the body still follows the playhead."""
    w = window
    w.engine.pose_key("hero", 0)
    w.engine.pose_key("hero", 24, pose={"upperarm.L": {"flex": 60.0}})
    for let_go in (w.rig.cancel, lambda: (w.rig.set_on(False), w.rig.set_on(True))):
        w.slider.setValue(12)
        wait(app, lambda: not w.busy)
        refill(w)
        s = find(w, QSlider, "tween")
        s.setSliderDown(True)
        s.setValue(90)
        assert w.rig.tweening
        w._fill_props()  # the row stays put under a slider that is held
        assert w.rig.tweening and find(w, QSlider, "tween") is s
        let_go()
        s.blockSignals(True)
        s.setSliderDown(False)
        assert not w.rig.tweening
        w.slider.setValue(24)
        w._refresh_handles()
        at_end = w.rig.positions["hand.L"].copy()
        w.slider.setValue(0)
        w._refresh_handles()
        assert np.linalg.norm(w.rig.positions["hand.L"] - at_end) > 0.1


def test_a_curve_type_picked_in_the_sheet_plays_on_a_character(app, window):
    w = window
    w.engine.pose_key("hero", 0)
    w.engine.pose_key("hero", 24, pose={"upperarm.L": {"flex": 60.0}})
    w._refresh_dope()
    sheet = w.scene_dope.sheet
    sheet.model.select_all()
    sheet.move_keys(2)
    wait(app, lambda: not w.busy and hero(w).keys[0].time > 0)
    assert hero(w).blend != "curves"  # keys that only move play as they did
    sheet.model.select_all()
    sheet.set_interp("constant")
    wait(app, lambda: hero(w).blend == "curves")
    assert abs(w.engine.char_rig_pose("hero", 20 / 24)["pose"].get("upperarm.L", {}).get("flex", 0.0)) < 1.0
    w.engine.undo()
    assert hero(w).blend != "curves"
