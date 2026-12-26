# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose page and the turn rings, by click and by drag (docs/RIG_MODE.md): each control reaches the pose that plays."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QPushButton, QSlider  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.rig_controls import FREE  # noqa: E402
from orrunfx.character import controls as CT  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.solvers.character import pose_at, pose_dofs  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("pose_page"), look=False)[0]


@pytest.fixture
def w(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far", output="mesh")
    win = MainWindow(engine=e, end_frame=48)
    win.autocook_btn.setChecked(False)
    win.resize(1500, 950)
    win.show()
    win._refresh_scene()
    win.rig.flesh_on = False
    win._scene_changed = lambda *_a: None  # posing is tested here, not the character's simulation, which a new pose would build anew
    win.select("Ann")
    win._stage_verb("Pose")
    cam = win.viewport.camera  # from the front, all of the body in view
    cam.target, cam.distance, cam.yaw, cam.pitch = np.array([0.0, 0.0, 0.9]), 3.5, -np.pi / 2 + 0.3, 0.1
    app.processEvents()
    yield win
    win.rig.set_on(False)
    win.cancel_cook()
    win.close()


def ann(w):
    return w.engine.scene.find("Ann")


def played(w):
    lim = w.rig.lim
    return np.array(pose_dofs(lim, pose_at(ann(w), 0.0, lim)), float).reshape(-1)


def settle(w, app, cond):
    wait_until(cond, 60, pump=app.processEvents)
    wait_until(lambda: not w.busy, 60, pump=app.processEvents)
    w._refresh_handles()
    w.pose_page.reload()


def find(w, kind, name):
    got = w.pose_page.findChild(kind, f"rig_{name}")
    assert got is not None, name
    return got


def ring(w, joint, dof):
    return next(g for g in w.rig.rings() if (g["joint"], g["dof"]) == (joint, dof))


def test_the_rigging_tab_opens_posing_for_a_person(w, app):
    assert w.pose_page.isVisible() and w.rig.on
    w._stage_verb("Rig")
    w._stage_verb("Model")
    w.select("Ann")
    w.stage._tab("Rigging")  # it used to go back to hinges and ask for a solid shape
    assert w._bench_verb == "Pose" and w.pose_page.isVisible()


def test_a_click_on_the_map_picks_and_the_ring_turns_the_joint(w, app):
    page = w.pose_page
    QTest.mouseClick(page.map, Qt.LeftButton, Qt.NoModifier, page.map.spot("l_lowarm").toPoint())
    assert w.rig.part == "l_lowarm"
    parts = [g["part"] for g in w.rig.rings()]
    assert parts == ["turn:l_lowarm:flexion", "turn:l_lowarm:pronation"]
    g = ring(w, "l_lowarm", "flexion")
    vp, giz = w.viewport, w.viewport.handles[0]
    vp.camera.yaw = float(np.arctan2(g["axis"][1], g["axis"][0])) + 0.4  # the ring open to the view
    shape = max((s for s in giz.shapes(vp.camera, vp.height()) if s.part == g["part"] and len(s.lines)), key=lambda s: s.width)
    o = np.asarray(w.rig.positions["l_lowarm"], float)
    # a point well inside the strong arc, then 30 degrees on round the ring
    arc = shape.lines[::2]
    way = [np.degrees(np.arctan2(np.cross(g["zero"], p - o) @ g["axis"], g["zero"] @ (p - o))) for p in arc]
    i = next(k for k, a in enumerate(way) if a > 40)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    v = arc[i] - o
    to = o + c * v + s * np.cross(g["axis"], v) + (1 - c) * (g["axis"] @ v) * g["axis"]
    giz.hot = g["part"]
    from orrunfx.app.handles_view import Drag

    ray = lambda p: vp.camera.ray(*_xy(w, p), vp.width(), vp.height())  # noqa: E731
    d = Drag(giz, g["part"], vp.camera, vp.height(), ray(arc[i]), _xy(w, arc[i]))
    for f in (0.5, 1.0):
        w._on_handle(giz, g["part"], d.args(ray(arc[i] + f * (to - arc[i])), _xy(w, arc[i] + f * (to - arc[i]))), f == 1.0)
    settle(w, app, lambda: ann(w).keys)
    q = played(w)
    assert q[g["k"]] == pytest.approx(30.0, abs=1.5)
    assert np.abs(np.delete(q, g["k"])).max() < 1e-6, "only the ring's own angle turned"
    assert find(w, QDoubleSpinBox, "angle_l_lowarm_flexion").value() == pytest.approx(q[g["k"]], abs=0.06)


def _xy(w, p):
    vp = w.viewport
    pts, _ = vp.camera.project(np.asarray(p, float)[None], vp.width(), vp.height())
    return float(pts[0][0]), float(pts[0][1])


def test_a_ring_goes_past_half_a_turn_and_the_outer_one_turns_freely(w):
    w.rig.pick("l_uparm")
    giz = w.viewport.handles[0]
    g = w.rig.rings()[0]
    for by in (90.0, 170.0, -170.0):  # what the drag says past 180 degrees
        w._on_handle(giz, g["part"], {"by": by}, False)
    assert w.rig.q[g["k"]] == pytest.approx(g["angle"] + 190.0)
    w._cancel_handle(giz)
    before = w.rig.lim.world(w.rig.q[None])[0][0, w.rig.lim.sk.index("l_uparm")]
    w._on_handle(giz, FREE, {"by": 25.0}, False)
    after = w.rig.lim.world(w.rig.q[None])[0][0, w.rig.lim.sk.index("l_uparm")]
    R = after @ before.T
    f, _, _ = w.viewport.camera.basis()
    assert np.degrees(np.arccos((np.trace(R) - 1) / 2)) == pytest.approx(25.0, abs=0.5)
    assert abs(CT._vector(R) @ f) / np.radians(25.0) == pytest.approx(1.0, abs=0.02)
    w._cancel_handle(giz)


def test_a_ring_seen_from_its_edge_still_turns(w):
    w.rig.pick("l_lowarm")
    vp, giz = w.viewport, w.viewport.handles[0]
    g = w.rig.rings()[0]
    vp.camera.yaw = float(np.arctan2(g["axis"][1], g["axis"][0])) + np.pi / 2
    f, right, up = vp.camera.basis()
    assert abs(g["axis"] @ f) < 0.17
    from orrunfx.app.handles_view import Drag

    x, y = _xy(w, w.rig.positions["l_lowarm"])
    way = np.cross(g["axis"], -f)  # where the near side goes
    to = (x + 30 * float(way @ right), y - 30 * float(way @ up))
    d = Drag(giz, g["part"], vp.camera, vp.height(), vp.camera.ray(x, y, vp.width(), vp.height()), (x, y))
    by = d.args(vp.camera.ray(*to, vp.width(), vp.height()), to)["by"]
    assert 15 < by < 45


def test_leaning_leaves_the_standing_feet(w):
    w.rig.pick("root")
    feet = {j: w.rig.positions[j].copy() for j in w.rig.held()}
    assert feet
    giz = w.viewport.handles[0]
    w._on_handle(giz, "turn:root:tilt", {"by": 20.0}, False)
    assert max(np.linalg.norm(w.rig.positions[j] - p) for j, p in feet.items()) < 2e-3
    w._cancel_handle(giz)


def test_a_slider_shows_first_and_keys_when_let_go(w, app):
    w.rig.pick("l_lowleg")
    s = find(w, QSlider, "turn_l_lowleg_flexion")
    s.setSliderDown(True)
    s.setValue(40)
    k = w.rig.lim._index["l_lowleg", "flexion"]
    assert w.rig.q[k] == pytest.approx(40.0) and not ann(w).keys
    s.setSliderDown(False)
    settle(w, app, lambda: ann(w).keys)
    assert played(w)[k] == pytest.approx(40.0)
    w.send("undo")
    settle(w, app, lambda: not ann(w).keys)
    assert find(w, QSlider, "turn_l_lowleg_flexion").value() == 0


def test_typed_numbers_come_back_exactly_in_any_order(w, app):
    w.rig.pick("l_uparm")
    box = find(w, QDoubleSpinBox, "angle_l_uparm_flexion")
    box.setValue(33.3)
    settle(w, app, lambda: ann(w).keys)
    assert played(w)[w.rig.lim._index["l_uparm", "flexion"]] == pytest.approx(33.3)
    order = find(w, QComboBox, "order")
    order.setCurrentText("ZYX")
    order.activated.emit(order.currentIndex())
    settle(w, app, lambda: ann(w).rig.get("order"))
    find(w, QDoubleSpinBox, "Z").setValue(20.0)
    settle(w, app, lambda: not w.busy)
    assert CT.read_xyz(w.rig.lim, played(w), "l_uparm", "ZYX")[2] == pytest.approx(20.0, abs=1e-3)


def test_a_lock_stops_drags_and_rings(w, app):
    w.rig.pick("l_lowarm")
    find(w, QPushButton, "lock_l_lowarm_flexion").click()
    settle(w, app, lambda: ann(w).rig.get("locks"))
    assert ann(w).rig["locks"] == {"l_lowarm": ["flexion"]}
    k = w.rig.lim._index["l_lowarm", "flexion"]
    giz = w.viewport.handles[0]
    drawn = {s.part for s in giz.shapes(w.viewport.camera, w.viewport.height())}
    assert "turn:l_lowarm:flexion" not in drawn and "turn:l_lowarm:pronation" in drawn
    w._on_handle(giz, "l_wrist", {"by": [0.0, -0.2, 0.2]}, False)
    assert w.rig.q[k] == pytest.approx(0.0, abs=1e-9) and np.abs(w.rig.q).max() > 1.0
    w._cancel_handle(giz)


def test_groups_hide_show_and_solo(w, app):
    find(w, QPushButton, "group_Left arm").click()
    settle(w, app, lambda: ann(w).rig.get("hidden"))
    assert "l_lowarm" not in w.rig.controls and "r_lowarm" in w.rig.controls
    find(w, QPushButton, "show_all").click()
    settle(w, app, lambda: not ann(w).rig.get("hidden"))
    w.rig.pick("r_lowarm")
    find(w, QPushButton, "solo").click()
    settle(w, app, lambda: ann(w).rig.get("hidden"))
    assert {w.rig.info[j].group for j in w.rig.controls} == {"Right arm"}


def test_the_foot_card(w, app):
    w.rig.pick("l_talocrural")
    find(w, QSlider, "foot_roll").setValue(30)
    settle(w, app, lambda: ann(w).keys)
    assert CT.read_roll(w.rig.lim, played(w), "l") > 28


def hand(w, app):
    w.rig.pick("l_wrist")
    find(w, QPushButton, "this_hand").click()
    h = w.hand_window
    wait_until(lambda: h.pad.picture is not None and h.pad.at, 60, pump=app.processEvents)
    return h


def test_the_hand_window_shapes_and_sliders(w, app):
    h = hand(w, app)
    assert h.isVisible() and not h.isModal() and h.side == "l"
    h.tiles["Fist"].click()
    settle(w, app, lambda: ann(w).keys)
    assert min(CT.read_hand(w.rig.lim, played(w), "l")["curl"].values()) > 0.98 and h.sliders["index"].value() >= 98
    assert max(CT.read_hand(w.rig.lim, played(w), "r")["curl"].values()) < 0.5
    h.both.setChecked(True)
    h.sliders["index"].setValue(10)  # a click on the track: one step, keyed at once
    settle(w, app, lambda: CT.read_hand(w.rig.lim, played(w), "l")["curl"]["index"] < 0.12)
    for s in "lr":
        got = CT.read_hand(w.rig.lim, played(w), s)["curl"]
        assert got["index"] < 0.12 and got["ring"] > 0.98, s
    wait_until(lambda: len(h.tile_pictures) == len(CT.SHAPES), 60, pump=app.processEvents)
    h.close()


def test_a_knuckle_dragged_on_the_picture_bends_and_spreads(w, app):
    h, lim = hand(w, app), w.rig.lim
    at = h.pad.at["l_index1"].toPoint()
    bend, fan = (lim._index["l_index1", d] for d in ("flexion", "spread"))
    was = np.array(w.rig.q)
    QTest.mousePress(h.pad, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
    tip = lim.sk.index("l_index3")
    x0 = h.drawers["l"].spot(h.drawers["l"].placed(w.rig.q, h.palm)[1], 380)[tip, 0]
    QTest.mouseMove(h.pad, at + QPoint(-10, 0))
    x1 = h.drawers["l"].spot(h.drawers["l"].placed(w.rig.q, h.palm)[1], 380)[tip, 0]
    assert x1 < x0 - 1, "the finger goes with the mouse"
    QTest.mouseMove(h.pad, at + QPoint(-10, 40))
    assert not ann(w).keys, "nothing is keyed while the mouse is down"
    QTest.mouseRelease(h.pad, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at + QPoint(-10, 40))
    settle(w, app, lambda: ann(w).keys)
    q = played(w)
    assert q[bend] == pytest.approx(was[bend] + 32, abs=1) and abs(q[fan] - was[fan]) > 2
    assert w.rig.part == "l_index1"
    h.pad.zeroed.emit("l_index1")
    settle(w, app, lambda: abs(played(w)[bend]) < 0.1)
    h.close()


def test_travel_limits_and_looks(w, app):
    w.rig.pick("l_wrist")
    find(w, QPushButton, "way_drag").click()
    settle(w, app, lambda: ann(w).rig.get("limbs"))
    assert ann(w).rig["limbs"]["l_arm"][0][1] == "drag"
    find(w, QPushButton, "limits_stop").click()
    settle(w, app, lambda: ann(w).limits == "stop")
    box = find(w, QComboBox, "look_shape")
    box.setCurrentIndex(box.findData("diamond"))
    box.activated.emit(box.currentIndex())
    settle(w, app, lambda: ann(w).rig.get("look"))
    assert ann(w).rig["look"]["l_wrist"]["shape"] == "diamond" and w.rig.look["l_wrist"]["shape"] == "diamond"


def test_nobody_selected_says_what_to_do(w, app):
    w.select(None)
    w.pose_page.reload()
    assert w.pose_page.who.text() == "Pose" and [b.text() for b in w.pose_page.findChildren(QPushButton)][-1] == "Make a person"
