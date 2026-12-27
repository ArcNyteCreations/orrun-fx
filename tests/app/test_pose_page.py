# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose page and the turn rings, by click and by drag (docs/POSING.md): each control reaches the pose that plays."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QPushButton, QSlider, QToolButton, QWidget  # noqa: E402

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
    e.create_object("character", "Ann", package=package, tier="far")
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


def _drag(w, app, part, by):
    """Drag one of the controls on the body as the mouse does, in steps."""
    g = w.rig.gizmos()[0]
    for i in (1, 2, 3):
        w.rig.on_drag(g, part, {"by": [x * i / 3 for x in by]}, i == 3)
    settle(w, app, lambda: True)


def test_a_hand_leads_its_arm(w, app):
    from orrunfx.character.travel import led_at

    r = w.rig
    was_whole = r.whole
    r.set_whole(False)
    r.pick("l_wrist")
    find(w, QPushButton, "lead_1.0").click()
    settle(w, app, lambda: led_at(ann(w), "l_arm", 0.0) == 1.0 and r.led["l_arm"] == 1.0)
    assert {"ik:l_arm", "aim:l_arm", "ik:r_arm", "master"} <= set(r.extra) and "aim:r_arm" not in r.extra
    shapes = {s.part: s for s in r.gizmos()[0].shapes(w.viewport.camera, 600)}
    assert shapes["ik:l_arm"].width > 2 * shapes["ik:r_arm"].width and shapes["ik:l_arm"].alpha > 2 * shapes["ik:r_arm"].alpha
    assert shapes["l_uparm"].width < shapes["r_uparm"].width
    hand, body = r.positions["l_wrist"].copy(), r.positions["c_head"].copy()
    _drag(w, app, "ik:l_arm", [0.0, -0.15, 0.2])  # the box takes the hand along, and only the arm
    assert np.linalg.norm(r.positions["l_wrist"] - hand - [0.0, -0.15, 0.2]) < 0.002 and np.linalg.norm(r.positions["c_head"] - body) < 1e-6
    hand, elbow = r.positions["l_wrist"].copy(), r.positions["l_lowarm"].copy()
    _drag(w, app, "aim:l_arm", [0.1, 0.0, 0.25])  # the elbow turns to its aim, the hand stays
    assert np.linalg.norm(r.positions["l_wrist"] - hand) < 0.002 < 0.02 < np.linalg.norm(r.positions["l_lowarm"] - elbow)
    r.edit(lambda q: q + 10.0 * (np.arange(len(q)) == r.lim._index["c_spine1", "flexion"]), "c_spine1")  # and when the back bends
    r.end_edit()
    settle(w, app, lambda: True)
    assert np.linalg.norm(r.positions["l_wrist"] - hand) < 0.002 < 0.02 < np.linalg.norm(r.positions["c_head"] - body)
    r.set_whole(True)
    _drag(w, app, "root", [0.0, 0.0, -0.08])  # and when the hips go down
    assert np.linalg.norm(r.positions["l_wrist"] - hand) < 0.002
    r.pick("l_wrist")
    box = find(w, QComboBox, "follows")
    box.setCurrentIndex(box.findData("c_head"))
    box.activated.emit(box.currentIndex())
    settle(w, app, lambda: r.follows["l_arm"] == "c_head")
    blend = find(w, QSlider, "lead_blend")
    blend.setValue(40)
    settle(w, app, lambda: abs(r.led["l_arm"] - 0.4) < 1e-6)
    r.lead("l_arm", 0.0)
    settle(w, app, lambda: r.led["l_arm"] == 0.0)
    assert "aim:l_arm" not in r.extra
    r.set_whole(was_whole)


def test_the_right_click_rows_change_what_leads_an_arm(w, app):
    from PySide6.QtCore import QPoint

    r = w.rig
    row = lambda text: next(a for a in w.menus.menu.actions() if a.text() == text)  # noqa: E731
    w.menus.pose_joint("r_wrist", QPoint(300, 200))
    row("Led by Its Hand (IK)").trigger()
    settle(w, app, lambda: r.led["r_arm"] == 1.0)
    w.menus.pose_joint("r_wrist", QPoint(300, 200))
    along = row("Goes Along With").menu()
    next(a for a in along.actions() if a.text() == w.pose_page.followed("r_arm")["root"]).trigger()
    settle(w, app, lambda: r.follows["r_arm"] == "root")
    w.menus.pose_joint("r_wrist", QPoint(300, 200))
    row("Led by Its Joints (FK)").trigger()
    settle(w, app, lambda: r.led["r_arm"] == 0.0)
    w.menus.menu.close()


def test_the_ring_on_the_ground_carries_the_whole_person(w, app):
    r = w.rig
    before = {k: v.copy() for k, v in r.positions.items()}
    _drag(w, app, "master", [0.3, -0.2, 0.5])  # on the ground: it does not lift
    assert max(np.linalg.norm(r.positions[k] - v - [0.3, -0.2, 0.0]) for k, v in before.items()) < 1e-6
    g = r.gizmos()[0]
    r.on_drag(g, "master:turn", {"by": 90.0}, True)
    settle(w, app, lambda: True)
    r.on_drag(g, "master:lift", {"by": [0.0, 0.0, 0.25]}, True)
    settle(w, app, lambda: True)
    assert r.root4 == pytest.approx([0.3, -0.2, 0.25, 90.0], abs=1e-6)
    r.on_drag(g, "master", {"click": True}, True)
    app.processEvents()
    find(w, QDoubleSpinBox, "whole_x").setValue(0.0)
    settle(w, app, lambda: abs(r.root4[0]) < 1e-9)
    r.carry_to(x=0.0, y=0.0, z=0.0, turn=0.0)


def test_the_joint_list_opens_finds_and_picks(w, app, monkeypatch):
    r = w.rig
    r.pick("l_uparm")
    app.processEvents()
    t = w.pose_page.joints
    assert t.tree.currentItem().text(0) == "Left shoulder" and set(t.items) == set(r.info)
    path = lambda it: [it.text(0), *(path(it.parent()) if it.parent() else [])]  # noqa: E731
    assert path(t.items["l_index2"])[-1] == "Hips" and "Left elbow" in path(t.items["l_index2"])
    assert not t.items["l_wrist"].isExpanded() and t.items["l_uparm"].isExpanded()
    it = t.items["l_lowarm"]
    t.tree.scrollToItem(it)
    app.processEvents()
    QTest.mouseClick(t.tree.viewport(), Qt.MouseButton.LeftButton, pos=t.tree.visualItemRect(it).center())
    app.processEvents()
    assert r.part == "l_lowarm"
    r.pick("l_index2")  # picked on the body, it opens in the list
    app.processEvents()
    assert t.items["l_wrist"].isExpanded() and t.tree.currentItem() is t.items["l_index2"]
    t.finder.setText("knee")
    assert {j for j, i in t.items.items() if not i.isHidden() and "knee" in i.text(0).lower()} == {"l_lowleg", "r_lowleg"} and t.items["l_wrist"].isHidden()
    t.finder.setText("")
    assert not t.items["l_wrist"].isHidden()
    r.lead("l_arm", 1.0)
    settle(w, app, lambda: r.led["l_arm"] == 1.0)
    assert t.items["l_wrist"].text(1) == "IK" and t.items["r_wrist"].text(1) == "FK"
    asked = []
    monkeypatch.setattr(w.menus, "show", lambda m, at: asked.append([a.text() for a in m.actions() if a.text()]))
    t.asked.emit("l_wrist", QPoint(5, 5))
    assert "Led by Its Hand (IK)" in asked[0] and len(asked[0]) <= 14, asked


def test_limits_and_looks(w, app):
    w.rig.pick("l_wrist")
    find(w, QPushButton, "limits_stop").click()
    settle(w, app, lambda: ann(w).limits == "stop")
    box = find(w, QComboBox, "look_shape")
    box.setCurrentIndex(box.findData("diamond"))
    box.activated.emit(box.currentIndex())
    settle(w, app, lambda: ann(w).rig.get("look"))
    assert ann(w).rig["look"]["l_wrist"]["shape"] == "diamond" and w.rig.look["l_wrist"]["shape"] == "diamond"


def test_groups_of_your_own(w, app, monkeypatch):
    from PySide6.QtWidgets import QMenu

    from orrunfx.app.stage import dialogs

    monkeypatch.setattr(dialogs, "ask_name", lambda *_a, **_k: "Reach")
    menu = lambda: (lambda m: (w.pose_page.fill_groups(m), m)[1])(QMenu())  # noqa: E731
    act = lambda m, word: next(a for a in m.actions() if a.text() == word)  # noqa: E731
    w.rig.pick("l_wrist")
    m = menu()
    act(m, "New Group from the Picked Control…").trigger()
    settle(w, app, lambda: ann(w).rig.get("groups") == {"Reach": ["l_wrist"]})
    w.rig.pick("c_head")
    m = menu()
    act(m, "Reach").trigger()
    settle(w, app, lambda: ann(w).rig["groups"]["Reach"] == ["l_wrist", "c_head"])
    m = menu()
    act(m, "Work on Only").menu().actions()[0].trigger()
    settle(w, app, lambda: ann(w).rig.get("solo") == "Reach")
    assert sorted(w.rig.controls) == ["c_head", "l_wrist"]
    find(w, QPushButton, "show_all").click()
    settle(w, app, lambda: not ann(w).rig.get("solo"))
    assert len(w.rig.controls) > 20
    m = menu()
    act(m, "Take Apart").menu().actions()[0].trigger()
    settle(w, app, lambda: not ann(w).rig.get("groups"))


def test_how_a_bone_gives_way_in_a_chain(w, app):
    w.rig.pick("l_lowarm")
    assert w.pose_page.findChild(QDoubleSpinBox, "rig_ik_stiffness") is None
    goal = w.engine.add_empty("Goal", at=[0.5, -0.4, 1.2])["id"]
    w.engine.add_bone_constraint(ann(w).name, "l_wrist", "ik", goal)
    w.pose_page.reload()
    b = find(w, QDoubleSpinBox, "ik_stiffness")
    b.setValue(0.6)
    b.editingFinished.emit()
    settle(w, app, lambda: ann(w).rig.get("ik") == {"l_lowarm": {"stiffness": 0.6}})
    find(w, QPushButton, "ik_limits").click()
    settle(w, app, lambda: ann(w).rig["ik"]["l_lowarm"].get("limits") is False)


def test_nobody_selected_says_what_to_do(w, app):
    w.select(None)
    w.pose_page.reload()
    assert w.pose_page.who.text() == "Pose" and [b.text() for b in w.pose_page.findChildren(QPushButton)][-1] == "Make a person"


def test_constraints_on_the_picked_bone(w, app):
    from PySide6.QtCore import QPoint

    r = w.rig
    rows = lambda: ann(w).rig.get("constraints", {})  # noqa: E731
    goal = w.engine.add_empty("Goal", at=[0.3, -0.35, 1.25])["id"]
    w._refresh_scene()
    w.select("Ann")
    r.set_on(True)
    r.pick("l_wrist")
    menu = find(w, QPushButton, "constrain").menu()
    move = next(a.menu() for a in menu.actions() if a.text() == "Move and turn")
    next(a for a in move.actions() if a.text() == "Copy Location").trigger()
    settle(w, app, lambda: "l_wrist" in rows() and w.pose_page.findChild(QComboBox, "bone_copy_location_target"))
    page, was = w.pose_page, r.positions["l_wrist"].copy()
    assert page.findChild(QLabel, "errorReason").text() == "Choose a target"
    box = page.findChild(QComboBox, "bone_copy_location_target")
    box.setCurrentIndex(box.findData(goal))
    box.activated.emit(box.currentIndex())
    settle(w, app, lambda: rows()["l_wrist"][0].get("target") == goal and np.linalg.norm(r.positions["l_wrist"] - was) > 1e-3)
    assert np.allclose(r.positions["l_wrist"], [0.3, -0.35, 1.25], atol=1e-5)  # the control goes with the body
    n = page.findChild(QDoubleSpinBox, "bone_copy_location_influence")
    n.setValue(0.5)
    n.editingFinished.emit()
    settle(w, app, lambda: rows()["l_wrist"][0].get("influence") == 0.5)
    assert np.allclose(r.positions["l_wrist"], 0.5 * (was + [0.3, -0.35, 1.25]), atol=1e-4)
    page.findChild(QCheckBox, "bone_copy_location_on").click()
    settle(w, app, lambda: rows()["l_wrist"][0].get("mute"))
    assert np.allclose(r.positions["l_wrist"], was, atol=1e-5)
    w.menus.pose_joint("c_head", QPoint(300, 200))  # and by right click, for another bone
    add = next(a.menu() for a in w.menus.menu.actions() if a.text() == "Add Constraint")
    point = next(a.menu() for a in add.actions() if a.text() == "Point and reach")
    next(a for a in point.actions() if a.text() == "Damped Track").trigger()
    settle(w, app, lambda: "c_head" in rows())
    w.menus.menu.close()
    for cid in ("copy_location", "damped_track"):
        w.send("remove_bone_constraint", name=ann(w).name, constraint=cid)
    settle(w, app, lambda: not rows())


def test_every_kind_of_constraint_has_its_rows(w, app):
    from orrunfx.app import bone_panel as BP
    from orrunfx.rig import bone_constraints as BC

    assert {t for kinds in BP.MENU.values() for t in kinds} == set(BC.TYPES) == set(BP.MAIN)
    for t in BC.TYPES:
        values = {s: (row[1] if not isinstance(row[1], tuple) else list(row[1])) for s, row in {**BC.FIELDS[t], **BC.COMMON}.items()}
        one = BP._One(w, w.rig.name, {"id": t, "type": t, "joint": "l_wrist", "label": BC.LABELS[t], "values": values, "keyed": [], "problem": ""}, 0, 1)
        shown = {o.objectName().removeprefix(f"bone_{t}_") for o in one.findChildren(QWidget)}
        for s in BC.FIELDS[t]:
            assert any(k == s or k.startswith(f"{s}_") for k in shown) or s in BP.PAIRS, (t, s, shown)
        one.deleteLater()


def test_an_arm_may_stretch_when_asked(w, app):
    r = w.rig
    r.pick("l_wrist")
    assert w.pose_page.findChild(QDoubleSpinBox, "rig_stretch_now") is None  # off to begin with
    far = lambda: np.linalg.norm(r.positions["l_wrist"] - r.positions["l_lowarm"])  # noqa: E731
    was = far()
    w.pose_page.findChild(QCheckBox, "rig_stretch").click()
    settle(w, app, lambda: w.pose_page.findChild(QDoubleSpinBox, "rig_stretch_now") is not None)
    w.pose_page.findChild(QDoubleSpinBox, "rig_stretch_now").setValue(1.5)
    settle(w, app, lambda: far() > 1.01 * was)
    assert abs(far() / was - 1.5) < 1e-3
    w.pose_page.findChild(QCheckBox, "rig_stretch").click()
    settle(w, app, lambda: abs(far() / was - 1.0) < 1e-3)


def test_a_bendy_bone_and_a_back_bent_by_its_points(w, app):
    r = w.rig
    r.pick("c_spine2")
    w.pose_page.reload()
    w.pose_page.findChild(QToolButton, "bone_made").click()
    n = w.pose_page.findChild(QDoubleSpinBox, "bone_made_segments")
    n.setValue(6)
    n.editingFinished.emit()
    settle(w, app, lambda: ann(w).rig.get("bones") == {"c_spine2": {"segments": 6}})
    bow = w.pose_page.findChild(QDoubleSpinBox, "bone_made_curve_in_x")
    bow.setValue(0.02)
    bow.editingFinished.emit()
    settle(w, app, lambda: ann(w).rig["bones"]["c_spine2"].get("curve_in_x") == 0.02)
    w.pose_page.findChild(QToolButton, "bone_made_curve_in_x_key").click()
    settle(w, app, lambda: "bendy:c_spine2.curve_in_x" in ann(w).channels)
    w.pose_page.findChild(QPushButton, "bone_curve_add").click()
    settle(w, app, lambda: len(ann(w).rig.get("curves", {})) == 1 and r.curves)
    (id, parts), was = next(iter(r.curves.items())), r.positions["c_spine2"].copy()
    assert len(parts) == 3 and {parts[1]} <= {s.part for s in r.gizmos()[0].shapes(w.viewport.camera, 900)}
    at = r.extra[parts[1]].copy()
    r.on_drag(None, parts[1], {"to": (at + [0.04, 0, 0]).tolist()}, False)
    r.on_drag(None, parts[1], {"to": (at + [0.08, 0, 0]).tolist()}, True)
    settle(w, app, lambda: f"curve:{id}.2.x" in ann(w).channels and np.linalg.norm(r.positions["c_spine2"] - was) > 0.01)
    assert np.allclose(r.extra[parts[1]], at + [0.08, 0, 0], atol=1e-3)
    w.pose_page.findChild(QToolButton, "bone_curve_remove").click()
    settle(w, app, lambda: not ann(w).rig.get("curves") and not r.curves)
    assert np.allclose(r.positions["c_spine2"], was, atol=1e-5)
