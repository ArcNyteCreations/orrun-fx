# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""Join (Ctrl+J) and Rig mode's Join Parts: separate shapes become one model that joints can bend, and what stands in the way
stays on screen until it is gone (ten judges, 2026-12-24)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from test_object_ops import app, key, settle, w  # noqa: F401 - fixtures

from orrunfx.core.commands import CommandError, Engine


def arm(send) -> list[str]:
    """Three boxes on top of each other, each of its own colour."""
    ids = []
    for i in range(3):
        ids.append(send("add_shape", type="field_box", name=f"Part {i + 1}", params={"size": [0.4, 0.4, 1.0], "center": [0.0, 0.0, 0.5 + i]})["id"])
        send("object_look", object=ids[-1], colour=[0.2 * i, 0.5, 0.5])
    return ids


def test_joined_shapes_are_one_object_with_a_joint_that_bends_and_one_undo_parts_them():
    e = Engine()
    e.new_scene()
    a, b, c = arm(lambda _c, **k: getattr(e, _c)(**k))
    got = e.join_objects([a, b, c])
    assert got["id"] == a and e.field(got["node"]).shapes() == [a, b, c]
    assert {o["id"]: o["inside"] for o in e.list_objects()["objects"]} == {a: None, b: a, c: a}
    r = e.rig_add(got["node"])
    e.rig_body(r["rig"], "top", [c])
    e.rig_joint(r["rig"], "hinge", child="top", anchor=[0, 0, 2.0], axis=[0, 1, 0])
    e.rig_pose_set(r["pose"], "top", 90.0)
    hi = e.field(r["pose"]).bounds()[1]
    assert hi[0] == pytest.approx(1.0, abs=0.05) and hi[2] == pytest.approx(2.2, abs=0.05), "the top part lies over to one side"
    d = e.add_shape("field_box", name="Hand", params={"size": [0.2, 0.2, 0.2], "center": [1.0, 0.0, 0.2]})["id"]
    e.join_objects([a, d])
    assert d in e.field(e.list_objects()["objects"][0]["node"]).shapes()
    assert e.rig_report(r["pose"])["joints"], "the rig it had is still there, and has the new part to joint"
    assert e.scene.graph["display"] == r["pose"]
    e.undo()
    assert next(o for o in e.list_objects()["objects"] if o["id"] == d)["inside"] is None
    with pytest.raises(CommandError, match="already"):
        e.join_objects([a, b])
    with pytest.raises(CommandError, match="two"):
        e.join_objects([a])


def ball(e, name: str, x: float, size: float = 0.2) -> str:
    return e.add_shape("field_box", name=name, params={"size": [size] * 3, "center": [x, 0.0, 0.5]})["id"]


def spans(e, node: str) -> list[list[float]]:
    return np.round(e.field(node).bounds(), 2).tolist()


def test_what_goes_into_a_rig_that_was_moved_can_be_jointed_and_stays_where_it_is():
    e = Engine()
    e.new_scene()
    a, b = ball(e, "A", 0.0), ball(e, "B", 1.0)
    r = e.rig_add(a)
    e.place_object(a, location=[0.0, 2.0, 0.5], rotation=[0, 0, 90.0], scale=2.0)
    was, there = np.array(spans(e, e.list_objects()["objects"][0]["node"])), np.array(spans(e, b))
    undo = len(e._undo)
    got = e.join_objects([a, b])
    assert {a, b} <= set(e.field(r["pose"]).shapes()), "the new part is one the rig can joint"
    now = np.array(spans(e, got["node"]))
    assert np.allclose(now, [np.minimum(was[0], there[0]), np.maximum(was[1], there[1])], atol=0.05), "nothing moved"
    assert len(e._undo) == undo + 1
    e.undo()
    assert np.allclose(spans(e, e.list_objects()["objects"][1]["node"]), there, atol=0.02)


@pytest.mark.parametrize("child", ["part", "whole"])
def test_an_attached_shape_that_is_joined_moves_once(child):
    e = Engine()
    e.new_scene()
    a, b = ball(e, "A", 0.0), ball(e, "B", 1.0)
    e.attach_object([b], a) if child == "part" else e.attach_object([a], b)
    hat = ball(e, "Hat", 1.0, 0.1)
    e.attach_object([hat], b)
    e.place_object(a if child == "part" else b, location=[0.5 if child == "part" else 1.5, 0.0, 0.5])
    e.join_objects([a, b])
    from orrunfx.core import attach as AT

    def seen(k):
        return AT.Places(e.scene.graph, e.scene, 0.0, e.motion).place(k)[:3, 3]

    end = e.list_objects()["objects"][0]["node"]
    assert np.allclose(np.array(spans(e, end))[:, 0], [0.4, 1.6], atol=0.03), "both stay where they were"
    assert not AT.parents_of(e.scene.graph, b) and not AT.parents_of(e.scene.graph, a)
    was = seen(hat)
    e.place_object(a, location=[1.5, 0.0, 0.5])
    end = e.list_objects()["objects"][0]["node"]
    assert np.allclose(np.array(spans(e, end))[:, 0], [1.4, 2.6], atol=0.03), "one object, moved once"
    assert np.allclose(seen(hat) - was, [1.0, 0.0, 0.0], atol=1e-6), "what hung on a part goes with the whole"


def test_join_parts_is_there_when_nothing_is_picked_and_a_click_picks_the_whole(app, w):
    a, b, c = arm(lambda _c, **k: getattr(w.engine, _c)(**k))
    w.engine.join_objects([a, b])
    w._refresh_scene()
    settle(app, w)
    w.click_node(b)
    assert w.ops.current()[0] == a, "one click picks the joined object"
    w.edit_mode.set_mode("rig")
    settle(app, w)
    w.ops.alone()
    w.deselect()
    assert w.rig_mode.can_join() == [c]


def test_rig_mode_says_what_is_missing_until_join_parts_does_it(app, w):
    a, b, c = arm(lambda _c, **k: getattr(w.engine, _c)(**k))
    w._refresh_scene()
    w.ops.set_picked([a, b, c])
    settle(app, w)
    active = w.ops.current()[0]
    w.edit_mode.set_mode("rig")
    settle(app, w)
    m, box = w.rig_mode, w.rig_panel
    assert m.active and "Join Parts" in box.list_label.text() and not box.join_btn.isHidden()
    box.join_btn.click()
    settle(app, w)
    assert m.active and sorted(m.parts_there()) == sorted([a, b, c])
    assert "Join Parts" not in box.list_label.text() and box.join_btn.isHidden()
    m.parts = [c]
    m.refresh()
    assert "J" in box.list_label.text()
    w.undo()
    settle(app, w)
    assert all(o["inside"] is None for o in w.engine.list_objects()["objects"])
    assert active in m.parts_there() or not m.active


def test_ctrl_j_joins_the_picked_shapes_into_the_active_one(app, w):
    a, b, _c = arm(lambda _c, **k: getattr(w.engine, _c)(**k))
    w._refresh_scene()
    w.ops.set_picked([a, b], active=a)
    settle(app, w)
    key(w, Qt.Key_J, Qt.ControlModifier)
    settle(app, w)
    assert {o["id"]: o["inside"] for o in w.engine.list_objects()["objects"]}[b] == a and w.ops.current() == (a, True)
    lo, hi = w.engine.field(w.ops.end(a)).bounds()
    assert np.allclose(hi[2] - lo[2], 2.0, atol=0.05)


def test_a_refusal_stays_until_its_cause_is_gone(app, w):
    blocked = [True]
    w.refuse("No way through", lambda: blocked[0])
    for _ in range(3):  # its time is up, again and again
        w._notice_timer.stop()
        w._notice_over()
        assert "No way through" in w.notice_label.text()
    w.notice("Something else", 10)
    w._notice_over()
    assert "No way through" in w.notice_label.text()
    blocked[0] = False
    w._notice_over()
    assert w.notice_label.text() == ""


def test_paint_says_when_the_view_does_not_draw_it(app, w):
    w.add_shape("field_sphere")
    settle(app, w)
    w.set_shading("solid")
    w.edit_mode.set_mode("paint")
    settle(app, w)
    says = w.paint_mode.panel.unseen
    if w.paint_mode.can_be_seen():
        assert w.viewport.shading == "solid" and says.isHidden(), "Solid draws the paint"
        w.set_shading("wire")
        w.paint_mode.panel.sync()
    assert not says.isHidden() and says.text() == w.paint_mode.why_unseen() != ""
    w.edit_mode.set_mode("object")


def test_three_copied_cubes_become_a_bending_arm_with_one_drag_and_its_keys_are_on_the_timeline(app, w):  # noqa: F811
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    said, notice = [], w.notice
    w.notice = lambda *a, **k: (said.append(a[0]), notice(*a, **k))[1]
    w.add_shape("field_box")
    settle(app, w)
    for _ in range(2):
        w.send("duplicate_object", object=w.ops.current()[0], move=[0, 0, 1.05])
        settle(app, w)
    w.edit_mode.set_mode("rig")
    settle(app, w)
    m, box, v = w.rig_mode, w.rig_panel, w.viewport
    w.ops.join([*m.can_join(), m.model()])
    settle(app, w)
    w.frame_all()
    settle(app, w)

    def at(p) -> QPoint:
        return QPoint(*map(int, v.camera.project(np.array([p], float), v.width(), v.height())[0][0]))

    QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at([0.5, 0.0, 1.55]))
    settle(app, w)
    assert len(m.parts) == 1, "a cube that was copied and moved can be picked"
    m.parts = []
    box.bone_btn.click()
    settle(app, w)
    assert box.bone_btn.isChecked() and "Drag" in box.list_label.text()
    a, b = at([0, 0, 0.02]), at([0, 0, 3.08])
    QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    for t in np.linspace(0, 1, 12):
        c = QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)
        QApplication.sendEvent(v, QMouseEvent(QMouseEvent.Type.MouseMove, c, v.mapToGlobal(c), Qt.MouseButton.NoButton,
                                              Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))  # fmt: skip
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)
    settle(app, w)
    assert sorted(len(p) for b, p in m.info["bodies"].items() if p) == [1, 1, 1] and list(m.info["bones"]) == ["Cube.1", "Cube.2", "Cube.3"]
    assert any(s.startswith("3 bones") for s in said) and not box.bone_btn.isChecked()
    bend = m._carry() @ [*m.info["bones"]["Cube.2"]["head"], 1.0]  # bones are kept in the model's own space
    assert bend[2] == pytest.approx(1.025, abs=0.03), "it bends where two cubes meet"

    m.key()
    settle(app, w)
    assert any(s.startswith("Keyed Cube.1") for s in said)
    sheet = w.scene_dope.sheet.model
    chan = (m.pose_node, "joint:Cube.2")
    assert sheet.channels[chan].keys == [[0.0, 0.0, "smooth"]]
    w._scene_keys({chan: [[12.0, 0, "linear"], [24.0, 0, "smooth"]]})  # moved, and copied
    settle(app, w)
    assert [k[0] for k in w.scene_dope.sheet.model.channels[chan].keys] == [12.0, 24.0]
    w._scene_keys({chan: []})
    settle(app, w)
    assert chan not in w.scene_dope.sheet.model.channels


def test_an_arm_of_joints_is_posed_by_dragging_its_parts_and_keyed(app, w):  # noqa: F811
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    ids = arm(lambda c, **k: getattr(w.engine, c)(**k))
    w.send("join_objects", objects=ids)
    settle(app, w)
    w.select_object(ids[0]) if hasattr(w, "select_object") else w.ops.select(ids[0])
    settle(app, w)
    w.edit_mode.set_mode("rig")
    settle(app, w)
    w.frame_all()
    settle(app, w)
    m, box, v = w.rig_mode, w.rig_panel, w.viewport
    said, notice = [], w.notice
    w.notice = lambda *a, **k: (said.append(a[0]), notice(*a, **k))[1]
    m.ready(lambda: None)
    settle(app, w)
    for part, z in ((ids[1], 1.0), (ids[2], 2.0)):
        w.engine.rig_body(m.rig_node, part, [part])
        w.send("rig_joint", node=m.rig_node, kind="ball", parent="auto", child=part, id=part, anchor=[0, 0, z])
        settle(app, w)
    assert any("Part 3 turns on Part 2" in s for s in said), said
    m.set_tool("pose")
    settle(app, w)

    def at(p) -> QPoint:
        return QPoint(*map(int, v.camera.project(np.array([p], float), v.width(), v.height())[0][0]))

    a = at([0.0, -0.2, 1.8])
    b = QPointF(a.x() + 90, a.y() + 30)
    QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    QApplication.sendEvent(v, QMouseEvent(QMouseEvent.Type.MouseMove, b, v.mapToGlobal(b), Qt.MouseButton.NoButton,
                                          Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))  # fmt: skip
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b.toPoint())
    settle(app, w)
    turn = m.row(ids[1]).get("value")
    assert m.joint == ids[1] and max(map(abs, turn)) > 5, "the part dragged turns on its joint"
    assert box.key_btn.isVisibleTo(box)
    box.key_btn.click()
    settle(app, w)
    assert "Keyed Part 2 at frame 0" in said and w._key_frames() == [0], "the key is told, and marked on the ruler"

    m.win.edit_mode.set_mode("object")
    settle(app, w)
    w.ops.select(ids[1])  # a part, in the list
    settle(app, w)
    nodes = set(w.engine.scene.graph["nodes"])
    w.edit_mode.set_mode("rig")
    settle(app, w)
    assert set(w.engine.scene.graph["nodes"]) == nodes and [j["id"] for j in m.joints()] == ids[1:], "the rig it is part of, not a new one"


def test_ctrl_p_hangs_the_picked_parts_on_the_last_one(app, w):
    a, b, c = arm(lambda _c, **k: getattr(w.engine, _c)(**k))
    w._refresh_scene()
    w.ops.set_picked([a, b, c], active=a)
    w.ops.join()
    settle(app, w)
    w.edit_mode.set_mode("rig")
    settle(app, w)
    m, box = w.rig_mode, w.rig_panel
    m.parts = [c, b]
    m.refresh()
    assert not box.parent_btn.isHidden()
    box.parent_btn.click()  # the first tool makes the rig, then its menu opens
    settle(app, w)
    acts = [x for x in w.ops._menu.actions() if x.text()]
    assert acts[0].text() == m.named(b) and acts[-1].text() == "Nothing"
    said, notice = [], w.notice
    w.notice = lambda text, ms=5000: (said.append(text), notice(text, ms))  # the line itself is gone after 5 s
    acts[0].trigger()
    settle(app, w)
    js = w.engine._rig(m.rig_node)["joints"]
    assert [(j["kind"], j["parent"], j["child"]) for j in js] == [("fixed", b, c)]
    assert any("goes where" in t for t in said), said
    m.parts = [c]
    key(w, Qt.Key_P, Qt.ControlModifier)
    next(x for x in w.ops._menu.actions() if x.text() == "Nothing").trigger()
    settle(app, w)
    assert not w.engine._rig(m.rig_node)["joints"]
