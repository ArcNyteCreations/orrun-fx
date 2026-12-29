# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Several objects at once, attaching and groups by mouse, keys, menus, the list and the sidebar (docs/ATTACH.md)."""

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QMenu
from test_object_ops import add, app, at, key, middle, rows, settle, type_, w  # noqa: F401 - the fixtures too


def two(app, w):
    a = add(app, w, "field_box")
    w.engine.transform_object(a, move=[-1.5, 0, 0])
    b = add(app, w, "field_sphere")
    w.engine.transform_object(b, move=[1.5, 0, 0])
    w._refresh_scene()
    w._refresh_flags()
    w.frame_all()
    settle(app, w)
    return a, b


def click(app, w, k, mods=Qt.NoModifier):
    QTest.mouseClick(w.viewport, Qt.LeftButton, mods, at(w, middle(w, k)))
    settle(app, w)


def lit(w):
    return {w._row_key(it) for it in w.outliner.selectedItems()}


def test_shift_click_adds_and_takes_away(app, w):
    a, b = two(app, w)
    click(app, w, a)
    assert w.ops.several() == [a]
    click(app, w, b, Qt.ShiftModifier)
    assert w.ops.several() == [a, b] and lit(w) == {a, b}
    w._stage_sync()
    assert len(w.viewport.outlined_each) == 2 and {a, b} <= w.viewport.outlined, "both are lined in the view"
    click(app, w, a, Qt.ShiftModifier)
    assert w.ops.several() == [b, a], "one that is picked already becomes the active one"
    click(app, w, a, Qt.ShiftModifier)
    assert w.ops.several() == [b], "and the active one leaves"
    click(app, w, a)
    assert w.ops.several() == [a] and lit(w) == {a}, "a plain click picks one alone"


def test_they_move_together_in_one_step(app, w):
    a, b = two(app, w)
    key(w, Qt.Key_A)
    settle(app, w)
    assert set(w.ops.several()) == {a, b}
    was = middle(w, a), middle(w, b)
    key(w, Qt.Key_G)
    key(w, Qt.Key_Y)
    type_(w, "2")
    settle(app, w)
    key(w, Qt.Key_Return)
    settle(app, w)
    assert np.allclose(middle(w, a) - was[0], [0, 2, 0]) and np.allclose(middle(w, b) - was[1], [0, 2, 0])
    w.undo()
    settle(app, w)
    assert np.allclose(middle(w, a), was[0]) and np.allclose(middle(w, b), was[1])
    key(w, Qt.Key_R)
    key(w, Qt.Key_Z)
    type_(w, "90")
    key(w, Qt.Key_Return)
    settle(app, w)
    mid, far = (was[0] + was[1]) / 2, np.linalg.norm(was[0] - was[1]) / 2
    assert abs(middle(w, a)[0] - mid[0]) < 0.1 and abs(abs(middle(w, a)[1] - mid[1]) - far) < 0.1, "they turn about their shared middle"


def test_copies_are_picked_and_deleting_takes_all(app, w):
    a, b = two(app, w)
    key(w, Qt.Key_A)
    settle(app, w)
    key(w, Qt.Key_D, Qt.ShiftModifier)
    settle(app, w)
    new = w.ops.several()
    assert len(new) == 2 and not set(new) & {a, b} and w.ops.moving
    key(w, Qt.Key_Escape)
    settle(app, w)
    w.delete_selected()
    settle(app, w)
    assert set(rows(w)) == {a, b}


def test_a_box_picks_what_it_touches(app, w):
    a, b = two(app, w)
    r = w.viewport.object_rect(a)
    p, q = r.topLeft().toPoint(), r.bottomRight().toPoint()
    w.deselect()
    key(w, Qt.Key_B)
    assert w.ops.box.on
    QTest.mousePress(w.viewport, Qt.LeftButton, Qt.NoModifier, p)
    QTest.mouseMove(w.viewport, q)
    QTest.mouseRelease(w.viewport, Qt.LeftButton, Qt.NoModifier, q)
    settle(app, w)
    assert w.ops.several() == [a] and not w.ops.box.on
    w.ops.box.take(QRectF(w.viewport.rect()), Qt.NoModifier)
    assert set(w.ops.several()) == {a, b}
    w.ops.box.take(r, Qt.ControlModifier)
    assert w.ops.several() == [b]


def test_attach_by_the_menu_and_let_go(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    m = QMenu()
    w.ops.fill_attach(m)
    assert m.actions()[0].text() == "To Sphere"
    was = middle(w, a)
    m.actions()[0].trigger()
    settle(app, w)
    assert w.engine.object_attachment(a)["to"] == b and np.allclose(middle(w, a), was), "it stays where it is"
    assert w._shape_items()[a].parent() is w._shape_items()[b], "the list shows it under what it is on"
    w.engine.transform_object(b, move=[0, 1, 0])
    assert np.allclose(middle(w, a) - was, [0, 1, 0])
    w.ops.set_picked([a])
    settle(app, w)
    to = next(c for c in w._params_scroll.widget().findChildren(QComboBox) if c.accessibleName() == "Parent")
    assert to.currentText() == "Sphere"
    w.ops.detach()
    settle(app, w)
    assert w.engine.object_attachment(a)["to"] is None and np.allclose(middle(w, a) - was, [0, 1, 0])


def test_modelling_an_attached_one_works_at_its_own_place(app, w):
    a, b = two(app, w)
    w.engine.attach_object([a], b)
    w.ops.set_picked([a])
    settle(app, w)
    assert w.edit_mode.set_mode("edit") and w.engine.own_space == {a}
    assert w.edit_mode.set_mode("object") and not w.engine.own_space


def test_bones_turn_an_object_with_a_constraint(app, w):
    """Its constraint moved the picture and hid the pose behind it: the numbers read 0 and the drawn bone stayed (judges,
    2026-12-28). It is rigged at its own place, like modelling."""
    a, b = two(app, w)
    w.engine.add_constraint([a], "track_to", target=b)
    w._refresh_scene()
    w.ops.set_picked([a])
    settle(app, w)
    assert w.edit_mode.set_mode("rig") and w.engine.own_space == {a}
    settle(app, w)
    rm = w.rig_mode
    rm.ready(lambda: None)
    settle(app, w)
    lo, hi = w.engine.object_box(a, 0.0)
    mid = (np.asarray(lo) + hi) / 2
    w.send("rig_bone", node=rm.rig_node, name="arm", head=[*mid[:2], float(lo[2])], tail=[float(v) for v in mid], bind=True,
           mirror=False)  # fmt: skip
    settle(app, w)
    rm.set_tool("pose")
    rm.bone = "arm"
    was = np.array(rm.bone_ends("arm"))
    rm.turn_bone()
    for ch in "40":
        QTest.keyClick(w.viewport, ch)
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    assert np.abs(rm.info["values"]["arm"]).max() > 5 and np.abs(np.array(rm.bone_ends("arm")) - was).max() > 0.05
    assert w.edit_mode.set_mode("object") and not w.engine.own_space


def test_groups_in_the_list(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    w.ops.new_group()
    settle(app, w)
    from orrunfx.app.main_window import GROUP_ROW

    row = next(it for it in w._list_rows() if it.data(0, GROUP_ROW) == "Collection")
    assert row.childCount() == 2
    w.deselect()
    row.setSelected(True)
    settle(app, w)
    assert set(w.ops.several()) == {a, b}, "a group's row picks what is in it"
    row = next(it for it in w._list_rows() if it.data(0, GROUP_ROW) == "Collection")
    w._on_outliner_click(row, 1)
    settle(app, w)
    assert w.ops.seen() == [] and not w.viewport.shown_fields(), "its eye hides them all"
    w.send("set_group", name="Collection", view=True, pick=False)
    settle(app, w)
    click(app, w, a)
    assert w.ops.several() == [], "a click passes a locked group by"


def group_row(w, name):
    from orrunfx.app.main_window import GROUP_ROW

    return next(it for it in w._list_rows() if it.data(0, GROUP_ROW) == name)


def inside(w, name):
    row = group_row(w, name)
    return [w._row_key(row.child(i)) for i in range(row.childCount()) if w._row_key(row.child(i))]


def drag(app, w, what, onto, keep=False):
    """Drag a list row onto another one (None: the empty part of the list), through the list's own drag events."""
    from PySide6.QtCore import QMimeData, QPoint
    from PySide6.QtGui import QDragMoveEvent, QDropEvent

    from orrunfx.app.object_list import MIME

    lst = w.outliner
    lst.setCurrentItem(what)
    lst.load = lst.picked_up()
    mods = Qt.ControlModifier if keep else Qt.NoModifier
    data = QMimeData()
    data.setData(MIME, b"rows")
    pos = lst.visualItemRect(onto).center() if onto is not None else QPoint(20, lst.viewport().height() - 2)
    acts = Qt.MoveAction | Qt.CopyAction
    over = QDragMoveEvent(pos, acts, data, Qt.LeftButton, mods)
    lst.dragMoveEvent(over)
    if over.isAccepted():
        lst.dropEvent(QDropEvent(pos, acts, data, Qt.LeftButton, mods))
    lst.load = None
    settle(app, w)
    return over.isAccepted()


def row_of(w, key):
    return next(it for it in w._list_rows() if w._row_key(it) == key)


def test_objects_live_inside_their_group_and_are_dragged_in_and_out(app, w):
    a, b = two(app, w)
    w.send("group_objects", objects=[], name="Props")
    w.send("group_objects", objects=[], name="Set")
    settle(app, w)
    w.resize(1500, 1400)
    settle(app, w)
    assert w.outliner.topLevelItem(0).text(0) == "Props", "groups come first"
    assert drag(app, w, row_of(w, a), group_row(w, "Props"))
    assert inside(w, "Props") == [a] and sum(w._row_key(it) == a for it in w._list_rows()) == 1, "one row, in its group"
    assert drag(app, w, row_of(w, b), row_of(w, a)) and inside(w, "Props") == [a, b], "a drop on a member goes in its group"
    assert not any(w.outliner.topLevelItem(i).text(0) == "Shapes" for i in range(w.outliner.topLevelItemCount())), "no empty heading"
    assert drag(app, w, row_of(w, a), group_row(w, "Set"), keep=True)
    assert inside(w, "Props") == [a, b] and inside(w, "Set") == [a], "Ctrl keeps it in both"
    assert drag(app, w, group_row(w, "Set"), group_row(w, "Props"))
    assert w.outliner.home(group_row(w, "Set").parent()) == "Props"
    assert not drag(app, w, group_row(w, "Props"), group_row(w, "Set")), "a group never goes in itself"
    group_row(w, "Props").setExpanded(False)
    w._refresh_scene()
    assert not group_row(w, "Props").isExpanded(), "a folded group stays folded"
    group_row(w, "Props").setExpanded(True)
    assert drag(app, w, row_of(w, b), None) and b not in inside(w, "Props")
    w.undo()
    settle(app, w)
    assert b in inside(w, "Props"), "one undo step"


def test_what_hangs_on_an_object_and_the_filter_work_inside_groups(app, w):
    a, b = two(app, w)
    w.send("attach_object", objects=[a], to=b)
    w.send("group_objects", objects=[b], name="Set")
    settle(app, w)
    assert w._row_key(row_of(w, a).parent()) == b and inside(w, "Set") == [b], "its child comes along"
    w.send("group_objects", objects=[a], name="Other")
    settle(app, w)
    assert inside(w, "Other") == [a], "a child in another group is shown there"
    w.find_edit.setText(w.ops.label(a))
    app.processEvents()
    assert not row_of(w, a).isHidden() and not group_row(w, "Other").isHidden() and row_of(w, b).isHidden()
    w.find_edit.clear()
    app.processEvents()
    assert not row_of(w, b).isHidden()


def test_an_empty_is_drawn_picked_and_holds(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    w.add_empty()
    settle(app, w)
    (alone,) = w.ops.several()
    assert not w.engine.object_attachment(alone)["children"], "Add > Empty takes nothing along"
    w.undo()
    settle(app, w)
    w.ops.set_picked([a, b])
    w.parent_to_empty()
    settle(app, w)
    (e,) = w.ops.several()
    assert [x[0] for x in w.viewport.empties] == [e] and set(w.engine.object_attachment(e)["children"]) == {a, b}
    w.deselect()
    assert w.viewport.empty_at(at(w, w.viewport.empties[0][1][:3, 3])) == e


def test_the_view_follows_the_frame_when_another_object_is_picked(app, w):
    a, b = two(app, w)
    w.engine.attach_object([a], b)
    w.engine.key_object(b, 0)
    w.engine.transform_object(b, move=[0, 2, 0], frame=10)
    w.engine.key_object(b, 10)
    c = add(app, w, "field_box")
    assert w.ops.several() == [c]

    def drawn():
        lo, hi = w.viewport.shape_bounds(a)
        return ((lo + hi) / 2)[1]

    was = drawn()
    w.slider.setValue(10)
    settle(app, w)
    assert abs(drawn() - was - 2) < 0.05
    w.slider.setValue(0)
    settle(app, w)
    assert abs(drawn() - was) < 0.05


def test_a_refusal_says_why_and_a_camera_in_a_group_does_no_harm(app, w):
    a, b = two(app, w)
    w.engine.create_object("rigid_box", "crate", position=[0, 3, 3])
    cam = w.engine.create_camera()["camera"]
    w.engine.group_objects([cam, a, b], "Set")
    w.engine.group_objects([a, b, cam], "Set 2")
    w._refresh_scene()
    settle(app, w)
    said = []
    show, w.notice = w.notice, lambda text, *a_, **k: (said.append(text), show(text, *a_, **k))[1]
    w.ops.attach(["crate"], a)
    settle(app, w)
    assert any("moved by the simulation" in s for s in said) and not any("Attached" in s for s in said)
    for g in ("Set", "Set 2"):
        w.ops.pick_group(g)
        assert set(w.ops.several()) == {a, b}
    was = middle(w, a)
    key(w, Qt.Key_G)
    key(w, Qt.Key_X)
    type_(w, "1")
    key(w, Qt.Key_Return)
    settle(app, w)
    assert np.allclose(middle(w, a) - was, [1, 0, 0])


def test_the_sidebar_changes_one_stretch(app, w):
    from orrunfx.app import attach_panel

    a, b = two(app, w)
    w.engine.attach_object([a], b, frame=12, from_here=True)
    w._refresh_scene()
    w.slider.setValue(20)
    settle(app, w)
    attach_panel._attach(w, a, b, takes=[True, False, True])
    settle(app, w)
    assert [c["frame"] for c in w.engine.object_attachment(a, 20)["changes"]] == [None, 12.0]
    assert w.engine.object_attachment(a, 20)["takes"] == [True, False, True]


def test_several_go_from_here_to_there(app, w):
    a, b = two(app, w)
    key(w, Qt.Key_A)
    settle(app, w)
    was = middle(w, a), middle(w, b)
    n = len(w.engine.get_history()["undo"])
    assert w.ops.start("move", travel=True)
    key(w, Qt.Key_Y)
    type_(w, "2")
    key(w, Qt.Key_Return)
    settle(app, w)
    end = 2 * w.engine.scene.settings.fps
    for k, m in zip((a, b), was, strict=True):
        assert np.allclose(w.engine.object_middle(k, 0), m, atol=1e-3), "nothing jumps"
        assert np.allclose(w.engine.object_middle(k, end), m + [0, 2, 0], atol=1e-3)
    assert len(w.engine.get_history()["undo"]) == n + 1


def test_a_copy_follows_from_where_the_mouse_was_when_asked(app, w):
    """The copy takes a moment: what the mouse did meanwhile counts, as in Blender (a slow machine said "Nothing changed")."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QCursor

    add(app, w, "field_box")
    QCursor.setPos(w.viewport.mapToGlobal(QPoint(300, 300)))
    here = QCursor.pos()
    QCursor.setPos(w.viewport.mapToGlobal(QPoint(420, 300)))
    assert w.ops.start("move", at=here)
    assert (w.ops.at - w.ops.press).x() == 120
    w.ops.cancel()


def test_a_light_is_in_the_add_menu_and_a_deleted_shape_is_named(app, w):
    w.add_light_menu.actions()[0].trigger()
    settle(app, w)
    assert w.engine.get_lighting()["lights"][-1]["kind"] == "point"
    add(app, w, "field_box")
    said = []
    w.notice = lambda text, *_a: said.append(text)
    w.delete_selected()
    assert said[-1] == "Deleted Cube"


def test_a_copy_kept_in_place_says_so_and_a_pie_gives_the_keyboard_back(app, w):
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest

    from orrunfx.app.edit_mode import PieMenu

    key = add(app, w, "field_box")
    w.ops.duplicate()
    settle(app, w)
    said = []
    w.notice = lambda text, *_a: said.append(text)
    assert w.ops.moving and w.ops.copying
    w.ops.now = (np.zeros(3), np.eye(3), np.ones(3))
    w.ops.finish()
    assert said[-1] == "Copied, in the same place" and not w.ops.copying
    em = w.edit_mode
    assert em.shown(f"{key}.+z") == "Cube.+z" and em.shown(f"{key}:1") == "Cube:1"
    pie = PieMenu(w.viewport, "Joint", [("hinge", "Hinge")])
    pie.popup(QPointF(300, 300))
    QTest.keyClick(pie, Qt.Key.Key_1)
    assert w.viewport.hasFocus() or w.focusWidget() is w.viewport


def test_lighting_metal_paints_metal(app, w):
    m = w.paint_mode
    m.metal = 0.0
    m.channels = {"color"}
    m.toggle_channel("metal")
    assert m.metal == 1.0
