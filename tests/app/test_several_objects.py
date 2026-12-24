# SPDX-License-Identifier: GPL-3.0-or-later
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
    assert len(w.sel_layer.marks.rects) == 2, "both are marked in the view"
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
    to = next(c for c in w._params_scroll.widget().findChildren(QComboBox) if c.accessibleName() == "Attached to")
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


def test_groups_in_the_list(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    w.ops.new_group()
    settle(app, w)
    from orrunfx.app.main_window import GROUP_ROW

    row = next(it for it in w._list_rows() if it.data(0, GROUP_ROW) == "Group")
    assert row.childCount() == 2
    w.deselect()
    row.setSelected(True)
    settle(app, w)
    assert set(w.ops.several()) == {a, b}, "a group's row picks what is in it"
    row = next(it for it in w._list_rows() if it.data(0, GROUP_ROW) == "Group")
    w._on_outliner_click(row, 1)
    settle(app, w)
    assert w.ops.seen() == [] and not w.viewport.shown_fields(), "its eye hides them all"
    w.send("set_group", name="Group", view=True, pick=False)
    settle(app, w)
    click(app, w, a)
    assert w.ops.several() == [], "a click passes a locked group by"


def test_an_empty_is_drawn_picked_and_holds(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    w.add_empty()
    settle(app, w)
    (e,) = w.ops.several()
    assert [x[0] for x in w.viewport.empties] == [e] and set(w.engine.object_attachment(e)["children"]) == {a, b}
    w.deselect()
    assert w.viewport.empty_at(at(w, w.viewport.empties[0][1][:3, 3])) == e
