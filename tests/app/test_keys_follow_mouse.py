# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""Keys go to the editor the mouse is over (bots, 2026-12-24): a number field kept Shift+D and Home, the view did not take the
keyboard back from a panel, and letters typed into a new name ran as shortcuts when the list was filled again."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_object_ops import add, app, rows, settle, w  # noqa: F401 - fixtures


def number(w, name="Location"):
    from orrunfx.app.main_window import ScrubSpinBox

    return next(s for s in w.stage.findChildren(ScrubSpinBox) + w.findChildren(ScrubSpinBox)
                if s.isVisible() and s.suffix() == " m" and s.parentWidget() is not None)


def over_the_view(w):
    v = w.viewport
    p = next(QPoint(x, y) for x in range(v.width() // 2, 200, -40) for y in (v.height() // 2, v.height() // 3)
             if v.childAt(QPoint(x, y)) is None)
    QCursor.setPos(v.mapToGlobal(p))
    return p


def press(w, k, mods=Qt.NoModifier):
    """As the system sends it: to the window, which gives it to the shortcuts or to what has the keyboard."""
    QTest.keyClick(w.windowHandle(), k, mods)
    QApplication.processEvents()


@pytest.fixture
def ready(app, w):
    w.activateWindow()
    settle(app, w)
    if QApplication.activeWindow() is None:
        pytest.skip("this platform does not activate windows")
    return w


def test_a_key_over_the_view_leaves_the_number_field_and_takes_its_value(app, ready):
    w = ready
    a = add(app, w, "field_sphere")
    s = number(w)
    s.setFocus(Qt.FocusReason.MouseFocusReason)
    s.selectAll()
    QTest.keyClicks(s, "2")
    over_the_view(w)
    press(w, Qt.Key_D, Qt.ShiftModifier)
    settle(app, w)
    assert len(rows(w)) == 2, "one copy"
    assert w.engine.object_place(a, 0.0)["location"][0] == pytest.approx(2.0)
    press(w, Qt.Key_Escape)
    settle(app, w)


def test_digits_stay_in_the_field_wherever_the_mouse_is(app, ready):
    w = ready
    a = add(app, w, "field_sphere")
    s = number(w)
    s.setFocus(Qt.FocusReason.MouseFocusReason)
    s.selectAll()
    over_the_view(w)
    for k in (Qt.Key_1, Qt.Key_Period, Qt.Key_5, Qt.Key_Return):
        press(w, k)
    settle(app, w)
    assert w.engine.object_place(a, 0.0)["location"][0] == pytest.approx(1.5)


def test_home_frames_the_view_and_keeps_the_frames(app, ready):
    w = ready
    add(app, w, "field_sphere")
    w.viewport.setFocus()
    asked = []
    w.send = lambda name, *a, **k: asked.append(name)
    try:
        w.viewport.camera.distance = 77.0
        press(w, Qt.Key_Home)
    finally:
        del w.send
    assert "reset" not in asked and w.viewport.camera.distance != 77.0


def test_the_view_takes_the_keys_back_from_a_panel_over_it(app, ready):
    w = ready
    w.outliner.setFocus()
    p = over_the_view(w)
    at = QPointF(p)
    QApplication.sendEvent(w.viewport, QMouseEvent(QMouseEvent.Type.MouseMove, at, w.viewport.mapToGlobal(at), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    assert w.viewport.hasFocus()


def test_a_name_half_typed_survives_the_list_being_filled_again(app, ready):
    w = ready
    a = add(app, w, "field_sphere")
    w.rename_selected()
    box = w._name_box()
    QTest.keyClicks(box, "Le")
    w._refresh_scene()
    box = w._name_box()
    assert box is not None and QApplication.focusWidget() is box and box.text() == "Le"
    for k in (Qt.Key_G, Qt.Key_N, Qt.Key_Return):
        press(w, k)
    settle(app, w)
    assert rows(w)[a] == "Legn" and not w.ops.moving


def test_keys_go_to_the_node_graph_when_the_mouse_is_over_it(app, ready):
    from orrunfx.app.widgets import EditorFocus

    w = ready
    add(app, w, "field_sphere")
    w.stage.animate = False  # the panel is up at once: while it slides, the mouse is over nothing yet
    w.toggle_drawer("Graph", True)
    settle(app, w)
    page = w.node_view.viewport()
    p = page.rect().center()
    s = number(w)
    s.setFocus(Qt.FocusReason.MouseFocusReason)
    QCursor.setPos(page.mapToGlobal(p))
    assert EditorFocus.under_mouse() is w.node_view
    press(w, Qt.Key_Home)
    assert w.node_view.hasFocus()
    w.outliner.setFocus()
    at = QPointF(p)
    QApplication.sendEvent(page, QMouseEvent(QMouseEvent.Type.MouseMove, at, page.mapToGlobal(at), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    assert w.node_view.hasFocus()


def test_undo_works_from_a_number_field(app, ready):
    w = ready
    a = add(app, w, "field_sphere")
    w.engine.place_object(a, location=[1.0, 0.0, 0.0])
    w._refresh_scene()
    w._refresh_flags()
    w._fill_props()
    settle(app, w)
    s = number(w)
    s.setFocus(Qt.FocusReason.MouseFocusReason)
    press(w, Qt.Key_Z, Qt.ControlModifier)
    settle(app, w)
    assert w.engine.object_place(a, 0.0)["location"][0] == pytest.approx(0.0)
    s = number(w)
    s.setFocus(Qt.FocusReason.MouseFocusReason)
    s.selectAll()
    press(w, Qt.Key_7)
    press(w, Qt.Key_Z, Qt.ControlModifier)
    settle(app, w)
    assert len(rows(w)) == 1, "typing under way: Ctrl+Z is the field's"


def test_undo_reaches_the_scene_from_any_field_with_nothing_half_typed(app):
    """A field took Ctrl+Z whatever it held: an undo right after typing a setting was lost."""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QLineEdit, QMainWindow, QVBoxLayout, QWidget

    from orrunfx.app.main_window import ScrubSpinBox
    from orrunfx.app.widgets import RealSpinBox, SceneUndo, WholeSpinBox

    win, page, hits = QMainWindow(), QWidget(), []
    f = SceneUndo(win)
    app.installEventFilter(f)
    try:
        win.setCentralWidget(page)
        undo = QAction("Undo", win)
        undo.setShortcut("Ctrl+Z")
        undo.triggered.connect(lambda: hits.append(1))
        win.addAction(undo)
        lay = QVBoxLayout(page)
        fields = [WholeSpinBox(), RealSpinBox(), ScrubSpinBox(), QLineEdit()]
        for x in fields:
            lay.addWidget(x)
        win.show()
        app.processEvents()
        for x in fields:
            for typed in (False, True):
                x.setFocus()
                if typed:
                    x.selectAll()
                    QTest.keyClicks(x, "25")
                    QTest.keyClick(x, Qt.Key.Key_Return)
                    app.processEvents()
                    x.setFocus()
                hits.clear()
                QTest.keyClick(x, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
                assert hits == [1], (type(x).__name__, typed)
            x.selectAll()
            QTest.keyClicks(x, "7")  # half typed: the field takes that back itself
            hits.clear()
            QTest.keyClick(x, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
            assert not hits, type(x).__name__
    finally:
        app.removeEventFilter(f)
        win.close()
