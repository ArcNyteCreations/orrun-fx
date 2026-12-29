# SPDX-License-Identifier: GPL-3.0-or-later
"""The object list answers the same keys as the view, a cloth's fabric is in the sidebar, and flipbooks hold no handles
(what stopped the bots that used the app by mouse and keyboard, 2026-12-23)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app):
    w = MainWindow(end_frame=20)
    w.resize(1500, 900)
    w.show()
    yield w
    w.close()


def settle(app, w):
    wait_until(lambda: not w.busy and w.pending == 0, 60, pump=app.processEvents, step=0.01)
    for _ in range(3):
        app.processEvents()


def shapes(w):
    return [o["id"] for o in w.engine.list_objects()["objects"]]


def test_shift_d_in_the_list_makes_a_copy(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    n = len(shapes(w))
    w.outliner.setFocus()
    QTest.keyClick(w.outliner, Qt.Key_D, Qt.ShiftModifier)
    settle(app, w)
    assert len(shapes(w)) == n + 1
    w.ops.cancel()


def test_the_object_menu_holds_what_the_keys_do(win):
    words = [a.text() for a in win.object_menu.actions() if a.text()]
    assert {"Transform", "Duplicate", "Rename"} <= set(words)
    assert [a.text() for a in win.transform_menu.actions()] == ["Move", "Rotate", "Scale"]
    anim = next(a.menu() for a in win.object_menu.actions() if a.text() == "Animation")
    assert "Insert Keyframe" in [a.text() for a in anim.actions()]
    assert all(not a.icon().isNull() for a in (win.act_turn, win.act_scale, win.act_duplicate, win.act_rename, win.act_key))


def test_a_cloths_fabric_and_stiffness_are_in_the_sidebar(app, win):
    w = win
    w.add_shape("field_sphere")
    settle(app, w)
    w._on_graph_node(w.ops.end(w.ops.current()[0]))
    assert w.handle_target()
    w.add_object("garment")
    settle(app, w)
    g = w.engine.scene.garments[0]
    w.select(g.name)
    settle(app, w)
    assert w.handle_target() is None, "the ball's handles stay on the ball"
    pick = next(c for c in w.params_layout.parentWidget().findChildren(QComboBox) if c.accessibleName() == "Fabric")
    i = pick.findData("leather")
    pick.setCurrentIndex(i)
    pick.activated.emit(i)
    settle(app, w)
    assert {p.material for p in w.engine.scene.garments[0].panels} == {"leather"}
    s = next(c for c in w.params_layout.parentWidget().findChildren(type(next(iter(w._lens_spins.values()))))
             if c.accessibleName() == "Stiffness")  # fmt: skip
    s.setValue(10.0)
    s.editingFinished.emit()
    settle(app, w)
    assert {p.stiffness for p in w.engine.scene.garments[0].panels} == {10.0}
