# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Fewer clicks: the right-click menu in the view, typing to search a menu, keys shown in the menus, Blender's view and clear keys."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea, QTabWidget
from orrunfx.app.main_window import STAGE_DRAWERS
from orrunfx.core import scene_objects as SO
from test_object_ops import add, app, at, key, middle, settle, w  # noqa: F401 - the fixtures too
from test_several_objects import two


@pytest.fixture()
def letters(app):
    """Windows' own letters: its test machines run Qt with no fonts, and every letter is then a box twice as wide."""
    folder = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
    names = ("segoeui.ttf", "segoeuib.ttf", "consola.ttf") if sys.platform == "win32" else ()
    ids = [QFontDatabase.addApplicationFont(str(folder / n)) for n in names]
    yield
    for i in ids:
        if i >= 0:
            QFontDatabase.removeApplicationFont(i)


@pytest.fixture(autouse=True)
def no_menu_left(letters, w):  # the letters first: a window measures its words as it is made
    yield
    while (m := QApplication.activePopupWidget()) is not None:
        m.close()


def rows(w):
    """The words of the open right-click menu, its title and lines left out."""
    assert w.menus.menu.isVisible()
    return [a.text().split("\t")[0] for a in w.menus.menu.actions() if a.text() and a.isVisible()]


def shown(w):
    return [w.menus.menu.title(), *rows(w)]


def right_click(app, w, p):
    QTest.mouseClick(w.viewport, Qt.RightButton, Qt.NoModifier, p)
    settle(app, w)


def test_a_right_click_picks_what_is_there_and_opens_the_object_menu(app, w):
    a, b = two(app, w)
    w.ops.set_picked([b])
    right_click(app, w, at(w, middle(w, a)))
    assert w.ops.several() == [a] and shown(w)[0] == w.ops.label(a)
    w.menus.menu.close()
    w.ops.set_picked([a, b])
    right_click(app, w, at(w, middle(w, a)))
    assert w.ops.several() == [a, b], "several stay picked when one of them is clicked"


def test_a_right_click_on_nothing_adds_and_keeps_the_pick(app, w):
    a, _b = two(app, w)
    empty = QPoint(w.viewport.width() // 2, 60)
    w.ops.set_picked([a])
    right_click(app, w, empty)
    assert rows(w)[:2] == ["Add", f"Selected: {w.ops.label(a)}"] and w.ops.several() == [a]
    w.menus.menu.close()
    w.deselect()
    right_click(app, w, empty)
    assert rows(w)[0] == "Add" and not any(r.startswith("Selected") for r in rows(w))


def test_a_right_click_on_a_force_is_about_the_force(app, w):
    a, _b = two(app, w)
    w.send("create_object", kind="force", name="wind1", type="wind", position=[0.0, 0.0, 6.0])
    settle(app, w)
    assert w.viewport.frame_object("wind1")
    settle(app, w)
    w.ops.set_picked([a])
    there = at(w, w.viewport.object_corners("wind1").mean(0))
    assert w.viewport.rect().contains(there)
    right_click(app, w, there)
    assert w.ops.several() == ["wind1"] and shown(w)[0] == w.ops.label("wind1") and "Edit Mode" not in rows(w)


def test_a_right_click_during_a_drag_opens_nothing(app, w):
    two(app, w)
    v, p = w.viewport, QPoint(w.viewport.width() // 2, 60)
    v._tool_drag = ("x", None, None)
    try:
        QTest.mousePress(v, Qt.RightButton, Qt.NoModifier, p)
        assert v._menu_press is None
    finally:
        v._tool_drag = v._drag = None


def test_a_right_drag_still_pans(app, w):
    two(app, w)
    v, p = w.viewport, QPoint(w.viewport.width() // 2, w.viewport.height() // 2)
    was = np.array(v.camera.target)
    QTest.mousePress(v, Qt.RightButton, Qt.NoModifier, p)
    for i in (1, 2, 3):
        QTest.mouseMove(v, p + QPoint(20 * i, 0))
    QTest.mouseRelease(v, Qt.RightButton, Qt.NoModifier, p + QPoint(60, 0))
    assert QApplication.activePopupWidget() is None
    assert not np.allclose(was, v.camera.target)


def test_a_letter_in_the_add_menu_searches_all_of_it(app, w):
    w.add_menu.popup(w.mapToGlobal(QPoint(300, 200)))
    QTest.keyClicks(w.add_menu, "c")
    assert not w.add_menu.isVisible() and w.palette.isVisible() and w.palette.input.text() == "c"
    QTest.keyClicks(w.palette.input, "one")
    assert w.palette._shown[0].title == "Cone"
    QTest.keyClick(w.palette.input, Qt.Key_Return)
    settle(app, w)
    assert [o["name"] for o in w.engine.list_objects()["objects"]] == ["Cone"]


def test_escape_in_the_search_gives_the_view_the_keys(app, w):
    w.activateWindow()
    w.quick_add.open_search("w")
    assert not [e.category for e in w.palette.entries() if any(c.isdigit() for c in e.category)], "no counts beside the names"
    w.palette._came_from = None  # nothing had them
    QTest.keyClick(w.palette.input, Qt.Key_Escape)
    app.processEvents()
    assert not w.palette.isVisible() and w.focusWidget() is w.viewport


def test_the_search_reaches_a_submenu_that_is_open(app, w):
    w.add_menu.popup(w.mapToGlobal(QPoint(300, 200)))
    w.add_shape_menu.popup(w.mapToGlobal(QPoint(400, 200)))
    QTest.keyClicks(w.add_shape_menu, "o")
    assert w.palette.isVisible() and "Ocean" in [e.title for e in w.palette.entries()]


def test_menus_show_the_key_while_they_are_open(app, w):
    w.object_menu.popup(w.mapToGlobal(QPoint(300, 200)))
    assert w.act_duplicate.text() == "Duplicate\tShift+D" and w.act_delete.text() == "Delete\tX"
    w.object_menu.close()
    assert w.act_duplicate.text() == "Duplicate"


def test_the_add_menu_fits_a_small_screen(app, w):
    rows = [a for a in w.add_menu.actions() if not a.isSeparator()]
    assert len(rows) <= 23 and rows[0].text() == "Shape"


def test_clear_keys_put_a_shape_back(app, w):
    a, b = two(app, w)
    w.engine.transform_object(a, turn=[0, 0, 30], scale=2.0)
    w._refresh_scene()
    w.ops.set_picked([a, b])
    for k in (Qt.Key_G, Qt.Key_R, Qt.Key_S):
        key(w, k, Qt.AltModifier)
        settle(app, w)
    for k in (a, b):
        place = w.engine.object_place(k, 0.0)
        assert np.allclose(place["location"], 0) and np.allclose(place["rotation"], 0) and np.allclose(place["scale"], 1)
    w.engine.undo()
    assert w.engine.object_place(a, 0.0)["scale"][0] == pytest.approx(2.0), "one step for both"


def test_f_frames_what_is_picked_and_local_view_comes_back(app, w):
    a, b = two(app, w)
    far = w.viewport.camera.distance
    w.ops.set_picked([a])
    key(w, Qt.Key_F)
    assert w.viewport.camera.distance < far
    v, steps = w.viewport, w.engine.get_history()

    def drawn():
        settle(app, w)
        return {lv.node for lv in v.shown_fields()}

    both = drawn()
    w.act_local_view.trigger()
    assert drawn() == {SO.end_of(w.engine.scene.graph, a)} and "(Local)" in w.stage._camera
    w.act_local_view.trigger()
    assert drawn() == both and len(both) == 2
    w.act_local_view.trigger()
    w.show_all()  # Alt+H ends it too
    assert drawn() == both and not v.away
    assert w.engine.get_history() == steps  # looking changes nothing in the scene
    key(w, Qt.Key_H, Qt.ShiftModifier)
    settle(app, w)
    assert w.ops.shown(a) and not w.ops.shown(b)


def test_numpad_views(app, w):
    w.view_actions["front"].trigger()
    front = np.array(w.viewport.camera.basis()[0])
    w.view_actions["back"].trigger()
    assert np.allclose(front, [0, 1, 0], atol=1e-6) and np.allclose(w.viewport.camera.basis()[0], [0, -1, 0], atol=1e-6)
    w.view_actions["left"].trigger()
    assert np.allclose(w.viewport.camera.basis()[0], [1, 0, 0], atol=1e-6)
    assert not any(b.isChecked() for b in w.view_buttons.values())


def test_the_number_pad_without_num_lock_never_deletes(app, w):
    a, _b = two(app, w)
    w.ops.set_picked([a])
    w.activateWindow()
    app.processEvents()
    if QApplication.activeWindow() is None:
        pytest.skip("this platform does not activate windows")
    w.viewport.setFocus()
    QTest.keyClick(w.windowHandle(), Qt.Key_Delete, Qt.KeypadModifier)
    QTest.keyClick(w.windowHandle(), Qt.Key_End, Qt.KeypadModifier)
    settle(app, w)
    assert a in {o["id"] for o in w.engine.list_objects()["objects"]}
    assert np.allclose(w.viewport.camera.basis()[0], [0, 1, 0], atol=1e-6)


def test_no_sidebar_page_is_wider_than_the_sidebar(app, w):
    w.resize(1920, 1040)  # a full HD screen
    app.processEvents()
    for name, drawer in STAGE_DRAWERS.items():
        if drawer[0] != "side" or name not in w.stage.drawers:
            continue
        w._set_drawer(name, True)
        app.processEvents()
        for tabs in [t for t in w.stage.sidebar.findChildren(QTabWidget) if t.isVisible()] or [None]:
            for i in range(tabs.count() if tabs else 1):
                if tabs:
                    tabs.setCurrentIndex(i)
                app.processEvents()
                for area in w.stage.sidebar.findChildren(QScrollArea):
                    if area.isVisible() and area.widget() is not None:
                        assert area.widget().width() <= area.viewport().width() + 1, (name, i)
