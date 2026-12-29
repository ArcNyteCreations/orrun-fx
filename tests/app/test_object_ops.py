# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole objects by mouse and keys, as in Blender: Add > Shape, the list, G R S, Shift+D, I, H, X, F2."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, timeout=120):
    calm = 0

    def still() -> bool:
        nonlocal calm
        QTest.qWait(5)
        calm = calm + 1 if w.pending == 0 and w.geo_jobs.idle else 0
        return calm > 4

    wait_until(still, timeout, what="the window never came to rest", pump=app.processEvents)


@pytest.fixture()
def w(app):
    w = MainWindow()
    w.resize(1500, 900)
    w.show()
    w.set_shading("solid")
    settle(app, w)
    yield w
    w.ops.cancel()
    w.close()


def add(app, w, kind):
    w.add_shape(kind)
    settle(app, w)
    return w.ops.current()[0]


def rows(w):
    return {k: it.text(0) for k, it in w._shape_items().items()}


def middle(w, key, frame=0.0):
    return np.array(w.engine.object_middle(key, frame))


def key(w, k, mods=Qt.NoModifier):
    w.viewport.setFocus()
    QTest.keyClick(w.viewport, k, mods)


def type_(w, text):
    for c in text:
        QTest.keyClick(w.viewport, c)


def at(w, p):
    xy = w.ops._screen(p)
    return QPoint(int(xy[0]), int(xy[1]))


def test_two_shapes_stay_and_the_list_names_them(app, w):
    a, b = add(app, w, "field_box"), add(app, w, "field_sphere")
    assert rows(w) == {a: "Cube", b: "Sphere"}
    assert w._shape_items()[b].isSelected() and not w._shape_items()[a].isSelected()
    assert len(w.viewport.shown_fields()) == 2, "both are drawn"
    assert w.stage.side_page() == "Lens", "its settings show in the sidebar"


def test_a_click_in_the_view_and_in_the_list_picks(app, w):
    a = add(app, w, "field_box")
    w.engine.transform_object(a, move=[-1.5, 0, 0])
    b = add(app, w, "field_sphere")
    w.frame_all()
    app.processEvents()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, at(w, middle(w, a)))
    settle(app, w)
    assert w.ops.current() == (a, True) and w._shape_items()[a].isSelected()
    w.outliner.setCurrentItem(w._shape_items()[b])
    settle(app, w)
    assert w.ops.current() == (b, True) and w.engine.scene.graph["display"] == w.ops.end(b)


def test_g_x_2_return_moves_two_metres_along_x(app, w):
    a = add(app, w, "field_sphere")
    was = middle(w, a)
    key(w, Qt.Key_G)
    assert w.ops.moving
    type_(w, "x2")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    assert not w.ops.moving and np.allclose(middle(w, a) - was, [2, 0, 0], atol=0.02)
    w.undo()
    settle(app, w)
    assert np.allclose(middle(w, a), was, atol=0.02)


def test_the_mouse_moves_it_live_and_escape_puts_it_back(app, w):
    a = add(app, w, "field_box")
    was, lo = middle(w, a), np.array(w.viewport.overlay_field.lo)
    p = at(w, was)
    QTest.mouseMove(w.viewport, p)
    key(w, Qt.Key_G)
    # from where the app says the move began: that is the system's cursor, which a Windows run had elsewhere (PR 702)
    QTest.mouseMove(w.viewport, w.ops.press.toPoint() + QPoint(150, 0))
    for _ in range(60):
        app.processEvents()
        QTest.qWait(5)
    assert w.ops.at.x() - w.ops.press.x() == pytest.approx(150, abs=2), "the mouse moved 150 pixels"
    assert np.linalg.norm(np.array(w.viewport.overlay_field.lo) - lo) > 0.1, "the shape itself follows the mouse"
    QTest.keyClick(w.viewport, Qt.Key_Escape)
    settle(app, w)
    assert np.allclose(np.array(w.viewport.overlay_field.lo), lo, atol=0.05) and np.allclose(middle(w, a), was)


def test_r_z_90_and_s_2(app, w):
    a = add(app, w, "field_box")
    key(w, Qt.Key_R)
    type_(w, "z45")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    n = w.engine.scene.graph["nodes"][w.ops.end(a)]
    assert np.allclose(n["params"]["rotate"], [0, 0, 45], atol=1e-6)
    key(w, Qt.Key_S)
    type_(w, "2")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    assert w.engine.scene.graph["nodes"][w.ops.end(a)]["params"]["scale"] == pytest.approx(2.0)


def test_shift_d_copies_and_the_copy_follows_the_mouse(app, w):
    a = add(app, w, "field_cylinder")
    key(w, Qt.Key_D, Qt.ShiftModifier)
    settle(app, w)
    assert w.ops.moving and w.ops.current()[0] != a
    type_(w, "y3")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    b = w.ops.current()[0]
    assert rows(w) == {a: "Cylinder", b: "Cylinder.001"} and np.allclose(middle(w, b) - middle(w, a), [0, 3, 0], atol=0.03)


def test_the_tools_drag_a_shape(app, w):
    a = add(app, w, "field_box")
    was = middle(w, a)
    w.set_tool("move")
    p = at(w, was)
    QTest.mousePress(w.viewport, Qt.LeftButton, Qt.NoModifier, p)
    QTest.mouseMove(w.viewport, p + QPoint(120, 0))
    QTest.mouseRelease(w.viewport, Qt.LeftButton, Qt.NoModifier, p + QPoint(120, 0))
    settle(app, w)
    assert not w.ops.moving and np.linalg.norm(middle(w, a) - was) > 0.1


def test_i_keys_and_the_timeline_moves_it(app, w):
    a = add(app, w, "field_sphere")
    w.slider.setValue(0)
    key(w, Qt.Key_I)
    settle(app, w)
    w.slider.setValue(20)
    settle(app, w)
    key(w, Qt.Key_G)
    type_(w, "z2")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    assert middle(w, a, 20)[2] - middle(w, a, 0)[2] == pytest.approx(2.0, abs=0.03)
    hi = float(w.viewport.overlay_field.hi[2])
    w.slider.setValue(0)
    settle(app, w)
    assert float(w.viewport.overlay_field.hi[2]) < hi - 1.0, "the view shows it at the frame"


def test_h_hides_x_deletes_and_f2_renames(app, w):
    a, b = add(app, w, "field_box"), add(app, w, "field_sphere")
    key(w, Qt.Key_H)
    settle(app, w)
    assert not w.ops.shown(b) and len(w.viewport.shown_fields()) == 1
    w.show_all()
    settle(app, w)
    assert w.ops.shown(b)
    w.ops.select(b)
    settle(app, w)
    w._shape_items()[b].setText(0, "Planet")
    settle(app, w)
    assert rows(w)[b] == "Planet"
    key(w, Qt.Key_X)
    settle(app, w)
    assert set(rows(w)) == {a}


def test_a_rigid_box_answers_g_too(app, w):
    w.add_object("rigid_box")
    settle(app, w)
    name = w.selected
    was = np.array(w.engine.scene.find(name).position)
    key(w, Qt.Key_G)
    type_(w, "y1")
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)
    assert np.allclose(np.array(w.engine.scene.find(name).position) - was, [0, 1, 0])


def test_nothing_picked_says_so(app, w):
    said = []
    w.notice = lambda text, ms=0: said.append(text)
    for k in (Qt.Key_R, Qt.Key_S, Qt.Key_I):
        key(w, k)
        assert not w.ops.moving and "Select an object" in said[-1]


def test_no_listed_key_is_silent(app, w):
    """Every key the keymap lists for the shot does something or says why not (plan B1)."""
    from PySide6.QtGui import QKeySequence

    from orrunfx.app import keymap as KM

    said = []
    real, w.notice = w.notice, lambda text, ms=0: said.append(text)
    add(app, w, "field_box")
    for k in KM.KEYMAP:
        if k.status != "planned" or k.context not in ("window", "viewport", "viewport.model") or KM.lookup("window", k.keys) not in (None, k):
            continue
        combo = QKeySequence(k.keys)[0]
        said.clear()
        key(w, combo.key(), combo.keyboardModifiers())
        assert said and (k.action in said[-1]), f"{k.keys} ({k.action}) said {said}"
    w.notice = real


def test_undo_history_goes_back_several_steps(app, w):
    add(app, w, "field_box")
    add(app, w, "field_sphere")
    m = w.undo_history()
    assert [a.text() for a in m.actions()][:2] == ["Undo add Sphere", "Undo add Cube"]
    m.actions()[1].trigger()
    m.close()
    wait_until(lambda: rows(w) == {}, 60, pump=app.processEvents, what="both steps undone")


def test_a_click_shows_what_the_list_shows_and_a_double_click_goes_into_the_part(app, w):
    """A moved shape clicked in the view showed the settings and arrows of the shape it started from, where that still was."""
    a = add(app, w, "field_sphere")
    w.send("transform_object", object=a, move=[1.5, 0.5, 0.2])
    settle(app, w)
    w.frame_all()
    w.ops.select(a)
    settle(app, w)
    listed, arrows = w.selected_node, [np.array(g.desc["origin"]) for g in w.viewport.handles]
    w.deselect()
    settle(app, w)
    p = at(w, middle(w, a) + [0.25, 0, 0.2])  # on the ball, beside its arrows
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, p)
    settle(app, w)
    w.viewport.follow_handles()
    assert w.selected_node == listed == w.ops.end(a)
    assert arrows and np.allclose([g.desc["origin"] for g in w.viewport.handles], arrows)
    assert np.allclose(arrows[0], middle(w, a), atol=0.05), "the arrows are on the ball"
    QTest.mouseDClick(w.viewport, Qt.LeftButton, Qt.NoModifier, p)
    settle(app, w)
    w.viewport.follow_handles()
    assert w.selected_node != listed and w.ops.current() == (a, True), "the ball it is made from"
    assert np.allclose(w.viewport.handles[0].desc["origin"], middle(w, a), atol=0.05), "its arrows are where it is seen"


def test_the_first_shape_is_brought_into_view_whole(app, w):
    w.send("new_scene")
    settle(app, w)
    v = w.viewport
    v.camera.distance = 1.0
    w.add_shape("field_box")
    settle(app, w)
    xy, z = v.camera.project([[x, y, h] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for h in (0.0, 1.0)], v.width(), v.height())
    assert (z > 0).all() and (xy > 0).all() and (xy[:, 0] < v.width()).all() and (xy[:, 1] < v.height()).all(), xy
    v.camera.distance = d = 1.5
    w.add_shape("field_sphere")
    settle(app, w)
    assert v.camera.distance == d, "a second one leaves the view alone"


def test_next_object_goes_on_to_the_camera(app, w):
    """It did nothing, without a word, with one object and a camera (testers, round ten)."""
    key = add(app, w, "field_box")
    said = []
    w.notice = lambda text, *a: said.append(text)
    w.select_step(1)
    assert said and w.ops.current()[0] == key
    w.engine.create_camera(eye=[4.0, -4.0, 2.0], target=[0.0, 0.0, 0.5])
    w._refresh_scene()
    settle(app, w)
    w.ops.set_picked([key])
    w.select_step(1)
    cam = next(iter(w.loose.cameras()))
    assert w.loose.picked() == cam
    w.select_step(1)
    assert w.ops.current()[0] == key
