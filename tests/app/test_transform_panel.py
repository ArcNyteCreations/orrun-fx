# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Transform: every object shows a location, a rotation and a scale (or its own size), and typing one
puts the object there."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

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


def put(app, w, field, value):
    s = w._lens_spins[field]
    s.setValue(value)
    s.editingFinished.emit()
    settle(app, w)


def test_a_shape_is_placed_by_typing(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    key = w.ops.current()[0]
    at = w.engine.object_place(key)
    assert [w._lens_spins[(key, "location", a)].value() for a in "xyz"] == pytest.approx(at["location"], abs=1e-3)
    put(app, w, (key, "location", "x"), 2.0)
    put(app, w, (key, "rotation", "z"), 30.0)
    put(app, w, (key, "scale", None), 2.0)
    now = w.engine.object_place(key)
    assert now["location"] == pytest.approx([2.0, *at["location"][1:]]) and now["rotation"] == pytest.approx([0, 0, 30.0])
    assert now["scale"] == pytest.approx([2.0] * 3)
    lo, hi = w.engine.field(w.ops.end(key)).bounds()
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(2.0, abs=0.05), "it turned and grew about its own center"
    assert w.ops.current() == (key, True), "it stays picked"
    # its own size is under the Transform, though a transform step now ends its chain
    size = next(k for k in w._lens_spins if k[1] == "size" and k[2] == "x")
    put(app, w, size, 0.4)
    assert w.engine.scene.graph["nodes"][now["base"]]["params"]["size"][0] == pytest.approx(0.4)
    names = [e for e in w.engine.get_history()["undo"]][-4:]
    assert len(names) == 4
    w.undo()
    settle(app, w)
    assert w.engine.scene.graph["nodes"][now["base"]]["params"]["size"][0] == pytest.approx(1.0)


def test_a_keyed_shape_is_keyed_by_an_edit(app, win):
    w = win
    w.add_shape("field_sphere")
    settle(app, w)
    key = w.ops.current()[0]
    w.ops.key()
    settle(app, w)
    x0 = w.engine.object_place(key, 0.0)["location"][0]
    w.slider.setValue(10)
    settle(app, w)
    put(app, w, (key, "location", "x"), x0 + 3.0)
    assert w.engine.object_place(key, 10.0)["location"][0] == pytest.approx(x0 + 3.0)
    assert w.engine.object_place(key, 0.0)["location"][0] == pytest.approx(x0)
    assert set(w.engine.object_place(key)["keyed"]) == {"location", "rotation", "scale"}


def test_a_rigid_box_has_a_rotation(app, win):
    w = win
    w.add_object("rigid_box")
    settle(app, w)
    name = w.engine.scene.rigid_boxes[0].name
    w.select(name)
    settle(app, w)
    put(app, w, (name, "rotation", "y"), 25.0)
    assert w.engine.scene.rigid_boxes[0].rotation == pytest.approx((0.0, 25.0, 0.0))
    w.ops.start("turn")
    w.ops.axis, w.ops.typed = 2, "40"
    w.ops._update()
    assert w.viewport.ghost_form[0] == name, "the view shows it turning before it is kept"
    w.ops.cancel()
    assert w.viewport.ghost_form is None


def test_undoing_the_first_move_keeps_it_picked(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    key = w.ops.current()[0]
    put(app, w, (key, "location", "y"), 1.5)
    assert w.ops.end(key).endswith("_place")
    w.undo()
    settle(app, w)
    assert w.ops.current() == (key, True) and (key, "location", "y") in w._lens_spins


# -- Look and Physics ---------------------------------------------------------------------------------------------
def test_a_colour_typed_in_the_sidebar_is_the_view_s(app, win):
    w = win
    w.add_shape("field_sphere")
    settle(app, w)
    key = w.ops.current()[0]
    text = w._look_widgets["hex"]
    text.setText("red")
    text.editingFinished.emit()
    settle(app, w)
    assert w.viewport.object_rgb(key, (0, 0, 0)) == pytest.approx((1.0, 0.0, 0.0), abs=1e-3)
    assert w._look_widgets["hex"].text() == "#ff0000"
    for said in ("1f7acd", "##1F7ACD"):  # without its #, and after the one a double-click leaves standing (bots, 2026-12-25)
        w.ops.look(key, colour=[1.0, 0.0, 0.0])
        settle(app, w)
        text = w._look_widgets["hex"]
        text.setText(said)
        text.editingFinished.emit()
        settle(app, w)
        assert w._look_widgets["hex"].text() == "#1f7acd"
    pick = w._look_widgets["material"]
    pick.setCurrentIndex(pick.findData("gold"))
    pick.activated.emit(pick.currentIndex())
    settle(app, w)
    assert w.viewport.object_material(key)["metallic"] == 1.0
    assert w._look_widgets["metallic"].value() == 1.0
    w._look_widgets["reset"].click()
    settle(app, w)
    assert w.viewport.object_material(key) is None and "reset" not in w._look_widgets


def test_a_rigid_box_takes_a_colour_and_keeps_its_frames(app, win):
    w = win
    w.send("create_object", kind="rigid_box", name="crate", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    settle(app, w)
    w.select("crate")
    settle(app, w)
    n = len(w.frames)
    text = w._look_widgets["hex"]
    assert w._look_widgets["object"] == "crate"
    text.setText("#3366cc")
    text.editingFinished.emit()
    settle(app, w)
    assert w.viewport.object_rgb("crate", (0, 0, 0)) == pytest.approx((0.2, 0.4, 0.8), abs=1e-3)
    assert len(w.frames) >= n


def test_the_collides_switch(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    assert not w._collides.isChecked()
    w._collides.click()
    settle(app, w)
    assert w._collides.isChecked() and w.engine.scene.field_colliders[0].solid
    w.undo()
    settle(app, w)
    assert not w._collides.isChecked() and not w.engine.scene.field_colliders


def test_the_render_panel_starts_a_render_and_says_where_it_went(app, win, monkeypatch, tmp_path):
    w = win
    w.render_dock.show()
    p = w.render_panel
    p.setVisible(True)
    app.processEvents()
    began = []
    monkeypatch.setattr(w._final(), "start", lambda frames=None: began.append(w.engine.scene.render.width) or True)
    p.output_form.rows["width"].editor.setValue(640)
    p.output_form.rows["width"].editor.editingFinished.emit()  # as Return or the click on Render does
    p.box.image.click()
    assert began == [640]
    w._final().jobs, w._final().spp = [{"frame": 1}, {"frame": 2}], 10
    w._final()._report(1, 5)
    assert p.box.bar.value() == 750 and not p.box.stop.isHidden() and p.box.image.isHidden()
    w._quiet_render = True
    png = str(tmp_path / "a.png")
    w._render_finished({"results": [{"png": png}], "jobs": [{}], "notes": [], "code": 0, "stopped": False})
    assert png in p.box.state.text() and not p.box.open.isHidden() and not p.box.image.isHidden()


def test_a_scene_saved_without_an_ending_gets_one(app, win, monkeypatch, tmp_path):
    from orrunfx.app.stage import dialogs
    from PySide6.QtWidgets import QFileDialog

    w = win
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "cake"), ""))
    assert w.save_scene()
    settle(app, w)
    assert (tmp_path / "cake.orrun").exists() and not (tmp_path / "cake").exists()
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: False)
    assert not w.save_scene()


def test_search_offers_shapes_first_and_every_node(app, win):
    from orrunfx.app.palette import rank

    entries = win.palette_entries()
    assert "Add array objects node" in {e.title for e in entries}
    for typed, first in (("cube", "Add cube"), ("sphere", "Add sphere"), ("add plane", "Add plane"), ("torus", "Add torus")):
        assert (rank(typed, entries)[0].title, rank(typed, entries)[0].category) == (first, "Shape")
    assert any(e.title == "Add sphere" for e in rank("ball", entries))


def test_a_cloth_sheet_drapes_over_a_shape_that_collides(app, win, monkeypatch):
    w = win
    said = []
    monkeypatch.setattr(w, "notice", lambda text, ms=5000: said.append(text))
    w.add_shape("field_sphere")
    settle(app, w)
    w.autocook_btn.setChecked(False)
    w.add_object("garment")
    settle(app, w)
    assert any("passes through Sphere until you tick Collision" in t for t in said)
    key = next(o["id"] for o in w.engine.list_objects()["objects"] if o["node"])
    assert w.selected.startswith("cloth")
    w.ops.collides(key, True)
    settle(app, w)
    w.engine.step(16)
    x = w.engine.sim.solvers["cloth"].positions(w.selected)
    f = w.engine.field(w.ops.end(key))
    assert float(f.distance(x).min()) > -0.01  # nothing inside the ball
    assert float(x[:, 2].max()) > 0.95  # it lies on top
    assert float(x[:, 2].min()) < 0.95  # and hangs down round it


def test_typing_down_the_panel_keeps_the_keyboard_and_the_words(app, win):
    """Bots, 2026-12-24: each number typed rebuilt the panel; the next typing went to the object filter or was lost."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = win
    w.activateWindow()
    w.add_shape("field_box")
    settle(app, w)
    key = w.ops.current()[0]

    def spin(a, what="location"):
        return w._lens_spins[(key, what, a)]

    QTest.mouseClick(spin("x").lineEdit(), Qt.MouseButton.LeftButton)
    QTest.keyClicks(QApplication.focusWidget(), "1.5")  # a click picks the whole number, typing replaces it
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
    assert QApplication.focusWidget() is spin("y")
    QTest.keyClicks(QApplication.focusWidget(), "0.")  # the first number is still being taken
    settle(app, w)
    f = QApplication.focusWidget()
    assert f is spin("y") and f.lineEdit().text().startswith("0. "), "the panel was built again under the typing"
    QTest.keyClicks(f, "7")
    QTest.keyClick(f, Qt.Key.Key_Return)
    settle(app, w)
    assert w.engine.object_place(key)["location"][:2] == pytest.approx([1.5, 0.7])
    assert QApplication.focusWidget() is w.viewport, "Return leaves the field: the next key is a tool again"
    assert not w.find_edit.text()
    QTest.mouseClick(spin("z").lineEdit(), Qt.MouseButton.LeftButton)
    was = spin("z").value()
    QTest.keyClicks(QApplication.focusWidget(), "9")
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
    settle(app, w)
    assert w.engine.object_place(key)["location"][2] == pytest.approx(was, abs=1e-3)


def test_a_new_panel_is_drawn_whole_at_once(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    w._fill_props()  # no event loop in between: the app is busy
    assert w._lens_spins[(w.ops.current()[0], "location", "x")].isVisible() and w.params.height() > 300  # (Roughness is on the Material tab)


def test_a_click_in_adds_first_submenu_adds_the_shape(app, win):
    """The first item is lit without opening its submenu: Qt drops the clicks in a submenu opened that way."""
    from orrunfx.app.main_window import _light_first

    w = win
    w.add_menu.popup(w.mapToGlobal(w.rect().center()))
    app.processEvents()
    _light_first(w.add_menu)
    app.processEvents()
    assert w.add_menu.activeAction().text() == "Shape" and not w.add_shape_menu.isVisible()
    w.add_menu.hide()


def test_the_wheel_over_a_number_scrolls_and_never_edits():
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QScrollArea, QVBoxLayout, QWidget

    from orrunfx.app.widgets import WheelScrolls

    app = QApplication.instance() or QApplication([])
    area, page = QScrollArea(), QWidget()
    lay = QVBoxLayout(page)
    boxes = [QDoubleSpinBox() for _ in range(40)]
    for b in boxes:
        lay.addWidget(b)
    area.setWidget(page)
    area.resize(200, 200)
    area.show()
    f = WheelScrolls()
    app.installEventFilter(f)

    def wheel(mods):
        at = QPointF(5, 5)
        QApplication.sendEvent(boxes[0], QWheelEvent(at, boxes[0].mapToGlobal(at), QPoint(0, 0), QPoint(0, -120), Qt.MouseButton.NoButton, mods,
                                                     Qt.ScrollPhase.NoScrollPhase, False))

    try:
        wheel(Qt.KeyboardModifier.NoModifier)
        assert boxes[0].value() == 0.0 and area.verticalScrollBar().value() > 0
        boxes[0].setValue(50.0)
        wheel(Qt.KeyboardModifier.ControlModifier)
        assert boxes[0].value() != 50.0
    finally:
        app.removeEventFilter(f)
        area.close()


def test_numbers_typed_in_a_row_all_arrive(app, win):
    """X, Y and Z typed faster than the worker answers: each goes on the last one sent, and an undo starts afresh."""
    w = win
    w.add_shape("field_box")
    settle(app, w)
    key = w.ops.current()[0]
    base = w.engine.object_place(key)["base"]
    for what, values in (("location", (1.0, 2.0, 3.0)), ("size", (0.5, 0.6, 0.7))):
        fields = [w._lens_spins[next(k for k in w._lens_spins if k[1] == what and k[2] == a)] for a in "xyz"]
        for s, v in zip(fields, values, strict=True):  # nothing is processed in between
            s.setValue(v)
            s.editingFinished.emit()
        assert w.pending >= 3
        settle(app, w)
    assert w.engine.object_place(key)["location"] == pytest.approx([1.0, 2.0, 3.0])
    assert w.engine.get_node(base)["params"]["size"] == pytest.approx([0.5, 0.6, 0.7])
    w.undo()
    settle(app, w)
    put(app, w, next(k for k in w._lens_spins if k[1] == "size" and k[2] == "x"), 0.9)
    assert w.engine.get_node(base)["params"]["size"] == pytest.approx([0.9, 0.6, 1.0]), "Z went back with the undo"


def test_a_click_between_the_fields_keeps_the_pick(app, win):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    w = win
    w.add_shape("field_box")
    settle(app, w)
    key = w.ops.current()
    for at in (w._params_scroll.viewport(), w.stage.view_l, w.stage.main_l.leg):
        QTest.mouseClick(at, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(at.width() - 2, at.height() - 2))
        settle(app, w)
        assert w.ops.current() == key, at


def test_a_new_shapes_place_and_size_are_both_in_sight(app, win):
    """Size was at the bottom of the panel, under the look, the parent and the physics, and new shapes came in away from the
    middle (every table bot, 2026-12-24)."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QScrollArea

    w = win
    w.resize(1920, 1080)
    w.set_shading("wire")  # the panel is what is looked at
    for kind, _word, _art, _tip, params, up in w.SHAPES:
        w.add_shape(kind)
        settle(app, w)
        key = w.ops.current()[0]
        assert w.engine.object_place(key)["location"] == pytest.approx([0.0, 0.0, up]), kind
        app.processEvents()
        base = "field_box" if kind == "floor" else kind
        assert w.engine.get_node(key)["type"] == base
        for field in ((key, "location", "x"), *((o, k, a) for o, k, a in w._lens_spins if k in params)):
            s = w._lens_spins[field]
            box = s.parentWidget()
            while box is not None and not isinstance(box, QScrollArea):
                box = box.parentWidget()
            seen = box.viewport()
            assert seen.rect().contains(s.mapTo(seen, QPoint(0, 0))) and seen.rect().contains(s.mapTo(seen, s.rect().bottomRight())), (kind, field)
        w.send("new_scene")
        settle(app, w)


def test_wide_letters_do_not_push_the_fields_out_of_the_panel(app, win):
    """One long button made the whole panel wider than it shows, and every field's end was cut off (Windows without the app's
    fonts, 2026-12-25)."""
    import re

    w, was = win, win.styleSheet()
    try:
        w.setStyleSheet(re.sub(r"font-size: *(\d+)px", lambda m: f"font-size: {round(int(m[1]) * 1.8)}px", was))
        w.add_shape("field_box")
        settle(app, w)
        app.processEvents()
        assert w.params.width() == w._params_scroll.viewport().width()
        s = w._lens_spins[(w.ops.current()[0], "location", "x")]
        assert s.mapTo(w.params, s.rect().bottomRight()).x() < w.params.width()
    finally:
        w.setStyleSheet(was)
        w.send("new_scene")
        settle(app, w)


def test_tab_goes_down_the_size_of_a_box(app, win):
    """A bot, 2026-12-25: Tab after a new size lost the field, and the next keys went to the view."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = win
    w.activateWindow()
    w.add_shape("field_box")
    settle(app, w)
    node = w.selected_node
    size = [f for f in w._fields(w._params_scroll) if "size" in f.accessibleName().lower()][:3]
    assert len(size) == 3, [f.accessibleName() for f in w._fields(w._params_scroll)]
    QTest.mouseClick(size[0].lineEdit(), Qt.MouseButton.LeftButton)
    for n in ("0.4", "0.5", "1.2"):
        QTest.keyClicks(QApplication.focusWidget(), n)
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        settle(app, w)
        assert QApplication.focusWidget() is not w.viewport and w._params_scroll.isAncestorOf(QApplication.focusWidget())
    assert w.engine.scene.graph["nodes"][node]["params"]["size"] == pytest.approx([0.4, 0.5, 1.2])


def test_the_colour_picker_shows_its_numbers():
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QAbstractSpinBox

    from orrunfx.app.widgets import colour_dialog

    d = colour_dialog(QColor("#1f7acd"))
    boxes = d.findChildren(QAbstractSpinBox)
    assert len(boxes) >= 6 and all(b.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.NoButtons for b in boxes)
    d.deleteLater()
