# SPDX-License-Identifier: GPL-3.0-or-later
"""Fields in Properties: back to the default, copy and paste, the changed mark, presets of one's own, and the step
ladder (docs/plans/everyday-interface.md, B1 to B4)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QToolButton

from orrunfx.app import ladder as L
from orrunfx.app.main_window import MainWindow, ScrubSpinBox
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "assets"))
    w = MainWindow(end_frame=20)
    w.resize(1500, 900)
    w.show()
    w.add_shape("field_box")
    settle(app, w)
    yield w
    w.close()


def settle(app, w):
    wait_until(lambda: not w.busy and w.pending == 0, 60, pump=app.processEvents, step=0.01)
    for _ in range(3):
        app.processEvents()


def field(w, key, axis=None):
    """The number field of setting ``key``, its row's name and its base node."""
    spin = next(s for (_o, k, a), s in w._lens_spins.items() if (k, a) == (key, axis) and s in w.setting_fields.fields)
    f = w.setting_fields.fields[spin]
    label = next(x for x, g in w.setting_fields.fields.items() if g is f and x is not spin)
    return spin, label


def params(w):
    key = w.ops.current()[0]
    return w.engine.get_node(w.engine.object_place(key)["base"])["params"]


def words(menu):
    return [a.text().split("\t")[0] for a in menu.actions() if a.text()]


def pick(menu, word):
    next(a for a in menu.actions() if a.text().split("\t")[0] == word).trigger()


def key(app, k, text="", mods=Qt.KeyboardModifier.NoModifier):
    app.sendEvent(app.activeWindow() or app.topLevelWidgets()[0], QKeyEvent(QEvent.Type.KeyPress, k, mods, text))


def test_one_number_or_the_whole_setting_goes_back(app, win):
    w = win
    for a, v in (("x", 2.0), ("y", 3.0)):
        s, label = field(w, "size", a)
        assert not label.property("changed") or a == "y"
        s.setValue(v)
        s.editingFinished.emit()
        settle(app, w)
    s, label = field(w, "size", "x")
    assert label.property("changed") and params(w)["size"] == pytest.approx([2.0, 3.0, 1.0])
    at = QPoint(0, label.height() // 2)
    assert label.grab().toImage().pixelColor(at).lightness() > 200, "the white bar is drawn, not only set"
    m = w.setting_fields.menu(s)
    assert words(m)[:4] == ["Reset All to Default Values", "Reset Single to Default Value", "Copy", "Paste"]
    pick(m, "Reset Single to Default Value")
    settle(app, w)
    assert params(w)["size"] == pytest.approx([1.0, 3.0, 1.0])
    s, _ = field(w, "size", "x")
    pick(w.setting_fields.menu(s), "Reset All to Default Values")
    settle(app, w)
    assert params(w)["size"] == pytest.approx([1.0] * 3) and not field(w, "size", "x")[1].property("changed")
    w.undo()
    settle(app, w)
    assert params(w)["size"] == pytest.approx([1.0, 3.0, 1.0]), "one undo step brings it back"


def test_the_keys_work_on_the_field_under_the_mouse(app, win):
    w, sf = win, win.setting_fields
    s, _ = field(w, "corner_radius")
    start = s.value()
    s.setValue(start + 0.1)
    s.editingFinished.emit()
    settle(app, w)
    s, _ = field(w, "corner_radius")
    w.viewport.setFocus()
    app.sendEvent(s, QEvent(QEvent.Type.Enter))
    key(app, Qt.Key.Key_C, "c", Qt.KeyboardModifier.ControlModifier)
    assert float(app.clipboard().text()) == pytest.approx(start + 0.1)
    key(app, Qt.Key.Key_Backspace)
    settle(app, w)
    assert params(w)["corner_radius"] == pytest.approx(start)
    s, _ = field(w, "corner_radius")
    app.sendEvent(s, QEvent(QEvent.Type.Enter))
    key(app, Qt.Key.Key_V, "v", Qt.KeyboardModifier.ControlModifier)
    settle(app, w)
    assert params(w)["corner_radius"] == pytest.approx(start + 0.1)
    s, _ = field(w, "corner_radius")
    app.clipboard().setText("a word")
    sf.paste(sf.fields[s])
    settle(app, w)
    assert params(w)["corner_radius"] == pytest.approx(start + 0.1), "text is not a number"
    app.sendEvent(s, QEvent(QEvent.Type.Enter))
    app.sendEvent(s, QEvent(QEvent.Type.Leave))
    assert sf.over is None


def test_a_place_and_a_material_go_back_too(app, win):
    w = win
    obj = w.ops.current()[0]
    s = w._lens_spins[(obj, "scale", None)] if (obj, "scale", None) in w._lens_spins else w._lens_spins[(obj, "scale", "x")]
    s.setValue(2.0)
    s.editingFinished.emit()
    settle(app, w)
    assert w.engine.object_place(obj)["scale"][0] == pytest.approx(2.0)
    s = next(v for k, v in w._lens_spins.items() if k[:2] == (obj, "scale"))
    pick(w.setting_fields.menu(s), "Reset to Default Value")
    settle(app, w)
    assert w.engine.object_place(obj)["scale"][0] == pytest.approx(1.0)


def test_presets_of_ones_own(app, win):
    w, sf = win, win.setting_fields
    s, _ = field(w, "corner_radius")
    s.setValue(0.2)
    s.editingFinished.emit()
    settle(app, w)
    buttons = [b for b in w.params.findChildren(QToolButton, "settingPresets") if b.isVisibleTo(w.params)]
    assert len(buttons) == 1, "one for the whole object"
    m = buttons[0].menu()
    m.aboutToShow.emit()
    assert words(m) == ["Save Preset…", "Reset All to Default Values"]
    base = w.engine.object_place(w.ops.current()[0])["base"]
    assert sf.save_preset(base, "field_box", "Soft & round")
    pick(m, "Reset All to Default Values")
    settle(app, w)
    assert params(w)["corner_radius"] != pytest.approx(0.2)
    m = w.params.findChild(QToolButton, "settingPresets").menu()
    m.aboutToShow.emit()
    pick(m, "Soft && round")
    settle(app, w)
    assert params(w)["corner_radius"] == pytest.approx(0.2)


def test_my_evening_light(app, win):
    w = win
    p = w.lighting_panel
    w.send("set_lighting", exposure=1.5)
    settle(app, w)
    p.save_preset("My evening light")
    assert p.preset_group.currentText() == "My Presets"
    w.send("set_lighting", exposure=0.0)
    settle(app, w)
    from PySide6.QtWidgets import QPushButton

    b = next(b for b in p.findChildren(QPushButton, "myLightPreset") if b.text() == "My evening light")
    b.click()
    settle(app, w)
    assert w.engine.get_lighting()["exposure"] == pytest.approx(1.5)


# -- the ladder ------------------------------------------------------------------------------------------------------
def test_the_steps_fit_the_field():
    assert L.steps_for(2, 1000.0) == [100.0, 10.0, 1.0, 0.1, 0.01]
    assert L.steps_for(0, 20.0) == [10.0, 1.0]
    assert L.steps_for(2, 1.0) == [1.0, 0.1, 0.01]


def mouse(app, w, kind, at, down=True):
    g = w.mapToGlobal(QPoint(5, 5)) + at
    b = Qt.MouseButton.LeftButton
    app.sendEvent(w, QMouseEvent(kind, QPointF(5, 5) + QPointF(at), QPointF(g), Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else b,
                                 b if down else Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))  # fmt: skip


@pytest.fixture
def spin(app):
    s = ScrubSpinBox()
    s.setRange(-1000.0, 1000.0)
    s.setDecimals(2)
    s.setSingleStep(0.1)
    s.setValue(5.0)
    s.resize(120, 32)
    s.move(300, 300)
    s.show()
    yield s
    s.close()


def test_hold_pick_a_step_and_drag(app, spin):
    sent = []
    spin.editingFinished.connect(lambda: sent.append(spin.value()))
    e = spin.lineEdit()
    mouse(app, e, QEvent.Type.MouseButtonPress, QPoint(0, 0))
    wait_until(lambda: spin.ladder.on, 5, pump=app.processEvents, step=0.01)
    box = spin.ladder.ladder
    assert box.steps[box.pick] == pytest.approx(0.1), "it opens on the field's own step"
    up = QPoint(0, -L.ROW)
    mouse(app, e, QEvent.Type.MouseMove, up)
    assert box.steps[box.pick] == pytest.approx(1.0) and spin.value() == 5.0
    out = box.x() + box.width() - (e.mapToGlobal(QPoint(5, 5)).x())
    mouse(app, e, QEvent.Type.MouseMove, up + QPoint(out + 3 * L.PX_A_STEP + 2, 0))
    assert spin.value() == pytest.approx(8.0) and not sent
    mouse(app, e, QEvent.Type.MouseButtonRelease, up + QPoint(out + 3 * L.PX_A_STEP + 2, 0), down=False)
    assert sent == [pytest.approx(8.0)] and not spin.ladder.on


def test_a_drag_at_once_and_a_click_stay_as_they_were(app, spin):
    e = spin.lineEdit()
    mouse(app, e, QEvent.Type.MouseButtonPress, QPoint(0, 0))
    mouse(app, e, QEvent.Type.MouseMove, QPoint(20, 0))
    assert spin.value() == pytest.approx(5.5) and not spin.ladder._timer.isActive()
    mouse(app, e, QEvent.Type.MouseButtonRelease, QPoint(20, 0), down=False)
    mouse(app, e, QEvent.Type.MouseButtonPress, QPoint(0, 0))
    mouse(app, e, QEvent.Type.MouseButtonRelease, QPoint(0, 0), down=False)
    assert not spin.ladder._timer.isActive() and spin.value() == pytest.approx(5.5)


def test_escape_puts_the_number_back(app, spin):
    e = spin.lineEdit()
    mouse(app, e, QEvent.Type.MouseButtonPress, QPoint(0, 0))
    wait_until(lambda: spin.ladder.on, 5, pump=app.processEvents, step=0.01)
    mouse(app, e, QEvent.Type.MouseMove, QPoint(200, 0))
    assert spin.value() != 5.0
    app.sendEvent(spin, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert spin.value() == pytest.approx(5.0) and not spin.ladder.on
