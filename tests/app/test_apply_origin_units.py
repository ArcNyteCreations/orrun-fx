# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""Object > Apply, Set Origin and Snap, Add > Armature, and Scene > Units, as they are clicked and typed."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QComboBox, QMenu  # noqa: E402
from test_object_ops import add, app, settle, w  # noqa: E402,F401 - fixtures

from orrunfx import lengths  # noqa: E402
from orrunfx.app.main_window import ScrubSpinBox, show_lengths_in  # noqa: E402


def click(fill, word):
    m = QMenu()
    fill(m)
    next(a for a in m.actions() if a.text().replace("&&", "&") == word).trigger()


def words(fill):
    m = QMenu()
    fill(m)
    return [a.text().replace("&&", "&") for a in m.actions() if a.text()]


def field(w, name):
    return next(s for s in w.params.findChildren(ScrubSpinBox) if s.accessibleName() == name)


def test_apply_origin_and_snap_from_the_menus(app, w):
    a, b = add(app, w, "field_box"), add(app, w, "field_sphere")
    w.engine.place_object(a, location=[1.23, 0.0, 0.5], rotation=[0.0, 0.0, 30.0], scale=2.0)
    w._refresh_scene()
    w.ops.set_picked([a])
    settle(app, w)
    assert words(w.ops.fill_apply) == ["Location", "Rotation", "Scale", "All Transforms", "Rotation & Scale"]
    click(w.ops.fill_apply, "Rotation & Scale")
    settle(app, w)
    p = w.engine.object_place(a)
    np.testing.assert_allclose([*p["rotation"], *p["scale"], p["location"][0]], [0, 0, 0, 1, 1, 1, 1.23], atol=1e-7)
    click(w.ops.fill_origin, "Origin to World Origin")
    settle(app, w)
    np.testing.assert_allclose(w.engine.object_place(a)["location"], [0, 0, 0], atol=1e-7)
    w.ops.set_picked([b, a])
    settle(app, w)
    w.engine.place_object(a, location=[3.04, 0.0, 0.0])
    click(w.ops.fill_snap, "Selection to Active")
    settle(app, w)
    np.testing.assert_allclose(w.engine.object_place(b)["location"], w.engine.object_place(a)["location"], atol=1e-7)
    for key, mod in ((Qt.Key_A, Qt.ControlModifier), (Qt.Key_S, Qt.ShiftModifier)):
        QTest.keyClick(w.viewport, key, mod)
        assert w.ops._menu.isVisible() and w.ops._menu.actions()
        w.ops._menu.close()


def test_add_armature_puts_a_bone_in_the_shape(app, w):
    w.ops.set_picked([])
    w.act_add_armature.trigger()
    settle(app, w)
    assert "select one" in w.notice_label.text() and w.edit_mode.mode == "object"
    a = add(app, w, "field_box")
    w.ops.set_picked([a])
    w.act_add_armature.trigger()
    settle(app, w)
    settle(app, w)
    assert w.edit_mode.mode == "rig" and len(w.rig_mode.bones()) == 1
    w.edit_mode.set_mode("object")


def test_units_change_what_is_shown_and_typed_and_nothing_else(app, w):
    a = add(app, w, "field_box")
    w.send("place_object", object=a, location=[0.5, 0.0, 0.25])
    settle(app, w)
    sim = w.engine.sim
    try:
        w.send("set_settings", length_unit="cm")
        settle(app, w)
        assert w.engine.sim is sim
        x = field(w, "location X")
        assert x.text() == "50.00 cm" and x.value() == 0.5
        for typed, metres in (("12", 0.12), ("1 in", 0.0254), ("2m", 2.0)):
            x = field(w, "location X")
            x.setFocus()
            x.selectAll()
            QTest.keyClicks(x.lineEdit(), typed)
            QTest.keyClick(x, Qt.Key_Return)
            settle(app, w)
            assert w.engine.object_place(a)["location"][0] == pytest.approx(metres, abs=1e-7)
        w.send("place_object", object=a, location=[1.0 / 3.0, 0.0, 0.25])
        settle(app, w)
        w.send("set_settings", length_unit="in")
        settle(app, w)
        x = field(w, "location X")
        was = x.value()
        x.interpretText()  # looked at, not changed
        assert x.text() == "13.123 in" and x.value() == was
        assert lengths.words(0.0254) == "1.00 in" and lengths.parse("2") == pytest.approx(0.0508)
        x.setValue(100.0)
        assert "," not in x.text() and x.valueFromText("1,23.00 in") == x.value()  # what it can't read changes nothing
        sizes = []
        x.valueChanged.connect(sizes.append)
        x.setValue(0.0254)
        sizes.clear()
        show_lengths_in("m")
        assert not sizes and x.value() == pytest.approx(0.0254) and x.text() == "0.0254 m"
        show_lengths_in("in")
        w.ops.set_picked([])
        w.show_props("scene")
        settle(app, w)
        box = next(c for c in w.findChildren(QComboBox) if c.accessibleName() == "Unit System")
        assert box.currentText() == "Imperial"
        box.setCurrentIndex(box.findText("Metric"))
        box.activated.emit(box.currentIndex())
        settle(app, w)
        assert w.engine.scene.settings.length_unit == "m" and lengths.shown() == "m"
    finally:
        lengths.use("m")


def test_the_frame_range_belongs_to_the_scene(app, w, tmp_path):
    w.in_spin.setValue(1)
    w.out_spin.setValue(60)
    w._on_range_typed()
    settle(app, w)
    s = w.engine.scene.settings
    assert (s.frame_start, s.frame_end) == (1, 60)
    path = str(tmp_path / "shot.orrun")
    w.engine.save_scene(path)
    w.new_scene()
    settle(app, w)
    w.set_play_range(0, 240)
    w.open_path(path)
    settle(app, w)
    assert (w.slider.range_in, w.slider.range_out, w.out_spin.value()) == (1, 60, 60)
    with pytest.raises(Exception, match="last frame comes after"):
        w.engine.set_settings(frame_start=80, frame_end=60)


def test_the_camera_frame_follows_the_render_page(app, w):
    w.send("create_camera", name="Shot", shot="plain")
    settle(app, w)
    w.show_render()
    w.render_panel._send(width=320, height=180)
    assert {c.size for c in w.viewport.shot_cameras} == {(320, 180)}


def test_dimensions_count_an_applied_scale(app, w):
    from orrunfx.app.transform_panel import _dimensions

    key = add(app, w, "field_box")
    w.engine.transform_object(key, turn=[0, 0, 30])
    w.engine.transform_object(key, scale=1.5)
    w.engine.apply_transforms([key], "scale")
    at = w.engine.object_place(key, 0.0)
    assert np.allclose(_dimensions(w, key, at), [1.5, 1.5, 1.5], atol=1e-3)
