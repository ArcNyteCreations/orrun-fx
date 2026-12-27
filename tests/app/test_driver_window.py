# SPDX-License-Identifier: GPL-3.0-or-later
"""The window for skin shapes and drivers (docs/POSING.md, "Shapes and drivers"), by click."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QPushButton, QSlider

from test_pose_page import app, find, package, w  # noqa: F401 - fixtures
from orrunfx_testing import wait_until


@pytest.fixture
def h(w, app):  # noqa: F811
    find(w, QPushButton, "drivers").click()
    app.processEvents()
    assert w.driver_window.isVisible() and w.driver_window.c is not None
    yield w.driver_window
    w.driver_window.close()


def settle(win):
    wait_until(lambda: not win.busy, 60, pump=QApplication.processEvents)
    QApplication.processEvents()


def got(h, kind, name):
    b = h.scroller.findChild(kind, name)
    assert b is not None, (name, [x.objectName() for x in h.scroller.findChildren(kind)])
    return b


def press(h, name, kind=QPushButton):
    b = got(h, kind, name)
    assert b.isEnabled(), name
    b.click()
    settle(h.win)


def choose(h, name, data):
    b = got(h, QComboBox, name)
    i = b.findData(data)
    assert i >= 0, (name, data)
    b.setCurrentIndex(i)
    b.activated.emit(i)
    settle(h.win)


def type_in(h, name, v):
    b = got(h, QDoubleSpinBox, name)
    b.setFocus()
    b.selectAll()
    QTest.keyClicks(b, str(v))
    QTest.keyClick(b, Qt.Key.Key_Return)
    settle(h.win)


def test_a_swell_that_an_elbow_shows(h, app):  # noqa: F811
    e, name = h.win.engine, h.name
    choose(h, "bump_joint", "l_uparm")
    choose(h, "bump_side", "front")
    got(h, QLineEdit, "bump_name").setText("Biceps")
    got(h, QLineEdit, "bump_name").editingFinished.emit()
    press(h, "bump_add")
    assert list(e.skin_shapes(name)["shapes"]) == ["Biceps"]
    got(h, QSlider, "shape_Biceps").setValue(60)
    settle(h.win)
    assert e.skin_shapes(name)["shapes"]["Biceps"]["value"] == pytest.approx(0.6)

    press(h, "driver_add")
    d = e.list_drivers(name)["drivers"][0]
    assert d["to"] == "shape:Biceps" and d["reads"][0]["kind"] == "turn" and not got(h, QSlider, "shape_Biceps").isEnabled()
    choose(h, "driver1_read0_joint", "l_lowarm")
    e.pose_joint(name, "l_lowarm", {"flexion": 80.0}, frame=0)
    h.reload()
    press(h, "driver1_here1")  # 1 at the elbow as it is now
    d = e.list_drivers(name)["drivers"][0]
    assert d["map"][1][0] == pytest.approx(80, abs=0.01) and d["gives"] == pytest.approx(1, abs=1e-3)
    type_in(h, "driver1_is1", 0.5)
    assert e.list_drivers(name)["drivers"][0]["gives"] == pytest.approx(0.5, abs=1e-3) and "0.5" in h.says["driver1"].text()

    press(h, "driver1_on", QCheckBox)
    assert e.list_drivers(name)["drivers"][0]["mute"] and h.says["driver1"].text() == "Off"
    press(h, "driver1_remove")
    assert e.list_drivers(name)["drivers"] == [] and got(h, QSlider, "shape_Biceps").isEnabled()
    press(h, "shape_remove_Biceps")
    assert e.skin_shapes(name)["shapes"] == {}


def test_every_kind_of_thing_can_be_read_and_moved(h):
    e, name = h.win.engine, h.name
    press(h, "driver_add")
    for kind in ("distance", "angle", "place", "channel", "frame", "turn"):
        choose(h, "driver1_read0_kind", kind)
        assert e.list_drivers(name)["drivers"][0]["reads"][0]["kind"] == kind and not e.list_drivers(name)["drivers"][0]["problem"]
    moves = got(h, QComboBox, "driver1_moves")
    for kind in [moves.itemData(i) for i in range(moves.count())]:
        choose(h, "driver1_moves", kind)
        d = e.list_drivers(name)["drivers"][0]
        assert d["to"].startswith(kind + ":") and not d["problem"], d


def test_several_things_and_a_formula(h):
    e, name = h.win.engine, h.name
    press(h, "driver_add")
    press(h, "driver1_more")
    press(h, "driver1_also")
    choose(h, "driver1_how", "expression")
    d = e.list_drivers(name)["drivers"][0]
    assert d["expression"] == "a + b" and len(d["reads"]) == 2
    text = got(h, QLineEdit, "driver1_expression")
    text.setText("max(a, b) / 2")
    text.editingFinished.emit()
    settle(h.win)
    assert e.list_drivers(name)["drivers"][0]["expression"] == "max(a, b) / 2"
    choose(h, "driver1_mix", "add")
    press(h, "driver1_point")
    d = e.list_drivers(name)["drivers"][0]
    assert d["mix"] == "add" and len(d["map"]) == 3
    press(h, "driver1_point2_off")
    assert len(e.list_drivers(name)["drivers"][0]["map"]) == 2


def test_a_body_goes_out_and_comes_back_as_a_shape(h, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog

    f = tmp_path / "body.obj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(f), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(f), ""))
    press(h, "shape_save_body")
    rows = f.read_text().splitlines()
    x, y, z = map(float, rows[100].split()[1:])
    rows[100] = f"v {x} {y} {z + 0.02}"
    f.write_text("\n".join(rows))
    press(h, "shape_from_file")
    got_ = h.win.engine.skin_shapes(h.name)["shapes"]["body"]
    assert got_["points"] == 1 and got_["most"] == pytest.approx(0.02, abs=1e-4)


def test_the_controls_sit_on_a_joint_that_is_driven(h):
    win, name = h.win, h.name
    win.rig.set_on(True)
    win._refresh_handles()
    was = win.rig.positions["r_wrist"].copy()
    win.engine.add_driver(name, "turn:r_lowarm.flexion", [{"kind": "turn", "joint": "l_lowarm", "dof": "flexion"}], map=[[0, 90], [90, 90]])
    win._refresh_handles()
    assert win.rig.positions and ((win.rig.positions["r_wrist"] - was) ** 2).sum() ** 0.5 > 0.1
