# SPDX-License-Identifier: GPL-3.0-or-later
"""The window that makes anything posable (docs/POSING.md, "Creatures of your own"), by click and by dragging a joint."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QPushButton

from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    t, z = np.linspace(0, 2 * np.pi, 16, endpoint=False), np.linspace(0, 1.5, 40)
    p = [(0.12 * np.cos(a) * (1.1 - h / 1.6), 0.12 * np.sin(a) * (1.1 - h / 1.6), h) for h in z for a in t] + [(0, 0, 0), (0, 0, 1.5)]
    f = [(i * 16 + j, i * 16 + (j + 1) % 16, i * 16 + 16 + (j + 1) % 16, i * 16 + 16 + j) for i in range(39) for j in range(16)]
    f += [((j + 1) % 16, j, 640) for j in range(16)] + [(624 + j, 624 + (j + 1) % 16, 641) for j in range(16)]
    (tmp_path / "arm.obj").write_text("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in p) + "".join("f " + " ".join(str(k + 1) for k in x) + "\n" for x in f))
    e = Engine()
    e.new_scene()
    w = MainWindow(engine=e, end_frame=24)
    w.autocook_btn.setChecked(False)
    w.resize(1300, 850)
    w.show()
    w.show_creature()
    w.creature_window.choose(str(tmp_path / "arm.obj"))
    yield w
    w.creature_window.close()
    w.cancel_cook()
    w.close()


def settle(w):
    wait_until(lambda: not (w.busy or w._windows_timer.isActive()), 90, pump=QApplication.processEvents)
    QApplication.processEvents()


def got(w, kind, name):
    b = w.creature_window.scroller.findChild(kind, name)
    assert b is not None, name
    return b


def press(w, name):
    b = got(w, QPushButton, name)
    assert b.isEnabled(), name
    b.click()
    settle(w)


def choose(w, name, data):
    b = got(w, QComboBox, name)
    i = b.findData(data)
    assert i >= 0, (name, data)
    b.setCurrentIndex(i)
    b.activated.emit(i)
    settle(w)


def make(w):
    choose(w, "creature_kind", "tentacle")
    got(w, QCheckBox, "creature_muscles").click()
    press(w, "creature_make")
    assert w.creature_window.name == "arm" and w.selected == "arm", w.status_left.text()


def test_a_mesh_becomes_posable_and_a_joint_is_dragged(w):
    make(w)
    page = w.creature_window
    assert not got(w, QPushButton, "creature_fit").isEnabled()
    press(w, "creature_move")
    assert page.moving and "arm" in w.viewport.live_characters
    c = w.viewport.camera
    c.target, c.distance, c.yaw, c.pitch = np.array([0.0, 0.0, 0.75]), 3.0, 0.0, 0.0
    w._refresh_handles()
    giz = w.viewport.handles[0]
    dot = next(s for s in giz.shapes(c, w.viewport.height()) if s.part == "tentacle05").dots[0]
    x, y = np.asarray(c.project(np.array([dot]), w.viewport.width(), w.viewport.height())[0]).reshape(-1)[:2]
    at = QPoint(round(x), round(y))
    was = page._local("tentacle05")
    QTest.mousePress(w.viewport, Qt.LeftButton, pos=at)
    QTest.mouseMove(w.viewport, at + QPoint(0, -10))
    QTest.mouseMove(w.viewport, at + QPoint(0, -25))
    QTest.mouseRelease(w.viewport, Qt.LeftButton, pos=at + QPoint(0, -25))
    settle(w)
    now = page._local("tentacle05")
    assert now[2] > was[2] + 0.02 and now[0] == pytest.approx(0, abs=1e-9) and page.joint == "tentacle05"
    assert page.moving and got(w, QPushButton, "creature_fit").isEnabled()
    press(w, "creature_fit")
    assert not page.made["moved"] and page._local("tentacle05") == pytest.approx(now, abs=1e-4)
    press(w, "creature_pose")
    assert w.rig.on and not page.moving and w.rig.name == "arm"
    wait_until(lambda: "arm" in w.viewport.live_characters, 30, pump=QApplication.processEvents)
    assert "look" in w.viewport.live_characters["arm"]


def test_typing_a_place_and_starting_over(w):
    make(w)
    choose(w, "creature_joint", "tentacle03")
    b = got(w, QDoubleSpinBox, "creature_z")
    b.setFocus()
    b.selectAll()
    QTest.keyClicks(b, "0.4")
    QTest.keyClick(b, Qt.Key.Key_Return)
    settle(w)
    assert w.creature_window._local("tentacle03")[2] == pytest.approx(0.4)
    w.send("undo")
    settle(w)
    assert w.creature_window._local("tentacle03")[2] != pytest.approx(0.4)
    choose(w, "creature_other", "tail")
    press(w, "creature_again")
    assert w.creature_window.made["template"] == "tail"


def test_a_rigged_file_plays_from_the_window(w, tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "character"))
    from test_make_posable import rigged

    rigged(tmp_path / "worm.glb")
    w.creature_window.choose(str(tmp_path / "worm.glb"))
    assert w.creature_window.skeleton == "own"  # a file like this mostly has bones: offered first
    press(w, "creature_make")
    assert w.creature_window.name == "worm" and w.creature_window.motions
    n = len(w.engine._find("worm").keys)
    w.slider.setValue(12)
    press(w, "creature_play")
    assert len(w.engine._find("worm").keys) > n


def test_nothing_is_offered_before_a_file_is_picked(w):
    w.creature_window.file = ""
    w.creature_window.reload()
    assert not got(w, QPushButton, "creature_make").isEnabled()


def test_a_creatures_bones_follow_each_other_from_the_panel(w):
    """It has no head or wrist to start from, as a person has."""
    make(w)
    press(w, "creature_pose")
    w.rig.pick("tentacle05")
    w.engine.add_bone_constraint("arm", "tentacle05", "copy_rotation")
    w.pose_page.reload()
    box = w.pose_page.findChild(QComboBox, "bone_copy_rotation_target")
    i = box.findText("This body")
    box.setCurrentIndex(i)
    box.activated.emit(i)
    settle(w)
    names = w.rig.lim.sk.joints
    on = w.engine._find("arm").rig["constraints"]["tentacle05"][0]
    assert on["bone"] in names and on["bone"] != "tentacle05"
    w.rig.pick(None)
    w.show_drivers("arm")
    page = w.driver_window
    page.add()
    settle(w)
    d = w.engine.list_drivers("arm")["drivers"][0]
    assert d["reads"][0]["joint"] in names and not d["problem"]


def test_picking_another_mesh_in_the_window_keeps_the_app_alive(w):
    """The list that was clicked is still there while the page it stands on is made again (it used to close the app)."""
    from PySide6.QtCore import QCoreApplication, QEvent

    key = w.engine.add_shape("field_box")["id"]
    w.creature_window.reload()
    for source in (f"node:{key}", "file", f"node:{key}"):
        was = got(w, QComboBox, "creature_source")
        choose(w, "creature_source", source if source != "file" else was.itemData(was.count() - 1))
        assert was.count()  # not deleted under the click
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert w.creature_window.source == f"node:{key}"
