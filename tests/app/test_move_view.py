# SPDX-License-Identifier: GPL-3.0-or-later
"""Move from Here to There by mouse: pick the place, the way with its three dots, and the sidebar's settings."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from orrunfx.app import move_view
from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, tries=400):
    calm = 0
    for _ in range(tries):
        app.processEvents()
        QTest.qWait(5)
        calm = calm + 1 if w.pending == 0 and w.geo_jobs.idle else 0
        if calm > 4:
            return
    raise AssertionError("the window never came to rest")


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


def middle(w, key, frame):
    return np.array(w.engine.object_middle(key, frame))


def travel(app, w, keys="x3"):
    assert w.ops.start("move", travel=True)
    for c in keys:
        QTest.keyClicks(w.viewport, c)
    QTest.keyClick(w.viewport, Qt.Key_Return)
    settle(app, w)


def test_pick_a_place_and_it_goes_there(app, w):
    w.add_shape("field_box")
    settle(app, w)
    k, _ = w.ops.current()
    w.slider.setValue(10)
    settle(app, w)
    at = middle(w, k, 0)
    travel(app, w)
    fps = w.engine.scene.settings.fps
    assert w.ops.current() == (k, True), "the same object, still picked"
    assert np.allclose(middle(w, k, 10), at, atol=1e-3) and np.allclose(middle(w, k, 10 + 2 * fps), at + [3, 0, 0], atol=1e-3)
    # its way is in the view: three handles, one with arrows, and the way through all of them
    gs = w.viewport.handles
    assert sorted(g.name for g in gs) == ["bend", "end", "start"] and sum(g.picked for g in gs) == 1
    cam, h = w.viewport.camera, w.viewport.height()
    line = next(s for g in gs for s in g.shapes(cam, h) if len(s.lines) and not s.part)
    assert np.allclose(line.lines[0], at, atol=1e-3) and np.allclose(line.lines[-1], at + [3, 0, 0], atol=1e-3)
    # drag the end's dot: the way follows while it moves, and one undo step takes it back
    end = next(g for g in gs if g.name == "end")
    n = len(w.engine.get_history()["undo"])
    w._on_handle(end, "center", {"by": [0.0, 2.0, 0.0]}, False)
    assert np.allclose(next(g for g in gs if g.name == "start").p["end"], at + [3, 2, 0], atol=1e-3)
    w._on_handle(end, "center", {"by": [0.0, 2.0, 0.0]}, True)
    settle(app, w)
    assert np.allclose(middle(w, k, 1000), at + [3, 2, 0], atol=1e-3) and len(w.engine.get_history()["undo"]) == n + 1
    # another place for one that moves already: only where it goes changes
    node = move_view.carrier(w, k)
    w.slider.setValue(10 + int(2 * fps))
    settle(app, w)
    travel(app, w, "z1")
    assert move_view.carrier(w, k) == node and np.allclose(middle(w, k, 1000), at + [3, 2, 1], atol=1e-3)
    assert np.allclose(middle(w, k, 0), at, atol=1e-3)


def test_a_new_place_for_something_that_bobs_is_not_raised_by_the_bob(app, w):
    w.add_shape("field_box")
    settle(app, w)
    k, _ = w.ops.current()
    w.engine.animate_move(k, by=[2, 0, 0], seconds=2, bob=1.0, bob_seconds=4)
    fps = w.engine.scene.settings.fps
    settle(app, w)
    end = w.engine.get_node(w.ops.end(k))["params"]["end"]
    w.slider.setValue(int(fps))  # the top of its bob
    settle(app, w)
    x = middle(w, k, fps)[0]
    travel(app, w)
    new = w.engine.get_node(w.ops.end(k))["params"]["end"]
    assert np.allclose(new, [x + 3, end[1], end[2]], atol=1e-3)


def test_the_sidebar_has_its_settings_and_takes_it_away(app, w):
    w.add_shape("field_sphere")
    settle(app, w)
    k, _ = w.ops.current()
    b = w.params_dock.findChild(QPushButton, "moveStart") or w.findChild(QPushButton, "moveStart")
    assert b is not None and b.toolTip()
    b.click()
    assert w.ops.moving and w.ops.travel
    QTest.keyClick(w.viewport, Qt.Key_Escape)
    assert not w.ops.moving and move_view.carrier(w, k) is None
    travel(app, w)
    node = move_view.carrier(w, k)
    s = next(v for key, v in w._lens_spins.items() if key[0].endswith(node) and key[1] == "seconds")
    s.setValue(5.0)
    s.editingFinished.emit()
    settle(app, w)
    assert w.engine.get_node(node)["params"]["seconds"] == 5.0
    w.findChild(QPushButton, "moveRemove").click()
    settle(app, w)
    assert move_view.carrier(w, k) is None and w.ops.current() == (k, True)


def test_a_simulated_box_says_why_not(app, w):
    w.add_object("rigid_box")
    settle(app, w)
    assert not w.ops.start("move", travel=True)
    assert "simulated" in w.notice_label.text()
