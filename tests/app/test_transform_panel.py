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
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(2.0, abs=0.05), "it turned and grew about its own centre"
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
