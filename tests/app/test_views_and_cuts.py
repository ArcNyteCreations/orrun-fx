# SPDX-License-Identifier: GPL-3.0-or-later
"""The axis ball and the plain views always show the scene, and Object > Cut Hole With cuts (bots, 2026-12-23)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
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


def test_every_end_of_the_axis_ball_turns_the_view(app, win):
    ball = next(
        b for b in win.viewport.findChildren(object) if hasattr(b, "ends"))  # fmt: skip
    seen = set()
    for name, sign in [(n, s) for n, s, *_ in ball.ends()]:
        win.set_view("persp")
        app.processEvents()
        ball.repaint()
        q = next(e[3] for e in ball.ends() if e[:2] == (name, sign))
        if ball.at(q) != (name, sign):  # another end is in front of it
            continue
        QTest.mouseClick(ball, Qt.LeftButton, pos=QPoint(round(q.x()), round(q.y())))
        seen.add(win._view_word())
    assert "Perspective" not in seen and len(seen) >= 4, seen


def test_the_floor_never_hides_the_scene_from_under_it(win):
    v = win.viewport
    win.send("set_render_settings", floor=True)
    settle(QApplication.instance(), win)
    v.camera.target[2] = 1.0
    v.set_view("front")
    assert v.shows_floor() and not v.floor_seen()  # edge on
    v.toggle_ortho()
    assert v.floor_seen()
    v.camera.target[2] = -0.2  # framed above an open panel: the eye is under the floor
    assert v.shows_floor() and not v.floor_seen()


def test_cut_hole_with_lists_the_other_shapes_and_cuts(app, win):
    w = win
    w.cut_menu.aboutToShow.emit()
    assert [a.isEnabled() for a in w.cut_menu.actions()] == [False]  # says what to do first
    w.add_shape("field_cylinder")
    settle(app, w)
    tool = w.ops.current()[0]
    w.add_shape("field_box")
    settle(app, w)
    box = w.ops.current()[0]
    w.cut_menu.aboutToShow.emit()
    rows = w.cut_menu.actions()
    assert [a.text() for a in rows] == [w.ops.label(tool)]
    rows[0].trigger()
    settle(app, w)
    got = {o["id"]: o for o in w.engine.list_objects()["objects"]}
    assert got[tool]["inside"] == box and w.ops.current()[0] == box
    assert w.engine.scene.graph["nodes"][got[box]["node"]]["params"]["mode"] == "subtract"


def test_a_number_past_the_limit_becomes_the_limit(app):
    from orrunfx.app.main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setRange(0.0, 50.0)
    s.setDecimals(3)
    s.setSuffix(" m")
    s.show()
    for typed, want in (("230", 50.0), ("23", 23.0), ("-4", 0.0), ("7.25", 7.25)):
        s.setFocus()
        s.selectAll()
        QTest.keyClicks(s, typed)
        s.interpretText()
        assert s.value() == want, typed
