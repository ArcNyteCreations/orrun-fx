# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Match Points in the real window: clicks, drags, undo, save and load, check and move (docs/plans/match-points.md)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
import orrunfx_match_bodies as B  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.character.match import points as PT  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("bodies")
    return (B.write(d / "keep.obj", *B.torso(0.008, **B.KEEP)), B.write(d / "take.obj", *B.torso(0.006, **B.TAKE)))


def until(app, ok, seconds=240.0):  # CI runs this without the compiled core, beside three other workers
    wait_until(ok, seconds, pump=app.processEvents)


@pytest.fixture
def win(app, files):
    w = MainWindow(layout="stage")
    w.resize(1200, 700)
    w.show()
    w.act_match_points.trigger()
    mw = w.match_window
    mw.resize(1100, 700)
    mw.new_match(*map(str, files))
    until(app, lambda: all(v.body is not None for v in mw.views.values()) and not w.pending)
    app.processEvents()
    yield w
    w.close()


def click(app, w, side, p, button=Qt.MouseButton.LeftButton):
    v = w.match_window.views[side]
    QTest.mouseClick(v, button, pos=QPoint(*(round(c) for c in v.pixel(p))))
    until(app, lambda: not w.pending)


def spots(w):
    return w.engine.scene.matches[0]["points"]


def test_it_asks_in_order_and_a_click_lands_on_the_skin(app, win):
    mw = win.match_window
    at = {"a": B.places(**B.KEEP), "b": B.places(**B.TAKE)}
    assert mw.current() == "neck_notch" and "Neck notch" in mw.prompt.text() and "body that stays" in mw.prompt.text()
    click(app, win, "a", at["a"]["neck_notch"])
    assert "source body" in mw.prompt.text() and not mw.check_btn.isEnabled()
    click(app, win, "a", at["a"]["navel"])  # the wrong body: nothing moves, and the window says where to click
    assert "source body" in mw.said.text() and set(spots(win)["neck_notch"]) == {"a"}
    click(app, win, "b", at["b"]["neck_notch"])
    assert mw.current() == "left_shoulder"
    v = mw.views["a"]
    pixel = v.span / v.height()
    assert np.linalg.norm(np.array(spots(win)["neck_notch"]["a"]) - at["a"]["neck_notch"]) < 3 * pixel
    # drag the dot, then undo the drag, then remove it with a right click
    before, frm = spots(win)["neck_notch"]["a"], QPoint(*(round(c) for c in v.pixel(spots(win)["neck_notch"]["a"])))
    QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=frm)
    for k in (6, 14, 20):
        QTest.mouseMove(v, frm + QPoint(0, k))
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=frm + QPoint(0, 20))
    until(app, lambda: not win.pending)
    after = spots(win)["neck_notch"]["a"]
    assert before[1] - after[1] == pytest.approx(20 * pixel, abs=2 * pixel)
    mw.match_undo_btn.click()
    until(app, lambda: not win.pending)
    assert spots(win)["neck_notch"]["a"] == before
    mw.match_redo_btn.click()
    until(app, lambda: not win.pending)
    assert spots(win)["neck_notch"]["a"] == after
    click(app, win, "a", after, Qt.MouseButton.RightButton)
    assert set(spots(win)["neck_notch"]) == {"b"} and mw.current() == "neck_notch"


def test_turning_and_zooming_keep_dots_on_their_skin(app, win):
    v = win.match_window.views["a"]
    for name in ("Left", "Below", "Front"):
        win.match_window.view_buttons["a", name].click()
        p = v.skin_at(v.width() / 2, v.height() / 2)
        assert np.allclose(v.pixel(p), (v.width() / 2, v.height() / 2), atol=1e-6)
        assert not v.hidden(p)
    left = v.body.front * 0 + np.array([1.0, 0, 0])  # the body's own left is +x when it faces +z
    win.match_window.view_buttons["a", "Left"].click()
    assert v.frame()[2] @ left < -0.99  # looking at its left side


def test_check_move_save_and_load(app, win, tmp_path):
    mw = win.match_window
    at = {"a": B.places(**B.KEEP), "b": B.places(**B.TAKE)}
    for s in PT.spots("chest"):
        for side in PT.SIDES:
            win.send("match_set_point", match="match1", point=s.key, side=side, position=at[side][s.key].tolist())
    until(app, lambda: not win.pending)
    assert mw.check_btn.isEnabled() and not mw.move_btn.isEnabled() and "Press Check" in mw.prompt.text()
    mw.check_btn.click()
    until(app, lambda: not win.pending)
    assert mw.answer["passed"] and "Check passed" in mw.said.text() and mw.move_btn.isEnabled()
    out = tmp_path / "moved.obj"
    mw.move_shape(str(out))
    until(app, lambda: not win.pending)
    assert out.is_file() and "Wrote" in mw.said.text()
    assert not mw.nipple_size.isEnabled()  # the whole breast keeps its size
    mw.part.setCurrentIndex(mw.part.findData("nipples"))
    assert mw.nipple_size.isEnabled()
    mw.nipple_size.setValue(80)
    mw.smooth.setChecked(True)
    small = tmp_path / "nipples.obj"
    mw.move_shape(str(small))
    until(app, lambda: not win.pending)
    assert small.is_file() and small.stat().st_size != out.stat().st_size
    mw.move_shape(str(out))  # never over an existing file
    until(app, lambda: not win.pending)
    assert "already exists" in mw.said.text()
    held = [dict(m) for m in win.engine.scene.matches]
    win.send("save_scene", path=str(tmp_path / "s.orrun"))
    win.send("new_scene")
    until(app, lambda: not win.pending)
    assert mw.match() is None and not mw.check_btn.isEnabled()
    win.send("load_scene", path=str(tmp_path / "s.orrun"))
    until(app, lambda: not win.pending)
    assert win.engine.scene.matches == held and mw.match() is not None
    # a point changed since the check: the old answer no longer counts
    win.send("match_remove_point", match="match1", point="navel", side="b")
    until(app, lambda: not win.pending)
    assert mw.answer is None and not mw.move_btn.isEnabled()


def test_an_undo_while_dragging_and_a_file_that_comes_back(app, win, files):
    mw = win.match_window
    v = mw.views["a"]
    p = B.places(**B.KEEP)["neck_notch"]
    click(app, win, "a", p)
    assert win.act_undo.isEnabled()  # the main window's own buttons follow
    at = QPoint(*(round(c) for c in v.pixel(p)))
    QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseMove(v, at + QPoint(0, 15))
    win.act_undo.trigger()
    until(app, lambda: not win.pending)
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=at + QPoint(0, 15))
    app.processEvents()
    assert not v.dots and not win.pending
    away = files[0].with_suffix(".away")
    files[0].rename(away)
    try:
        mw._loaded.clear()
        mw.reload()
        until(app, lambda: "Could not show" in v.message)
    finally:
        away.rename(files[0])
    win.act_match_points.trigger()
    until(app, lambda: v.body is not None)


def test_ctrl_s_in_this_window_saves_the_points(app, win, tmp_path):
    out = tmp_path / "s.orrun"
    win.send("save_scene", path=str(out))
    until(app, lambda: not win.pending)
    win.scene_path = str(out)
    click(app, win, "a", B.places(**B.KEEP)["neck_notch"])
    assert '"neck_notch"' not in out.read_text()
    win.match_window.activateWindow()
    app.processEvents()
    QTest.keyClick(win.match_window.views["a"], Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    until(app, lambda: '"neck_notch"' in out.read_text(), 10)


def test_a_script_that_moves_a_point_drops_the_old_check(app, win):
    mw = win.match_window
    mw.answer = {"passed": False, "worst_mm": 9.0, "limit_mm": 5.0, "points": []}
    win.send("run_script", code="match_set_point(match='match1', point='navel', side='a', position=[0, 1, 0.1])")
    until(app, lambda: not win.pending)
    assert mw.answer is None and "navel" in mw.views["a"].dots


def test_a_lips_match_asks_for_the_mouth(app, win, tmp_path):
    keep = B.write(tmp_path / "keep.obj", *B.face(0.005, **B.FACE_KEEP))
    take = B.write(tmp_path / "take.obj", *B.face(0.004, **B.FACE_TAKE))
    mw = win.match_window
    mw.kind.setCurrentIndex(mw.kind.findData("mouth"))
    mw.new_match(str(keep), str(take))
    until(app, lambda: mw.match() is not None and mw.match()["list"] == "mouth" and not win.pending
          and all(v.body is not None for v in mw.views.values()))
    assert mw.spots.count() == 7 and "corner" in mw.prompt.text().lower()
    assert not mw.part.isVisible() and all(v.centre @ v.body.up > 1.45 for v in mw.views.values())  # at the face
    for k in B.face_places():
        for side, shape in (("a", B.FACE_KEEP), ("b", B.FACE_TAKE)):
            win.send("match_set_point", match=mw.name, point=k, side=side, position=B.face_places(**shape)[k].tolist())
    until(app, lambda: not win.pending)
    mw.check_btn.click()
    until(app, lambda: not win.pending)
    assert "between the lips" in mw.said.text() and "passed" in mw.said.text()
    mw.move_shape(str(tmp_path / "lips.obj"))
    until(app, lambda: not win.pending)
    assert (tmp_path / "lips.obj").is_file()
    mw.show_match("match1")
    assert mw.part.isVisible()
