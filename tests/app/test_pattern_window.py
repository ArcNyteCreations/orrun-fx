# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Import Pattern and the Person panel's Hide page in the real window: a made-up picture is circled with the mouse, read, put
right with clicks and undone; a ready pattern goes on a person (docs/PATTERNS.md)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx_testing import wait_until  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.photo import models  # noqa: E402
from orrunfx.photo import stones as Q  # noqa: E402
from orrunfx.terrain.images import write_png  # noqa: E402

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_PATTERNS", str(tmp_path / "patterns"))
    monkeypatch.setattr(models, "available", lambda: True)
    monkeypatch.setattr(Q, "_ask", lambda *a: [])  # the dark seams alone: no model is needed
    w = MainWindow(layout="stage")
    w.resize(1200, 700)
    w.show()
    w.act_import_pattern.trigger()
    yield w
    w.close()


def settle(app, w):
    for _ in range(3):
        wait_until(lambda: not (w.pending or w.pattern_window.busy or w.pattern_window._asked or w.person_panel.busy), 240.0, pump=app.processEvents)
        app.processEvents()


def wall(path):
    img = np.full((300, 360, 3), (52, 40, 34), np.uint8)
    y, x = np.mgrid[0:300, 0:360]
    for j in range(8):
        for i in range(9):
            on = (np.abs(x - 44 * i - 22 * (j % 2)) / 18) ** 3 + (np.abs(y - 44 * j) / 18) ** 3 < 1
            img[on] = 190 + 7 * ((3 * i + 5 * j) % 6)
    return str(write_png(path, img))


def drag(sheet, places):
    at = [sheet.to_screen(*p).toPoint() for p in places]
    QTest.mousePress(sheet, LEFT, pos=at[0])
    for p in at[1:]:
        QTest.mouseMove(sheet, p)
    QTest.mouseRelease(sheet, LEFT, pos=at[-1])


def test_a_pattern_is_circled_read_and_put_right(app, win, tmp_path):
    pw = win.pattern_window
    assert "Open a picture" in pw.prompt.text() and not pw.read_btn.isEnabled()
    pw.open_picture(wall(tmp_path / "wall.png"))
    assert pw.tool == "circle"
    drag(pw.sheet, [(20, 20), (180, 18), (340, 20), (340, 280), (20, 280), (20, 100)])
    assert len(pw.area) == 1
    QTest.mouseClick(pw.read_btn, LEFT)
    settle(app, win)
    n = len(pw.pattern["stones"])
    assert n > 25 and f"{n} stones" in pw.counts.text() and "guesses" in pw.counts.text()
    QTest.mouseClick(pw.keep_btn, LEFT)
    settle(app, win)
    assert "guesses" not in pw.counts.text()
    pw.pick_tool("remove")
    x, y = pw.pattern["stones"][n // 2]["at"]
    QTest.mouseClick(pw.sheet, LEFT, pos=pw.sheet.to_screen(x, y).toPoint())
    settle(app, win)
    assert len(pw.pattern["stones"]) == n - 1
    QTest.mouseClick(pw.undo_btn, LEFT)
    assert len(pw.pattern["stones"]) == n
    QTest.mouseClick(pw.redo_btn, LEFT)
    assert len(pw.pattern["stones"]) == n - 1
    pw.across.setValue(20.0)
    pw.gap.setValue(12.0)
    kept = pw.pattern["gap"]
    x, y = pw.pattern["stones"][3]["at"]
    QTest.mouseClick(pw.sheet, LEFT, pos=pw.sheet.to_screen(x, y).toPoint())
    settle(app, win)
    assert len(pw.pattern["stones"]) == n - 2 and pw.pattern["gap"] == kept == pytest.approx(0.12)  # a width set by hand stays
    (tmp_path / "other").mkdir()
    pw.open_picture(wall(tmp_path / "other" / "wall.png"))  # another picture of the same name doesn't take its place
    pw.read()
    assert "already" in pw.said.text() and not pw.busy
    pw.show_pattern("wall")
    pw.open_picture(str(tmp_path / "missing.png"))
    assert "can't be opened" in pw.said.text() and len(pw.pattern["stones"]) == n - 2


def test_a_person_wears_it_and_the_hide_page_changes_it(app, win, tmp_path):
    pw, pp = win.pattern_window, win.person_panel
    body = P.build("Ana", P.Spec(age=30, sex="female"), tmp_path, look=False)[0]
    win.send("create_object", kind="character", name="Ana", package=body, tier="far")
    settle(app, win)
    pw.show_pattern("pebbles")
    who = lambda: win.engine.scene.characters[0]  # noqa: E731
    who().hide = {"pattern": "pebbles", "areas": {"hands": {}}}  # one small area keeps this short
    pw.reload()
    QTest.mouseClick(pw.grow_btn, LEFT)
    settle(app, win)
    assert "Ana now has" in pw.said.text()
    win.show_person_tab(6)
    pp.pick("Ana")
    pp.hide_area.setCurrentIndex(pp.hide_area.findData("hands"))
    pp.reload()
    assert pp.hide_on.isChecked()
    pp._put(pp.hide_num["size"], 1.4)
    pp.hide_num["size"].sliderReleased.emit()
    settle(app, win)
    assert who().hide["areas"]["hands"]["size"] == pytest.approx(1.4, abs=0.02)
    was = win.frame_at(win.slider.value()).characters["Ana"]["hide"]  # its pattern's stones get larger: so do hers, with no new simulation
    many = len(was.stones.stones)
    pw.show_pattern("pebbles")
    pw.across.setValue(20.0)
    wait_until(lambda: win.frame_at(win.slider.value()).characters["Ana"]["hide"] is not was, 60.0, pump=app.processEvents)
    assert len(win.frame_at(win.slider.value()).characters["Ana"]["hide"].stones.stones) < many
    pp._put(pp.hide_marble["amount"], 0.9)
    pp.hide_marble["amount"].sliderReleased.emit()
    settle(app, win)
    assert who().hide["marble"]["amount"] == pytest.approx(0.9, abs=0.02)
    pp.hide_pattern.setCurrentIndex(0)
    pp.hide_pattern.activated.emit(0)
    settle(app, win)
    assert who().hide == {}
