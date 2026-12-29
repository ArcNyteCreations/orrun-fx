# SPDX-License-Identifier: GPL-3.0-or-later
"""Help > Lesson: Build an Alcove: it opens in the app, and its button builds a step as one undo step."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app import start_screen as SS
from orrunfx.app.main_window import MainWindow

pytest.importorskip("pydantic_monty")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage(app):
    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    yield w
    w.close()


def until(app, ok, seconds=30.0):
    end = time.monotonic() + seconds
    while not ok():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def test_the_lesson_opens_from_the_start_screen_and_help(stage, app):
    link = stage.show_start_screen().learn_links[SS.LESSON]
    QTest.mouseClick(link, Qt.LeftButton, pos=link.rect().center())
    assert stage.lesson.isVisible() and "thick plate" in stage.lesson.text.toPlainText()
    assert not stage.lesson.make.isVisible(), "the first page only explains"
    stage.lesson.close()
    next(a for a in stage.help_actions if a.text() == SS.LESSON).trigger()
    assert stage.lesson.isVisible()


def test_a_step_is_built_by_its_button_and_taken_back_by_one_undo(stage, app):
    stage.show_lesson()
    d = stage.lesson
    d.show_page(2)
    assert not d.make.isEnabled() and "before this one" in d.note.text()
    d.show_page(1)
    QTest.mouseClick(d.make, Qt.LeftButton)
    assert not d.make.isEnabled() and d.note.text().startswith("Building")
    until(app, lambda: not d.building)
    assert "frame" in stage.engine.scene.graph["nodes"] and d.note.text().startswith("Built")
    assert stage.viewport.scene.graph is stage.engine.scene.graph, "the view shows what was built"
    assert any(it.text(0) == "frame" for it in stage._list_rows()) and stage.act_undo.isEnabled()
    d.show_page(2)
    assert d.make.isEnabled(), "the next step can be built now"
    stage.send("undo")
    until(app, lambda: not d.make.isEnabled())
    assert "frame" not in stage.engine.scene.graph["nodes"]


def test_a_failed_step_says_so(stage, app):
    stage.show_lesson()
    d = stage.lesson
    d.show_page(1)
    d.building = "x"
    stage._build_lesson("create_node('no_such_node')", "x")
    until(app, lambda: not d.building)
    assert d.note.text().startswith("Nothing was changed") and d.make.isEnabled()
