# SPDX-License-Identifier: GPL-3.0-or-later
"""An icon says its name and key at once, beside it and never over the next icon (judges, 2026-12-24, 9 of 10 votes)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx.app.stage.components import NameTag, StageButton, name_and_key


def test_the_key_is_read_from_the_tip():
    assert name_and_key("Move", "Move: drag it  (G)") == ("Move", "G")
    assert name_and_key("Undo", "Undo  (Ctrl+Z)") == ("Undo", "Ctrl+Z")
    assert name_and_key("Previous frame", "Previous frame  (,)") == ("Previous frame", ",")
    assert name_and_key("Jump to start", "Jump to start  (Shift+Left)") == ("Jump to start", "Shift+Left")
    assert name_and_key("Pull", "Drag a face (Shift: fine)") == ("Pull", "")


def test_every_icon_on_the_bars_is_named_at_once_and_covers_no_neighbour():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    try:
        w.resize(1920, 1080)
        w.show()
        app.processEvents()
        icons = [b for b in w.findChildren(StageButton) if b.isVisible() and b.isEnabled() and b.tagged()]
        assert len(icons) > 20
        bars = [list(w.stage.tool_buttons.values()), list(w.stage.sidebar.tabs.values())]
        for b in icons:
            here = QPointF(b.rect().center())
            app.sendEvent(b, QEnterEvent(here, here, QPointF(b.mapToGlobal(QPoint(5, 5)))))
            tag = NameTag._one
            assert tag is not None and tag.isVisible() and tag.of is b, b.objectName()
            assert b.name().split(":")[0] in tag.text().replace("&amp;", "&"), (b.name(), tag.text())
            for bar in bars:
                if b in bar:
                    over = [x.objectName() for x in bar if x.isVisible() and
                            QRect(x.mapToGlobal(QPoint(0, 0)), x.size()).intersects(tag.geometry())]
                    assert not over, (b.objectName(), over)
            app.sendEvent(b, QEvent(QEvent.Type.Leave))
            assert not tag.isVisible()
    finally:
        NameTag.drop()
        w.close()


def test_the_long_text_keeps_its_sentence_and_goes_with_the_window():
    app = QApplication.instance() or QApplication([])
    b = StageButton("", "Move what is selected  (G)")
    b.setAccessibleName("Move")
    b.setProperty("tag", "right")
    try:
        b.show()
        app.processEvents()
        NameTag.show_for(b, more=True)
        tag = NameTag._one
        assert "Move what is selected" in tag.text() and tag.isVisible()
        b.setToolTip("Move: drag it  (G)")
        NameTag.show_for(b, more=True)
        assert ">Drag it" in tag.text()
        app.sendEvent(b, QEvent(QEvent.Type.WindowDeactivate))  # another program came to the front
        assert not tag.isVisible()
    finally:
        NameTag.drop()
        b.close()


def test_box_select_from_the_menu_waits_for_a_corner():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    try:
        w.show()
        app.processEvents()
        w.act_select_box.trigger()
        assert w.ops.box.start is None  # not False, which counted as a button already held
        w.ops.box.end()
    finally:
        w.close()
