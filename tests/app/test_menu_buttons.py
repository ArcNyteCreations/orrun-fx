# SPDX-License-Identifier: GPL-3.0-or-later
"""Buttons with a menu open it at a click. Nine in the Sculpt and Paint boxes opened at a long press only (Qt's default
for a tool button), found with a real mouse in December 2026."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QToolButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_every_menu_button_in_the_window_opens_at_a_click(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage")
    try:
        with_menu = [b for b in w.findChildren(QToolButton) if b.menu() is not None]
        slow = [b.objectName() for b in with_menu if b.popupMode() == QToolButton.ToolButtonPopupMode.DelayedPopup]
        assert len(with_menu) > 9 and not slow
    finally:
        w.close()


def test_a_click_shows_the_menu(app):
    from orrunfx.app.stage.components import StageButton

    b = StageButton("Mask", "Masks")
    menu = QMenu(b)
    menu.addAction("Grow")
    b.setMenu(menu)
    b.show()
    seen = []
    menu.aboutToShow.connect(lambda: (seen.append(1), QTimer.singleShot(0, menu, menu.close)))
    QTest.mouseClick(b, Qt.MouseButton.LeftButton)
    assert seen
    b.close()
