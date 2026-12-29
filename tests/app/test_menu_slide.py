# SPDX-License-Identifier: GPL-3.0-or-later
"""View, Select, Add and Object sit side by side: with one open, sliding onto the next opens that one."""

import pytest

pytest.importorskip("PySide6")
from orrunfx_testing import wait_until  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMenu, QToolButton, QWidget  # noqa: E402

from orrunfx.app.stage.components import MenuSlide  # noqa: E402


def test_sliding_onto_the_next_word_opens_its_menu():
    app = QApplication.instance() or QApplication([])
    box = QWidget()
    row, buttons, opened = QHBoxLayout(box), [], []
    slide = MenuSlide(box, lambda: buttons)
    for word in ("View", "Select"):
        b = QToolButton()
        b.setText(word)
        b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(b)
        m.addAction(f"in {word}")
        b.setMenu(m)
        slide.follow(m)
        m.aboutToShow.connect(lambda word=word: opened.append(word))
        row.addWidget(b)
        buttons.append(b)
    box.show()

    def move_on():
        to = QPointF(buttons[1].mapToGlobal(buttons[1].rect().center()))
        menu = buttons[0].menu()
        app.sendEvent(menu, QMouseEvent(QEvent.Type.MouseMove, QPointF(menu.mapFromGlobal(to)), to, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    QTimer.singleShot(100, move_on)
    QTimer.singleShot(1500, lambda: [b.menu().close() for b in buttons])
    buttons[0].showMenu()
    wait_until(lambda: opened == ["View", "Select"], 10, pump=app.processEvents)
    box.close()
