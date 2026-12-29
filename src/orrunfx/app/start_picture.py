# SPDX-License-Identifier: GPL-3.0-or-later
"""The picture on screen while the app starts: what it is doing, and which step of how many that is.

The window is built on this same thread, so nothing moves by itself here: every step calls :func:`say`, which draws the
picture at once. It goes when the window has drawn. It takes no focus from what the person is doing meanwhile."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from .theme import TOKENS, use_theme

STEPS = ("Loading the tools", "Starting the graphics card", "Building the panels", "Setting out your layout", "Drawing the first picture")
WIDTH, FOOT = 520, 62

_UP: list[StartPicture] = []


class _Foot(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(FOOT)
        self.k = 0

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = float(self.width()), float(self.height())
        p.fillRect(self.rect(), QColor(TOKENS["bg.panel"]))
        f = QFont(self.font())
        f.setPixelSize(13)
        p.setFont(f)
        p.setPen(QColor(TOKENS["text"]))
        line = QRectF(18, 8, w - 36, h - 24)
        p.drawText(line, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, STEPS[self.k])
        p.setPen(QColor(TOKENS["text.dim"]))
        p.drawText(line, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"Step {self.k + 1} of {len(STEPS)}")
        p.fillRect(QRectF(0, h - 4, w, 4), QColor(TOKENS["bg.input"]))
        p.fillRect(QRectF(0, h - 4, w * self.k / len(STEPS), 4), QColor(TOKENS["state.cooking"]))
        p.end()


class StartPicture(QWidget):
    def __init__(self, version: str):
        super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
        from .start_screen import _Banner

        use_theme("stage")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_Banner(version))
        self.foot = _Foot()
        lay.addWidget(self.foot)
        self.setFixedWidth(WIDTH)
        self.adjustSize()
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.move(screen.availableGeometry().center() - self.rect().center())

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(TOKENS["bg.app"]))
        p.end()

    def at(self, k: int) -> None:
        self.foot.k = k
        self.repaint()
        self.foot.repaint()
        QApplication.sendPostedEvents(self)

    def finish(self, window: QWidget, drew) -> None:
        """Go once ``window`` has drawn (``drew()``)."""
        wait = QTimer(self)
        wait.setInterval(30)

        def look() -> None:
            if drew() or not window.isVisible():
                wait.stop()
                _UP.clear()
                self.close()

        wait.timeout.connect(look)
        wait.start()


def show(version: str) -> StartPicture:
    p = StartPicture(version)
    _UP[:] = [p]
    p.show()
    QApplication.processEvents()
    p.at(0)
    return p


def say(step: str) -> None:
    """The start is at this step (one of ``STEPS``). Nothing when no picture is up."""
    if _UP:
        _UP[0].at(STEPS.index(step))


__all__ = ["STEPS", "StartPicture", "say", "show"]
