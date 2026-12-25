# SPDX-License-Identifier: GPL-3.0-or-later
"""The step ladder (docs/plans/everyday-interface.md, B4): hold the mouse still on a number and a column of steps opens;
move up or down to pick one, then sideways to change the number by it. A drag that starts at once scrubs as before, and
a click still types. ``LadderDrag`` is the gesture, for any number field: ScrubSpinBox and the Stage's ScrubField."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtCore import QObject, QPoint, QRectF, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from .stage.components import ui_font
from .stage.glass import colour
from .theme import TOKENS

HOLD_MS = 350  # the mouse stays this long on a number before the ladder opens
STILL = 3  # px it may wander meanwhile
ROW, WIDE = 28, 72
PX_A_STEP = 8  # sideways px for one step
STEPS = (100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)


def steps_for(decimals: int, span: float) -> list[float]:
    """The steps that make sense for a field showing ``decimals`` places over a range of ``span``."""
    out = [s for s in STEPS if s >= 10.0**-decimals * 0.999 and (s <= max(span, 0.0) or not math.isfinite(span))]
    return out or [10.0**-decimals]


class Ladder(QWidget):
    """The column of steps. It takes no mouse or keys of its own: the field that opened it has them."""

    def __init__(self, steps: list[float], pick: int):
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setObjectName("stepLadder")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.steps, self.pick = steps, pick
        self.resize(WIDE, ROW * len(steps))

    def place(self, at: QPoint) -> None:
        """Open with the picked step under ``at`` (global), kept on the screen."""
        x, y = at.x() - WIDE // 2, at.y() - ROW * self.pick - ROW // 2
        screen = self.screen()
        if screen is not None:
            g = screen.availableGeometry()
            x = max(g.left(), min(x, g.right() - self.width()))
            y = max(g.top(), min(y, g.bottom() - self.height()))
        self.move(x, y)

    def row_at(self, at: QPoint) -> int:
        return max(0, min(len(self.steps) - 1, (at.y() - self.y()) // ROW))

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(colour(str(TOKENS["bg.raised"])))
        p.drawRoundedRect(QRectF(self.rect()), 4, 4)
        p.setFont(ui_font("size.sm", mono=True))
        for i, s in enumerate(self.steps):
            r = QRectF(0, i * ROW, WIDE, ROW)
            if i == self.pick:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour(str(TOKENS["text.hi"])))
                p.drawRoundedRect(r.adjusted(4, 4, -4, -4), 4, 4)
            p.setPen(colour(str(TOKENS["bg.app"] if i == self.pick else TOKENS["text"])))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, f"{s:g}")


class LadderDrag(QObject):
    """The gesture for one number field. ``read()`` gives its value, ``write(v)`` shows one (the field commits when the
    mouse is let go), ``decimals`` and ``span`` say which steps fit and ``step`` which one is under the mouse first."""

    def __init__(self, field: QWidget, read: Callable[[], float], write: Callable[[float], object],
                 shape: Callable[[], tuple[int, float, float]]):
        super().__init__(field)
        self.read, self.write, self.shape = read, write, shape
        self.ladder: Ladder | None = None
        self._at: QPoint | None = None  # where the mouse went down
        self._from: tuple[int, float] | None = None  # sideways: the x it counts from, and the value there
        self._first = 0.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(HOLD_MS)
        self._timer.timeout.connect(self.open)

    @property
    def on(self) -> bool:
        return self.ladder is not None

    def press(self, at: QPoint) -> None:
        self.end()
        self._at, self._first = at, self.read()
        self._timer.start()

    def open(self) -> None:
        if self._at is None:
            return
        decimals, span, step = self.shape()
        steps = steps_for(decimals, span)
        pick = min(range(len(steps)), key=lambda i: abs(math.log10(steps[i] / max(step, 1e-9))))
        self.ladder = Ladder(steps, pick)
        self.ladder.place(self._at)
        self.ladder.show()

    def move(self, at: QPoint) -> bool:
        """The mouse moved with the button down. True: the ladder has it, the field does nothing more."""
        if self.ladder is None:
            if self._at is not None and (at - self._at).manhattanLength() > STILL:
                self._timer.stop()  # moving already: the field's own drag
            return False
        left, right = self.ladder.x(), self.ladder.x() + self.ladder.width()
        if left <= at.x() <= right:  # on the ladder: pick
            row = self.ladder.row_at(at)
            if row != self.ladder.pick:
                self.ladder.pick = row
                self.ladder.update()
            self._from = None
            return True
        edge = right if at.x() > right else left
        if self._from is None or self._from[0] != edge:
            self._from = (edge, self.read())
        n = int((at.x() - edge) / PX_A_STEP)
        step = self.ladder.steps[self.ladder.pick]
        self.write(self._from[1] + n * step)
        return True

    def end(self, keep: bool = True) -> bool:
        """The button went up (or Escape: ``keep`` False puts the first value back). True: the number was changed."""
        self._timer.stop()
        was, self.ladder, self._at, self._from = self.ladder, None, None, None
        if was is None:
            return False
        was.hide()
        was.deleteLater()
        if not keep:
            self.write(self._first)
            return False
        return self.read() != self._first
