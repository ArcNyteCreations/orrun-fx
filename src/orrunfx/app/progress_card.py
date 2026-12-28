# SPDX-License-Identifier: GPL-3.0-or-later
"""The progress card over the view: every job that takes longer than ``AFTER_S`` has a row on it until it ends.

A row says what the job is, which step of how many it is at, how far that step is when the work counts something, and the
time so far. Nothing on it is guessed: a step that can't say how far it is shows no bar, only its name and the clock. Cancel
is there when the work can be stopped. How the job ended stays for a few seconds.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from PySide6.QtCore import QObject, QRect, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from .stage.components import PanelFrame, StageButton

AFTER_S = 2.0  # a job shorter than this has no row
TICK_MS = 250
STAYS_S = 8.0  # how a job ended stays this long
WIDTH = 380


def clock(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    return f"{s // 3600} h {s % 3600 // 60} min"


class Row(QWidget):
    """One job."""

    def __init__(self, title: str, stop: Callable[[], object] | None):
        super().__init__()
        self.setObjectName("progressRow")
        self.title, self.stop = title, stop
        self.t0 = time.monotonic()
        self.ended: float | None = None
        self.step: tuple[int, int, str] | None = None
        self.done, self.total, self.message = 0, 0, ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        self.head = QLabel(title)
        self.head.setObjectName("progressTitle")
        self.head.setWordWrap(True)
        self.time = QLabel("")
        self.time.setObjectName("faint")
        top.addWidget(self.head, 1)
        top.addWidget(self.time)
        self.cancel = StageButton("Cancel", "Stop this. Nothing of it is kept")
        self.cancel.setObjectName("progressCancel")
        self.cancel.clicked.connect(self._cancel)
        self.cancel.setVisible(stop is not None)
        top.addWidget(self.cancel)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.hide()
        lay.addWidget(self.bar)
        self.line = QLabel("")
        self.line.setObjectName("faint")
        self.line.setWordWrap(True)
        self.line.hide()
        lay.addWidget(self.line)

    def _cancel(self) -> None:
        self.cancel.setEnabled(False)
        self.head.setText(f"{self.title}: stopping…")
        if self.stop is not None:
            self.stop()

    def words(self) -> str:
        """The step's line."""
        if self.step is None:
            return self.message
        k, n, name = self.step
        inner = f": {self.message}" if self.message and self.message != name else ""
        return f"Step {k} of {n} · {name}{inner}"

    def refresh(self) -> None:
        self.time.setText(clock((self.ended or time.monotonic()) - self.t0))
        if self.ended is not None:
            return
        line = self.words()
        self.line.setText(line)
        self.line.setVisible(bool(line))
        self.bar.setVisible(self.total > 1)
        if self.total > 1:
            self.bar.setRange(0, self.total)
            self.bar.setValue(min(self.done, self.total))

    def end(self, text: str) -> None:
        self.ended = time.monotonic()
        self.cancel.hide()
        self.bar.hide()
        self.line.hide()
        self.head.setText(text)


class ProgressCard(QObject):
    """The jobs under way, and the card that shows them on ``host`` at the place ``spot`` gives (its middle and lower edge)."""

    def __init__(self, host: QWidget, spot: Callable[[], tuple[int, int]], parent: QObject | None = None):
        super().__init__(parent)
        self.spot = spot
        self.rows: dict[str, Row] = {}
        self.card = PanelFrame(host)
        self.card.setObjectName("progressCard")
        self.card.setFixedWidth(WIDTH)
        self._lay = QVBoxLayout(self.card)
        self._lay.setContentsMargins(14, 10, 14, 12)
        self._lay.setSpacing(12)
        self.card.hide()
        self._tick = QTimer(self)
        self._tick.setInterval(TICK_MS)
        self._tick.timeout.connect(self.refresh)

    def start(self, key: str, title: str, stop: Callable[[], object] | None = None) -> None:
        """A job began. Its row comes once it has taken ``AFTER_S``."""
        if key in self.rows and self.rows[key].ended is not None:  # how the last one ended stays its while
            over = self.rows.pop(key)
            self.rows[f"{key} {over.t0}"] = over
        self._drop(key)
        row = self.rows[key] = Row(title, stop)
        row.hide()
        self._lay.addWidget(row)
        self._tick.start()

    def running(self, key: str) -> bool:
        row = self.rows.get(key)
        return row is not None and row.ended is None

    def say(self, key: str, done: int = 0, total: int = 0, message: str = "", step: tuple[int, int, str] | None = None) -> None:
        """How far a job is: the step (which, of how many, its name), and what is counted inside it."""
        row = self.rows.get(key)
        if row is not None and row.ended is None:
            row.done, row.total, row.message, row.step = done, total, message, step

    def allow_stop(self, key: str, stop: Callable[[], object]) -> None:
        """The job can be stopped from here on."""
        row = self.rows.get(key)
        if row is not None and row.stop is None and row.ended is None:
            row.stop = stop
            row.cancel.show()

    def end(self, key: str, text: str = "") -> None:
        """A job ended. ``text`` stays a while when its row was up."""
        row = self.rows.get(key)
        if row is None or row.ended is not None:
            return
        if text and time.monotonic() - row.t0 >= AFTER_S:
            row.end(text)
        else:
            self._drop(key)
        self.refresh()

    def _drop(self, key: str) -> None:
        row = self.rows.pop(key, None)
        if row is not None:
            self._lay.removeWidget(row)
            row.hide()
            row.deleteLater()

    def refresh(self) -> None:
        now = time.monotonic()
        for key, row in list(self.rows.items()):
            if row.ended is not None and now - row.ended > STAYS_S:
                self._drop(key)
        up = False
        for row in self.rows.values():
            row.refresh()
            on = row.ended is not None or now - row.t0 >= AFTER_S
            row.setVisible(on)
            up |= on
        if not self.rows:
            self._tick.stop()
        self.card.setVisible(up)
        if up:
            self.place()

    def place(self) -> None:
        h = self._lay.heightForWidth(WIDTH) if self._lay.hasHeightForWidth() else self._lay.sizeHint().height()
        middle, low = self.spot()
        r = QRect(middle - WIDTH // 2, low - h, WIDTH, h)
        if self.card.geometry() != r:
            self.card.setGeometry(r)
        self.card.raise_()


__all__ = ["AFTER_S", "ProgressCard", "clock"]
