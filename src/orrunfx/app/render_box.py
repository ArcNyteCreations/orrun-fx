# SPDX-License-Identifier: GPL-3.0-or-later
"""The top of the Render panel: Render Image and Render Animation, how far a running render is, Stop, and where the last
picture went."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from .theme import TOKENS


class RenderBox(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("renderBox")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 8)
        lay.setSpacing(4)
        self.image = QPushButton("Render Image")
        self.image.setObjectName("primary")
        self.image.setToolTip("Render the frame on screen with the settings below  (F12)")
        self.image.clicked.connect(lambda: window.render_image())
        self.animation = QPushButton("Render Animation")
        self.animation.setToolTip("Render every frame of the play range  (Ctrl+F12)")
        self.animation.clicked.connect(lambda: window.render_animation())
        self.stop = QPushButton("Stop")
        self.stop.setToolTip("Stop the render  (Esc)")
        self.stop.clicked.connect(lambda: window.stop_render())
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setStyleSheet(f"QProgressBar {{ background: {TOKENS['field.fill']}; border: none; }} "
                               f"QProgressBar::chunk {{ background: {TOKENS['active']}; }}")
        self.state = QLabel("")
        self.state.setObjectName("faint")
        self.state.setWordWrap(True)
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open = QPushButton("Open Image")
        self.folder = QPushButton("Show in Folder")
        self.open.clicked.connect(lambda: self._show(self.png))
        self.folder.clicked.connect(lambda: self._show(str(Path(self.png).parent)))
        self.png = ""
        lay.addWidget(self.image)
        lay.addWidget(self.animation)
        lay.addWidget(self.stop)
        lay.addWidget(self.bar)
        lay.addWidget(self.state)
        row = QHBoxLayout()
        row.addWidget(self.open)
        row.addWidget(self.folder)
        lay.addLayout(row)
        self._running(False)
        self._say("")
        self.open.hide()
        self.folder.hide()

    def _say(self, text: str) -> None:
        self.state.setText(text)
        self.state.setVisible(bool(text))  # nothing to say takes no room

    @staticmethod
    def _show(path: str) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _running(self, on: bool) -> None:
        self.image.setVisible(not on)
        self.animation.setVisible(not on)
        self.stop.setVisible(on)
        if not on:
            self.stop.setText("Stop")
            self.stop.setToolTip("Stop the render  (Esc)")
        self.bar.setVisible(on)

    def step(self, text: str, share: float) -> None:
        """A render is ``share`` (0 to 1) done."""
        self._running(True)
        self.open.hide()
        self.folder.hide()
        self.bar.setRange(0, 1000 if share > 0 else 0)  # nothing back yet: the bar only says that it works
        self.bar.setValue(int(1000 * share))
        if self.stop.text() == "Stop":  # else it says that it is stopping
            self._say(text)

    def stopping(self) -> None:
        """Stop was pressed: the picture so far is being written."""
        self.stop.setText("Stop Now")
        self.stop.setToolTip("Stop without keeping the picture so far")
        self._say("Stopping: keeping the picture so far")

    def done(self, text: str, png: str = "") -> None:
        self._running(False)
        self._say(text)
        self.png = png
        self.open.setVisible(bool(png))
        self.folder.setVisible(bool(png))


__all__ = ["RenderBox"]
