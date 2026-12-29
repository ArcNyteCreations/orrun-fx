# SPDX-License-Identifier: GPL-3.0-or-later
"""Help > Lesson: Build an Alcove: the field playbook (``agent/playbook.md``) as pages, with a button that builds each step.

The pages and the scripts come from the same file the AI skill uses, so the two can't drift apart. A step is one script and so
one undo step; it stays beside the shot, and can be built once the step before it is there."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QImage, QTextBlockFormat, QTextCursor, QTextDocument
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from ..agent import playbook as P
from .stage import dialogs as DLG
from .start_screen import LESSON as NAME
from .theme import TOKENS

PICTURE = 440  # how wide the pictures are shown, in the page's pixels


def pages() -> list[tuple[str, str, P.Step | None]]:
    """(title, markdown, the step it builds): what to know first, the steps, and what to do next."""
    steps = P.steps()
    return [("How to Think in Fields", P.section("Six rules for any film scene") + "\n\n### Traps\n\n" + P.section("Traps"), None),
            *((f"{i}. {s.title}", s.text, s) for i, s in enumerate(steps, 1)),
            ("Now Make Your Own", P.section("Now make your own"), None)]


class Lesson(DLG.StageDialog):
    build = Signal(str, str)  # the step's script, and its name

    def __init__(self, parent: QWidget | None, nodes: Callable[[], set[str]]):
        super().__init__(parent)
        self.nodes = nodes  # the names in the scene now
        self.set_art("info")
        self.setObjectName("lesson")
        self.setWindowTitle(NAME)
        self.resize(520, 640)
        self.pages, self.at, self.building = pages(), 0, ""
        lay = QVBoxLayout(self)
        self.head = QLabel()
        self.head.setStyleSheet(f"color:{TOKENS['text.hi']}; font-size:17px; font-weight:600")
        lay.addWidget(self.head)
        self.text = QTextBrowser()
        self.text.setAccessibleName(NAME)
        lay.addWidget(self.text, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        row = QHBoxLayout()
        self.back, self.make, self.next = QPushButton("Back"), QPushButton("Build This Step"), QPushButton("Next")
        self.make.setProperty("role", "main")
        self.make.setToolTip("Adds this step to the open scene, as one undo step")
        self.back.clicked.connect(lambda _=False: self.show_page(self.at - 1))
        self.next.clicked.connect(lambda _=False: self.show_page(self.at + 1))
        self.make.clicked.connect(self._make)
        row.addWidget(self.back)
        row.addStretch(1)
        row.addWidget(self.make)
        row.addWidget(self.next)
        lay.addLayout(row)
        self.show_page(0)
        self.next.setFocus(Qt.FocusReason.TabFocusReason)

    def show_page(self, i: int) -> None:
        self.at = max(0, min(len(self.pages) - 1, i))
        title, text, step = self.pages[self.at]
        self.head.setText(title)
        doc = self.text.document()
        self.text.setMarkdown(f"![{title}]({step.picture})\n\n{text}" if step else text)
        if step is not None:
            image = QImage.fromData(P.picture(step.picture))
            image.setDevicePixelRatio(image.width() / PICTURE)  # sharp on a dense screen, and never wider than the page
            doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(step.picture), image)
        airy = QTextBlockFormat()
        airy.setBottomMargin(9)
        b = doc.begin()
        while b.isValid():  # markdown comes in without room between its paragraphs
            if QTextCursor(b).currentTable() is None:
                QTextCursor(b).mergeBlockFormat(airy)
            b = b.next()
        self.text.moveCursor(QTextCursor.MoveOperation.Start)
        self.refresh()

    def refresh(self) -> None:
        """What can be pressed now, and why not: after a page turn and after every command."""
        step = self.pages[self.at][2]
        self.back.setEnabled(self.at > 0)
        self.next.setEnabled(self.at < len(self.pages) - 1)
        self.make.setVisible(step is not None)
        if step is None:
            self.note.setText("")
            return
        here = self.nodes()
        before = self.pages[self.at - 1][2]
        done, ready = step.makes in here, before is None or before.makes in here
        self.make.setEnabled(ready and not done and not self.building)
        self.note.setText("Building…" if self.building else "Built. Ctrl+Z takes it back." if done else
                          "" if ready else "Build the step before this one first.")

    def _make(self) -> None:
        step = self.pages[self.at][2]
        if step is None:
            return
        self.building = step.title
        self.refresh()
        self.build.emit(P.script(step, pictures=False), step.title)

    def finished_step(self, error: str = "") -> None:
        """The script ended; ``error`` says why it changed nothing."""
        self.building = ""
        self.refresh()
        if error:
            self.note.setText(f"Nothing was changed: {error}")
