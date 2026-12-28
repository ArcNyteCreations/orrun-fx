# SPDX-License-Identifier: GPL-3.0-or-later
"""The joints of a body as a list that opens and closes, each under the one it hangs from (docs/POSING.md "The joint list").

Click a row to pick its joint, right-click it for the same menu as its control on the body, type to find one. The list only shows and
says what was clicked; the Pose page and the weight painter fill it."""

from __future__ import annotations

from typing import Any
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from .theme import TOKENS

ROLE = Qt.ItemDataRole.UserRole
TALL = 230


@dataclass(frozen=True)
class Row:
    joint: str
    label: str
    parent: str | None  # the row it sits under
    token: str = "text"  # its colour, a theme token
    dim: bool = False  # its control is hidden
    mark: str = ""  # a word at the right: IK, locked


class _Tree(QTreeWidget):
    def drawBranches(self, p, rect, index) -> None:
        """An arrow before a row that opens."""
        if not self.model().hasChildren(index):
            return
        x, y, open_ = rect.right() - 6.0, rect.center().y() + 0.5, self.isExpanded(index)
        k = [(-4, -2), (0, 2.5), (4, -2)] if open_ else [(-2, -4), (2.5, 0), (-2, 4)]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(TOKENS["text.dim"]), 1.6))
        p.drawPolyline([QPointF(x + a, y + b) for a, b in k])
        p.restore()


class JointTree(QWidget):
    picked = Signal(str)
    asked = Signal(str, QPoint)  # a right click, with where on the screen

    def __init__(self, name: str = "rig_joints"):
        super().__init__()
        self.setObjectName(name)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.finder = QLineEdit()
        self.finder.setObjectName(f"{name}_find")
        self.finder.setPlaceholderText("Search Joints")
        self.finder.setClearButtonEnabled(True)
        self.finder.setAccessibleName("Search Joints")
        self.finder.textChanged.connect(self._filter)
        lay.addWidget(self.finder)
        self.tree = _Tree()
        self.tree.setStyleSheet("QTreeWidget::item { padding: 1px 2px; min-height: 18px; }")
        self.tree.setObjectName(f"{name}_tree")
        self.tree.setAccessibleName("The body's joints")
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(2)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.setIndentation(11)
        self.tree.setFixedHeight(TALL)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.currentItemChanged.connect(lambda now, _was: None if now is None else self.picked.emit(now.data(0, ROLE)))
        self.tree.itemExpanded.connect(lambda it: self._opened(it, True))
        self.tree.itemCollapsed.connect(lambda it: self._opened(it, False))
        lay.addWidget(self.tree)
        self.rows: list[Row] = []
        self.items: dict[str, QTreeWidgetItem] = {}
        self.shut: Any = None  # rows closed by hand; None: not filled yet

    def fill(self, rows: list[Row], on: str | None, shut=()) -> None:
        """Show ``rows`` (a parent before what hangs from it), with ``on`` picked. ``shut``: rows closed the first time."""
        if self.shut is None:
            self.shut = set(shut)
        with QSignalBlocker(self.tree):
            if rows != self.rows:
                at = self.tree.verticalScrollBar().value()
                self.rows = list(rows)
                self.tree.clear()
                self.items = {}
                for r in rows:
                    up = self.items.get(r.parent or "")
                    it = QTreeWidgetItem([r.label, r.mark])
                    it.setData(0, ROLE, r.joint)
                    c = QColor(TOKENS[r.token])
                    if r.dim:
                        c.setAlpha(90)
                    it.setForeground(0, c)
                    it.setForeground(1, QColor(TOKENS["text.dim"]))
                    it.setToolTip(0, r.joint)
                    (up.addChild if up is not None else self.tree.addTopLevelItem)(it)
                    self.items[r.joint] = it
                self._filter(self.finder.text())
                self.tree.verticalScrollBar().setValue(at)
            now = self.items.get(on or "")
            if now is not self.tree.currentItem():
                self.tree.setCurrentItem(now)  # ty: ignore[invalid-argument-type]
                if now is not None:
                    self.tree.scrollToItem(now)
            up = now.parent() if now is not None else None
            while up is not None:  # what is picked on the body is seen here too
                up.setExpanded(True)
                self.shut.discard(up.data(0, ROLE))
                up = up.parent()

    def _opened(self, it, on: bool) -> None:
        if not self.finder.text():
            (self.shut.discard if on else self.shut.add)(it.data(0, ROLE))

    def _filter(self, text: str) -> None:
        """Only the rows that match, and what they sit under."""
        want = text.strip().lower()

        def go(it) -> bool:
            kids = [go(it.child(i)) for i in range(it.childCount())]
            mine = want in it.text(0).lower() or want in it.data(0, ROLE).lower()
            it.setHidden(not (mine or any(kids)))
            it.setExpanded(any(kids) if want else it.data(0, ROLE) not in (self.shut or ()))
            return mine or any(kids)

        with QSignalBlocker(self.tree):
            for i in range(self.tree.topLevelItemCount()):
                go(self.tree.topLevelItem(i))

    def _menu(self, pos: QPoint) -> None:
        it = self.tree.itemAt(pos)
        if it is not None:
            self.asked.emit(it.data(0, ROLE), self.tree.viewport().mapToGlobal(pos))


__all__ = ["JointTree", "Row"]
