# SPDX-License-Identifier: GPL-3.0-or-later
"""The object list at the top of the sidebar: rows are dragged into groups, out of them, and groups into each other.

Blender's outliner rules (docs/ATTACH.md "Groups"): a drop on a group, or on anything in it, puts the objects there and takes
them out of the group they were dragged from; with Ctrl they stay in that one too. A drop outside every group takes them out.
The list only says what was dropped where (``on_drop``); MainWindow sends the commands and fills the list again."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QItemSelectionModel, QMimeData, QPoint, Qt
from PySide6.QtGui import QColor, QDrag, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QTreeWidget, QTreeWidgetItem

from .theme import TOKENS

MIME = "application/x-orrunfx-rows"


@dataclass(frozen=True)
class Load:
    """What is being dragged: objects or groups, and the group the pressed row is in ("": none)."""

    objects: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    source: str = ""


class ObjectList(QTreeWidget):
    """``object_of(row)`` and ``group_of(row)`` say what a row stands for (None: neither, a heading)."""

    def __init__(self, object_of: Callable[[QTreeWidgetItem], str | None], group_of: Callable[[QTreeWidgetItem], str | None]):
        super().__init__()
        self.object_of, self.group_of = object_of, group_of
        self.on_drop: Callable[[Load, str, bool], None] | None = None  # (what, the group it goes in or "", keep it where it was too)
        self.can_drop: Callable[[Load, str], bool] = lambda _load, _to: True
        self.load: Load | None = None
        self._over: str | None = None  # the group a drop would go in ("": out of every group); None: no drag
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(False)  # a drop goes in a group, never between two rows
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)

    def selectionCommand(self, index, event=None):  # noqa: N802 - Qt's name
        """A click on an eye or a camera only switches it: what is selected, and its settings, stay."""
        if index.isValid() and index.column() in (1, 2) and event is not None and event.type() in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseMove):  # fmt: skip
            return QItemSelectionModel.SelectionFlag.NoUpdate
        return super().selectionCommand(index, event)

    # -- what is dragged -----------------------------------------------------------------------------------------
    def home(self, it: QTreeWidgetItem | None) -> str:
        """The group a row is shown in, or the group it is; "" outside every group."""
        while it is not None:
            if name := self.group_of(it):
                return name
            it = it.parent()
        return ""

    def picked_up(self) -> Load | None:
        """What the drag that starts now carries: a group when its row was pressed, else the picked objects."""
        now = self.currentItem()
        if now is None:
            return None
        rows = self.selectedItems()
        if group := self.group_of(now):
            names = [g for it in rows if (g := self.group_of(it))] or [group]
            return Load(groups=tuple(dict.fromkeys(names)), source=self.home(now.parent()))
        keys = [k for it in rows if not self.group_of(it) and (k := self.object_of(it))]
        return Load(objects=tuple(dict.fromkeys(keys)), source=self.home(now)) if keys else None

    def startDrag(self, _actions) -> None:  # noqa: N802 - Qt's name
        self.load = self.picked_up()
        if self.load is None:
            return
        drag, data = QDrag(self), QMimeData()
        data.setData(MIME, b"rows")
        drag.setMimeData(data)
        try:
            drag.exec(Qt.DropAction.MoveAction | Qt.DropAction.CopyAction, Qt.DropAction.MoveAction)
        finally:
            self.load = None
            self._light(None)

    # -- where it goes -------------------------------------------------------------------------------------------
    def _to(self, at: QPoint) -> str:
        return self.home(self.itemAt(at))

    def _ours(self, e) -> bool:
        return self.load is not None and e.mimeData().hasFormat(MIME)

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        e.acceptProposedAction() if self._ours(e) else e.ignore()

    def dragMoveEvent(self, e) -> None:  # noqa: N802
        if self.load is None or not self._ours(e):
            e.ignore()
            return
        super().dragMoveEvent(e)  # scrolls near an edge
        at = e.position().toPoint()
        to = self._to(at)
        if self.can_drop(self.load, to):
            self._light(to)
            e.accept()
        else:
            self._light(None)
            e.ignore()

    def dragLeaveEvent(self, e) -> None:  # noqa: N802
        self._light(None)
        super().dragLeaveEvent(e)

    def dropEvent(self, e) -> None:  # noqa: N802
        """Never Qt's own move of rows: the list is filled again from the scene."""
        load, to = self.load, self._to(e.position().toPoint())
        self._light(None)
        if load is None or not self._ours(e) or not self.can_drop(load, to):
            e.ignore()
            return
        e.accept()
        if self.on_drop is not None:
            self.on_drop(load, to, bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier))

    def _light(self, group: str | None) -> None:
        if group != self._over:
            self._over = group
            self.viewport().update()

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self._over is None:
            return
        p = QPainter(self.viewport())
        p.setPen(QPen(QColor(str(TOKENS["text.hi"])), 1))
        r = self.viewport().rect()
        if self._over:
            row = next((it for it in self._rows() if self.group_of(it) == self._over), None)
            r = self.visualItemRect(row) if row is not None else r
            r.setLeft(0)
            r.setRight(self.viewport().width())
        p.drawRect(r.adjusted(0, 0, -1, -1))
        p.end()

    def _rows(self):
        todo = [it for i in range(self.topLevelItemCount()) if (it := self.topLevelItem(i)) is not None]
        while todo:
            it = todo.pop()
            yield it
            todo += [c for k in range(it.childCount()) if (c := it.child(k)) is not None]


__all__ = ["Load", "ObjectList"]
