# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens's Shapes section (F4): every shape node that went into the selected field node, in order.

Each row names the shape as the object list does, says whether it adds material or cuts it, and has
Hide and Solo toggles that only change what the viewport shows (``MainWindow.set_shape_view``). Dragging a
cutter up or down reorders the wires into its Boolean's B input (``field_reorder``, one undo step):
each cutter is taken away in turn, so the order decides which one owns a face where two overlap.
Double-click a row to select that shape node.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QToolButton, QWidget

from ..core import scene_objects as SO
from .icons import icon
from .widgets import PropPanel

NAME_ROLE = Qt.UserRole + 1


class ShapeList(QListWidget):
    """The rows; a drop asks the window to reorder the moved shape's Boolean inputs."""

    def __init__(self, window, node: str, rows: list[dict]):
        super().__init__()
        self.setObjectName("shapeList")
        self.window_, self.node, self.rows = window, node, {r["name"]: r for r in rows}
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        hidden, solo = window.shape_view.get(node, (set(), None))
        graph = window.engine.scene.graph
        for r in rows:
            it = QListWidgetItem()
            it.setData(NAME_ROLE, r["name"])
            it.setToolTip(f"{SO.node_name(graph, r['name'])} ({r['type'].replace('_', ' ')}): "
                          f"{'adds material' if r['adds'] else 'cuts material away'}"
                          + (f", wired into {SO.node_name(graph, r['boolean'])} {r['input'].upper()}" if r["boolean"] else ""))
            self.addItem(it)
            self.setItemWidget(it, self._row(r, r["name"] in hidden, solo == r["name"]))
        self.setFixedHeight(min(10, max(1, len(rows))) * 26 + 4)
        self.itemDoubleClicked.connect(lambda it: window.pick_node(it.data(NAME_ROLE)))

    def _row(self, r: dict, hidden: bool, solo: bool) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(8, 0, 4, 0)
        lay.setSpacing(4)
        mark = QLabel("+" if r["adds"] else "−")
        mark.setObjectName("mono")
        mark.setFixedWidth(12)
        mark.setToolTip("adds material" if r["adds"] else "cuts material away")
        lay.addWidget(mark)
        lab = QLabel(SO.node_name(self.window_.engine.scene.graph, r["name"]))
        lab.setObjectName("shapeName")
        lay.addWidget(lab, 1)
        kind = QLabel(r["type"].replace("field_", "").replace("_", " "))
        kind.setObjectName("faint")
        lay.addWidget(kind)
        hide = QToolButton()
        hide.setObjectName("shapeHide")
        hide.setCheckable(True)
        hide.setChecked(hidden)
        hide.setIcon(icon("hide_on" if hidden else "hide_off"))
        hide.setToolTip(f"Hide {lab.text()} in the viewport (view only: the scene keeps it)")
        hide.toggled.connect(lambda on, n=r["name"]: self._hide(n, on))
        lay.addWidget(hide)
        so = QToolButton()
        so.setObjectName("shapeSolo")
        so.setCheckable(True)
        so.setChecked(solo)
        so.setText("Solo")
        so.setToolTip(f"Show only {lab.text()} in the viewport (view only)")
        so.toggled.connect(lambda on, n=r["name"]: self._solo(n, on))
        lay.addWidget(so)
        return w

    def _hide(self, name: str, on: bool) -> None:
        hidden, _ = self.window_.shape_view.get(self.node, (set(), None))
        hidden = set(hidden) | {name} if on else set(hidden) - {name}
        self.window_.set_shape_view(self.node, hidden=hidden)

    def _solo(self, name: str, on: bool) -> None:
        self.window_.set_shape_view(self.node, solo=name if on else None)

    def order(self) -> list[str]:
        return [self.item(i).data(NAME_ROLE) for i in range(self.count())]

    def dropEvent(self, e):
        moved = self.currentItem().data(NAME_ROLE) if self.currentItem() else None
        super().dropEvent(e)
        r = self.rows.get(moved)
        if r is None or not r["boolean"] or r["input"] != "b":
            self.window_.notice("Only cutters wired into the same Boolean's B input can be reordered", 3000)
            self.window_._fill_props()
            return
        order = [n for n in self.order() if self.rows[n]["boolean"] == r["boolean"] and self.rows[n]["input"] == "b"]
        self.window_.reorder_shapes(r["boolean"], order)


def build(window, node: str) -> PropPanel | None:
    """The Shapes section for field node ``node`` (None when it isn't a field or has a single shape)."""
    from ..fields import shapes as SH

    try:
        f = window.engine.field(node, float(window.slider.value()))
    except Exception:  # noqa: BLE001 - a field that doesn't cook shows no list; its error shows elsewhere
        return None
    if f is None:
        return None
    nodes = window.engine.scene.graph["nodes"]
    rows = [r for r in SH.rows(f, window.engine.scene.graph)  # what an edit made is in Edit Mode's list of edits
            if nodes.get(r["name"].split(":")[0], {}).get("type") != "field_edit"]
    if len(rows) < 2:
        return None
    panel = PropPanel("Shapes")
    window.shape_list = ShapeList(window, node, rows)
    panel.body_layout.addWidget(window.shape_list)
    tip = QLabel("Hide and Solo change only the view. Drag a cutter to change which cuts first; double-click "
                 "to select it.")
    tip.setObjectName("faint")
    tip.setWordWrap(True)
    panel.body_layout.addWidget(tip)
    return panel


__all__ = ["ShapeList", "build"]
