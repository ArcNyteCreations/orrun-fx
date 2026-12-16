# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's visible UI as text, so an agent can read the screen without a screenshot.

A screenshot costs an agent ~1-2k tokens and can be misread; this lists what is on screen (panels, buttons,
labels, fields, sliders, menus, the focused widget, open popups) as short lines, at a few hundred tokens.
Agents read this every step and take a picture only when the look itself matters.
"""

from __future__ import annotations

import html
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QGraphicsView,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPlainTextEdit,
    QTabBar,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItemIterator,
    QWidget,
)

TEXT_MAX = 80
_TAG = re.compile(r"<[^>]+>")


def _clip(s: str) -> str:
    s = html.unescape(_TAG.sub("", str(s)))  # rich-text labels: keep the words, drop the markup
    s = " ".join(s.split())
    return s if len(s) <= TEXT_MAX else s[: TEXT_MAX - 1] + "…"


def _flags(w: QWidget) -> str:
    out = []
    if not w.isEnabled():
        out.append("disabled")
    if isinstance(w, QAbstractButton) and w.isCheckable() and w.isChecked():
        out.append("on")
    if w.hasFocus():
        out.append("FOCUS")
    return (" [" + ",".join(out) + "]") if out else ""


def describe(w: QWidget) -> str | None:
    """One line for a widget an artist can see or use, or None for layout-only widgets."""
    name = w.objectName()
    tip = w.toolTip()
    if isinstance(w, QAbstractButton):
        label = w.text() or w.accessibleName() or tip or name
        return f"button {_clip(label)!r}{_flags(w)}" if label else None
    if isinstance(w, QLabel):
        if w.text().strip():
            return f"text {_clip(w.text())!r}"
        return None
    if isinstance(w, QLineEdit):
        return f"field {_clip(w.accessibleName() or w.placeholderText() or name)!r} = {_clip(w.text())!r}{_flags(w)}"
    if isinstance(w, QPlainTextEdit | QTextEdit):
        text = w.toPlainText()
        return f"textbox {_clip(name)!r} ({len(text.splitlines())} lines) last: {_clip(text.splitlines()[-1] if text else '')!r}"
    if isinstance(w, QComboBox):
        return f"choice {_clip(w.accessibleName() or tip or name)!r} = {_clip(w.currentText())!r}{_flags(w)}"
    if isinstance(w, QAbstractSpinBox):
        return f"number {_clip(w.accessibleName() or tip or name)!r} = {_clip(w.text())}{_flags(w)}"
    if isinstance(w, QAbstractSlider):
        return f"slider {_clip(w.accessibleName() or tip or name)!r} = {w.value()} ({w.minimum()}..{w.maximum()}){_flags(w)}"
    if isinstance(w, QTabBar):
        tabs = [w.tabText(i) for i in range(w.count())]
        cur = w.tabText(w.currentIndex()) if w.count() else ""
        return f"tabs {_clip(', '.join(tabs))} (current {cur!r})"
    return None


ROWS_MAX = 40


def _row_lines(w: QWidget, root: QWidget | None, depth: int) -> list[str]:
    """The visible rows of a tree or list (Find, Ctrl+K results): text, selected, click point."""
    pad = "  " * depth
    rows: list[tuple[str, int, object]] = []
    if isinstance(w, QTreeWidget):
        it = QTreeWidgetItemIterator(w)
        while it.value() is not None and len(rows) < ROWS_MAX:
            item, d, p = it.value(), 0, it.value().parent()
            while p is not None:
                d, p = d + 1, p.parent()
            if not item.isHidden() and all(not a.isHidden() and a.isExpanded() for a in _ancestors(item)):
                rows.append((item.text(0), d, item))
            it += 1
        rect = w.visualItemRect
    else:
        # a row drawn by a widget (Ctrl+K results) has no text of its own: its accessible text names it
        rows = [(w.item(i).text() or str(w.item(i).data(Qt.AccessibleTextRole) or ""), 0, w.item(i))
                for i in range(w.count()) if not w.item(i).isHidden()][:ROWS_MAX]
        rect = w.visualItemRect
    name = w.accessibleName() or w.objectName() or ("tree" if isinstance(w, QTreeWidget) else "list")
    more = " (first {ROWS_MAX}; scroll for more)".format(ROWS_MAX=ROWS_MAX) if len(rows) >= ROWS_MAX else ""
    out = [pad + f"rows {_clip(name)!r} ({len(rows)} shown){more}:"]
    for text, d, item in rows:
        flags = []
        if item.isSelected():
            flags.append("selected")
        if not (item.flags() & Qt.ItemIsSelectable):
            flags.append("heading")
        at = ""
        if root is not None:
            g = w.viewport().mapToGlobal(rect(item).center()) - root.mapToGlobal(root.rect().topLeft())
            at = f" @{g.x()},{g.y()}"
        fl = (" [" + ",".join(flags) + "]") if flags else ""
        out.append(pad + "  " + "  " * d + f"row {_clip(text)!r}{fl}{at}")
    return out


def _ancestors(item):
    p = item.parent()
    while p is not None:
        yield p
        p = p.parent()


def _menu_lines(menu: QMenu, root: QWidget | None = None) -> list[str]:
    out = [f"menu {_clip(menu.title() or menu.objectName())!r} open:"]
    for a in menu.actions():
        if a.isSeparator() or not a.isVisible():
            continue
        flags = "" if a.isEnabled() else " [disabled]"
        sc = a.shortcut().toString()
        at = ""
        if root is not None:
            g = menu.mapToGlobal(menu.actionGeometry(a).center()) - root.mapToGlobal(root.rect().topLeft())
            at = f" @{g.x()},{g.y()}"
        out.append(f"  item {_clip(a.text().replace('&', ''))!r}{' ' + sc if sc else ''}{flags}{at}")
    return out


def _graph_lines(view, root: QWidget | None, depth: int) -> list[str]:
    """Nodes in a graph view (items with a ``node`` dict): title, type, flags, where to click them."""
    out = ["  " * depth + f"graph {_clip(view.objectName() or type(view).__name__)!r}"]
    vis = view.viewport().rect()
    for item in view.items():
        node = getattr(item, "node", None)
        if not isinstance(node, dict) or not item.isVisible() or item.parentItem() is not None:
            continue
        c = view.mapFromScene(item.sceneBoundingRect().center())
        if not vis.contains(c):
            continue
        flags = [k for k in ("display", "bypass", "template") if node.get(k)]
        if item.isSelected():
            flags.append("selected")
        line = "  " * (depth + 1) + f"node {_clip(node.get('title') or node.get('name') or '')!r}"
        if node.get("type"):
            line += f" ({_clip(node['type'])})"
        if flags:
            line += " [" + ",".join(flags) + "]"
        if root is not None:
            g = view.viewport().mapToGlobal(c) - root.mapToGlobal(root.rect().topLeft())
            line += f" @{g.x()},{g.y()}"
        out.append(line)
    return out if len(out) > 1 else out[:1] + ["  " * (depth + 1) + "(no nodes in view)"]


def _list_popup_lines(popup: QWidget, root: QWidget | None) -> list[str]:
    """An open drop-down list (a combo box's choices): its rows, the current one marked, with @x,y when asked."""
    from PySide6.QtWidgets import QAbstractItemView

    out: list[str] = []
    for view in popup.findChildren(QAbstractItemView):
        if not view.isVisible() or view.model() is None:
            continue
        model, cur = view.model(), view.currentIndex()
        for r in range(min(model.rowCount(), 60)):
            idx = model.index(r, view.modelColumn() if hasattr(view, "modelColumn") else 0)
            line = f"  item {_clip(idx.data() or '')!r}" + (" [current]" if idx == cur else "")
            rect = view.visualRect(idx)
            if root is not None and rect.isValid() and view.viewport().rect().intersects(rect):
                g = view.viewport().mapToGlobal(rect.center()) - root.mapToGlobal(root.rect().topLeft())
                line += f" @{g.x()},{g.y()}"
            out.append(line)
    return out


def dump(root: QWidget, max_lines: int = 400, coords: bool = False) -> dict:
    """Visible widgets under root grouped by their panel, plus open popups and the focused widget."""
    lines: list[str] = [f"window {_clip(root.windowTitle())!r} {root.width()}x{root.height()}"]
    seen = 0

    def walk(w: QWidget, depth: int, panel: str) -> None:
        nonlocal seen
        for child in w.findChildren(QWidget, options=_DIRECT):
            if not child.isVisible() or len(lines) >= max_lines:
                continue
            name = child.objectName()
            if isinstance(child, QGraphicsView):  # the node graph: its nodes are items, not widgets
                lines.extend(_graph_lines(child, root if coords else None, depth)[: max(0, max_lines - len(lines))])
                seen += 1
                continue
            if isinstance(child, QTreeWidget | QListWidget):  # rows, named or not (before the panel rule)
                lines.extend(_row_lines(child, root if coords else None, depth)[: max(0, max_lines - len(lines))])
                seen += 1
                continue
            line = describe(child)
            if line is None and name and not name.startswith("qt_") and child.children():
                # a named container is a panel: print it so the lines under it have a home (dropped if empty)
                at = len(lines)
                lines.append("  " * depth + f"[{name}]")
                walk(child, depth + 1, name)
                if len(lines) == at + 1:
                    lines.pop()
                continue
            if line is not None:
                if coords:
                    g = child.mapToGlobal(child.rect().center()) - root.mapToGlobal(root.rect().topLeft())
                    line += f" @{g.x()},{g.y()}"
                lines.append("  " * depth + line)
                seen += 1
            if not isinstance(child, QAbstractSpinBox | QComboBox):  # their inner editors repeat the value
                walk(child, depth, panel)

    walk(root, 1, "")
    app = QApplication.instance()
    popup = app.activePopupWidget() if app else None
    if isinstance(popup, QMenu):
        lines += _menu_lines(popup, root if coords else None)
    elif popup is not None:
        lines.append(f"popup {popup.metaObject().className()} {_clip(popup.objectName())!r}")
        lines += _list_popup_lines(popup, root if coords else None)
    modal = app.activeModalWidget() if app else None
    if modal is not None and modal is not root:
        lines.append(f"dialog {_clip(modal.windowTitle() or modal.objectName())!r} is open")
    focus = app.focusWidget() if app else None
    if focus is not None:
        lines.append(f"focus: {describe(focus) or focus.metaObject().className() + ' ' + repr(focus.objectName())}")
    truncated = len(lines) >= max_lines
    if truncated:
        lines.append(f"... cut at {max_lines} lines; pass max_lines to see more")
    return {"text": "\n".join(lines), "widgets": seen, "truncated": truncated, "source": "app"}


try:  # Qt 6: only direct children, so the walk can keep panel nesting
    _DIRECT = Qt.FindChildOption.FindDirectChildrenOnly
except (ImportError, AttributeError):  # pragma: no cover
    _DIRECT = None
