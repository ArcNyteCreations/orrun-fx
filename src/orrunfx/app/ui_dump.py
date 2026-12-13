# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's visible UI as text, so an agent can read the screen without a screenshot.

A screenshot costs an agent ~1-2k tokens and can be misread; this lists what is on screen (panels, buttons,
labels, fields, sliders, menus, the focused widget, open popups) as short lines, at a few hundred tokens.
Agents read this every step and take a picture only when the look itself matters.
"""

from __future__ import annotations

import html
import re

from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTabBar,
    QTextEdit,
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
    from PySide6.QtCore import Qt

    _DIRECT = Qt.FindChildOption.FindDirectChildrenOnly
except (ImportError, AttributeError):  # pragma: no cover
    _DIRECT = None
