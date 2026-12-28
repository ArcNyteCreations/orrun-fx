# SPDX-License-Identifier: GPL-3.0-or-later
"""What every field in Properties can do beside taking a value (docs/plans/everyday-interface.md, B1 to B3): back to its
default, copy and paste, a mark when it was changed, and presets of the user's own for the whole node.

Right-click a field or its name, or point at it and press Backspace (default), Ctrl+C, Ctrl+V. The keys work on the field
under the mouse while nothing is being typed, as in Blender. The commands are in core/setting_commands.py."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTextEdit,
    QToolButton,
    QWidget,
)

from ..core.commands import CommandError
from ..core.setting_commands import MISSING, PLACE, default_of, same
from .icons import icon
from .theme import TOKENS
from .widgets import ChoiceBox, LinesEdit
from .stage import dialogs as DLG

SCENE = "__settings__"  # the owner of the shot's own settings


@dataclass
class Field:
    """One field: the value it shows, its default (MISSING: it has none) and how a value is sent."""

    widget: QWidget
    label: str
    default: Any
    read: Callable[[], Any]
    write: Callable[[Any], object]
    reset_all: Callable[[], object] | None = None  # a vector's: all its numbers at once

    def usable(self) -> bool:
        return self.widget.isEnabled() and not (isinstance(self.widget, QAbstractSpinBox) and self.widget.isReadOnly())


def shown(w: Any) -> Any:
    """The value a field shows."""
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, ChoiceBox):
        return w.key()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QLineEdit):
        return w.text()
    return w.value()


def show(w: Any, v: Any) -> None:
    """Put ``v`` in a field without sending it."""
    was = w.blockSignals(True)
    try:
        if isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, ChoiceBox):
            w.put(v)
        elif isinstance(w, QComboBox):
            w.setCurrentText(str(v))
        elif isinstance(w, QLineEdit):
            w.setText(str(v))
        elif isinstance(w, LinesEdit):
            w.put(str(v))
        else:
            w.setValue(v)
    finally:
        w.blockSignals(was)


def as_text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def from_text(text: str, like: Any) -> Any:
    """Clipboard text as a value of the same sort as ``like``; None when it is something else."""
    text = text.strip()
    if isinstance(like, str):
        return text
    if isinstance(like, bool):
        return {"true": True, "false": False}.get(text.lower())
    try:
        v = float(text.replace(",", ".") if text.count(",") == 1 and "." not in text else text)
    except ValueError:
        return None
    return v if abs(v) < float("inf") else None


def mark(label: QLabel, changed: bool) -> None:
    """The white bar in front of a changed setting's name (the same bar the object settings have)."""
    label.setProperty("changed", changed)
    label.setIndent(6)  # room for the bar, there or not
    bar = label.findChild(QFrame, "settingChanged")
    if bar is None:
        if not changed:
            return
        bar = QFrame(label)  # (a border in a style sheet is not drawn: the Stage's style draws the frames)
        bar.setObjectName("settingChanged")
        bar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        bar.setStyleSheet(f"background: {TOKENS['text.hi']};")
        bar.setGeometry(0, 4, 2, 16)
    bar.setVisible(changed)


class SettingFields(QObject):
    """MainWindow owns one (``win.setting_fields``)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.app: Any = QApplication.instance()
        self.fields: dict[QWidget, Field] = {}
        self.over: Field | None = None  # the one under the mouse

    # -- what a setting starts as ---------------------------------------------------------------------------------
    def node_of(self, owner: str) -> str | None:
        """The node that holds these settings, or None (the shot's, a joint's, a tool's)."""
        from .main_window import JOINT_OWNER, NODE_OWNER, TOOL_OWNER

        if owner.startswith(NODE_OWNER):
            return owner[len(NODE_OWNER):]
        if owner == SCENE or owner.startswith((TOOL_OWNER, JOINT_OWNER)):
            return None
        try:
            return self.win.engine._node_named(owner)
        except CommandError:
            return None

    def default(self, owner: str, key: str) -> Any:
        from ..core.setting_commands import field_default
        from ..scene.scene import Joint
        from .main_window import CT, JOINT_OWNER, TOOL_OWNER

        if owner.startswith(TOOL_OWNER):
            return CT.defaults(owner[len(TOOL_OWNER):]).get(key, MISSING)
        if owner.startswith(JOINT_OWNER):
            return field_default(Joint, key)
        node = self.node_of(owner)
        if node is not None and (d := default_of(self.win.engine, node, key)) is not MISSING:
            return d
        return default_of(self.win.engine, "" if owner == SCENE else owner, key)

    # -- a row of Properties ----------------------------------------------------------------------------------------
    def add(self, owner: str, key: str, axis: str | None, widget: QWidget, label: QLabel, name: str, value: Any) -> None:
        """A field was built for ``owner``'s setting ``key`` (one number of it with ``axis``)."""
        win = self.win
        whole = self.default(owner, key)
        i = None if axis is None else "xyz".index(axis)
        default = whole
        if i is not None:
            default = whole[i] if isinstance(whole, list) and i < len(whole) else MISSING

        def write(v) -> None:
            show(widget, v)
            win._edit(owner, key, axis, v)

        def reset_all() -> None:
            node = self.node_of(owner)
            if node is not None and not self._animated(node, key):
                win._graph_edit("reset_params", name=node, params=[key])
            else:  # keyed: each number is keyed at this frame, as typing it would
                for a, v in zip("xyz", whole, strict=False):
                    win._edit(owner, key, a, v)

        mark(label, key not in PLACE and whole is not MISSING and not same(value, whole))
        self.track(Field(widget, name, default, lambda: shown(widget), write,
                         reset_all if i is not None and isinstance(whole, list) else None), label)

    def _animated(self, node: str, key: str) -> bool:
        n = self.win.engine.scene.graph["nodes"].get(node, {})
        return any(c.split(".")[0] == key for part in ("anim", "expr") for c in n.get(part, {}))

    def track(self, f: Field, label: QLabel | None = None) -> None:
        """Give ``f`` its keys and, unless it has a menu of its own (``fill`` adds to that), its right-click menu."""
        for w in (f.widget, label):
            if w is None:
                continue
            self.fields[w] = f
            w.installEventFilter(self)
            w.destroyed.connect(lambda _=None, w=w: self._gone(w))
            text = isinstance(w, QLineEdit | LinesEdit)  # keeps its own menu (cut, select all); the name has this one
            if not text and w.contextMenuPolicy() != Qt.ContextMenuPolicy.CustomContextMenu:
                w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                w.customContextMenuRequested.connect(lambda pos, w=w: self.menu(w).popup(w.mapToGlobal(pos)))

    def track_spin(self, spin: Any, label: QLabel | None, name: str, default: Any) -> None:
        """A number field of a panel that sends its own value when editing ends."""
        def write(v) -> None:
            spin.setValue(v)
            spin.editingFinished.emit()

        for w in (spin, spin.lineEdit()):
            w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            w.customContextMenuRequested.connect(lambda pos, w=w: self.menu(spin).popup(w.mapToGlobal(pos)))
        self.track(Field(spin, name, default, spin.value, write), label)

    def _gone(self, w: QWidget) -> None:
        f = self.fields.pop(w, None)
        if f is not None and f is self.over:
            self._leave()

    # -- the menu -----------------------------------------------------------------------------------------------------
    def menu(self, w: QWidget) -> QMenu:
        m = QMenu(self.win)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.fill(m, w)
        return m

    def fill(self, m: QMenu, w: QWidget) -> None:
        """Reset, Copy and Paste for field ``w``, in Blender's words."""
        f = self.fields.get(w)
        if f is None:
            return
        ok, has = f.usable(), f.default is not MISSING and f.default is not None
        if f.reset_all is not None:
            m.addAction("Reset All to Default Values", f.reset_all).setEnabled(ok)
            m.addAction("Reset Single to Default Value\tBackspace", lambda: self.reset(f)).setEnabled(ok and has)
        else:
            m.addAction("Reset to Default Value\tBackspace", lambda: self.reset(f)).setEnabled(ok and has)
        m.addSeparator()
        m.addAction("Copy\tCtrl+C", lambda: self.copy(f))
        m.addAction("Paste\tCtrl+V", lambda: self.paste(f)).setEnabled(ok)

    def reset(self, f: Field) -> None:
        if f.default is MISSING or f.default is None:
            self.win.notice(f"{f.label} has no default")
        elif f.usable():
            f.write(f.default)

    def copy(self, f: Field) -> None:
        text = as_text(f.read())
        QApplication.clipboard().setText(text)
        self.win.notice(f"Copied {text}", 2000)

    def paste(self, f: Field) -> None:
        if not f.usable():
            return
        text = QApplication.clipboard().text()
        w: Any = f.widget
        v = from_text(text, f.read())
        if v is None or (isinstance(w, QComboBox) and w.findText(v) < 0):
            self.win.notice(f"{text[:40]!r} doesn't fit {f.label}" if text else "Nothing to paste")
            return
        if isinstance(w, QAbstractSpinBox):
            v = min(max(v, w.minimum()), w.maximum())
        f.write(v)

    # -- the keys, for the field under the mouse ------------------------------------------------------------------------
    def _leave(self) -> None:
        if self.over is not None:
            self.over = None
            self.app.removeEventFilter(self)

    @staticmethod
    def _typing() -> bool:
        w = QApplication.focusWidget()
        return isinstance(w, QLineEdit | QTextEdit | QPlainTextEdit | QAbstractSpinBox) or (isinstance(w, QComboBox) and w.isEditable())

    def eventFilter(self, obj, e) -> bool:
        t = e.type()
        if t == QEvent.Type.Enter and obj in self.fields:
            if self.over is None:
                self.app.installEventFilter(self)
            self.over = self.fields[obj]
        elif t == QEvent.Type.Leave and self.over is not None and self.fields.get(obj) is self.over:
            self._leave()
        elif t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and self.over is not None:
            do = self._key(e)
            if do is not None and not self._typing() and QApplication.activePopupWidget() is None:
                if t == QEvent.Type.KeyPress:
                    do(self.over)
                e.accept()
                return True
        return False

    def _key(self, e) -> Callable[[Field], None] | None:
        mods = e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if mods == Qt.KeyboardModifier.NoModifier:
            return self.reset if e.key() == Qt.Key.Key_Backspace else None
        if mods == Qt.KeyboardModifier.ControlModifier:
            return {Qt.Key.Key_C: self.copy, Qt.Key.Key_V: self.paste}.get(e.key())
        return None

    # -- the whole node: presets and reset ------------------------------------------------------------------------------
    def presets_button(self, owner: str) -> QToolButton | None:
        """The Presets button of a panel's header, for settings that a node holds; None for others."""
        node = self.node_of(owner)
        if node is None:
            return None
        b = QToolButton()
        b.setObjectName("settingPresets")
        b.setIcon(icon("preset"))
        b.setToolTip("Presets: save these settings under a name, use saved ones, or put all back to their defaults")
        b.setAccessibleName("Presets")
        b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(b)
        m.aboutToShow.connect(lambda: self.fill_presets(m, node))
        b.setMenu(m)
        return b

    def fill_presets(self, m: QMenu, node: str) -> None:
        m.clear()
        n = self.win.engine.scene.graph["nodes"].get(node)
        if n is None:
            return
        kind = n["type"]
        names = [p["name"] for p in self.win.engine.list_setting_presets(kind)["presets"]]
        for name in names:
            m.addAction(name.replace("&", "&&"), lambda name=name: self.win._graph_edit("apply_setting_preset", name=name, to=node))
        if names:
            m.addSeparator()
        m.addAction("Save Preset…", lambda: self.save_preset(node, kind))
        if names:
            sub = m.addMenu("Delete Preset")
            for name in names:
                sub.addAction(name.replace("&", "&&"), lambda name=name: self.delete_preset(name, kind))
        m.addSeparator()
        m.addAction("Reset All to Default Values", lambda: self.win._graph_edit("reset_params", name=node)).setToolTip(
            "Every setting but its place; Ctrl+Z brings them back")

    def save_preset(self, source: str, kind: str, name: str | None = None) -> bool:
        """Keep the settings of ``source`` ("lighting": the shot's lights) under a name; asks for one when none is given."""
        engine = self.win.engine
        if name is None:
            name = DLG.ask_name(self.win, "Save Preset", "Name", go="Save")
            if not name:
                return False
        name = " ".join(name.split())
        taken = {p["name"].lower() for p in engine.list_setting_presets(kind)["presets"]}
        if name.lower() in taken and not DLG.confirm(self.win, "Save Preset", f"Replace the preset {name}?", "Replace", danger=True):
            return False
        try:
            engine.save_setting_preset(name, source, overwrite=True)
        except (CommandError, OSError) as e:
            self.win.notice(f"Not saved: {e}")
            return False
        self.win.notice(f"Preset saved: {name}")
        return True

    def delete_preset(self, name: str, kind: str) -> bool:
        if not DLG.confirm(self.win, "Delete Preset", f"Delete the preset {name}? This can't be undone.", "Delete", danger=True):
            return False
        try:
            self.win.engine.delete_setting_preset(name, kind)
        except (CommandError, OSError) as e:
            self.win.notice(str(e))
            return False
        return True
