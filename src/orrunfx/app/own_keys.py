# SPDX-License-Identifier: GPL-3.0-or-later
"""The user's own keys inside an editor (Preferences > Keymap). An editor reads the keys the app came with; this turns the key that
was pressed into the one its action came with, before the editor sees it. The window's own shortcuts are QActions and are
rebound directly (prefs_apply.py).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QWidget

from . import keymap as KM


def tables(overrides: dict[str, str]) -> dict[str, dict[str, str | None]]:
    """editor -> {pressed key: the factory key it stands for, None when it does nothing any more}."""
    out: dict[str, dict[str, str | None]] = {}
    rows = [k for k in KM.KEYMAP if k.context != "window" and KM.rebindable(k) and KM.row_id(k) in overrides]
    for k in rows:  # the old key goes quiet
        out.setdefault(k.context, {})[k.keys] = None
    for k in rows:  # unless another action has it now
        if new := overrides[KM.row_id(k)]:
            out[k.context][new] = k.keys
    return out


class OwnKeys(QObject):
    """An event filter of the app: ``contexts`` says which editor a widget is (None: not one of ours)."""

    def __init__(self, parent: QObject, context: Callable[[QWidget], str | None]):
        super().__init__(parent)
        self.context, self.tables = context, {}
        self._sending = False

    def set(self, overrides: dict[str, str]) -> None:
        app, had = QApplication.instance(), bool(self.tables)
        self.tables = tables(overrides)
        if app is not None and bool(self.tables) != had:
            app.installEventFilter(self) if self.tables else app.removeEventFilter(self)

    def stands_for(self, context: str, keys: str) -> tuple[bool, str | None]:
        """(whether the user changed it, the key to act on)."""
        nearer: set[str] = set()  # keys a narrower editor has a meaning of its own for
        for c in KM.parents(context):
            if keys in self.tables.get(c, {}):
                to = self.tables[c][keys]
                return (False, keys) if to in nearer else (True, to)
            nearer |= {k.keys for k in KM.KEYMAP if k.context == c and k.status == "live"}
            if any(k.context == c and k.keys == keys and k.status == "live" for k in KM.KEYMAP):
                return False, keys  # the editor's own key, unchanged, comes before a wider one
        return False, keys

    def eventFilter(self, obj, e) -> bool:  # noqa: N802 - Qt's name
        if self._sending or e.type() not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride) or not isinstance(obj, QWidget):
            return False
        context = self.context(obj)
        if context is None:
            return False
        changed, to = self.stands_for(context, KM.key_text(QKeySequence(e.keyCombination()).toString()))
        if not changed:
            return False
        if e.type() == QEvent.Type.ShortcutOverride:
            e.setAccepted(to is not None)  # the editor's, not a window shortcut's; a key it gave up is the window's again
            return True
        if to is not None:
            c = QKeySequence(to)[0]  # ty: ignore[not-subscriptable]  (PySide6 has it, its type stubs do not)
            text = chr(c.key().value).lower() if 32 < c.key().value < 127 and not c.keyboardModifiers() else ""
            self._sending = True
            try:
                QApplication.sendEvent(obj, QKeyEvent(e.type(), c.key(), c.keyboardModifiers() or Qt.KeyboardModifier.NoModifier, text, e.isAutoRepeat()))
            finally:
                self._sending = False
        return True
