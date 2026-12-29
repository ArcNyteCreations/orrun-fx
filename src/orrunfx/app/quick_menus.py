# SPDX-License-Identifier: GPL-3.0-or-later
"""Fewer clicks in the menus, as in Blender: a right click in the view opens the Object menu, a letter typed in an open menu
searches everything in it, and a row shows the key that does the same (docs/UI_DESIGN.md)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QAction, QCursor
from PySide6.QtWidgets import QMenu
from shiboken6 import isValid

from . import keymap as KM
from .palette import Entry

_TIP_KEY = re.compile(r"\(([^()]+)\)$")
OWN_KEYS: dict[str, str] = {}  # a view key the app came with -> the user's ("": none); set by prefs_apply.py
_KEYS = {k.keys for k in KM.KEYMAP if k.status == "live"}


def tip_key(a: QAction) -> str:
    """The key a row's tip ends with, "(Shift+D)", when the keymap knows it and Qt does not show it already."""
    if not a.shortcut().isEmpty():
        return ""
    m = _TIP_KEY.search((a.property("plainTip") or a.toolTip()).strip())
    if m is None or m.group(1).replace("Numpad ", "Num+") not in _KEYS:
        return ""
    return OWN_KEYS.get(m.group(1), m.group(1))


def leaves(menu: QMenu, under: str = "") -> Iterator[tuple[QAction, str]]:
    """(row, the submenus it is in) of everything a menu can do now; submenus that fill as they open are filled."""
    for a in menu.actions():
        sub = a.menu()
        if a.isSeparator() or not a.isVisible():
            continue
        if sub is None:
            yield a, under
        elif isinstance(sub, QMenu) and a.isEnabled():
            sub.aboutToShow.emit()
            name = re.split(r"\t| {3}", a.text())[0]  # without the count some rows end with
            yield from leaves(sub, f"{under} › {name}" if under else name)


def entries(menu: QMenu) -> list[Entry]:
    return [Entry(a.text().split("\t")[0], under or menu.title(), a.trigger, a.shortcut().toString() or tip_key(a), a.toolTip(), a.isEnabled())
            for a, under in leaves(menu)]


class QuickMenu(QObject):
    """Gives a menu its key column and its search. ``search`` opens the search box: (entries, hint, text, place)."""

    def __init__(self, menu: QMenu, search: Callable[[list[Entry], str, str, QPoint], None]):
        super().__init__(menu)
        self.menu, self.search, self._lent = menu, search, []
        self._watched: set[QMenu] = set()
        menu.aboutToShow.connect(self._show_keys)
        menu.aboutToHide.connect(self._hide_keys)
        self._watch(menu)

    def _watch(self, menu: QMenu) -> None:
        """The letters typed go to the submenu that is open, so each is listened to."""
        if menu in self._watched:
            return
        self._watched.add(menu)
        menu.installEventFilter(self)
        # (a menu filled anew each time it opens leaves its old submenus deleted)
        menu.aboutToShow.connect(lambda: self._watch_under(menu))

    def _watch_under(self, menu: QMenu) -> None:
        if isValid(self):  # its own menu may be gone while one it watched lives on
            for a in menu.actions():
                if isinstance(m := a.menu(), QMenu) and isValid(m):
                    self._watch(m)

    def _show_keys(self) -> None:
        self._hide_keys()
        for a in self.menu.actions():
            if a.menu() is None and (key := tip_key(a)):
                self._lent.append((a, a.text()))
                a.setText(f"{a.text()}\t{key}")

    def _hide_keys(self) -> None:
        for a, was in self._lent:
            a.setText(was)
        self._lent = []

    def open_search(self, text: str = "") -> None:
        at = self.menu.pos() if self.menu.isVisible() else QCursor.pos()
        for m in self._watched:
            if isValid(m):
                m.close()
        self.search(entries(self.menu), f"Search {self.menu.title()}…", text, at)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.KeyPress and e.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            text = e.text()
            if len(text) == 1 and text.isalnum():
                self.open_search(text)
                return True
        return False
