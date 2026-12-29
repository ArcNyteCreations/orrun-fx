# SPDX-License-Identifier: GPL-3.0-or-later
"""R while posing: the picked bone turns with the mouse until a click or Return keeps it, about X, Y or Z when asked, by a typed
number of degrees, as Blender's pose mode does. Rig mode's bones and a character's joints both use it."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

AXES = {Qt.Key.Key_X: 0, Qt.Key.Key_Y: 1, Qt.Key.Key_Z: 2}


class TurnKeys(QObject):
    """``show(axis, degrees)`` draws the turn about a direction of the scene; ``keep()`` and ``drop()`` end it."""

    def __init__(self, win, who: str, pivot, show: Callable[[np.ndarray, float], Any], keep: Callable[[], Any], drop: Callable[[], Any]):
        super().__init__(win)
        self.win, self.who, self.pivot = win, who, np.asarray(pivot, float)
        self.show, self.keep, self.drop = show, keep, drop
        self.axis: int | None = None
        self.typed, self.turned, self.on = "", 0.0, True
        self.at = QPointF(win.viewport.mapFromGlobal(QCursor.pos()))
        win.viewport.setFocus()
        app: Any = QApplication.instance()
        app.installEventFilter(self)
        self.update()

    def degrees(self) -> float:
        try:
            return float(self.typed)
        except ValueError:
            return self.turned

    def update(self) -> None:
        f = np.asarray(self.win.viewport.camera.basis()[0], float)
        axis, deg = (-f, self.degrees()) if self.axis is None else (np.eye(3)[self.axis], self.degrees())
        if self.axis is not None and not self.typed and float(axis @ f) > 0:
            deg = -deg  # the far side: it still follows the mouse
        self.show(axis, deg)
        about = "" if self.axis is None else f" about {'XYZ'[self.axis]}"
        self.win.notice(f"Rotate {self.who}   {deg:+.1f}°{about}{f'   [{self.typed}]' if self.typed else ''}   ·   click or Return keeps it, "
                        "Esc or right-click cancels, X Y Z an axis, digits an angle", 600000)  # fmt: skip

    def end(self, kept: bool) -> None:
        if not self.on:
            return
        self.on = False
        app: Any = QApplication.instance()
        app.removeEventFilter(self)
        (self.keep if kept else self.drop)()
        self.win.notice(f"Rotated {self.who}" if kept else f"{self.who} is back where it was", 2500)
        self.deleteLater()

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        t = e.type()
        if not self.on:
            return False
        if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            k = e.key()
            ours = k in AXES or k in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Backspace, Qt.Key.Key_R) or (bool(e.text()) and e.text() in "0123456789.,-")
            if ours and t == QEvent.Type.KeyPress:
                self.key(k, e.text())
            if ours:
                e.accept()
            return ours
        if t in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            if not obj.isWidgetType() and not obj.isWindowType():
                return False
            self.mouse(QPointF(self.win.viewport.mapFromGlobal(e.globalPosition())), e.modifiers())
            if t == QEvent.Type.MouseButtonPress:
                self.end(e.button() == Qt.MouseButton.LeftButton)
            return True
        return False

    def mouse(self, at: QPointF, mods) -> None:
        c = self.win.viewport.project(self.pivot)[0][0]
        a, b = (math.atan2(p.y() - c[1], p.x() - c[0]) for p in (self.at, at))
        self.turned += math.degrees((a - b + math.pi) % (2 * math.pi) - math.pi) * (0.1 if mods & Qt.KeyboardModifier.ShiftModifier else 1.0)
        self.at = at
        self.update()

    def key(self, k, text: str) -> None:
        if k == Qt.Key.Key_Escape:
            return self.end(False)
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return self.end(True)
        if k == Qt.Key.Key_Backspace:
            self.typed = self.typed[:-1]
        elif k in AXES:
            self.axis = None if self.axis == AXES[k] else AXES[k]
        elif text == "-":
            self.typed = self.typed[1:] if self.typed.startswith("-") else "-" + self.typed
        elif k != Qt.Key.Key_R:
            self.typed += text.replace(",", ".")
        self.update()


__all__ = ["TurnKeys"]
