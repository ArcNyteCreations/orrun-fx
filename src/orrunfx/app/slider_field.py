# SPDX-License-Identifier: GPL-3.0-or-later
"""A number field with a drag slider in front of it: one spin box, a track on the left and the number, which can be
typed, in a box at its right end (Arc, 2026-12-27).

``slider(spin, lo, hi)`` turns any spin box into one. lo to hi is the usual range the track covers; the number may go
past it as far as the spin box allows. The Gamma style paints it and gives the line edit the right end; a field too
narrow for a track stays a plain number box. The value goes out as the spin box's owner already expects: once, when
the drag ends, unless the box says so itself while it moves (``ScrubSpinBox``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any, cast

from PySide6.QtCore import QEvent, QObject, QRect, QRectF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QResizeEvent
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QSlider

from .. import lengths

PROP = "sliderRange"
BOX = 62  # px of the number box
UNIT_BOX = 76  # the same with a unit in it
GAP = 8  # between the track and the number box
MIN_TRACK = 44  # a shorter track says nothing: the field stays a plain number box
KNOB = 6.0  # the knob's radius


def usual_range(spec: Any) -> tuple[float, float] | None:
    """The range a setting's slider covers, or None for one without a usual range (a position, a seed, a name)."""
    if spec.vector or spec.text or spec.toggle or spec.choices:
        return None
    lo, hi = max(float(spec.min), float(spec.soft_min)), min(float(spec.max), float(spec.soft_max))
    unset = (float(spec.soft_min), float(spec.soft_max)) == (-1.0, 1.0)
    if unset and not (math.isfinite(spec.min) and math.isfinite(spec.max) and spec.min <= lo and spec.max >= hi and spec.max - spec.min <= 2.0):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo or (spec.unit == "m" and lo < 0.0):
        return None
    return lo, hi


def slider(spin: QAbstractSpinBox, lo: float, hi: float) -> None:
    """Give ``spin`` a drag slider over lo to hi."""
    first = spin.property(PROP) is None
    spin.setProperty(PROP, [float(lo), float(hi)])
    if first:
        _Drag(spin)
    _lay_out(spin)
    spin.update()


def _lay_out(spin: QAbstractSpinBox) -> None:
    """Move the text to the number box: Qt places it only when the field changes size, and until then it lay over the track and
    took its drags at a third of the pointer's speed (testers, round ten)."""
    QApplication.sendEvent(spin, QResizeEvent(spin.size(), spin.size()))


def shown_range(spin: Any) -> tuple[float, float] | None:
    r = spin.property(PROP) if spin is not None else None
    return (float(r[0]), float(r[1])) if r else None


def split(rect: QRect, spin: Any) -> tuple[QRect, QRect] | None:
    """(track, number box) of a slider field in ``rect``, or None when it has no slider or no room for one."""
    if shown_range(spin) is None:
        return None
    box = UNIT_BOX if spin.suffix().strip() else BOX
    track = rect.width() - box - GAP
    if track < MIN_TRACK:
        return None
    return (QRect(rect.left(), rect.top(), track, rect.height()), QRect(rect.right() + 1 - box, rect.top(), box, rect.height()))


def fraction(spin: Any) -> float:
    lo, hi = shown_range(spin) or (0.0, 1.0)
    return min(1.0, max(0.0, (float(spin.value()) - lo) / (hi - lo)))


def knob_x(track: QRect | QRectF, part: float) -> float:
    return track.left() + KNOB + 1 + (track.width() - 2 * KNOB - 2) * part


class _Drag(QObject):
    """The mouse on the track of one spin box."""

    def __init__(self, spin: Any):
        super().__init__(spin)
        self.spin = spin
        self.start: tuple[float, float, float] | None = None  # where the drag began: x, value, value before the press
        spin.installEventFilter(self)
        spin.lineEdit().installEventFilter(self)  # after the box's own filter, so it is asked first

    def eventFilter(self, obj, e) -> bool:
        kind = e.type()
        if obj is not self.spin:  # the text may lie over the track until Qt places it: the track is still the slider's
            if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease):
                return False
            e = QMouseEvent(kind, obj.mapTo(self.spin, e.position()), e.globalPosition(), e.button(), e.buttons(), e.modifiers())
        if kind == QEvent.Type.Show:
            _lay_out(self.spin)
        if kind == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
            return self._press(e)
        if self.start is None:
            return False
        if kind == QEvent.Type.MouseMove:
            self._to(e)
            return True
        if kind == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
            self._end()
            return True
        if kind == QEvent.Type.ShortcutOverride and cast(QKeyEvent, e).key() == Qt.Key.Key_Escape:
            e.accept()
            return True
        if kind == QEvent.Type.KeyPress and cast(QKeyEvent, e).key() == Qt.Key.Key_Escape:  # given up: the value it had
            self._show(self.start[2])
            self._end()
            return True
        return False

    def _press(self, e) -> bool:
        s, parts = self.spin, split(self.spin.rect(), self.spin)
        if parts is None or not s.isEnabled() or s.isReadOnly() or not parts[0].contains(e.position().toPoint()):
            return False
        s.interpretText()
        s.setFocus(Qt.FocusReason.OtherFocusReason)
        x, was = e.position().x(), float(s.value())
        s.dragging = True
        self.start = (x, was, was)
        if abs(x - knob_x(parts[0], fraction(s))) > KNOB + 2:  # beside the knob: it comes to the pointer
            self._show(self._at(x, parts[0]))
            self.start = (x, float(s.value()), was)
        s.update()
        return True

    def _at(self, x: float, track: QRect) -> float:
        lo, hi = shown_range(self.spin) or (0.0, 1.0)
        return lo + (hi - lo) * min(1.0, max(0.0, (x - track.left() - KNOB - 1) / max(1.0, track.width() - 2 * KNOB - 2)))

    def _to(self, e) -> None:
        parts = split(self.spin.rect(), self.spin)
        if parts is None or self.start is None:
            return
        lo, hi = shown_range(self.spin) or (0.0, 1.0)
        fine = 0.1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        span = max(1.0, parts[0].width() - 2 * KNOB - 2)
        v = self.start[1] + (e.position().x() - self.start[0]) / span * (hi - lo) * fine
        self._show(min(max(v, min(lo, self.start[1])), max(hi, self.start[1])))

    def _show(self, v: float) -> None:
        s = self.spin
        if hasattr(s, "_scrub"):  # it knows how to show a value while the mouse drags
            s._scrub(v)
        else:
            was = s.blockSignals(True)
            s.setValue(round(v) if isinstance(s.value(), int) else v)
            s.blockSignals(was)
        s.update()

    def _end(self) -> None:
        s = self.spin
        start, self.start = self.start, None
        s.dragging = False
        s.update()
        if start is None or s.value() == start[2]:
            return
        if getattr(s, "send_once", True):  # its owner has not heard a word of the drag
            s.valueChanged.emit(s.value())
        s.editingFinished.emit()


_NUMBER = re.compile(r"[-+]?(?:\d+[.,]?\d*|[.,]\d+)")
_LENGTH = re.compile(r"\d\s*(mm|cm|km|mi|m|in|ft)\s*$")


def number_in(text: str, shown: str = "") -> float | None:
    """The number someone typed over ``shown``. A length comes back in metres: a bare number has the unit that was shown."""
    m = _NUMBER.search(text)
    if m is None:
        return None
    unit = _LENGTH.search(text) or _LENGTH.search(shown)
    return float(m[0].replace(",", ".")) * (lengths.UNITS[unit[1]] if unit else 1.0)


class NumberBox(QLineEdit):
    """The number beside a QSlider, which can be typed: what is typed moves the slider as one finished drag, so its
    owner hears what it hears from the mouse. ``ticks`` turns the typed number into the slider's own value.
    ``words`` makes the box say the slider's value by itself; without it the owner sets the text, as on a label."""

    def __init__(self, of: QSlider, ticks: Callable[[float], float] = float, words: Callable[[int], str] | None = None, width: int = 62):
        super().__init__()
        self.of, self.ticks, self.words = of, ticks, words
        self.setObjectName("sliderNumber")
        self.setFixedWidth(width)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip(of.toolTip())
        self.setAccessibleName(f"{of.accessibleName() or of.toolTip()} (number)")
        self._said = ""
        self.editingFinished.connect(self._typed)
        of.installEventFilter(self)
        if words is not None:
            self._follow()

    def setText(self, arg__1: str | None, /) -> None:  # noqa: N802 - Qt's name
        self._said = text = arg__1 or ""
        if not (self.hasFocus() and self.isModified()):
            super().setText(text)
            self.setCursorPosition(0)

    def _follow(self) -> None:
        self.setEnabled(self.of.isEnabled())
        if self.words is not None and (text := self.words(self.of.value())) != self._said:
            self.setText(text)

    def eventFilter(self, obj, e) -> bool:
        if e.type() in (QEvent.Type.Paint, QEvent.Type.EnabledChange):  # also when its value was set without a signal
            self._follow()
        elif e.type() == QEvent.Type.ToolTipChange:
            self.setToolTip(self.of.toolTip())
        return False

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        self._fresh = e.reason() == Qt.FocusReason.MouseFocusReason
        if not self._fresh:
            self.selectAll()

    _fresh = False

    def mouseReleaseEvent(self, e) -> None:
        super().mouseReleaseEvent(e)
        if self._fresh and not self.hasSelectedText():  # the click that enters the box picks the whole number
            self.selectAll()
        self._fresh = False

    def mouseDoubleClickEvent(self, _e) -> None:
        self.selectAll()  # the whole number, not the digits on one side of its point

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape and self.isModified():
            super().setText(self._said)
            self.selectAll()
            return
        super().keyPressEvent(e)

    def _typed(self) -> None:
        if not self.isModified():
            return
        v = number_in(self.text(), self._said)
        self.setModified(False)
        super().setText(self._said)
        if v is None or not self.of.isEnabled():
            return
        at = min(max(round(self.ticks(v)), self.of.minimum()), self.of.maximum())
        if at != self.of.value():
            self.of.setSliderDown(True)
            self.of.setValue(at)
            self.of.setSliderDown(False)


__all__ = ["NumberBox", "fraction", "knob_x", "number_in", "shown_range", "slider", "split", "usual_range"]
