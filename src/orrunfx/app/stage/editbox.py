# SPDX-License-Identifier: GPL-3.0-or-later
"""The scrub field the mode panels use, and the marks round the selected object.

Scrub fields: drag sideways to scrub (Shift fine, as in the sidebar), arrows step (Shift: ten steps), Return or a
click types a number, Esc puts it back. The fill bar is neutral grey; focus is the amber ring (owner: cyan is live
data only). Every target is at least 32 px.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QDoubleValidator, QPainter, QValidator
from PySide6.QtWidgets import QLineEdit, QWidget

from ... import lengths
from ..ladder import LadderDrag
from ..theme import MIN_TARGET, TOKENS
from .components import ui_font
from .gamma_style import field_bed
from .paint import colour
from .selection import (
    SelectionMarks,
)


class _Length(QValidator):
    """A length being typed: a number, with a unit or without."""

    def validate(self, text: str, pos: int):
        state = QValidator.State.Acceptable if lengths.parse(text) is not None else (
            QValidator.State.Intermediate if lengths.begun(text) else QValidator.State.Invalid)
        return state, text, pos


BOX_W = 272  # a mode panel's base width: a label and three fields side by side, all at least 32 px tall


class ScrubField(QWidget):
    """A number you drag, step or type. committed(value) fires once per change the user makes: at the end of
    a drag, after typing, or a moment after the last arrow-key step (so a held key is one edit, not fifty)."""

    committed = Signal(float)
    STEP_IDLE_MS = 350

    def __init__(self, spec, value: float, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.spec = spec
        self.value = float(value)
        self._press: tuple[float, float] | None = None
        self.ladder = LadderDrag(self, lambda: self.value, self._set, lambda: (
            0 if spec.integer else int(spec.decimals), float(spec.max) - float(spec.min), float(spec.step)))
        self.dragging = False
        self.setObjectName("scrubField")
        self.setAccessibleName(name)
        unit = f" {spec.unit}" if getattr(spec, "unit", "") else ""
        self.setToolTip(f"{name}{unit}. Drag to scrub (Shift fine), arrows step (Shift ×10), Return to type")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))
        self.setFont(ui_font("size.sm", mono=True))
        self.setMinimumSize(48, MIN_TARGET)
        self._step_timer = QTimer(self)
        self._step_timer.setSingleShot(True)
        self._step_timer.timeout.connect(lambda: self.committed.emit(self.value))
        self._edit: QLineEdit | None = None

    # -- value ------------------------------------------------------------------------------------------
    def sizeHint(self) -> QSize:
        return QSize(72, MIN_TARGET)

    def _clamp(self, v: float) -> float:
        v = min(max(v, float(self.spec.min)), float(self.spec.max))
        if self.spec.integer:
            return float(round(v))
        return round(v, max(int(self.spec.decimals), 0) + 2)  # no 0.11000000000000001 from summed steps

    def set_value(self, v: float) -> None:
        """Show a value from outside (undo, the Lens, a sim frame); never while the user is changing it."""
        if self.dragging or self._edit is not None or self._step_timer.isActive():
            return
        if v != self.value:
            self.value = float(v)
            self.update()

    def text(self) -> str:
        return self._said(0 if self.spec.integer else max(0, min(int(self.spec.decimals), 4)))

    def _said(self, d: int) -> str:
        """The number with ``d`` decimals; a length in the scene's unit, with as many as say the same there."""
        if self.spec.unit != "m":
            return f"{self.value:.{d}f}"
        return f"{self.value / lengths.size():.{lengths.places(d)}f}"

    def shown_text(self, advance, room: float) -> str:
        """The value as it fits the field: fewer decimals before anything is cut (real-app shot, B9: three
        position fields showed "|.250"). The full value is in the tooltip and the Lens."""
        t = self.text()
        d = 0 if self.spec.integer else max(0, min(int(self.spec.decimals), 4))
        while advance(t) > room and d > 0:
            d -= 1
            t = self._said(d)
        return t

    def fill(self) -> float | None:
        """How full the grey bar is (0..1) on the value's usual range, or None when it has no usual range."""
        lo, hi = float(self.spec.soft_min), float(self.spec.soft_max)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            return None
        return min(1.0, max(0.0, (self.value - lo) / (hi - lo)))

    def _set(self, v: float) -> bool:
        v = self._clamp(v)
        if v == self.value:
            return False
        self.value = v
        self.update()
        return True

    # -- keyboard ----------------------------------------------------------------------------------------
    def keyPressEvent(self, e) -> None:
        k = e.key()
        big = 10.0 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        if k in (Qt.Key.Key_Up, Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Left):
            sign = 1.0 if k in (Qt.Key.Key_Up, Qt.Key.Key_Right) else -1.0
            if self._set(self.value + sign * float(self.spec.step) * big):
                self._step_timer.start(self.STEP_IDLE_MS)
            e.accept()
            return
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.start_typing()
            e.accept()
            return
        if e.text() and (e.text().isdigit() or e.text() in "-."):
            self.start_typing(e.text())
            e.accept()
            return
        super().keyPressEvent(e)

    def flush(self) -> None:
        """Commit a step still waiting for its idle moment (before the field goes away or changes object)."""
        if self._step_timer.isActive():
            self._step_timer.stop()
            self.committed.emit(self.value)

    def focusOutEvent(self, e) -> None:
        if self._step_timer.isActive():  # leaving mid-step still keeps the value
            self._step_timer.stop()
            self.committed.emit(self.value)
        self.update()
        super().focusOutEvent(e)

    def focusInEvent(self, e) -> None:
        self.update()
        super().focusInEvent(e)

    # -- typing ------------------------------------------------------------------------------------------
    def start_typing(self, first: str = "") -> None:
        if self._edit is not None:
            return
        ed = QLineEdit(self)
        ed.setObjectName("scrubFieldEdit")
        ed.setFont(self.font())
        ed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ed.setValidator(_Length(ed) if self.spec.unit == "m" else QDoubleValidator(ed))
        ed.setFrame(False)
        ed.setStyleSheet(f"background: {TOKENS['bg.panel']}; color: {TOKENS['text.value']};")
        ed.setGeometry(self.rect().adjusted(4, 4, -4, -4))
        ed.setText(first or self.text())
        if not first:
            ed.selectAll()
        ed.installEventFilter(self)
        ed.editingFinished.connect(self._typed)
        self._edit = ed
        ed.show()
        ed.setFocus(Qt.FocusReason.OtherFocusReason)

    def _typed(self) -> None:
        ed, self._edit = self._edit, None
        if ed is None:
            return
        try:
            v = lengths.parse(ed.text()) if self.spec.unit == "m" else float(ed.text().replace(",", "."))
        except ValueError:
            v = None
        ed.hide()
        ed.deleteLater()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        if v is not None and self._set(v):
            self.committed.emit(self.value)

    def eventFilter(self, obj, e) -> bool:
        if obj is self._edit and e.type() == QEvent.Type.KeyPress and e.key() == Qt.Key.Key_Escape:
            ed, self._edit = self._edit, None  # Esc: the old value stays
            ed.blockSignals(True)
            ed.hide()
            ed.deleteLater()
            self.setFocus(Qt.FocusReason.OtherFocusReason)
            return True
        if obj is self._edit and e.type() == QEvent.Type.MouseButtonDblClick:  # the first click opened it: take the whole number, not a word of it
            obj.selectAll()
            return True
        return False

    # -- mouse -------------------------------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._press = (e.position().x(), self.value)
            self.dragging = False
            self.ladder.press(e.globalPosition().toPoint())
            e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        if self.ladder.move(e.globalPosition().toPoint()):
            self.dragging = True
            return
        dx = e.position().x() - self._press[0]
        if self.dragging or abs(dx) > 3:
            self.dragging = True
            fine = 0.1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
            self._set(self._press[1] + round(dx / 4) * float(self.spec.step) * fine)

    def mouseReleaseEvent(self, e) -> None:
        if self._press is None:
            return
        was, start = self.dragging, self._press[1]
        self._press, self.dragging = None, False
        self.ladder.end()
        if was:
            if self.value != start:
                self.committed.emit(self.value)
        else:  # a click without a drag types
            self.start_typing()

    # -- look --------------------------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        field_bed(p, QRectF(self.rect()), self.hasFocus() or self._edit is not None, self.isEnabled(), self.devicePixelRatioF())
        f = self.fill()
        if f is not None and f > 0:  # a line along its foot says how far it is
            p.fillRect(QRectF(r.left() + 2, r.bottom() - 2, (r.width() - 4) * f, 2), colour(str(TOKENS["slider.fill"])))
        if self._edit is None:
            p.setPen(colour(str(TOKENS["text.value"])))
            p.setFont(self.font())
            # numbers sit right, in mono, so a column of them lines up (two-tone rows, v3 mockup)
            box = r.adjusted(4, 0, -6, 0)
            p.drawText(box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       self.shown_text(p.fontMetrics().horizontalAdvance, box.width()))
        p.end()


class StageSelection(QObject):
    """Ties the selection marks to the viewport. MainWindow hands it the selection (set_selection) and what is under
    the mouse (set_hover); the marks follow on each frame the viewport draws. A click's settings are in the sidebar."""

    def __init__(self, viewport: QWidget, stage):
        super().__init__(viewport)
        self.viewport = viewport
        self.stage = stage
        self.marks = SelectionMarks(viewport)
        self.names: list[str] = []
        self.hover: str | None = None
        self._pending = False
        self.enabled = True

    def set_selection(self, names: list[str]) -> None:
        self.names = list(names)
        if self.hover in names:
            self.hover = None
        self.sync()

    def set_hover(self, name: str | None) -> None:
        if name in self.names:
            name = None  # the selection has its own marks
        if name != self.hover:
            self.hover = name
            self.sync()

    def request_sync(self) -> None:
        """From the viewport's paint: place on the next turn of the event loop (never move widgets mid-paint)."""
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self, self._run)

    def _run(self) -> None:
        self._pending = False
        self.sync()

    def rect_of(self, name: str) -> QRectF | None:
        f = getattr(self.viewport, "object_rect", None)
        return f(name) if f is not None else None

    def sync(self) -> None:
        if not self.enabled or not self.viewport.isVisible():
            return
        self.marks.setGeometry(self.viewport.rect())
        v: Any = self.viewport
        lined = v.outlined - v.unlined if getattr(v, "draws_outline", False) else ()  # (water has no shape of its own to line)
        areas = []
        for pane in v.each_view():  # the live view last
            rects = [r for r in (self.rect_of(n) for n in self.names if n not in lined) if r is not None]
            areas.append((QRectF(*pane.rect) if pane.rect is not None else None, rects, self.rect_of(self.hover) if self.hover else None))
        self.marks.set_marks(*areas[-1][1:])
        self.marks.set_views(areas)
        self.marks.show()
        kids = [c for c in self.viewport.children()  # (a Vulkan view's own native window doesn't count)
                if isinstance(c, QWidget) and c.objectName() != "vkNativeSurface"]
        if kids and kids[0] is not self.marks:  # under every panel (restacking repaints: only when needed)
            self.marks.lower()

    def hide(self) -> None:
        self.marks.hide()


__all__ = ["BOX_W", "ScrubField", "StageSelection"]
