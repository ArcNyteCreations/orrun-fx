# SPDX-License-Identifier: GPL-3.0-or-later
"""The edit box, its scrub fields and the hover box (Gamma bible "Selection and edit boxes", phase 3).

Selecting an object opens one edit box beside it, on a leader line: its name and type, a few scrub fields for its
most used values, and a row of quick actions. The main action (Lens: every setting) sits on the side of the box
nearest the object, where the leader meets it; the box itself keeps its gap (owner, 2026-12-13). The grip moves the
box, and it stays where it is put for that selection. Hovering an object shows a small read-only box.

Scrub fields: drag sideways to scrub (Shift fine, like the Lens), arrows step (Shift: ten steps), Return or a
click types a number, Esc puts it back. The fill bar is neutral grey; focus is the amber ring (owner: cyan is live
data only). Every target is at least 32 px.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QDoubleValidator, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from ..theme import MIN_TARGET, TOKENS
from .components import GlassFrame, StageButton, ui_font
from .glass import colour
from .selection import (
    GAP,
    Placement,
    SelectionMarks,
    centre_third,
    crosses,
    leader,
    marked,
    place_box,
    target_rect,
    xray_leader,
)

BOX_W = 272  # the edit box's width: a label and three fields side by side, all at least 32 px tall
HOVER_GAP = 12


@dataclass
class FieldDef:
    """One row of an edit box: a value (a number, or a vector shown as X Y Z fields) and its spec."""

    key: str
    label: str
    value: object  # float, or a list for a vector
    spec: object  # core.params.ParamSpec
    axes: tuple[str | None, ...] = field(default=(None,))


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
        d = 0 if self.spec.integer else max(0, min(int(self.spec.decimals), 3))
        return f"{self.value:.{d}f}"

    def shown_text(self, advance, room: float) -> str:
        """The value as it fits the field: fewer decimals before anything is cut (real-app shot, B9: three
        position fields showed "|.250"). The full value is in the tooltip and the Lens."""
        t = self.text()
        d = 0 if self.spec.integer else max(0, min(int(self.spec.decimals), 3))
        while advance(t) > room and d > 0:
            d -= 1
            t = f"{self.value:.{d}f}"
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
        ed.setValidator(QDoubleValidator(ed))
        ed.setFrame(False)
        ed.setStyleSheet(f"background: {TOKENS['glass.textbed']}; color: {TOKENS['text.value']};")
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
            v = float(ed.text().replace(",", "."))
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
        return False

    # -- mouse -------------------------------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._press = (e.position().x(), self.value)
            self.dragging = False
            e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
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
        if was:
            if self.value != start:
                self.committed.emit(self.value)
        else:  # a click without a drag types
            self.start_typing()

    # -- look --------------------------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.fillRect(r, colour(str(TOKENS["field.bed"])))
        f = self.fill()
        if f is not None and f > 0:  # neutral grey, focused or not (owner: cyan is live data only)
            p.fillRect(QRectF(r.left(), r.top(), r.width() * f, r.height()), colour(str(TOKENS["field.fill"])))
        p.setPen(QPen(colour(str(TOKENS["field.edge"])), 1))
        p.drawRect(r)
        if self._edit is None:
            p.setPen(colour(str(TOKENS["text.value"])))
            p.setFont(self.font())
            # numbers sit right, in mono, so a column of them lines up (two-tone rows, v3 mockup)
            box = r.adjusted(4, 0, -6, 0)
            p.drawText(box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       self.shown_text(p.fontMetrics().horizontalAdvance, box.width()))
        if self.hasFocus() or (self._edit is not None):  # focus: amber inside white, as on every control
            p.setPen(QPen(colour(str(TOKENS["focus.outline"])), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
            p.setPen(QPen(colour(str(TOKENS["focus.ring"])), 2))
            p.drawRect(r.adjusted(3, 3, -3, -3))
        p.end()


def key_label(text: str, unit: str = "") -> QLabel:
    """The key half of a two-tone row: the name in the key tone, its unit after it in the tertiary tone. Never
    wraps: a key is a word or two, not a sentence (glass-look judges: no prose in the chrome)."""
    lab = QLabel()
    lab.setTextFormat(Qt.TextFormat.RichText)
    u = f"&nbsp;<span style='color:{TOKENS['text.tertiary']}'>{unit}</span>" if unit else ""
    lab.setText(f"<span style='color:{TOKENS['text.key']}'>{text}</span>{u}")
    lab.setFont(ui_font("size.xs"))
    lab.setWordWrap(False)
    lab.setMinimumHeight(MIN_TARGET)
    lab.setAccessibleName(f"{text} {unit}".strip())
    return lab


class Grip(QWidget):
    """The edit box's header grip: drag to move the box (it stays where it is put for that selection)."""

    moved = Signal(QPoint)  # the box's new top-left, in its parent's coordinates

    def __init__(self, box: QWidget):
        super().__init__(box)
        self.box = box
        self._grab: QPoint | None = None
        self.setObjectName("editBoxGrip")
        self.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
        self.setToolTip("Drag to move the box")
        self.setFixedSize(20, MIN_TARGET)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._grab = e.globalPosition().toPoint() - self.box.pos()
            e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._grab is not None:
            self.moved.emit(e.globalPosition().toPoint() - self._grab)

    def mouseReleaseEvent(self, e) -> None:
        self._grab = None

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        c = colour(str(TOKENS["text.tertiary"]))
        for i in range(3):
            for j in range(2):
                p.fillRect(QRectF(6 + j * 5, 10 + i * 5, 2, 2), c)
        p.end()


class EditBox(GlassFrame):
    """The selected object's box. MainWindow fills it (set_object) and answers its actions; StageSelection
    places it."""

    ACTIONS = (  # (word, tip); the first is the main action
        ("Lens", "Every setting of this object, in the Lens"),
        ("Frame", "Frame this object in the view  (F frames everything)"),
        ("Hide", "Hide this object in the view  (Alt+H shows everything)"),
    )

    def __init__(self, parent: QWidget):
        super().__init__("chrome", parent)
        self.setObjectName("stageEditBox")
        self.setFixedWidth(BOX_W)
        self.name: str | None = None
        self.keys: tuple = ()
        self.near = "left"
        self.flip = False  # the main action at the right end of its row
        self.on_edit: Callable[[str, str, str | None, float], None] | None = None
        self.on_action: Callable[[str, str], None] | None = None
        self.fields: dict[tuple[str, str | None], ScrubField] = {}
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        self._lay = lay
        self.header = QWidget(self)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(int(TOKENS["space.1"]))
        self.grip = Grip(self)
        self.grip.setParent(self.header)
        hl.addWidget(self.grip)
        self.title = QLabel("")
        self.title.setObjectName("editBoxTitle")
        self.title.setFont(ui_font("size.md", bold=True))
        self.kind = QLabel("")
        self.kind.setObjectName("editBoxKind")
        self.kind.setFont(ui_font("size.xs"))
        hl.addWidget(self.title, 1)
        hl.addWidget(self.kind)
        self.body = QWidget(self)
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(int(TOKENS["space.1"]))
        self.grid.setVerticalSpacing(int(TOKENS["space.1"]))
        self.action_row = QWidget(self)
        self._actions_lay = QHBoxLayout(self.action_row)
        self._actions_lay.setContentsMargins(0, 0, 0, 0)
        self._actions_lay.setSpacing(int(TOKENS["space.1"]))
        self.buttons: dict[str, StageButton] = {}
        for word, tip in self.ACTIONS:
            b = StageButton(word, tip)
            b.setObjectName(f"editBox{word}")
            b.clicked.connect(lambda _=False, w=word: self._act(w))
            self.buttons[word] = b
        self.main = self.buttons[self.ACTIONS[0][0]]
        self.main.setProperty("primary", True)
        self._arrange()
        self.hide()

    # -- content -----------------------------------------------------------------------------------------
    def set_object(self, name: str | None, kind: str, fields: list[FieldDef], title: str | None = None) -> None:
        """name: the object the fields and actions act on; None for a many-object selection, which shows only its
        title (multi-select editing is not built: its actions stay off until it is)."""
        keys = tuple((f.key, f.axes) for f in fields)
        if name != self.name:  # a step still waiting lands on the object it was made on, never the next one
            for s in self.fields.values():
                s.flush()
        if name != self.name or keys != self.keys:
            self.name, self.keys = name, keys
            self._build(fields)
        else:
            for f in fields:
                vals = f.value if isinstance(f.value, (list, tuple)) else [f.value]
                for axis, v in zip(f.axes, vals, strict=False):
                    s = self.fields.get((f.key, axis))
                    if s is not None:
                        s.set_value(float(v))
        self.title.setText(title or name or "")
        self.kind.setText(kind)
        for b in self.buttons.values():
            b.setEnabled(name is not None)
        self.setAccessibleName(f"Edit box: {title or name}")
        self._lay.activate()
        self.adjustSize()

    def _build(self, fields: list[FieldDef]) -> None:
        while self.grid.count():
            it = self.grid.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        self.fields = {}
        for row, f in enumerate(fields):  # one row each: the key left, its value(s) right (two-tone, v3 mockup)
            lab = key_label(f.label, getattr(f.spec, "unit", ""))
            lab.setObjectName("editBoxLabel")
            lab.setToolTip(getattr(f.spec, "help", ""))
            self.grid.addWidget(lab, row, 0)
            vals = f.value if isinstance(f.value, (list, tuple)) else [f.value]
            for col, (axis, v) in enumerate(zip(f.axes, vals, strict=False)):
                name = f"{f.label} {axis.upper()}" if axis else f.label
                s = ScrubField(f.spec, float(v), name, self.body)
                s.committed.connect(lambda val, k=f.key, a=axis: self._commit(k, a, val))
                span = 3 if len(f.axes) == 1 else 1
                self.grid.addWidget(s, row, 1 + col, 1, span)
                self.fields[(f.key, axis)] = s
        self.grid.setColumnStretch(0, 0)
        for c in (1, 2, 3):
            self.grid.setColumnStretch(c, 1)
        self.adjustSize()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.adjustSize()  # rows built while hidden are measured only once shown: never squeeze a 32 px target

    def _commit(self, key: str, axis: str | None, value: float) -> None:
        if self.name and self.on_edit is not None:
            s = self.fields.get((key, axis))
            if s is not None and s.spec.integer:  # a whole-number value goes out as one (pieces: 41, not 41.0)
                value = int(round(value))
            self.on_edit(self.name, key, axis, value)

    def _act(self, word: str) -> None:
        if self.name and self.on_action is not None:
            self.on_action(word, self.name)

    def focus_order(self) -> list[QWidget]:
        """Fields top to bottom, left to right, then the actions in their row's order."""
        fs = sorted(self.fields.values(), key=lambda s: (s.y(), s.x()))
        acts = sorted(self.buttons.values(), key=lambda b: b.x())
        return [*fs, *acts]

    # -- the near side: where the main action sits ---------------------------------------------------------
    def set_near(self, near: str, flip: bool) -> None:
        """near: the box's edge facing the object (left, right, top, bottom); flip: for top and bottom, the main
        action goes to the right end of its row (the object is to the right of the box's middle)."""
        if (near, flip) != (self.near, self.flip):
            self.near, self.flip = near, flip
            self._arrange()

    def _arrange(self) -> None:
        while self._actions_lay.count():
            self._actions_lay.takeAt(0)
        right = self.near == "right" or (self.near in ("top", "bottom") and self.flip)
        order = [self.buttons[w] for w, _ in self.ACTIONS]
        if right:
            self._actions_lay.addStretch(1)
            for b in reversed(order):
                self._actions_lay.addWidget(b)
        else:
            for b in order:
                self._actions_lay.addWidget(b)
            self._actions_lay.addStretch(1)
        for w in (self.header, self.body, self.action_row):
            self._lay.removeWidget(w)
        parts = [self.action_row, self.header, self.body] if self.near == "top" else [self.header, self.body,
                                                                                   self.action_row]
        for w in parts:
            self._lay.addWidget(w)
        self._lay.activate()
        self.adjustSize()

    def anchor(self) -> QPointF:
        """Where the leader meets the box, in the parent's coordinates: on the near edge, level with the main
        action (bible: the main action sits where the leader line meets the box)."""
        g = self.geometry()
        m = QRectF(self.main.geometry()).translated(QPointF(self.action_row.pos()))
        c = m.center() + QPointF(g.topLeft())
        if self.near == "left":
            return QPointF(g.left(), c.y())
        if self.near == "right":
            return QPointF(g.right() + 1, c.y())
        if self.near == "top":
            return QPointF(c.x(), g.top())
        return QPointF(c.x(), g.bottom() + 1)


class HoverBox(GlassFrame):
    """Hovering an object: its name and one or two values, read only. No fields, no actions."""

    def __init__(self, parent: QWidget):
        super().__init__("chrome", parent)
        self.setObjectName("stageHoverBox")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width.small"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(0)
        self.label = QLabel("")
        self.label.setObjectName("hoverBoxTitle")
        self.label.setFont(ui_font("size.sm", bold=True))
        self.detail = QLabel("")
        self.detail.setObjectName("hoverBoxDetail")
        self.detail.setFont(ui_font("size.xs", mono=True))
        lay.addWidget(self.label)
        lay.addWidget(self.detail)
        self.name: str | None = None
        self.hide()

    def set_text(self, name: str, detail: str) -> None:
        self.name = name
        self.label.setText(name)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        self.adjustSize()


class StageSelection(QObject):
    """Ties the marks, the edit box and the hover box to the viewport and the Stage frame. MainWindow hands it
    the selection (set_selection) and what is under the mouse (set_hover); it places everything on each frame the
    viewport draws and whenever the frame moves its parts."""

    def __init__(self, viewport: QWidget, stage):
        super().__init__(viewport)
        self.viewport = viewport
        self.stage = stage
        self.marks = SelectionMarks(viewport)
        self.box = EditBox(viewport)
        self.hover_box = HoverBox(viewport)
        for w in (self.box, self.hover_box):
            w.backdrop = stage.backdrop
            stage.backdrop.panels.append(w)
        self.box.grip.moved.connect(self._dragged)
        self.names: list[str] = []
        self.hover: str | None = None
        self.user_pos: dict[str, QPoint] = {}  # selection -> where the user put its box (the grip)
        self.extra_blocked: Callable[[], list[QRect]] = lambda: []  # the tool shelf and anything else floating
        self.placement = None
        self._pending = False
        self.enabled = True
        # marks only, no edit box (1366 x 768 while the Lens shows the same object: never both, panels round)
        self.box_off = False

    # -- what is selected and hovered --------------------------------------------------------------------
    def set_selection(self, names: list[str], kind: str = "", fields: list[FieldDef] | None = None) -> None:
        key = ",".join(names)
        if names != self.names:
            self.user_pos = {k: v for k, v in self.user_pos.items() if k == key}  # a new selection: placed afresh
        self.names = list(names)
        if len(names) == 1 and fields is not None:
            self.box.set_object(names[0], kind, fields)
        elif len(names) > 1:  # many: one box with the count (shared fields come with multi-select editing)
            self.box.set_object(None, kind, [], title=f"{len(names)} objects")
        if self.hover in names:
            self.hover = None
        self.sync()

    def set_hover(self, name: str | None, detail: str = "") -> None:
        if name in self.names:
            name = None  # the selection has its edit box
        if name is not None:
            self.hover_box.set_text(name, detail)
        if name != self.hover:
            self.hover = name
            self.sync()

    # -- placing -----------------------------------------------------------------------------------------
    def request_sync(self) -> None:
        """From the viewport's paint: place on the next turn of the event loop (never move widgets mid-paint)."""
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self, self._run)

    def _run(self) -> None:
        self._pending = False
        self.sync()

    def free(self) -> QRect:
        st = self.stage
        return QRect(QPoint(st.left_x(), st.top_y()), QPoint(st.right_x(), st.floor_y()))

    def compact(self) -> bool:
        """The small-window rules apply (the centre third is kept clear): 1366 x 768 and the like."""
        v = self.viewport
        return bool(self.stage.compact) or v.height() < 860

    def blocked(self) -> list[QRect]:
        st = self.stage
        out = [r.adjusted(-8, -8, 8, 8) for r in st.slots().values()]
        if st.hint.isVisible():
            out.append(st.hint.geometry())
        out += [r for r in self.extra_blocked() if r is not None and not r.isEmpty()]
        if self.compact():
            out.append(centre_third(self.viewport.width(), self.viewport.height()))
        return out

    def rect_of(self, name: str) -> QRectF | None:
        f = getattr(self.viewport, "object_rect", None)
        return f(name) if f is not None else None

    def ring_of(self, name: str) -> QPointF | None:
        """The anchor ring's spot: the clicked surface point (or the pivot) as this frame shows it."""
        f = getattr(self.viewport, "object_anchor", None)
        return f(name) if f is not None else None

    def _dragged(self, pos: QPoint) -> None:
        if not self.names:
            return
        free = self.free()
        x = min(max(pos.x(), free.left()), free.right() - self.box.width() + 1)
        y = min(max(pos.y(), free.top()), free.bottom() - self.box.height() + 1)
        self.user_pos[",".join(self.names)] = QPoint(x, y)
        self.sync()

    def _place(self, target: QRectF | None, free: QRect, blocked: list[QRect]) -> Placement:
        user = self.user_pos.get(",".join(self.names))
        if user is not None:
            r = QRect(user, self.box.size())
            keep = marked(target).adjusted(-GAP + 1, -GAP + 1, GAP - 1, GAP - 1) if target is not None else None
            if keep is None or not QRectF(r).intersects(keep):  # where the user put it, until it would cover the object
                return Placement(r, "user", _near_side(QRectF(r), target))
        return place_box(target, self.box.size(), free, blocked)

    def sync(self) -> None:
        if not self.enabled or not self.viewport.isVisible():
            return
        self.marks.setGeometry(self.viewport.rect())
        rects = [r for r in (self.rect_of(n) for n in self.names) if r is not None]
        target = target_rect(rects)
        free, blocked = self.free(), self.blocked()
        line = None
        if self.names and not self.box_off:
            self.box.adjustSize()
            pl = self._place(target, free, blocked)
            for _ in range(3):  # the near side reorders the box's rows (and may change its height): settle it
                flip = target is not None and target.center().x() > pl.rect.center().x()
                before = self.box.size()
                self.box.set_near(pl.near, flip)
                if self.box.size() == before:
                    break
                pl = self._place(target, free, blocked)
            self.placement = pl
            if self.box.pos() != pl.rect.topLeft():
                self.box.move(pl.rect.topLeft())
            self.box.show()
            ring = self.ring_of(self.names[0]) if len(self.names) == 1 else None
            panels = [QRectF(r) for r in self.stage.slots().values()]
            line = xray_leader(ring, target, QRectF(self.box.geometry()), self.box.anchor(), panels)
        else:
            self.placement = None
            self.box.hide()
        hover_rect = self.rect_of(self.hover) if self.hover else None
        shown = False
        if hover_rect is not None:
            self.hover_box.adjustSize()
            more = [self.box.geometry().adjusted(-8, -8, 8, 8)] if self.box.isVisible() else []
            pl = place_box(hover_rect, self.hover_box.size(), free, blocked + more, gap=HOVER_GAP, cover=2.0)
            # no room beside it, or it would sit on the leader: the brackets alone say what is under the mouse
            if pl.side != "park" and (line is None or not (crosses(line.ring, line.out, QRectF(pl.rect))
                                                        or crosses(line.out, line.end, QRectF(pl.rect)))):
                if self.hover_box.pos() != pl.rect.topLeft():
                    self.hover_box.move(pl.rect.topLeft())
                self.hover_box.show()
                shown = True
        if not shown:
            self.hover_box.hide()
        _stack_on_top([w for w in (self.box, self.hover_box) if w.isVisible()])
        self.marks.set_marks(rects, hover_rect, line)
        self.marks.show()
        kids = [c for c in self.viewport.children()  # (a Vulkan view's own native window doesn't count)
                if isinstance(c, QWidget) and c.objectName() != "vkNativeSurface"]
        if kids and kids[0] is not self.marks:  # under every piece of glass (restacking repaints: only when needed)
            self.marks.lower()

    def hide(self) -> None:
        self.box.hide()
        self.hover_box.hide()
        self.marks.hide()


def _stack_on_top(ws: list[QWidget]) -> None:
    """Put these parts on top, in this order, only when they are not already: every raise restacks and repaints
    the view under it, and the view's next frame places them again (a raise each time would never settle)."""
    if not ws:
        return
    parent = ws[0].parentWidget()
    if parent is None:
        return
    kids = [c for c in parent.children() if isinstance(c, QWidget) and c.isVisible()]
    if kids[-len(ws):] != ws:
        for w in ws:
            w.raise_()


def _near_side(box: QRectF, obj: QRectF | None) -> str:
    """Which edge of a box the user put somewhere faces the object."""
    if obj is None:
        return "left"
    o = marked(obj)
    if box.left() >= o.right():
        return "left"
    if box.right() <= o.left():
        return "right"
    if box.top() >= o.bottom():
        return "top"
    if box.bottom() <= o.top():
        return "bottom"
    return "left" if box.center().x() >= o.center().x() else "right"


__all__ = ["BOX_W", "GAP", "EditBox", "FieldDef", "HoverBox", "ScrubField", "StageSelection"]
