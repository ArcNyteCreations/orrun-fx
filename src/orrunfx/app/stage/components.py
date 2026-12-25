# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared Stage parts. New UI builds from these and never invents a sibling (design system, "Components").

This phase (S0) has the frame parts: GlassFrame, StageButton, Chip, JumpStrip and the state marks. The value
field, Lens section and table arrive with the Lens (S2).
"""

from __future__ import annotations

import re
from html import escape

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygon, QPolygonF, QRegion
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QWidget

from shiboken6 import isValid

from ..theme import MIN_TARGET, TOKENS
from .gamma_style import caps_font, field_bed, mono_font, wants_caps
from .glass import colour, cut_path, l_points, latch_square, paint_glass, paint_latch, paint_obsidian

SEGMENTS = ("first", "mid", "last")  # a StageButton's place in a joined strip (property "seg"); none = on its own

# Every state has its own colour AND shape, so colour never carries meaning alone.
STATES = {
    "cooked": ("state.cached", "■"),
    "cooking": ("state.cooking", "◐"),
    "stale": ("state.stale", "◇"),
    "asleep": ("state.asleep", "○"),
    "warning": ("state.warning", "!"),
    "failed": ("state.error", "×"),
    "live": ("state.live", "●"),
    "agent": ("state.agent", "◆"),
}


def state_mark(state: str) -> tuple[str, str]:
    """(colour, glyph) for a state name."""
    key, glyph = STATES[state]
    return TOKENS[key], glyph


def _px(key: str) -> float:
    """A size token as a number (TOKENS holds strings and numbers)."""
    return float(TOKENS[key])


def _c(key: str):
    """A colour token as a QColor."""
    return colour(str(TOKENS[key]))


FLOOR_PX = 12  # no text is smaller (Gamma bible; Ingrid's re-judge asked for it as a px minimum)


def ui_font(size_key: str = "size.sm", bold: bool = False, mono: bool = False) -> QFont:
    """A font from the tokens: Rajdhani for words, JetBrains Mono for numbers (Stage), never under 12 px."""
    f = QFont()
    families = [x.strip().strip("'") for x in TOKENS["font.mono" if mono else "font.ui"].split(",")]
    families = [x for x in families if x not in ("sans-serif", "monospace")]
    f.setFamilies([*families, "DejaVu Sans Mono" if mono else "DejaVu Sans"])
    f.setPixelSize(max(FLOOR_PX, int(TOKENS[size_key])))
    if mono:
        f.setStyleHint(QFont.Monospace)
    rajdhani = bool(families) and families[0] == "Rajdhani"  # its regular is thin on glass: labels use 600
    if bold:
        f.setWeight(QFont.Bold if rajdhani else QFont.DemiBold)
    elif rajdhani:
        f.setWeight(QFont.DemiBold)
    return f


class GlassFrame(QFrame):
    """A frame painted as Stage glass. tier: chrome (over the shot), plate (holds text you read) or drawer."""

    def __init__(
        self,
        tier: str = "chrome",
        parent: QWidget | None = None,
        cut: float | None = None,
        trim: bool = False,
    ):
        super().__init__(parent)
        self.tier = tier
        self.cut = cut
        self.trim = trim  # the cyan bracket on the cut corner
        self.focused = False
        self.backdrop = None  # glass.Backdrop: the blurred shot behind this panel
        self.adapt = True  # thicken the frost where the shot is bright, so labels on the glass stay readable
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation, True)  # a click between two fields stays here: the view behind would deselect
        self.setAutoFillBackground(False)

    def set_focused(self, on: bool) -> None:
        if on != self.focused:
            self.focused = on
            self.update()

    def paintEvent(self, _event) -> None:
        if self.property("docked"):  # inside another pane's glass: no second pane
            return
        p = QPainter(self)
        behind = self.backdrop.region(self) if self.backdrop is not None else None
        paint_glass(
            p, QRectF(self.rect()), self.tier, self.focused, self.cut, self.trim_shown(), behind, self.adapt
        )
        p.end()

    def trim_shown(self) -> bool:
        """Cyan is rationed (judges r12: trims on every panel): a drawer's corner trim marks the focused drawer
        only; the rail and the title pill keep theirs."""
        return self.trim and (self.focused or self.tier != "drawer")


_KEY = re.compile(r"\s*\(((?:(?:Ctrl|Shift|Alt)\+)*(?:[A-Z0-9/.,]|F\d+|Tab|Space|Home|Esc|Left|Right|Up|Down))\)\s*$")


def name_and_key(name: str, tip: str) -> tuple[str, str]:
    """What an icon is called and the key that does the same, from its name and the "(G)" its tip ends with."""
    m = _KEY.search(tip)
    return name, m.group(1) if m else ""


class NameTag(QLabel):
    """The name and key of the icon under the pointer, beside it and at once; what it does follows if the pointer
    stays (judges, 2026-12-24: a tooltip came late and covered the next icon)."""

    _one: NameTag | None = None

    def __init__(self):
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setObjectName("nameTag")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setMargin(6)
        self.of: QWidget | None = None

    @classmethod
    def show_for(cls, b: StageButton, more: bool = False) -> None:
        if cls._one is None or not isValid(cls._one):  # Qt may have taken it down with the windows
            cls._one = cls()
        cls._one._say(b, more)

    @classmethod
    def drop(cls, b: QWidget | None = None) -> None:
        """Take the tag away (``b``: only when it is this button's)."""
        if cls._one is not None and isValid(cls._one) and (b is None or cls._one.of is b):
            cls._one.of = None
            cls._one.hide()

    def _say(self, b: StageButton, more: bool) -> None:
        name, key = name_and_key(b.name(), b.toolTip())
        words = f"<b>{escape(name)}</b>" + (f"&nbsp;&nbsp;<span style='color:{TOKENS['text.tertiary']}'>{escape(key)}</span>" if key else "")
        tip = _KEY.sub("", b.toolTip())
        if tip == name or tip.startswith(name + ":"):  # "Name: what it does"; a sentence that opens with the name stays whole
            tip = tip[len(name) + 1:].strip()
        more = more and bool(tip)
        if more:
            words += f"<br><span style='font-weight:400; color:{TOKENS['text.dim']}'>{escape(tip[0].upper() + tip[1:])}</span>"
        self.of = b
        self.setFont(ui_font("size.sm"))
        self.setStyleSheet(f"QLabel#nameTag {{ background: {TOKENS['glass.menu']}; color: {TOKENS['text.value']}; "
                           f"border: 1px solid {TOKENS['rim.outer.shade']}; }}")
        self.setWordWrap(more)
        self.setText(words)
        if more:
            self.setFixedWidth(280)
            self.setFixedHeight(self.heightForWidth(280))
        else:
            self.setMinimumSize(0, 0)
            self.setMaximumSize(16777215, 16777215)
            self.adjustSize()
        side, r = b.property("tag"), b.rect()
        at = {"right": QPoint(r.right() + 8, (r.height() - self.height()) // 2 if not more else 0),
              "left": QPoint(-self.width() - 8, (r.height() - self.height()) // 2 if not more else 0),
              "above": QPoint((r.width() - self.width()) // 2, -self.height() - 8)}.get(
                  side, QPoint((r.width() - self.width()) // 2, r.bottom() + 8))
        at = b.mapToGlobal(at)
        screen = b.screen().availableGeometry() if b.screen() is not None else None
        if screen is not None:
            at.setX(max(screen.left() + 2, min(at.x(), screen.right() - self.width() - 2)))
            at.setY(max(screen.top() + 2, min(at.y(), screen.bottom() - self.height() - 2)))
        self.move(at)
        self.show()


class StageButton(QToolButton):
    """A crisp button that acts on press, not release (design system, "Button"). kind "slab" is the chamfered
    Gamma slab of the main L; "flat" is the in-view control (tool shelf, drawers, panels). An icon-only button
    must have a tooltip: it is its name on hover and on keyboard focus.

    Buttons with a popup menu keep Qt's own press handling so the menu opens normally.
    """

    def __init__(
        self,
        text: str = "",
        tip: str = "",
        parent: QWidget | None = None,
        checkable: bool = False,
        kind: str = "flat",
    ):
        super().__init__(parent)
        if kind not in ("slab", "flat"):
            raise ValueError("kind must be 'slab' or 'flat'")
        self.setObjectName("stageButton")
        self.setText(text)
        self.setCheckable(checkable)
        if tip:
            self.setToolTip(tip)
        self.setAccessibleName(text or tip)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setFont(ui_font("size.sm"))
        self._acted = False
        self._flash = False  # lit for a moment on every press, so a press answers at once even if work lags
        self.ready = True  # False: a tool still being built; it stays clickable and says so
        self.hint = (
            ""  # a small right-aligned key or digit, drawn faint (e.g. the verb's key)
        )
        self.kind = kind  # "slab": chamfered, on the main L; "flat": inside the view (bible "Controls")
        self.vertical = False  # sideways label reading bottom to top (the L legs; bible "Layout", owner: kept)

    def setMenu(self, menu) -> None:  # noqa: N802 - Qt's name
        """The menu opens at a click: Qt's own default is a long press, and a click did nothing."""
        super().setMenu(menu)
        if self.popupMode() == QToolButton.ToolButtonPopupMode.DelayedPopup:
            self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

    def set_vertical(self, on: bool) -> None:
        if on != self.vertical:
            self.vertical = on
            self.updateGeometry()
            self.update()

    def text_font(self) -> QFont:
        """The type the words are drawn in: short words in tracked capitals (v3 mockup, glass-look judges), names
        and sentences in their own case; sideways leg words already carry their own capitals."""
        if self.vertical or not wants_caps(self.text(), self):
            return self.font()
        return caps_font(self.font())

    def hint_font(self) -> QFont:
        """Keys and digits beside the words: dim mono, one step down (two-tone, like key/value rows)."""
        return mono_font(int(TOKENS["size.xs"]))

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.text_font())
        w = fm.horizontalAdvance(self.text()) + 2 * self._pad()
        if self.isCheckable() and self.text() and not self.property("tab"):  # room for the latch square: a button never grows when it latches
            w += TOKENS["latch.mark.size"]
        if self.hint:
            w += QFontMetrics(self.hint_font()).horizontalAdvance(self.hint) + TOKENS["space.2"]
        side = max(int(TOKENS["size.row"]), MIN_TARGET)  # every click target is at least 32 px (bible "Targets")
        w = int(w)
        if self.vertical:
            return QSize(side, max(w, side))
        return QSize(max(w, side), side)

    def _pad(self) -> int:
        """Room each side of the words; "dense" (a mode's settings in the sidebar) keeps them close."""
        return int(TOKENS["space.1" if self.property("dense") else "space.3" if self.kind == "slab" else "space.2"])

    def face(self, r: QRectF) -> QRectF:
        """The visible obsidian face of a flat button: a little bigger than its words (owner, 2026-12-14), centred
        in the button, whose whole 32 px stays the click target."""
        fm = QFontMetrics(self.font())
        need = fm.height() + 2 * _px("obsidian.pad")
        if self.vertical:
            w = min(r.width(), max(need, 0.0))
            return QRectF(r.center().x() - w / 2, r.top(), w, r.height())
        h = min(r.height(), max(need, 0.0))
        return QRectF(r.left(), r.center().y() - h / 2, r.width(), h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.isEnabled() and self.menu() is None:
            self._acted = True
            self.flash()
            self.click()
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._acted:
            self._acted = False
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def flash(self) -> None:
        """Answer a press in this frame: a short lit state, then back (the action may take longer)."""
        from PySide6.QtCore import QTimer

        self._flash = True
        self.repaint()
        QTimer.singleShot(140, self, self._unflash)

    def _unflash(self) -> None:
        self._flash = False
        self.update()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and self.isEnabled():
            self.flash()
            if self.menu() is not None:
                self.showMenu()
            else:
                self.click()
            e.accept()
            return
        super().keyPressEvent(e)

    def tagged(self) -> bool:
        """Whether its name shows beside it at once: an icon without words on one of the bars (``tag``: which side)."""
        return bool(self.property("tag")) and not self.text()

    def event(self, e) -> bool:
        if self.tagged():
            if e.type() == QEvent.Type.ToolTip:
                NameTag.show_for(self, more=True)
                return True
            if e.type() in (QEvent.Type.Hide, QEvent.Type.MouseButtonPress, QEvent.Type.WindowDeactivate):
                NameTag.drop(self)
        return super().event(e)

    def enterEvent(self, e) -> None:
        self.update()
        if self.tagged():
            NameTag.show_for(self)
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self.update()
        NameTag.drop(self)
        super().leaveEvent(e)

    def paintEvent(self, _event) -> None:
        """Gamma buttons (bible "Controls"). A press is felt at once: the face drops a pixel, its top highlight
        goes dark and its fill deepens; no fade. A latched button is grey with an amber square at its leading
        edge (owner, 2026-12-14). Focus is an amber ring inside a white one. No cyan: that is live data only."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        down = self.isDown() or self._flash
        on = self.isChecked()
        hover = self.underMouse() and self.isEnabled()
        slab = self.kind == "slab"
        seg = self.property("seg")
        cut = _px("chamfer.button") if slab and seg in (None, "first") else 0.0
        r = QRectF(self.rect()).adjusted(0.5, 0.5 + (1 if down else 0), -0.5, -0.5)  # pressed sinks one pixel
        path = cut_path(r, cut)  # one cut, top left (owner 2026-12-14; glass_tokens: no second cut anywhere)
        if self.property("bare"):  # a close glyph or similar: no face until the pointer is on it (not a web modal)
            if down:
                p.fillRect(r, _c("flat.down"))
            elif hover:
                p.fillRect(r, _c("flat.hover"))
        elif self.property("field"):  # a field-like button (Search): the field bed and edge, words in the key tone
            field_bed(p, QRectF(self.rect()).adjusted(0, 4, 0, -4), False, self.isEnabled(),
                      self.devicePixelRatioF())
            if hover:
                p.fillRect(QRectF(self.rect()).adjusted(1, 5, -1, -5), _c("flat.hover"))
            on = down = False
        elif self.property("quiet") and not (on and self.property("tab")):
            # an icon or a word straight on the L's glass (Blender's tool column): a face only when it says something
            if on and not down:
                cut = _px("chamfer.button")
                path = cut_path(r, cut)
                paint_latch(p, path, r)
            elif down or hover:
                p.fillPath(path, _c("slab.down" if down else "flat.hover"))
        elif slab:
            p.fillPath(path, _c("slab.base"))
            fill, edge = "slab.fill", "slab.edge"
            if down:
                fill, edge = "slab.down", "slab.edge"
            elif on:
                fill = "latch.fill"
            elif hover:
                fill, edge = "slab.hover", "slab.hover.edge"
            elif self.property("primary"):  # the one filled action in a bar (Add)
                fill = "slab.hover"
            if on and not down:
                paint_latch(p, path, r)
            else:
                p.fillPath(path, _c(fill))
            top, bottom = ("slab.down.top", "slab.down.bottom") if down else ("slab.top", "slab.bottom")
            p.setPen(QPen(_c(top), 2 if down else 1))  # the top edge: lit, dark when pressed
            p.drawLine(QPointF(r.left() + cut, r.top() + 1), QPointF(r.right() - 1, r.top() + 1))
            p.setPen(QPen(_c(bottom), 1))
            p.drawLine(QPointF(r.left() + 1, r.bottom() - 1), QPointF(r.right() - 1, r.bottom() - 1))
            p.setPen(QPen(_c(edge), 1))
            if seg in SEGMENTS:  # a joined strip: one outline round the strip, hairline dividers inside it
                x0, y0, x1, y1 = r.left(), r.top(), r.right(), r.bottom()
                p.drawLine(QPointF(x0 + cut, y0), QPointF(x1, y0))
                p.drawLine(QPointF(x0, y1), QPointF(x1, y1))
                if seg == "first":
                    p.drawLine(QPointF(x0, y0 + cut), QPointF(x0, y1))
                    p.drawLine(QPointF(x0, y0 + cut), QPointF(x0 + cut, y0))
                if seg == "last":
                    p.drawLine(QPointF(x1, y0), QPointF(x1, y1))
                if seg != "first":
                    p.setPen(QPen(_c("flat.rule"), 1))
                    p.drawLine(QPointF(x0, y0 + 6), QPointF(x0, y1 - 6))
            else:
                p.drawPath(path)
        else:  # obsidian, a little bigger than its words; the click target round it stays 32 px (bible "Targets")
            r = self.face(r)
            cut = _px("chamfer.button")
            path = paint_obsidian(p, r, cut, down=down, hover=hover, latched=on)
        if self.hasFocus():  # focus: amber inside white, everywhere
            shape = cut_path
            p.setPen(QPen(_c("focus.outline"), 2))
            p.drawPath(shape(r.adjusted(1, 1, -1, -1), max(0, cut - 1)))
            p.setPen(QPen(_c("focus.ring"), 2))
            p.drawPath(shape(r.adjusted(3, 3, -3, -3), max(0, cut - 2)))
        if self.property("field") or (self.property("bare") and not (hover or down)):
            text = "text.key" if self.isEnabled() else "text.disabled"
        elif on or down or hover:
            text = "text.value"
        elif self.isEnabled():
            text = "text" if self.ready else "text.dim"
        else:
            text = "text.disabled"
        if self.vertical and self.text():  # sideways: the content turns, the glass and its cuts do not
            p.translate(r.left(), r.bottom())
            p.rotate(-90)
            r = QRectF(0, 0, r.height(), r.width())
        if on and self.property("tab"):  # the open workspace: lit, with an amber edge along its foot
            p.fillRect(QRectF(r.left() + 1, r.bottom() - 2, r.width() - 2, 2), _c("latch.mark"))
        elif on and not down:  # latched (owner, 2026-12-14): grey fill and an amber square at the leading edge
            m = _px("latch.mark.size")
            if self.text():
                latch_square(p, QRectF(r.left() + 5, r.center().y() - m / 2, m, m))
            else:  # icon only: the square sits in the top-left corner, clear of the icon
                latch_square(p, QRectF(r.left() + 4, r.top() + 4, m - 2, m - 2))
        pad = self._pad()
        lead = pad if self.property("tab") or not (on and self.text()) else max(pad, 5 + _px("latch.mark.size") + _px("space.1") + 2)
        body = r.adjusted(lead, 0, -pad, 0)
        A = Qt.AlignmentFlag
        if self.hint:
            p.setFont(self.hint_font())
            p.setPen(_c("text.tertiary" if self.isEnabled() else "text.disabled"))
            p.drawText(body, A.AlignRight | A.AlignVCenter, self.hint)
        p.setFont(self.text_font())
        p.setPen(_c(text))
        if self.text():
            lead_text = (self.hint or self.property("lead")) and not self.vertical  # sideways labels centre
            align = A.AlignLeft if lead_text else A.AlignHCenter
            words = QFontMetrics(p.font()).elidedText(self.text(), Qt.TextElideMode.ElideRight, int(body.width()) + 2)
            p.drawText(body.adjusted(-2, 0, 2, 0), align | A.AlignVCenter, words)
        elif not self.icon().isNull():
            s = self.iconSize()
            self.icon().paint(p, QRectF(r.center().x() - s.width() / 2, r.center().y() - s.height() / 2,
                                        s.width(), s.height()).toRect())
        p.end()

    def focusInEvent(self, e) -> None:
        """Icon-only buttons say their name when the keyboard reaches them (re-judge: icon legs at 1366)."""
        super().focusInEvent(e)
        if not self.text() and e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                                             Qt.FocusReason.ShortcutFocusReason):
            if self.tagged():
                NameTag.show_for(self)
                return
            from PySide6.QtWidgets import QToolTip

            QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), self.name(), self)

    def focusOutEvent(self, e) -> None:
        NameTag.drop(self)
        super().focusOutEvent(e)

    def name(self) -> str:
        """The word for this button: its text, else its accessible name, else its tooltip."""
        return self.text() or self.accessibleName() or self.toolTip()


class Chip(QFrame):
    """A 24 px chip: a state mark, then text. It always reserves room for its mark, so it never reflows."""

    clicked = Signal()

    def __init__(
        self, text: str = "", state: str | None = None, parent: QWidget | None = None
    ):
        super().__init__(parent)
        self.setObjectName("chip")
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._text = text
        self._state = state
        self.setFont(ui_font("size.sm"))
        self.setFixedHeight(TOKENS["size.row"])
        self.setCursor(Qt.PointingHandCursor)

    def text(self) -> str:
        return self._text

    def state(self) -> str | None:
        return self._state

    def set(self, text: str, state: str | None = None) -> None:
        if (text, state) != (self._text, self._state):
            self._text, self._state = text, state
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(
            fm.horizontalAdvance(self._text)
            + 2 * TOKENS["space.3"]
            + TOKENS["space.2"]
            + 8,
            TOKENS["size.row"],
        )

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.clicked.emit()
            e.accept()
            return
        super().mousePressEvent(e)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        paint_glass(p, QRectF(self.rect()), "plate", cut=TOKENS["chamfer.small"])
        p.setFont(self.font())
        x = TOKENS["space.3"]
        if (
            self._state
        ):  # the mark slot is always reserved, drawn only when there is a state
            c, glyph = state_mark(self._state)
            p.setPen(colour(c))
            p.drawText(QRectF(x - 2, 0, 12, self.height()), Qt.AlignCenter, glyph)
        p.setPen(colour(TOKENS["text"]))
        p.drawText(
            QRectF(x + 8 + TOKENS["space.2"] - 2, 0, self.width(), self.height()),
            Qt.AlignLeft | Qt.AlignVCenter,
            self._text,
        )
        p.end()


class JumpStrip(QWidget):
    """A row of section names in body order, each with a count of its rows; clicking one asks to jump there."""

    jump = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("jumpStrip")
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(TOKENS["space.1"])
        self.buttons: dict[str, StageButton] = {}

    def set_sections(self, sections: list[tuple[str, int]]) -> None:
        for b in self.buttons.values():
            b.deleteLater()
        self.buttons.clear()
        for name, count in sections:
            b = StageButton(name, f"Jump to {name}")
            b.hint = str(count)
            b.clicked.connect(lambda _=False, n=name: self.jump.emit(n))
            self.lay.addWidget(b)
            self.buttons[name] = b
        self.lay.addStretch(1)


class GlassL(GlassFrame):
    """One piece of glass in the shape of an L (bible "Layout"): the main L top left (toolbar arm + verb leg), its
    mirror bottom right (view-info arm + view-mode leg). ``arm`` and ``leg`` are plain holders for the controls;
    StageChrome sizes and places them. Outside the L the widget is masked, so clicks reach the shot."""

    def __init__(self, corner: str, parent: QWidget | None = None):
        super().__init__("chrome", parent)
        if corner not in ("tl", "br"):
            raise ValueError("corner must be 'tl' or 'br'")
        self.corner = corner
        self.arm = QWidget(self)
        self.arm.setObjectName("glassArm")
        self.leg = QWidget(self)
        self.leg.setObjectName("glassLeg")
        for w in (self.arm, self.leg):
            w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.arm_h = 48  # the arm's thickness and the leg's width (StageChrome sets both)
        self.leg_w = 46
        self.points: list[QPointF] = []
        self.rule = 0  # px from the bottom of a line across the arm: panels above it, the strip of buttons under it

    def shape_to(self, w: int, h: int, arm_h: int, leg_w: int) -> None:
        """Size the L: a w x h box, the arm arm_h thick, the leg leg_w wide."""
        if (w, h, arm_h, leg_w) == (self.width(), self.height(), self.arm_h, self.leg_w) and self.points:
            return
        self.arm_h, self.leg_w = arm_h, leg_w
        self.resize(w, h)
        cut = _px("chamfer.l")
        self.points = l_points(w, h, self.corner, arm_h, leg_w, cut)
        poly = QPolygon([QPoint(round(q.x()), round(q.y())) for q in l_points(w + 1, h + 1, self.corner, arm_h,
                                                                            leg_w, cut)])
        self.setMask(QRegion(poly))
        self.update()

    def arm_rect(self) -> QRectF:
        """The arm's box in this widget's coordinates."""
        if self.corner == "tl":
            return QRectF(0, 0, self.width(), self.arm_h)
        return QRectF(0, self.height() - self.arm_h, self.width(), self.arm_h)

    def leg_rect(self) -> QRectF:
        if self.corner == "tl":
            return QRectF(0, 0, self.leg_w, self.height())
        return QRectF(self.width() - self.leg_w, 0, self.leg_w, self.height())

    def paintEvent(self, _event) -> None:
        if not self.points:
            return
        p = QPainter(self)
        behind = self.backdrop.region(self) if self.backdrop is not None else None
        paint_glass(p, QRectF(self.rect()), self.tier, self.focused, _px("chamfer.l"), False, behind,
                    self.adapt, shape=self.points, band=float(TOKENS["rim.width.small"]))
        if self.rule:
            end = self.width() - (self.leg_w if self.height() > self.arm_h + 2 else 0)
            p.fillRect(QRectF(6, self.height() - self.rule, end - 12, 1), _c("flat.rule"))
        p.end()


class SideLabel(QWidget):
    """A quiet sideways label on a leg, reading bottom to top (the verbs still being built)."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._text = text
        self.setFont(ui_font("size.xs"))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:
        self._text = text
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(fm.height() + 4, fm.horizontalAdvance(self._text) + 8)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.translate(0, self.height())
        p.rotate(-90)
        p.setFont(self.font())
        p.setPen(_c("text.faint"))
        p.drawText(QRectF(0, 0, self.height(), self.width()), Qt.AlignmentFlag.AlignCenter, self._text)
        p.end()


class MiniRuler(QWidget):
    """The bottom arm's small scrub ruler (bible "Layout"): ticks over the frame range, the cache range and the
    playhead in cyan (live data), everything else neutral. Click or drag to move the playhead; arrow keys step a
    frame, Shift+arrow ten."""

    scrubbed = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("stageRuler")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Frame ruler")
        self.setToolTip("Drag to scrub; arrow keys step a frame (Shift: ten)")
        self.frame, self.end, self.cached = 0, 0, None
        self.setMinimumSize(48, MIN_TARGET)

    def sizeHint(self) -> QSize:
        return QSize(240, MIN_TARGET)

    def set_range(self, frame: int, end: int, cached: int | None = None) -> None:
        if (frame, end, cached) != (self.frame, self.end, self.cached):
            self.frame, self.end, self.cached = frame, end, cached
            self.update()

    def _x(self, f: float) -> float:
        span = max(1, self.end)
        return 6 + (self.width() - 12) * min(max(f, 0), span) / span

    def _frame_at(self, x: float) -> int:
        span = max(1, self.end)
        return round(min(max((x - 6) / max(1, self.width() - 12), 0.0), 1.0) * span)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.scrubbed.emit(self._frame_at(e.position().x()))
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.scrubbed.emit(self._frame_at(e.position().x()))
            e.accept()
            return
        super().mouseMoveEvent(e)

    def event(self, e) -> bool:
        from PySide6.QtCore import QEvent

        if e.type() == QEvent.Type.ShortcutOverride and e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            e.accept()  # focused, the arrows step this ruler, not the window's frame keys
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        step = 10 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        if e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            f = self.frame + (step if e.key() == Qt.Key.Key_Right else -step)
            self.scrubbed.emit(max(0, min(self.end, f)))
            e.accept()
            return
        super().keyPressEvent(e)

    def set_keys(self, frames) -> None:
        """Frames that hold a key of what is selected: a diamond each."""
        frames = tuple(sorted({round(float(f)) for f in frames}))
        if frames != self.keys:
            self.keys = frames
            self.update()

    keys: tuple[int, ...] = ()

    def step(self) -> int:
        """Frames between two numbers: 1, 2 or 5 times a power of ten, at least 52 px apart."""
        per = max(1, self.end) / max(1, self.width() - 12)
        k = 1
        while True:
            for m in (1, 2, 5):
                if m * k / per >= 52:
                    return m * k
            k *= 10

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        h = self.height()
        base = h - 7
        step = self.step()
        p.setFont(ui_font("size.xs", mono=True))
        fm = p.fontMetrics()
        flag = f"{self.frame}"
        fw = fm.horizontalAdvance(flag) + 8
        fx = round(self._x(self.frame))
        flag_r = QRectF(min(max(0, fx - fw / 2), self.width() - fw), 0, fw, fm.height() + 1)
        minor = max(1, step // 5)
        for f in range(0, self.end + 1, minor):
            x = round(self._x(f))
            tall = f % step == 0
            p.fillRect(x, base - (7 if tall else 4), 1, 7 if tall else 4, _c("text.tertiary" if tall else "rim.outer.shade"))
            if tall:
                w = fm.horizontalAdvance(str(f)) + 2
                r = QRectF(min(max(0, x - w / 2), self.width() - w), 0, w, fm.height() + 1)
                if not r.intersects(flag_r.adjusted(-3, 0, 3, 0)):
                    p.setPen(_c("text.dim"))
                    p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(f))
        p.fillRect(6, base, self.width() - 12, 1, _c("rim.outer.shade"))
        if self.cached is not None and self.end:  # the cache range: live data, so cyan
            p.fillRect(QRectF(6, base + 2, self._x(self.cached) - 6, 3), _c("signal"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_c("latch.mark"))
        for k in self.keys:
            if 0 <= k <= self.end:
                x = self._x(k)
                p.drawPolygon(QPolygonF([QPointF(x, base - 5), QPointF(x + 4, base - 1), QPointF(x, base + 3),
                                         QPointF(x - 4, base - 1)]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.fillRect(QRectF(fx, flag_r.bottom(), 2, h - flag_r.bottom()), _c("signal"))  # the playhead
        p.fillRect(flag_r, _c("signal"))
        p.setPen(QColor("#06090c" if _c("signal").lightness() > 110 else "#ffffff"))
        p.drawText(flag_r, Qt.AlignmentFlag.AlignCenter, flag)
        if self.hasFocus():  # focus: amber inside white, like every control
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c("focus.outline"), 2))
            p.drawRect(QRectF(self.rect()).adjusted(1, 1, -1, -1))
            p.setPen(QPen(_c("focus.ring"), 2))
            p.drawRect(QRectF(self.rect()).adjusted(3, 3, -3, -3))
        p.end()


class HeatScale(QWidget):
    """Heatmap's scale in the bottom arm while the mode is on (bible phase 7): the quantity, its min, the ramp and
    its max. The ramp is the viewport's own (view_modes.ramp), so the colours here are the colours in the shot.
    A click opens the quantity choice (``clicked``)."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("stageHeatScale")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Heatmap scale")
        self.word, self.unit, self.range = "Speed", "", None
        self.setMinimumHeight(MIN_TARGET)
        self.set_scale("Speed", "", None)

    def set_scale(self, word: str, unit: str, rng: tuple[float, float] | None) -> None:
        """``rng`` None: nothing in the frame has the quantity (the scale says so instead of showing numbers)."""
        if (word, unit, rng) == (self.word, self.unit, self.range) and self.toolTip():
            return
        resize = (word, unit) != (self.word, self.unit)
        self.word, self.unit, self.range = word, unit, rng
        lo, hi = self.texts()
        self.setToolTip(f"Heatmap: {word.lower()}" + (f" from {lo} to {hi}" if rng else ", nothing in this frame has it")
                        + ". Click to colour by something else")
        if resize:  # numbers alone never change the size (sizeHint)
            self.updateGeometry()
        self.update()

    def texts(self) -> tuple[str, str]:
        if self.range is None:
            return "no data", ""
        unit = f" {self.unit}" if self.unit else ""
        return f"{self.range[0]:.2g}", f"{self.range[1]:.2g}{unit}"

    BAR = 72  # the ramp's width

    def sizeHint(self) -> QSize:
        """A fixed width for the quantity (the widest numbers it can show), so the arm never re-lays out as the
        frame's min and max change during playback."""
        word = QFontMetrics(ui_font("size.xs")).horizontalAdvance(self.word.upper())
        mono = QFontMetrics(ui_font("size.xs", mono=True))
        unit = f" {self.unit}" if self.unit else ""
        lo, hi = mono.horizontalAdvance("-0.0e+00"), mono.horizontalAdvance("-0.0e+00" + unit)
        return QSize(word + lo + hi + self.BAR + 4 * 6 + 8, MIN_TARGET)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            e.accept()
            return
        super().mousePressEvent(e)

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(e)

    def paintEvent(self, _event) -> None:
        from PySide6.QtGui import QColor, QLinearGradient

        from ..view_modes import ramp
        from .hud import halo_text

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        h, x = self.height(), 4
        lo, hi = self.texts()
        p.setFont(ui_font("size.xs"))
        p.setPen(_c("text.tertiary"))
        fm = p.fontMetrics()
        halo_text(p, QRectF(x, 0, fm.horizontalAdvance(self.word.upper()) + 1, h), Qt.AlignmentFlag.AlignVCenter, self.word.upper())
        x += fm.horizontalAdvance(self.word.upper()) + 6
        p.setFont(ui_font("size.xs", mono=True))
        fm = p.fontMetrics()
        p.setPen(_c("text.value"))
        halo_text(p, QRectF(x, 0, fm.horizontalAdvance(lo) + 1, h), Qt.AlignmentFlag.AlignVCenter, lo)
        x += fm.horizontalAdvance(lo) + 6
        bar = QRectF(x, h / 2 - 4, self.BAR, 8)
        if self.range is not None:
            g = QLinearGradient(bar.left(), 0, bar.right(), 0)
            for i in range(9):
                r, gg, b = ramp(i / 8)
                g.setColorAt(i / 8, QColor.fromRgbF(r, gg, b))
            p.fillRect(bar, g)
        else:  # nothing has it: an empty, outlined bar
            p.setPen(QPen(_c("text.tertiary"), 1))
            p.drawRect(bar.adjusted(0.5, 0.5, -0.5, -0.5))
        x += self.BAR + 6
        p.setPen(_c("text.value"))
        halo_text(p, QRectF(x, 0, fm.horizontalAdvance(hi) + 1, h), Qt.AlignmentFlag.AlignVCenter, hi)
        if self.hasFocus():  # focus: amber inside white, like every control
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c("focus.outline"), 2))
            p.drawRect(QRectF(self.rect()).adjusted(1, 1, -1, -1))
            p.setPen(QPen(_c("focus.ring"), 2))
            p.drawRect(QRectF(self.rect()).adjusted(3, 3, -3, -3))
        p.end()
