# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared Stage parts. New UI builds from these and never invents a sibling (design system, "Components").

This phase (S0) has the frame parts: GlassFrame, StageButton, Chip, JumpStrip and the state marks. The value
field, Lens section and table arrive with the Lens (S2).
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton, QWidget

from ..theme import MIN_TARGET, TOKENS
from .glass import chamfer_path, colour, paint_glass

# Every state has its own colour AND shape, so colour never carries meaning alone.
STATES = {
    "cooked": ("state.cached", "■"),
    "cooking": ("state.cooking", "▲"),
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
        self.setAutoFillBackground(False)

    def set_focused(self, on: bool) -> None:
        if on != self.focused:
            self.focused = on
            self.update()

    def paintEvent(self, _event) -> None:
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

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        w = fm.horizontalAdvance(self.text()) + 2 * TOKENS["space.3"]
        if self.isCheckable():  # room for the latch square, so a button never grows when it latches
            w += TOKENS["latch.mark.size"]
        if self.hint:
            w += fm.horizontalAdvance(self.hint) + TOKENS["space.2"]
        side = max(TOKENS["size.row"], MIN_TARGET)  # every click target is at least 32 px (bible "Targets")
        return QSize(max(w, side), side)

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
        QTimer.singleShot(140, self._unflash)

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

    def enterEvent(self, e) -> None:
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self.update()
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
        cut = _px("chamfer.button") if slab else 0.0
        r = QRectF(self.rect()).adjusted(0.5, 0.5 + (1 if down else 0), -0.5, -0.5)  # pressed sinks one pixel
        path = chamfer_path(r, cut)
        if slab:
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
            p.fillPath(path, _c(fill))
            top, bottom = ("slab.down.top", "slab.down.bottom") if down else ("slab.top", "slab.bottom")
            p.setPen(QPen(_c(top), 2 if down else 1))  # the top edge: lit, dark when pressed
            p.drawLine(QPointF(r.left() + cut, r.top() + 1), QPointF(r.right() - 1, r.top() + 1))
            p.setPen(QPen(_c(bottom), 1))
            p.drawLine(QPointF(r.left() + 1, r.bottom() - 1), QPointF(r.right() - cut, r.bottom() - 1))
            p.setPen(QPen(_c(edge), 1))
            p.drawPath(path)
        else:
            fill = "flat.down" if down else "latch.fill" if on else "flat.hover" if hover else None
            if fill:
                p.fillPath(path, _c(fill))
            if hover and not (down or on):
                p.setPen(QPen(_c("flat.hover.edge"), 1))
                p.drawPath(path)
            elif not down:  # a quiet rule along the bottom says "this is a control"
                p.fillRect(QRectF(r.left(), r.bottom() - 1, r.width(), 1), _c("flat.rule"))
        if on and not down:  # latched (owner, 2026-12-14): grey fill and an amber square at the leading edge
            m = _px("latch.mark.size")
            p.fillRect(QRectF(r.left() + 5, r.center().y() - m / 2, m, m), _c("latch.mark"))
        if self.hasFocus():  # focus: amber inside white, everywhere
            p.setPen(QPen(_c("focus.outline"), 2))
            p.drawPath(chamfer_path(r.adjusted(1, 1, -1, -1), max(0, cut - 1)))
            p.setPen(QPen(_c("focus.ring"), 2))
            p.drawPath(chamfer_path(r.adjusted(3, 3, -3, -3), max(0, cut - 2)))
        if on or down or hover:
            text = "text.value"
        elif self.isEnabled():
            text = "text" if self.ready else "text.dim"
        else:
            text = "text.disabled"
        p.setFont(self.font())
        pad = _px("space.3")
        lead = pad if not on else max(pad, 5 + _px("latch.mark.size") + _px("space.1") + 2)  # clear the square
        body = r.adjusted(lead, 0, -pad, 0)
        A = Qt.AlignmentFlag
        if self.hint:
            p.setPen(_c("text.faint" if self.isEnabled() else "text.disabled"))
            p.drawText(body, A.AlignRight | A.AlignVCenter, self.hint)
        p.setPen(_c(text))
        if self.text():
            align = A.AlignLeft if self.hint or self.property("lead") else A.AlignHCenter
            p.drawText(body, align | A.AlignVCenter, self.text())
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
            from PySide6.QtWidgets import QToolTip

            QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), self.name(), self)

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
