# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared Stage parts. New UI builds from these and never invents a sibling (design system, "Components").

This phase (S0) has the frame parts: GlassFrame, StageButton, Chip, JumpStrip and the state marks. The value
field, Lens section and table arrive with the Lens (S2).
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton, QWidget

from ..theme import TOKENS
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


def ui_font(size_key: str = "size.sm", bold: bool = False, mono: bool = False) -> QFont:
    f = QFont()
    family = TOKENS["font.mono" if mono else "font.ui"].split(",")[0].strip().strip("'")
    f.setFamilies([family, "DejaVu Sans Mono" if mono else "DejaVu Sans"])
    f.setPixelSize(TOKENS[size_key])
    if mono:
        f.setStyleHint(QFont.Monospace)
    if bold:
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
    """A crisp chamfered button that acts on press, not release (design system, "Button").

    Buttons with a popup menu keep Qt's own press handling so the menu opens normally.
    """

    def __init__(
        self,
        text: str = "",
        tip: str = "",
        parent: QWidget | None = None,
        checkable: bool = False,
    ):
        super().__init__(parent)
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

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        w = fm.horizontalAdvance(self.text()) + 2 * TOKENS["space.3"]
        if self.hint:
            w += fm.horizontalAdvance(self.hint) + TOKENS["space.2"]
        return QSize(max(w, TOKENS["size.row"]), TOKENS["size.row"])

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
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        down = self.isDown() or self._flash
        r = QRectF(self.rect()).adjusted(
            1, 1 + (1 if down else 0), -1, -1
        )  # pressed sinks one pixel
        path = chamfer_path(r, TOKENS["chamfer.small"])
        on = self.isChecked()
        hover = self.underMouse() and self.isEnabled()
        if self.property("primary") and not down:  # the one filled action in a bar (Add): steel, not a cyan
            p.fillPath(path, colour(TOKENS["bg.button.hover"]))  # block (judges r12: cyan overload)
            p.setPen(QPen(colour(TOKENS["border.strong"]), 1))
            p.drawPath(path)
        if down:
            p.fillPath(path, colour(TOKENS["accent.soft"] if self._flash else TOKENS["edge.dark"]))
        elif on:  # lit by its cyan stripe alone, on a quiet raised fill
            p.fillPath(path, colour(TOKENS["bg.raised"]))
        elif hover:
            p.fillPath(path, colour(TOKENS["bg.hover"]))
        if on or hover or down or self.hasFocus():  # a metal rim; lit while pressed and when focused
            rim = (  # focus is a white ring everywhere (as on the start screen); cyan stays selection and press
                TOKENS["text.hi"]
                if self.hasFocus()
                else TOKENS["accent"] if self._flash else (TOKENS["steel.lo"] if down else TOKENS["border.glass"])
            )
            p.setPen(QPen(colour(rim), 2 if self.hasFocus() else 1))
            p.drawPath(path)
        if on:  # the lit bar: a 2 px cyan stripe on the leading edge
            p.fillRect(
                QRectF(
                    r.left() + 1,
                    r.top() + TOKENS["chamfer.small"] + 1,
                    2,
                    r.height() - TOKENS["chamfer.small"] - 3,
                ),
                colour(TOKENS["accent"]),
            )
        text = (
            TOKENS["text.hi"]
            if on
            else (
                TOKENS["text"]
                if self.isEnabled() and self.ready
                else (TOKENS["text.dim"] if self.isEnabled() else TOKENS["text.disabled"])
            )
        )
        p.setPen(colour(text))
        p.setFont(self.font())
        pad = TOKENS["space.3"]
        body = r.adjusted(pad, 0, -pad, 0)
        if self.hint:
            p.setPen(
                colour(
                    TOKENS["text.faint"]
                    if self.isEnabled()
                    else TOKENS["text.disabled"]
                )
            )
            p.drawText(body, Qt.AlignRight | Qt.AlignVCenter, self.hint)
            p.setPen(colour(text))
        align = Qt.AlignLeft if self.hint or self.property("lead") else Qt.AlignHCenter
        p.drawText(body, align | Qt.AlignVCenter, self.text())
        p.end()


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
