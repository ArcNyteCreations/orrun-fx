# SPDX-License-Identifier: GPL-3.0-or-later
"""The controls inside the view, with no panel behind them (owner's layout, 2026-12-23: "like Blender", no black
backgrounds). Three rows along the top of the shot (mode and menus left, handles and orientation centre, what shows
and how right), the axis ball under them on the right with zoom, pan and frame, and two lines of text top left that
say which view this is and what is selected.

Each glyph is drawn twice: a soft dark halo first, then the light face, so it reads on a white, grey or black shot.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..icons import icon, pixmap
from ..theme import TOKENS
from .components import MIN_TARGET, StageButton, ui_font

FACE, FACE_ON, HALO = "#eef1f5", "#ffffff", "#000000"
HALO_ALPHA = (150, 95)  # the halo's strength one and two pixels out
AXES = (("X", (1, 0, 0), "#f4536b"), ("Y", (0, 1, 0), "#7fc21f"), ("Z", (0, 0, 1), "#3f8df5"))


def halo_text(p: QPainter, r: QRectF, flags, text: str, face: str = FACE) -> None:
    """Text on the bare shot: a dark outline of two soft rings, then the face."""
    for d, alpha in ((2, HALO_ALPHA[1]), (1, HALO_ALPHA[0])):
        c = QColor(HALO)
        c.setAlpha(alpha)
        p.setPen(c)
        for dx, dy in ((-d, 0), (d, 0), (0, -d), (0, d), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            p.drawText(r.translated(dx, dy), flags, text)
    p.setPen(QColor(face))
    p.drawText(r, flags, text)


def halo_icon(p: QPainter, name: str, at: QPoint, size: int, face: str = FACE) -> None:
    dark = pixmap(name, HALO, size)
    for d, alpha in ((2, HALO_ALPHA[1]), (1, HALO_ALPHA[0])):
        p.setOpacity(alpha / 255)
        for dx, dy in ((-d, 0), (d, 0), (0, -d), (0, d)):
            p.drawPixmap(at + QPoint(dx, dy), dark)
    p.setOpacity(1.0)
    p.drawPixmap(at, pixmap(name, face, size))


class HudButton(StageButton):
    """A button drawn straight on the shot. ``glyph`` is an icon name; with a menu it wears a small arrow. ``disc``:
    a faint round shade behind it (the navigation buttons only)."""

    def __init__(self, text: str = "", tip: str = "", glyph: str | None = None, checkable: bool = False,
                 disc: bool = False, parent: QWidget | None = None, arrow: bool = False):
        super().__init__(text, tip, parent, checkable=checkable)
        self.arrow = arrow  # it opens a menu that is made when it is asked for
        self.glyph = glyph
        self.disc = disc
        self.setProperty("caps", False)
        self.setObjectName("hudButton")
        self.setProperty("tag", "left" if disc else "below")
        self.setFont(ui_font("size.md"))
        if glyph:
            self.setIcon(icon(glyph))  # what dump_ui and screen readers see
        self.on_drag: Callable[[int, int], None] | None = None  # press and drag (zoom, pan)
        self._from: QPoint | None = None

    def sizeHint(self) -> QSize:
        w = 0
        if self.glyph:
            w += 18
        if self.text():
            w += QFontMetrics(self.font()).horizontalAdvance(self.text()) + (6 if self.glyph else 0)
        if self.arrow or self.menu() is not None and self.text():
            w += 14
        return QSize(max(MIN_TARGET, w + 16 if self.text() or self.arrow else MIN_TARGET), MIN_TARGET)

    def mousePressEvent(self, e) -> None:
        if self.on_drag is not None and e.button() == Qt.MouseButton.LeftButton:
            self._from = e.globalPosition().toPoint()
            self.setDown(True)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._from is not None and self.on_drag is not None:
            now = e.globalPosition().toPoint()
            d, self._from = now - self._from, now
            self.on_drag(d.x(), d.y())
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._from is not None:
            self._from = None
            self.setDown(False)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        on = self.isChecked()
        lit = on or self.isDown() or (self.underMouse() and self.isEnabled())
        if self.disc:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 110 if lit else 70))
            p.drawEllipse(r.center(), 15.0, 15.0)
        face = FACE_ON if lit else FACE
        if not self.isEnabled():
            p.setOpacity(0.45)
        x = 8.0
        if self.glyph:
            s = 18
            gx = x if self.text() or self.arrow else (r.width() - s) / 2
            halo_icon(p, self.glyph, QPoint(round(gx), round((r.height() - s) / 2)), s, face)
            x += s + 6
        if self.text():
            p.setFont(self.font())
            tw = QFontMetrics(self.font()).horizontalAdvance(self.text()) + 2
            halo_text(p, QRectF(x, 0, tw, r.height()), Qt.AlignmentFlag.AlignVCenter, self.text(), face)
            x += tw
        if self.arrow or self.menu() is not None and self.property("arrow"):
            cx, cy = x + (6 if self.text() else 2), r.center().y() + 1
            path = QPainterPath(QPointF(cx - 3.5, cy - 2))
            path.lineTo(cx, cy + 1.8)
            path.lineTo(cx + 3.5, cy - 2)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, HALO_ALPHA[0]), 4))
            p.drawPath(path)
            p.setPen(QPen(QColor(face), 1.6))
            p.drawPath(path)
        if on:  # latched: the amber bar under it, over a dark line (never colour alone: the face brightens too)
            w = min(r.width() - 10, 22.0)
            bar = QRectF(r.center().x() - w / 2, r.bottom() - 4, w, 2)
            p.fillRect(bar.adjusted(-1, -1, 1, 1), QColor(0, 0, 0, HALO_ALPHA[0]))
            p.fillRect(bar, QColor(str(TOKENS["latch.mark"]) if "latch.mark" in TOKENS else "#f5a742"))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
            p.setPen(QPen(QColor(str(TOKENS["focus.ring"])), 2))
            p.drawRect(r.adjusted(3, 3, -3, -3))
        p.end()


class HudText(QLabel):
    """Lines of text on the bare shot. It never takes the mouse."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__("", parent)
        self.setObjectName("hudText")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFont(ui_font("size.sm"))

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        lines = self.text().split("\n")
        return QSize(max(fm.horizontalAdvance(t) for t in lines) + 8, fm.lineSpacing() * len(lines) + 4)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setFont(self.font())
        halo_text(p, QRectF(self.rect()).adjusted(3, 2, 0, 0), Qt.AlignmentFlag.AlignTop, self.text())
        p.end()


class AxisBall(QWidget):
    """The axis ball: the world's X, Y and Z as the camera sees them. Click an axis to look along it, drag to orbit."""

    SIZE = 96

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("hudAxes")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Axis ball")
        self.setToolTip("Click an axis to look along it; drag to orbit")
        self.right, self.up, self.fwd = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
        self.on_axis: Callable[[str, int], None] | None = None
        self.on_orbit: Callable[[int, int], None] | None = None
        self._from: QPoint | None = None
        self._moved = False

    def set_size(self, px: int) -> None:
        self.SIZE = int(px)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.update()

    def set_basis(self, fwd, right, up) -> None:
        if not (np.allclose(fwd, self.fwd) and np.allclose(right, self.right) and np.allclose(up, self.up)):
            self.fwd, self.right, self.up = (np.array(v, float) for v in (fwd, right, up))
            self.update()

    def ends(self) -> list[tuple[str, int, str, QPointF, float]]:
        """(axis, +1 or -1, colour, where it is drawn, depth toward the viewer), far ones first."""
        c, k = self.SIZE / 2, self.SIZE / 2 - 13
        out = []
        for name, v, col in AXES:
            for s in (1, -1):
                a = np.array(v, float) * s
                out.append((name, s, col, QPointF(float(c + a @ self.right * k), float(c - a @ self.up * k)), -float(a @ self.fwd)))
        return sorted(out, key=lambda e: e[4])

    def at(self, pos: QPointF) -> tuple[str, int] | None:
        for name, s, _c, q, _d in reversed(self.ends()):
            if math.hypot(q.x() - pos.x(), q.y() - pos.y()) <= 11:
                return name, s
        return None

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._from, self._moved = e.globalPosition().toPoint(), False
            e.accept()

    def mouseMoveEvent(self, e) -> None:
        if self._from is None:
            return
        now = e.globalPosition().toPoint()
        d = now - self._from
        if self._moved or d.manhattanLength() > 3:
            self._moved, self._from = True, now
            if self.on_orbit is not None:
                self.on_orbit(d.x(), d.y())

    def mouseReleaseEvent(self, e) -> None:
        hit = None if self._moved or self._from is None else self.at(e.position())
        self._from = None
        if hit is not None and self.on_axis is not None:
            self.on_axis(*hit)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = QPointF(self.SIZE / 2, self.SIZE / 2)
        f = ui_font("size.xs", bold=True)
        for name, s, col, q, _depth in self.ends():
            colour = QColor(col)
            if s > 0:
                p.setPen(QPen(QColor(0, 0, 0, 120), 5))
                p.drawLine(c, q)
                p.setPen(QPen(colour, 2.6))
                p.drawLine(c, q)
            p.setPen(QPen(QColor(0, 0, 0, 130), 1.5))
            fill = QColor(colour)
            if s < 0:
                fill = colour.darker(190)
                fill.setAlpha(210)
            p.setBrush(fill)
            p.drawEllipse(q, 9.5 if s > 0 else 7.5, 9.5 if s > 0 else 7.5)
            if s > 0:
                p.setFont(f)
                p.setPen(QColor("#0b0d10"))
                p.drawText(QRectF(q.x() - 10, q.y() - 10, 20, 20), Qt.AlignmentFlag.AlignCenter, name)
        p.end()


class HudRow(QWidget):
    """A bare row of view controls."""

    def __init__(self, parent: QWidget, name: str):
        super().__init__(parent)
        self.setObjectName(name)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def add(self, w: QWidget) -> QWidget:
        self.lay.addWidget(w)
        return w

    def gap(self, px: int) -> None:
        self.lay.addSpacing(px)


__all__ = ["AxisBall", "HudButton", "HudRow", "HudText", "halo_icon", "halo_text"]
