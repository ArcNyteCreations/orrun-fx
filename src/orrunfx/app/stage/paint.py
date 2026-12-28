# SPDX-License-Identifier: GPL-3.0-or-later
"""How the Stage's surfaces are drawn: panels, boxes and buttons in neutral grays (Arc, 2026-12-27).

A panel is a flat gray with a thin edge and small round corners. A box that groups settings is a step lighter and has a
soft shadow. Buttons are a step lighter again; what is on or focused is amber. Every color comes from ``theme.TOKENS``.
"""

from __future__ import annotations

from contextlib import contextmanager

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QRegion
from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QMenu, QRadioButton

from ..theme import TOKENS


def colour(value: str) -> QColor:
    """A QColor from a token value: #rrggbb or rgba(r, g, b, a) with a in 0..1."""
    v = value.strip()
    if v.startswith("rgba("):
        r, g, b, a = (float(x) for x in v[5:-1].split(","))
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(a)
        return c
    return QColor(v)


def round_path(rect: QRectF, radius: float | None = None) -> QPainterPath:
    """The outline of every panel, box and button: a rectangle with small round corners."""
    r = float(TOKENS["radius.area"] if radius is None else radius)
    path = QPainterPath()
    path.addRoundedRect(rect, r, r)
    return path


def paint_button(p: QPainter, r: QRectF, radius: float, down: bool = False, hover: bool = False, latched: bool = False) -> QPainterPath:
    """A button's face: a gray a step above the panel, lighter under the pointer, darker while pressed; one that is on
    has an amber edge and a warm fill. Returns the outline."""
    path = round_path(r, radius)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.fillPath(path, colour(str(TOKENS["slab.down" if down else "latch.fill" if latched else "slab.hover" if hover else "slab.base"])))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["latch.edge" if latched else "slab.hover.edge" if hover else "slab.edge"])), 1.0))
    p.drawPath(path)
    p.restore()
    return path


def polygon_path(pts: list[QPointF], radius: float = 0.0) -> QPainterPath:
    """A closed path through pts, its corners rounded by ``radius``."""
    path, n = QPainterPath(), len(pts)
    for i, q in enumerate(pts):
        a, b = pts[i - 1] - q, pts[(i + 1) % n] - q
        la, lb = max(1e-6, (a.x() ** 2 + a.y() ** 2) ** 0.5), max(1e-6, (b.x() ** 2 + b.y() ** 2) ** 0.5)
        d = min(radius, la / 2, lb / 2)
        start = q + a * (d / la)
        if i == 0:
            path.moveTo(start)
        else:
            path.lineTo(start)
        if d > 0:
            path.quadTo(q, q + b * (d / lb))
    path.closeSubpath()
    return path


def soft_shadow(p: QPainter, r: QRectF, radius: float, reach: int = 4) -> None:
    """A soft shadow round ``r``, a little lower than it: ``reach`` px on each side."""
    c = colour(str(TOKENS["card.shadow"]))
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    c.setAlphaF(c.alphaF() / reach)
    p.setBrush(c)
    for i in range(reach, 0, -1):
        p.drawRoundedRect(r.adjusted(-i + 0.5, -i + 2, i - 0.5, i), radius + i, radius + i)
    p.restore()


def paint_card(p: QPainter, r: QRectF) -> QPainterPath:
    """The raised box that holds one group of settings, with its soft shadow."""
    radius = float(TOKENS["radius.area"])
    soft_shadow(p, r, radius)
    path = round_path(r, radius)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.fillPath(path, colour(str(TOKENS["card"])))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["card.edge"])), 1.0))
    p.drawPath(path)
    p.restore()
    return path


def l_points(w: float, h: float, corner: str, arm: float, leg: float) -> list[QPointF]:
    """The outline of an L in a w x h box, clockwise: the main L sits top left, its mirror bottom right. arm: the
    horizontal bar's thickness; leg: the upright's width. The line sits half a pixel in, on whole pixels."""
    x0, y0, x1, y1 = 0.5, 0.5, w - 0.5, h - 0.5
    if corner not in ("tl", "br"):
        raise ValueError("corner must be 'tl' or 'br'")
    if h <= arm + 2:  # no leg: a plain bar (the sidebar hidden, a workspace with no tools)
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    elif corner == "tl":
        ay, lx = y0 + arm, x0 + leg  # arm bottom, leg right edge
        pts = [(x0, y0), (x1, y0), (x1, ay), (lx, ay), (lx, y1), (x0, y1)]
    else:
        ay, lx = y1 - arm, x1 - leg  # arm top, leg left edge
        pts = [(lx, y0), (x1, y0), (x1, y1), (x0, y1), (x0, ay), (lx, ay)]
    return [QPointF(*q) for q in pts]


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(c: QColor) -> float:
    """WCAG relative luminance of a colour (alpha ignored)."""
    return 0.2126 * _lin(c.redF()) + 0.7152 * _lin(c.greenF()) + 0.0722 * _lin(c.blueF())


def paint_latch(p: QPainter, path: QPainterPath, r: QRectF) -> None:
    """The face of whatever is on: a warm fill with an amber edge."""
    p.save()
    p.fillPath(path, colour(str(TOKENS["latch.fill"])))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["latch.edge"])), 1.0))
    p.drawPath(path)
    p.restore()


def paint_panel(p: QPainter, rect: QRectF, focused: bool = False, radius: float | None = None,
                shape: list[QPointF] | None = None) -> QPainterPath:
    """Paint one panel into ``rect`` and return its outline: the panel gray with a thin edge, white while it has the
    focus. ``shape``: a clockwise polygon (``l_points``) in place of the rectangle."""
    r = QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5)  # the edge sits on whole pixels
    corner = float(TOKENS["radius.area"] if radius is None else radius)
    path = round_path(r, corner) if shape is None else polygon_path(shape, corner)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.fillPath(path, colour(str(TOKENS["bg.panel"])))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["text.value" if focused else "panel.edge"])), 1.0))
    p.drawPath(path)
    p.restore()
    return path


# Every event of every widget passes the two filters below, so they compare the type before anything else.
_PAINT, _SHOW, _RESIZE = QEvent.Type.Paint, QEvent.Type.Show, QEvent.Type.Resize


class AppFilter(QObject):
    """An event filter on the whole application that only cares about widgets being shown, resized or painted."""


@contextmanager
def filters_paused(app: QCoreApplication):
    """Take every ``AppFilter`` off ``app`` for the block. A new stylesheet sends about 25 events to each widget and
    none of them is one these filters act on: with them on, a theme switch took twice as long,
    and longer again for each window (issue 634)."""
    found = [f for w in QApplication.topLevelWidgets() for f in w.findChildren(AppFilter)]
    for f in found:
        app.removeEventFilter(f)
    try:
        yield
    finally:
        for f in found:
            app.installEventFilter(f)


class MenuCorners(AppFilter):
    """Every pop-up menu takes the panels' round corners."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.on = True

    def eventFilter(self, obj, e):
        if e.type() in (_SHOW, _RESIZE) and self.on and isinstance(obj, QMenu) and obj.width() > 24 and obj.height() > 24:
            obj.setMask(QRegion(round_path(QRectF(obj.rect()).adjusted(0, 0, 1, 1)).toFillPolygon().toPolygon()))
        return False


class FocusMarks(AppFilter):
    """A button that the style paints shows the keyboard focus as a StageButton does: an amber line round it."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.on = True
        self._painting = False

    def eventFilter(self, obj, e):
        if (e.type() != _PAINT or not self.on or self._painting or not isinstance(obj, QAbstractButton)
                or hasattr(obj, "kind") or isinstance(obj, (QCheckBox, QRadioButton))  # these draw their own
                or not obj.hasFocus() or obj.focusPolicy() == Qt.FocusPolicy.NoFocus):
            return False
        self._painting = True  # the button paints itself first, then the line goes on top
        try:
            obj.event(e)
        finally:
            self._painting = False
        p = QPainter(obj)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(colour(str(TOKENS["focus.ring"])), 1.5))
        p.drawPath(round_path(QRectF(obj.rect()).adjusted(1, 1, -1, -1), float(TOKENS["radius"])))
        p.end()
        return True
