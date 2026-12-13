# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stage material: chamfered frost panels with a thin steel edge.

Two tiers (design system, "Tokens and materials"): ``chrome`` is a light tint over the shot for the rail, title
pill, chips and status; ``plate`` is nearly opaque for anything that holds text you read. The real 8 px blur
samples a downsampled copy of the shot that the GL viewport renders (a later phase); until then, and always on
the software viewport or with Reduce transparency, both tiers use the static frost: tint plus fine grain.
"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

from ..theme import TOKENS

TIERS = ("chrome", "plate", "drawer")


def colour(value: str) -> QColor:
    """A QColor from a token value: #rrggbb or rgba(r, g, b, a) with a in 0..1."""
    v = value.strip()
    if v.startswith("rgba("):
        r, g, b, a = (float(x) for x in v[5:-1].split(","))
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(a)
        return c
    return QColor(v)


def chamfer_path(rect: QRectF, cut: float | None = None) -> QPainterPath:
    """The Stage outline: a rectangle with its top-left and bottom-right corners cut at 45 degrees."""
    c = float(TOKENS["chamfer"] if cut is None else cut)
    c = max(0.0, min(c, rect.width() / 2, rect.height() / 2))
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    path = QPainterPath(QPointF(x0 + c, y0))
    path.lineTo(x1, y0)
    path.lineTo(x1, y1 - c)
    path.lineTo(x1 - c, y1)
    path.lineTo(x0, y1)
    path.lineTo(x0, y0 + c)
    path.closeSubpath()
    return path


@lru_cache(maxsize=1)
def _grain() -> QPixmap:
    """A small tile of fixed noise, the 'frost' of the static fallback (the same every run)."""
    size = 64
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    seed = 0x2545F491
    for y in range(size):
        for x in range(size):
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            a = (seed >> 16) % 10  # 0..9 of 255: barely there
            img.setPixelColor(x, y, QColor(255, 255, 255, a))
    return QPixmap.fromImage(img)


def bezel(p: QPainter, path: QPainterPath, rect: QRectF, focused: bool = False) -> None:
    """The machined edge: a dark hairline under 1.4 px of brushed steel lit from the top left."""
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(colour(TOKENS["edge.hairline"]), 2.6))
    p.drawPath(path)
    steel = QLinearGradient(rect.topLeft(), rect.bottomRight())
    steel.setColorAt(0.0, colour(TOKENS["steel.hi"]))
    steel.setColorAt(0.35, colour(TOKENS["border.glass"]))
    steel.setColorAt(1.0, colour(TOKENS["steel.lo"]))
    p.setPen(QPen(QBrush(steel), 1.4))
    p.drawPath(path)
    if focused:  # edge light only on the focused panel
        glow = colour(TOKENS["accent"])
        glow.setAlphaF(0.30)
        p.setPen(QPen(glow, 4))
        p.drawPath(path)
        p.setPen(QPen(colour(TOKENS["accent"]), 1))
        p.drawPath(path)


def bracket(p: QPainter, rect: QRectF, cut: float, leg: float = 14.0) -> None:
    """Cyan trim along the cut corner and a short way down both edges (trim, never a state)."""
    c = float(cut)
    if c <= 0:
        return
    x0, y0 = rect.left(), rect.top()
    path = QPainterPath(QPointF(x0, y0 + c + leg))
    path.lineTo(x0, y0 + c)
    path.lineTo(x0 + c, y0)
    path.lineTo(x0 + c + leg, y0)
    p.setBrush(Qt.NoBrush)
    glow = colour(TOKENS["line.cyber"])
    glow.setAlphaF(0.25)
    p.setPen(QPen(glow, 4, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
    p.drawPath(path)
    p.setPen(
        QPen(colour(TOKENS["line.cyber"]), 1.5, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin)
    )
    p.drawPath(path)


TINTS = {"chrome": "glass.chrome", "plate": "glass.plate", "drawer": "glass.drawer"}


def paint_glass(
    p: QPainter,
    rect: QRectF,
    tier: str = "chrome",
    focused: bool = False,
    cut: float | None = None,
    trim: bool = False,
) -> QPainterPath:
    """Paint one frost panel into rect and return its outline (for clipping its contents).

    trim: the cyan bracket on the cut corner (rail, title pill, drawers; not on small parts)."""
    if tier not in TINTS:
        raise ValueError(f"tier must be one of {tuple(TINTS)}")
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    c = float(TOKENS["chamfer"] if cut is None else cut)
    r = QRectF(rect).adjusted(1.5, 1.5, -1.5, -1.5)  # room for the bezel's hairline
    path = chamfer_path(r, c)
    p.fillPath(path, colour(TOKENS[TINTS[tier]]))
    p.setClipPath(path)
    p.fillRect(r, QBrush(_grain()))
    # inner top light and bottom shade: a raised surface, not a flat sticker
    p.setPen(QPen(colour(TOKENS["edge.light"]), 1))
    p.drawLine(
        QPointF(r.left() + c, r.top() + 1.5), QPointF(r.right() - 1, r.top() + 1.5)
    )
    p.setPen(QPen(colour(TOKENS["edge.dark"]), 1))
    p.drawLine(
        QPointF(r.left() + 1, r.bottom() - 1.5),
        QPointF(r.right() - c, r.bottom() - 1.5),
    )
    p.setClipping(False)
    bezel(p, path, r, focused)
    if trim:
        bracket(p, r, c)
    p.restore()
    return path
