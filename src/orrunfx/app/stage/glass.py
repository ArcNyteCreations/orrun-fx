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
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap

from ..theme import TOKENS

TIERS = ("chrome", "plate")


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


def paint_glass(
    p: QPainter,
    rect: QRectF,
    tier: str = "chrome",
    focused: bool = False,
    cut: float | None = None,
) -> QPainterPath:
    """Paint one frost panel into rect and return its outline (for clipping its contents)."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    r = QRectF(rect).adjusted(
        0.5, 0.5, -0.5, -0.5
    )  # the 1 px edge sits on pixel centres
    path = chamfer_path(r, cut)
    p.fillPath(
        path, colour(TOKENS["glass.chrome" if tier == "chrome" else "glass.plate"])
    )
    p.setClipPath(path)
    p.fillRect(r, QBrush(_grain()))
    # top light and bottom shade: a raised surface, not a flat sticker
    p.setPen(QPen(colour(TOKENS["edge.light"]), 1))
    p.drawLine(
        QPointF(r.left() + 1, r.top() + 1.0), QPointF(r.right() - 1, r.top() + 1.0)
    )
    p.setPen(QPen(colour(TOKENS["edge.dark"]), 1))
    p.drawLine(
        QPointF(r.left() + 1, r.bottom() - 1.0),
        QPointF(r.right() - 1, r.bottom() - 1.0),
    )
    p.setClipping(False)
    edge = colour(TOKENS["accent"] if focused else TOKENS["border.glass"])
    if focused:  # edge light only on the focused panel
        glow = QColor(edge)
        glow.setAlphaF(0.35)
        p.setPen(QPen(glow, 3))
        p.drawPath(path)
    p.setPen(QPen(edge, 1))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.restore()
    return path
