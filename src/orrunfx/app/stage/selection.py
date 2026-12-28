# SPDX-License-Identifier: GPL-3.0-or-later
"""Selection marks (Gamma bible "Selection").

A selected object is marked white with a dark keyline outside it, plus corner brackets: the only marking the
judges found that holds on every scene (every hue failed on the water demo). Its settings are in the sidebar;
nothing opens over the shot (owner, 2026-12-23).

Many selected: up to MANY objects each keep small brackets and one group bracket goes round them all; past that
(38 buildings) each object gets only a dot at its centre, so the marks never turn into noise.

Everything here is pure geometry or painting; StageSelection (in editbox.py) ties it to the window.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..theme import TOKENS
from .paint import colour

MANY = 8  # more selected than this: centre dots instead of brackets on each object
BRACKET_OUT = 4  # brackets sit this far outside the object's box, so they never draw over its edge


def sel_colour(key: str):
    """The selection's line or keyline colour (sel.line empty: the theme's active colour, as Classic has it)."""
    v = TOKENS[key] or (TOKENS["active"] if key == "sel.line" else "rgba(0, 0, 0, 0)")
    return colour(str(v))


def centre_third(w: int, h: int) -> QRect:
    """The middle third of the view both ways: at 1366 x 768 nothing of the frame enters it (re-judge)."""
    return QRect(w // 3, h // 3, w // 3, h // 3)


def screen_rect(camera, corners: np.ndarray, w: int, h: int, x0: int = 0) -> QRectF | None:
    """The screen box round world points (an object's 8 corners), or None when any is behind the camera."""
    xy, z = camera.project(np.asarray(corners, float), max(1, w), max(1, h))
    if len(z) == 0 or (z <= 0.01).any() or not np.isfinite(xy).all():
        return None
    lo, hi = xy.min(0), xy.max(0)
    return QRectF(x0 + float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def box_corners(centre, rot, half) -> np.ndarray:
    """The 8 corners of an oriented box (centre, 3x3 rotation, half size)."""
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return (s * np.asarray(half, float)) @ np.asarray(rot, float).T + np.asarray(centre, float)


def marked(r: QRectF) -> QRectF:
    """The object's box as its brackets show it (a little outside, never under a few pixels)."""
    out = QRectF(r).adjusted(-BRACKET_OUT, -BRACKET_OUT, BRACKET_OUT, BRACKET_OUT)
    if out.width() < 12:
        out.adjust(-(12 - out.width()) / 2, 0, (12 - out.width()) / 2, 0)
    if out.height() < 12:
        out.adjust(0, -(12 - out.height()) / 2, 0, (12 - out.height()) / 2)
    return out


def union(rects: list[QRectF]) -> QRectF | None:
    out = None
    for r in rects:
        out = QRectF(r) if out is None else out.united(r)
    return out


def group_rect(rects: list[QRectF]) -> QRectF | None:
    """The group bracket round several objects: a little outside all their brackets."""
    u = union([marked(r) for r in rects])
    return u.adjusted(-6, -6, 6, 6) if u is not None else None


class SelectionMarks(QWidget):
    """Painted over the shot, under the panels: brackets on the selection (or dots when many), the group bracket,
    and the hover brackets. It never takes the mouse."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("stageSelectionMarks")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rects: list[QRectF] = []  # the selected objects on screen, in the live view
        self.hover: QRectF | None = None  # the object under the mouse (not selected)
        self.areas: list[tuple[QRectF | None, list[QRectF], QRectF | None]] = []  # the same for the views beside it, each in its area
        self.box: QRectF | None = None  # the box being drawn to select what it touches

    def set_marks(self, rects: list[QRectF], hover: QRectF | None) -> None:
        if (rects, hover) != (self.rects, self.hover):
            self.rects, self.hover = list(rects), hover
            self.areas = [(None, self.rects, hover)]
            self.update()

    def set_views(self, areas: list) -> None:
        """Marks in several views: (the view's area, its rects, its hover) each."""
        if areas != self.areas:
            self.areas = areas
            self.update()

    def set_box(self, box: QRectF | None) -> None:
        self.box = None if box is None else QRectF(box)
        self.update()

    def group(self) -> QRectF | None:
        """The bracket round a many-object selection (None for one object)."""
        return group_rect(self.rects) if len(self.rects) > 1 else None

    @staticmethod
    def _pens(width: float) -> tuple[QPen, QPen]:
        key = QPen(sel_colour("sel.keyline"), width + 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin)
        line = QPen(sel_colour("sel.line"), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin)
        return key, line

    @staticmethod
    def brackets(p: QPainter, r: QRectF, arm: float | None = None, width: float = 2.0, alpha: float = 1.0) -> None:
        """Four corner brackets, white over a dark keyline (keyline first, so it reads outside the white)."""
        if arm is None:
            arm = max(6.0, min(18.0, min(r.width(), r.height()) * 0.22))
        pts = []
        for cx, cy, sx, sy in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                               (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
            pts.append((QPointF(cx + sx * arm, cy), QPointF(cx, cy), QPointF(cx, cy + sy * arm)))
        p.setOpacity(alpha)
        for pen in SelectionMarks._pens(width):
            p.setPen(pen)
            for a, c, b in pts:
                p.drawPolyline([a, c, b])
        p.setOpacity(1.0)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # crisp, on whole pixels
        for area, rects, hover in self.areas:
            p.save()
            if area is not None:
                p.setClipRect(area)
            self._paint(p, rects, hover)
            p.restore()
        if self.box is not None:
            for pen in self._pens(1.0):
                p.setPen(pen)
                p.drawRect(self.box)
        p.end()

    def _paint(self, p: QPainter, rects: list[QRectF], hover: QRectF | None) -> None:
        if hover is not None:
            self.brackets(p, marked(hover), width=1.0, alpha=0.7)
        many = len(rects) > MANY
        if len(rects) == 1:
            self.brackets(p, marked(rects[0]))
        elif rects:
            for r in rects:
                if many:  # 38 buildings: a dot each, the group bracket carries the rest
                    c = r.center()
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    p.setPen(QPen(sel_colour("sel.keyline"), 2))
                    p.setBrush(sel_colour("sel.line"))
                    p.drawEllipse(c, 3.5, 3.5)
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                else:
                    self.brackets(p, marked(r), arm=6.0, width=1.0)
            g = group_rect(rects)
            if g is not None:
                self.brackets(p, g)
