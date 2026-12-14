# SPDX-License-Identifier: GPL-3.0-or-later
"""Selection marks and where the edit box goes (Gamma bible "Selection and edit boxes", BUILD_PLAN phase 3).

A selected object is marked white with a dark keyline outside it, plus corner brackets: the only marking the
judges found that holds on every scene (every hue failed on the water demo). The edit box sits beside the object on
a thin leader line, keeps a clear gap from it, and parks at the window edge when the object fills the view, so the
model and its surroundings always stay visible (owner, 2026-12-13). The leader never crosses its object or a box.

Many selected (designed before it is built, re-judge): up to MANY objects each keep small brackets and one group
bracket goes round them all; past that (38 buildings) each object gets only a dot at its centre, so the marks never
turn into noise, and the group bracket plus the box's count carry the selection. One edit box at a time, always.

Everything here is pure geometry or painting; StageSelection (in editbox.py) ties it to the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..theme import TOKENS
from .glass import colour

GAP = 24  # px of shot kept clear between the object's brackets and its edit box (owner: never crowd the model)
PARK_COVER = 0.40  # the object covers this share of the free view or more: "zoomed in close", the box parks
MANY = 8  # more selected than this: centre dots instead of brackets on each object
BRACKET_OUT = 4  # brackets sit this far outside the object's box, so they never draw over its edge
SLIDE = 16  # px steps when a box slides along a side to get clear of a drawer or the shelf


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


def target_rect(rects: list[QRectF]) -> QRectF | None:
    """What the edit box sits beside and its leader points at: the one object, or the group bracket."""
    if len(rects) > 1:
        return group_rect(rects)
    return rects[0] if rects else None


@dataclass
class Placement:
    rect: QRect  # where the box goes, in viewport coordinates
    side: str  # the box's side of the object: right, left, below, above, or park (at the window edge)
    near: str  # which edge of the box faces the object: left, right, top or bottom (where the main action sits)


def _clear(r: QRect, free: QRect, blocked: list[QRect]) -> bool:
    return free.contains(r) and not any(r.intersects(b) for b in blocked)


def _slides(ideal: int, lo: int, hi: int) -> list[int]:
    """Positions from lo to hi, nearest to ideal first (the box slides along a side to get clear)."""
    if hi < lo:
        return []
    ideal = min(max(ideal, lo), hi)
    out = [ideal]
    k = 1
    while ideal - k * SLIDE >= lo or ideal + k * SLIDE <= hi:
        for v in (ideal - k * SLIDE, ideal + k * SLIDE):
            if lo <= v <= hi:
                out.append(v)
        k += 1
    for v in (lo, hi):
        if v not in out:
            out.append(v)
    return out


def zoomed_in(obj: QRectF, free: QRect, cover: float = PARK_COVER) -> bool:
    """The object fills enough of the free view that a box beside it would crowd it: the box parks instead."""
    seen = obj.intersected(QRectF(free))
    if seen.isEmpty() or free.isEmpty():
        return False
    return seen.width() * seen.height() >= cover * free.width() * free.height()


def place_box(obj: QRectF | None, size: QSize, free: QRect, blocked: list[QRect], gap: int = GAP,
              cover: float = PARK_COVER) -> Placement:
    """Where the edit box goes. Beside the object (right, then left, below, above), a clear gap away from its
    brackets and clear of every blocked rect (drawers, the shelf, the centre third at 1366 x 768). When the
    object fills the view, is off screen, or no side has room, the box parks at the window edge instead."""
    w, h = size.width(), size.height()
    if obj is not None and not obj.intersects(QRectF(free)):
        obj = None  # off screen: nothing to sit beside
    if obj is not None and not zoomed_in(obj, free, cover):
        o = marked(obj)
        keep = o.adjusted(-gap + 1, -gap + 1, gap - 1, gap - 1).toAlignedRect()  # the gap is part of the object
        cy, cx = int(o.center().y() - h / 2), int(o.center().x() - w / 2)
        sides = (
            ("right", "left", lambda t: QRect(int(o.right()) + gap, t, w, h), cy, free.top(), free.bottom() - h + 1),
            ("left", "right", lambda t: QRect(int(o.left()) - gap - w, t, w, h), cy, free.top(), free.bottom() - h + 1),
            ("below", "top", lambda t: QRect(t, int(o.bottom()) + gap, w, h), cx, free.left(), free.right() - w + 1),
            ("above", "bottom", lambda t: QRect(t, int(o.top()) - gap - h, w, h), cx, free.left(), free.right() - w + 1),
        )
        for side, near, at, ideal, lo, hi in sides:
            for t in _slides(ideal, lo, hi):
                r = at(t)
                if _clear(r, free, blocked) and not r.intersects(keep):
                    return Placement(r, side, near)
    # park at the window edge, where the box covers the least of the object (owner: the model stays visible);
    # among equals, the right edge and level with the object's middle
    ideal = int(obj.center().y() - h / 2) if obj is not None else free.top()
    edges = [(free.right() - w + 1, "left"), (free.left(), "right")]
    seen = marked(obj).toAlignedRect() if obj is not None else QRect()
    best = None
    for rank, (x, near) in enumerate(edges):
        for order, y in enumerate(_slides(ideal, free.top(), free.bottom() - h + 1)):
            r = QRect(x, y, w, h)
            if _clear(r, free, blocked):
                hit = r.intersected(seen)
                key = (hit.width() * hit.height() if not hit.isEmpty() else 0, rank, order)
                if best is None or key < best[0]:
                    best = (key, Placement(r, "park", near))
    if best is not None:
        return best[1]
    x, near = edges[0]  # nowhere is clear (a tiny window): the edge anyway, inside the free area
    return Placement(QRect(max(free.left(), x), free.top(), w, h), "park", near)


def nearest_on(r: QRectF, p: QPointF) -> QPointF:
    """The point of rect r nearest to p (p itself when inside)."""
    return QPointF(min(max(p.x(), r.left()), r.right()), min(max(p.y(), r.top()), r.bottom()))


def crosses(a: QPointF, b: QPointF, r: QRectF) -> bool:
    """Does segment a-b pass through the inside of r (touching its edge is fine)?"""
    inner = QRectF(r).adjusted(1.5, 1.5, -1.5, -1.5)
    if inner.isEmpty():
        return False
    n = max(2, int(max(abs(b.x() - a.x()), abs(b.y() - a.y())) / 2))
    for i in range(1, n):
        t = i / n
        if inner.contains(QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)):
            return True
    return False


def leader(anchor: QPointF, obj: QRectF | None, box: QRectF, others: list[QRectF] | tuple[()] = ()) -> tuple[QPointF, QPointF] | None:
    """The leader line from the box's anchor to the object's brackets, or None where it would cross the
    object, the box itself or another box (bible: it never does), or the anchor sits on the object."""
    if obj is None:
        return None
    o = marked(obj)
    if o.contains(anchor):
        return None
    end = nearest_on(o, anchor)
    if crosses(anchor, end, o) or crosses(anchor, end, box) or any(crosses(anchor, end, b) for b in others):
        return None
    if (end - anchor).manhattanLength() < 4:
        return None
    return anchor, end


class SelectionMarks(QWidget):
    """Painted over the shot, under the glass: brackets on the selection (or dots when many), the group bracket,
    the hover brackets and the leader line. It never takes the mouse."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("stageSelectionMarks")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rects: list[QRectF] = []  # the selected objects on screen
        self.hover: QRectF | None = None  # the object under the mouse (not selected)
        self.line: tuple[QPointF, QPointF] | None = None

    def set_marks(self, rects: list[QRectF], hover: QRectF | None, line) -> None:
        if (rects, hover, line) != (self.rects, self.hover, self.line):
            self.rects, self.hover, self.line = list(rects), hover, line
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
        if self.hover is not None:
            self.brackets(p, marked(self.hover), width=1.0, alpha=0.7)
        many = len(self.rects) > MANY
        if len(self.rects) == 1:
            self.brackets(p, marked(self.rects[0]))
        elif self.rects:
            for r in self.rects:
                if many:  # 38 buildings: a dot each, the group bracket carries the rest
                    c = r.center()
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    p.setPen(QPen(sel_colour("sel.keyline"), 2))
                    p.setBrush(sel_colour("sel.line"))
                    p.drawEllipse(c, 3.5, 3.5)
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                else:
                    self.brackets(p, marked(r), arm=6.0, width=1.0)
            g = self.group()
            if g is not None:
                self.brackets(p, g)
        if self.line is not None:
            a, b = self.line
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for pen in self._pens(1.0):
                p.setPen(pen)
                p.drawLine(a, b)
            p.setPen(QPen(sel_colour("sel.keyline"), 1.5))
            p.setBrush(sel_colour("sel.line"))
            p.drawEllipse(b, 2.5, 2.5)  # where it meets the brackets
        p.end()
