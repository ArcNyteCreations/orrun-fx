# SPDX-License-Identifier: GPL-3.0-or-later
"""The strip of the Story window: the cards in a row as long as they last, with texts, subtitles and sounds in lanes below.

Drag a card to another place, drag an edge to trim it, drag a text, subtitle or sound to another moment. A drag shows where things
go and changes the story once, when the button is let go. The ruler moves the playhead."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..story import model as M
from .story_player import WAVE
from .theme import TOKENS

RULER, CARD, LANE, GAP = 20, 88, 24, 4  # px, how high things are
EDGE = 7  # px at each end that trim
MARGIN = 12  # px before the first card
OFF = 16  # px, how wide a card that is left out shows
STEPS = (1 / 24, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)
LANES = ("texts", "subtitles", "sounds")
COLOURS = {"texts": "state.cooking", "subtitles": "state.warning", "sounds": "state.cached"}


@dataclass
class Box:
    """Something on the strip that can be clicked."""

    id: str
    what: str  # cards, texts, subtitles or sounds
    a: float  # seconds
    b: float
    y: float
    h: float
    label: str
    item: dict
    off: int = -1  # its number among the left-out cards that stand together


def _plain(text: str) -> str:
    """Without the marks for bold and the like."""
    return re.sub(r"\[/?[a-z]+(=[^\]]*)?\]", "", text)


def clock_text(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60.0)
    return f"{int(m)}:{s:05.2f}"


class Strip(QWidget):
    picked = Signal(str)
    scrubbed = Signal(float)
    moved_card = Signal(str, int)  # to that place in the list
    moved_item = Signal(str, float)  # by seconds
    trimmed = Signal(str, str, float)  # start or end, by seconds
    zoomed = Signal(float, float)  # times, around that x
    opened = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("storyStrip")
        self.setAccessibleName("Story strip")
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self.story, self.lay = M.Story(), M.layout(M.Story())
        self.boxes: list[Box] = []
        self.pictures: dict[str, QImage | None] = {}  # None: not rendered yet
        self.waves: dict[str, np.ndarray] = {}
        self.selected = ""
        self.at = 0.0
        self.scale = 40.0  # px a second
        self.drag: tuple[str, Box | None, float] | None = None  # (what it does, to what, from which x)
        self.by = 0.0  # px dragged so far

    # -- what is where ----------------------------------------------------------------------------------------------
    def load(self, story: M.Story, lay: M.Layout) -> None:
        self.story, self.lay, self.boxes, self.drag = story, lay, [], None
        fps = lay.fps
        end, off = 0.0, 0
        for c in story.cards:
            slot = lay.slot(c["id"])
            name = c.get("name") or (_plain(M.full(c).get("text", "")) if c["kind"] == "title" else "") or c["id"]
            if slot is None:
                self.boxes.append(Box(c["id"], "cards", end, end, RULER, CARD, name, c, off))
                off += 1
                continue
            off = 0
            end = (slot.at + slot.n) / fps
            self.boxes.append(Box(c["id"], "cards", (slot.at + slot.over) / fps, end, RULER, CARD, name, c))
        y = RULER + CARD + GAP
        self.lanes: list[tuple[str, float]] = []
        for what in LANES:
            rows: list[float] = []  # where each row is free again
            for x in getattr(story, what):
                a = M.starts(x, lay)
                if a is None:
                    continue
                s = x if what == "subtitles" else M.full(x)
                long = float(s["seconds"])
                if what == "sounds" and not long:
                    long = lay.seconds - a if s["repeat"] else max(float(x.get("facts", {}).get("seconds") or 0.0) - s["from"], 0.0) / s["speed"]
                b = a + max(long, 1.0 / fps)
                k = next((i for i, free in enumerate(rows) if free <= a + 1e-6), len(rows))
                rows[k : k + 1] = [b]
                self.boxes.append(Box(x["id"], what, a, b, y + k * LANE, LANE - 2, x.get("name") or _plain(s.get("text", "")) or x["id"], x))
            self.lanes.append((what, y))
            y += max(len(rows), 1) * LANE + GAP
        self.high = int(y)
        self.updateGeometry()
        self.setMinimumSize(self.sizeHint())
        self.update()

    def sizeHint(self) -> QSize:
        end = max([self.lay.seconds, *(b.b for b in self.boxes)], default=0.0)
        return QSize(int(end * self.scale) + 2 * MARGIN + 80, getattr(self, "high", RULER + CARD + 3 * LANE))

    def set_scale(self, scale: float) -> None:
        self.scale = min(max(scale, 0.5), 2000.0)
        self.setMinimumSize(self.sizeHint())
        self.update()

    def x_of(self, t: float) -> float:
        return MARGIN + t * self.scale

    def t_of(self, x: float) -> float:
        return max((x - MARGIN) / self.scale, 0.0)

    def box_rect(self, b: Box) -> QRectF:
        if b.off >= 0:
            return QRectF(self.x_of(b.a) - OFF / 2 + b.off * OFF, b.y + CARD * 0.6, OFF - 2, CARD * 0.4)
        return QRectF(self.x_of(b.a), b.y, max((b.b - b.a) * self.scale - 1.0, 3.0), b.h)

    def hit(self, p: QPointF) -> tuple[Box | None, str]:
        """(what is there, which part: start, end or middle)"""
        for b in sorted(self.boxes, key=lambda b: (b.off < 0, b.id != self.selected)):
            r = self.box_rect(b)
            if r.contains(p):
                edge = min(EDGE, r.width() / 4)
                if b.off < 0 and p.x() < r.left() + edge:
                    return b, "start"
                if b.off < 0 and p.x() > r.right() - edge:
                    return b, "end"
                return b, "middle"
        return None, ""

    def place(self, b: Box, x: float) -> int:
        """Which place in the story's list a card dropped at ``x`` gets."""
        others = [o for o in self.boxes if o.what == "cards" and o is not b]
        return sum(self.box_rect(o).center().x() < x for o in others)

    def place_at(self, x: float) -> int:
        return sum(self.box_rect(o).center().x() < x for o in self.boxes if o.what == "cards")

    # -- the mouse --------------------------------------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        p = e.position()
        b, part = self.hit(p)
        self.by = 0.0
        if b is None or p.y() < RULER:
            self.drag = ("scrub", None, p.x())
            self.scrubbed.emit(self.t_of(p.x()))
            return
        self.drag = ("move" if part == "middle" else part, b, p.x())
        self.picked.emit(b.id)

    def mouseMoveEvent(self, e) -> None:
        p = e.position()
        if self.drag is None:
            b, part = self.hit(p)
            shape = Qt.CursorShape.ArrowCursor if b is None else Qt.CursorShape.SizeHorCursor if part != "middle" else Qt.CursorShape.OpenHandCursor
            self.setCursor(shape)
            self.setToolTip("" if b is None else f"{b.label}\n{'Left out' if b.off >= 0 else f'{clock_text(b.a)} to {clock_text(b.b)}, {b.b - b.a:.2f} s'}")
            return
        what, _, x = self.drag
        if what == "scrub":
            self.scrubbed.emit(self.t_of(p.x()))
            return
        self.by = p.x() - x
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        drag, by = self.drag, self.by
        self.drag, self.by = None, 0.0
        self.update()
        if drag is None or abs(by) < 4 or (b := drag[1]) is None:
            return
        what = drag[0]
        if what != "move":
            self.trimmed.emit(b.id, what, by / self.scale)
        elif b.what == "cards":
            to = self.place(b, e.position().x())
            if to != [o.id for o in self.boxes if o.what == "cards"].index(b.id):
                self.moved_card.emit(b.id, to)
        else:
            self.moved_item.emit(b.id, by / self.scale)

    def mouseDoubleClickEvent(self, e) -> None:
        b, _ = self.hit(e.position())
        if b is not None:
            self.opened.emit(b.id)

    def wheelEvent(self, e) -> None:
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoomed.emit(1.2 ** (e.angleDelta().y() / 120.0), e.position().x())
            e.accept()
        else:
            e.ignore()

    # -- painting ---------------------------------------------------------------------------------------------------
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        seen = QRectF(e.rect())
        p.fillRect(seen, QColor(TOKENS["bg.app"]))
        self._ruler(p, seen)
        faint = QColor(TOKENS["text.faint"])
        for what, y in self.lanes if self.boxes else ():
            if not any(b.what == what for b in self.boxes):
                p.setPen(faint)
                p.drawText(QRectF(max(seen.left(), 0.0) + MARGIN, y, 400, LANE), Qt.AlignmentFlag.AlignVCenter, f"No {what} yet")
        last = [b for b in self.boxes if self.drag and b is self.drag[1]]
        for b in sorted(self.boxes, key=lambda b: b.off >= 0):
            r = self.box_rect(b)
            if b not in last and r.intersects(seen):
                self._box(p, b, r)
        for b in last:
            self._dragged(p, b)
        x = self.x_of(self.at)
        p.setPen(QPen(QColor(TOKENS["accent"]), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.setBrush(QColor(TOKENS["accent"]))
        p.drawPolygon(QPolygonF([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 8)]))
        p.end()

    def _ruler(self, p: QPainter, seen: QRectF) -> None:
        step = next((s for s in STEPS if s * self.scale >= 64), STEPS[-1])
        k = int(self.t_of(seen.left()) / step)
        p.setPen(QColor(TOKENS["text.faint"]))
        while self.x_of(k * step) < seen.right():
            x = self.x_of(k * step)
            p.drawLine(QPointF(x, RULER - 6), QPointF(x, RULER))
            p.drawText(QPointF(x + 4, RULER - 6), clock_text(k * step) if step < 1 else clock_text(k * step)[:-3])
            k += 1

    def _dragged(self, p: QPainter, b: Box) -> None:
        assert self.drag is not None
        what, r = self.drag[0], self.box_rect(b)
        if what == "move":
            if b.what == "cards" and abs(self.by) >= 4:
                at = self.place(b, self.drag[2] + self.by)
                others = [o for o in self.boxes if o.what == "cards" and o is not b]
                x = self.box_rect(others[at]).left() if at < len(others) else self.box_rect(others[-1]).right() if others else r.left()
                p.setPen(QPen(QColor(TOKENS["active"]), 3))
                p.drawLine(QPointF(x, RULER), QPointF(x, RULER + CARD))
                p.setOpacity(0.75)
            r.translate(self.by if abs(self.by) >= 4 else 0.0, 0)
        elif what == "start":
            r.setLeft(min(r.left() + self.by, r.right() - 3))
        else:
            r.setRight(max(r.right() + self.by, r.left() + 3))
        self._box(p, b, r)
        p.setOpacity(1.0)
        if what != "move" and self.by:
            p.setPen(QColor(TOKENS["text.hi"]))
            p.drawText(r.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignCenter, f"{r.width() / self.scale:.2f} s")

    def _wave(self, p: QPainter, b: Box, r: QRectF) -> None:
        """How loud the file is at each pixel of its box."""
        s, wave = M.full(b.item), self.waves[b.id]
        x = np.arange(max(r.left(), 0.0), r.right())
        x = x[(x >= self.visibleRegion().boundingRect().left()) & (x <= self.visibleRegion().boundingRect().right())]
        k = ((s["from"] + (x - self.box_rect(b).left()) / self.scale * s["speed"]) * WAVE).astype(int)
        if s["repeat"] and len(wave):
            begin = int(s["from"] * WAVE)
            k = begin + (k - begin) % max(len(wave) - begin, 1)
        ok = (k >= 0) & (k < len(wave))
        c = QColor(TOKENS[COLOURS["sounds"]])
        c.setAlphaF(0.35)
        p.setPen(c)
        for at, v in zip(x[ok], wave[k[ok]], strict=True):
            h = float(v) * r.height() / 2
            p.drawLine(QPointF(at, r.center().y() - h), QPointF(at, r.center().y() + h))

    def _box(self, p: QPainter, b: Box, r: QRectF) -> None:
        on = b.id == self.selected
        p.save()
        p.setClipRect(r.adjusted(-1, -1, 1, 1))
        p.setBrush(QColor(TOKENS["bg.raised"]))
        p.setPen(QPen(QColor(TOKENS["active" if on else "border.strong"]), 2 if on else 1))
        p.drawRoundedRect(r, 4, 4)
        if b.off >= 0:
            p.setPen(QColor(TOKENS["text.faint"]))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "×")
            p.restore()
            return
        inner = r.adjusted(2, 2, -2, -2)
        text = QColor(TOKENS["text"])
        if b.what == "cards":
            img = self.pictures.get(b.id)
            shot = QRectF(inner.left(), inner.top(), inner.width(), inner.height() - 20)
            if img is not None and not img.isNull():
                w = shot.height() * img.width() / img.height()
                p.setClipRect(shot)
                x = shot.left()
                while x < shot.right():
                    p.drawImage(QRectF(x, shot.top(), w, shot.height()), img)
                    x += w + 1
                p.setClipRect(r)
            elif b.id in self.pictures and shot.width() > 24:
                p.setPen(QColor(TOKENS["text.faint"]))
                p.drawText(shot.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "Not rendered yet")
            tag = M.full(b.item).get("tag", "none")
            if tag != "none":
                p.fillRect(QRectF(inner.left(), shot.bottom(), inner.width(), 3), QColor(tag))
            slot = self.lay.slot(b.id)
            if slot is not None and slot.over:  # the change with the card before, on its corner
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(TOKENS["active"]))
                p.drawPolygon(QPolygonF([inner.topLeft(), inner.topLeft() + QPointF(14, 0), inner.topLeft() + QPointF(0, 14)]))
            row = QRectF(inner.left() + 4, shot.bottom() + 2, inner.width() - 8, 18)
            long = f"{b.b - b.a:.1f} s"
            wide = p.fontMetrics().horizontalAdvance(long)
            if row.width() > wide:
                p.setPen(QColor(TOKENS["text.faint"]))
                p.drawText(row, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, long)
            row.setRight(row.right() - wide - 8)
        else:
            p.fillRect(QRectF(inner.left(), inner.top(), 3, inner.height()), QColor(TOKENS[COLOURS[b.what]]))
            row = inner.adjusted(8, 0, -4, 0)
            if b.what == "sounds" and b.id in self.waves:
                self._wave(p, b, inner)
        if row.width() > 12:
            p.setPen(text)
            p.drawText(row, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(b.label.replace("\n", " "), Qt.TextElideMode.ElideRight, int(row.width())))
        p.restore()
