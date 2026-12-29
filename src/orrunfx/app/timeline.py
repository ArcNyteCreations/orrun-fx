# SPDX-License-Identifier: GPL-3.0-or-later
"""The timeline ruler: frame ticks, playback range, per-solver cache lanes,
markers and a draggable playhead, painted in one widget.

It keeps the QSlider-style API the window already uses (value, setValue,
setRange, valueChanged, cached_to) so it can replace the old slider.
"""

from __future__ import annotations

from PySide6.QtCore import QLineF, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from .stage.paint import colour
from .theme import TOKENS

LABEL_STEPS = (1, 2, 5, 10, 12, 24, 48, 96, 120, 240, 480, 960, 1200, 2400, 4800, 9600)
MIN_LABEL_PX = 56
PAD = 12  # px left and right of frame 0 and the last frame
RULER_H = 24
LANE_H = 5
LANE_GAP = 3
SOUND_H = 20  # a row of sounds
SOUND_ROWS = 3  # sounds at the same time lie under each other, in this many rows


def label_step(px_per_frame: float, fps: float = 24.0) -> int:
    """Frames between labelled ticks: the smallest 'nice' step at least MIN_LABEL_PX apart.

    Multiples of the frame rate are preferred so labels land on whole seconds.
    """
    nice = sorted(set(LABEL_STEPS) | {int(fps) * k for k in (1, 2, 5, 10, 20, 50) if fps >= 1})
    for s in nice:
        if s * px_per_frame >= MIN_LABEL_PX:
            return s
    return nice[-1]


def minor_step(step: int) -> int:
    """Frames between the small ticks under labels ``step`` apart."""
    return max(1, step // (5 if step % 5 == 0 else 4 if step % 4 == 0 else 2 if step % 2 == 0 else step))


class TimelineWidget(QWidget):
    valueChanged = Signal(int)  # playhead moved by the user
    rangeChanged = Signal(int, int)  # playback in/out moved
    rangeSet = Signal()  # a drag of the in or out mark was let go
    soundMoved = Signal(str, float)  # a sound dragged this many frames
    soundMenu = Signal(str, QPoint)  # right-click on a sound, at this place on the screen
    markerActivated = Signal(int)  # double-click: add or rename a marker at this frame

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(RULER_H + 2 * (LANE_H + LANE_GAP) + 8)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self._min, self._max = 0, 240
        self._value = 0
        self.range_in, self.range_out = 0, 240
        self.cached_to = 0  # frames 0..cached_to are cached (contiguous)
        self.has_cache = False
        self.cooking_to: int | None = None
        self.lanes: list[tuple[str, str]] = []  # (label, colour token) per solver
        self.markers: list[dict] = []  # {"frame", "name", "note"}
        self.keyframes: list[float] = []  # keys of the node being looked at, drawn as diamonds
        self.sounds: list[dict] = []  # timeline_sound.mixed_of's rows, each with its "row"
        self._sound_drag: tuple[str, float, float] | None = None  # (which, frame it was taken at, frame it is at)
        self.fps = 24.0
        self._drag: str | None = None  # "playhead", "in", "out"

    # -- QSlider-like API -------------------------------------------------------------
    def value(self) -> int:
        return self._value

    def setValue(self, v: int) -> None:
        v = max(self._min, min(self._max, int(v)))
        if v != self._value:
            self._value = v
            self.update()
            if not self.signalsBlocked():
                self.valueChanged.emit(v)

    def setRange(self, lo: int, hi: int) -> None:
        self._min, self._max = int(lo), max(int(lo) + 1, int(hi))
        self.range_in = max(self._min, min(self.range_in, self._max - 1))
        self.range_out = min(self._max, max(self.range_out, self.range_in + 1))
        self.setValue(self._value)
        self.update()

    def minimum(self) -> int:
        return self._min

    def maximum(self) -> int:
        return self._max

    def set_play_range(self, a: int, b: int) -> None:
        a = max(self._min, min(int(a), self._max - 1))
        b = max(a + 1, min(int(b), self._max))
        if (a, b) != (self.range_in, self.range_out):
            self.range_in, self.range_out = a, b
            self.update()
            self.rangeChanged.emit(a, b)

    def set_sounds(self, rows: list[dict]) -> None:
        """Sounds under the ruler: the first free row each."""
        ends = [-1e18] * SOUND_ROWS
        out = []
        for x in sorted(rows, key=lambda x: x["from"]):
            i = next((i for i, e in enumerate(ends) if e <= x["from"]), min(range(SOUND_ROWS), key=lambda i: ends[i]))
            ends[i] = max(ends[i], x["to"])
            out.append({**x, "row": i})
        self.sounds = out
        self.setMinimumHeight(RULER_H + 2 * (LANE_H + LANE_GAP) + 8 + self.sound_height())
        self.update()

    def sound_height(self) -> int:
        return SOUND_H * (1 + max((x["row"] for x in self.sounds), default=-1))

    def sound_rect(self, x: dict) -> QRectF:
        by = self._sound_drag[2] - self._sound_drag[1] if self._sound_drag and self._sound_drag[0] == x["id"] else 0.0
        top = RULER_H + LANE_GAP + 1 + max(1, len(self.lanes)) * (LANE_H + LANE_GAP) + x["row"] * SOUND_H
        a = self.x_of(x["from"] + by)
        return QRectF(a, top, max(3.0, self.x_of(x["to"] + by) - a), SOUND_H - 2)

    def sound_at(self, pos: QPointF) -> dict | None:
        return next((x for x in reversed(self.sounds) if self.sound_rect(x).adjusted(-2, 0, 2, 0).contains(pos)), None)

    # -- geometry ----------------------------------------------------------------------
    def px_per_frame(self) -> float:
        return (self.width() - 2 * PAD) / max(1, self._max - self._min)

    def x_of(self, frame: float) -> float:
        return PAD + (frame - self._min) * self.px_per_frame()

    def frame_at(self, x: float) -> int:
        return max(self._min, min(self._max, round((x - PAD) / self.px_per_frame() + self._min)))

    def marker_at(self, x: float, y: float) -> dict | None:
        if y > RULER_H:
            return None
        for m in self.markers:
            if abs(self.x_of(m["frame"]) - x) <= 5:
                return m
        return None

    # -- painting --------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        t = TOKENS
        p.fillRect(self.rect(), colour(t["bg.track"]))

        # playback range: everything outside it is dimmed
        xa, xb = self.x_of(self.range_in), self.x_of(self.range_out)
        outside = QColor(0, 0, 0, 150)
        p.fillRect(QRectF(0, 0, xa, h), outside)
        p.fillRect(QRectF(xb, 0, w - xb, h), outside)

        # ruler ticks and labels
        step = label_step(self.px_per_frame(), self.fps)
        minor = minor_step(step)
        font = QFont(p.font())
        font.setPixelSize(t["size.xs"])
        p.setFont(font)
        faint, dim = QColor(t["text.faint"]), QColor(t["border.strong"])
        f = self._min - self._min % minor
        while f <= self._max:
            x = self.x_of(f)
            major = f % step == 0
            p.setPen(QPen(faint if major else dim, 1))
            p.drawLine(QPointF(x, RULER_H - (9 if major else 4)), QPointF(x, RULER_H))
            if major and x + 4 + p.fontMetrics().horizontalAdvance(str(f)) < w:
                p.drawText(QRectF(x + 3, 2, 60, 14), Qt.AlignLeft | Qt.AlignVCenter, str(f))
            f += minor
        p.setPen(QPen(QColor(t["border"]), 1))
        p.drawLine(QPointF(0, RULER_H + 0.5), QPointF(w, RULER_H + 0.5))

        # cache lanes, one per solver
        y = RULER_H + LANE_GAP + 1
        for _, token in self.lanes or [("", "state.cached")]:
            base = QColor(t[token])
            empty = QColor(base)
            empty.setAlpha(28)
            p.setPen(Qt.NoPen)
            p.setBrush(empty)
            p.drawRoundedRect(QRectF(self.x_of(self._min), y, self.x_of(self._max) - self.x_of(self._min), LANE_H), 2, 2)
            if self.has_cache:
                p.setBrush(base)
                p.drawRoundedRect(QRectF(self.x_of(self._min), y, max(2.0, self.x_of(self.cached_to) - self.x_of(self._min)), LANE_H), 2, 2)
            if self.cooking_to is not None and self.cooking_to > self.cached_to:
                c = QColor(t["state.cooking"])
                c.setAlpha(110)
                p.setBrush(c)
                x0 = self.x_of(self.cached_to)
                p.drawRect(QRectF(x0, y, self.x_of(self.cooking_to) - x0, LANE_H))
            y += LANE_H + LANE_GAP

        for x in self.sounds:
            self._paint_sound(p, x)

        # in / out handles
        acc = QColor(t["text.dim"])
        p.setBrush(acc)
        p.setPen(Qt.NoPen)
        for x, sign in ((xa, 1), (xb, -1)):
            p.drawPolygon(QPolygonF([QPointF(x, RULER_H - 10), QPointF(x, RULER_H), QPointF(x + 7 * sign, RULER_H)]))

        # markers: small flags on the ruler
        for m in self.markers:
            x = self.x_of(m["frame"])
            c = QColor(t["tl.marker"])
            c.setAlpha(200)
            p.setPen(QPen(c, 1))
            p.drawLine(QPointF(x, 2), QPointF(x, h - 2))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(x, 2), QPointF(x + 7, 5), QPointF(x, 8)]))

        # keyframes of the selected node: diamonds along the bottom of the ruler (Blender's timeline keys)
        if self.keyframes:
            p.setPen(QPen(QColor(0, 0, 0, 200), 1))
            r = 5.0
            yk = RULER_H - r - 1
            for f in self.keyframes:
                xk = self.x_of(f)
                p.setBrush(QColor("#ffbe33") if f == self._value else QColor(t["text"]))
                p.drawPolygon(QPolygonF([QPointF(xk, yk - r), QPointF(xk + r, yk), QPointF(xk, yk + r),
                                         QPointF(xk - r, yk)]))

        # playhead
        x = self.x_of(self._value)
        a = QColor(t["tl.playhead"])
        p.setPen(QPen(a, 2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.setPen(Qt.NoPen)
        p.setBrush(a)
        p.drawPolygon(QPolygonF([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 7)]))
        p.end()

    def _paint_sound(self, p: QPainter, x: dict) -> None:
        r = self.sound_rect(x)
        c = QColor(TOKENS["dope.key"] if x["line"] else TOKENS["text.dim"])
        c.setAlpha(70 if x["mute"] else 255)
        bed = QColor(c)
        bed.setAlpha(18 if x["mute"] else 40)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bed)
        p.drawRoundedRect(r, 3, 3)
        wave, seen = x["wave"], r.intersected(QRectF(self.rect()))
        if len(wave) and seen.width() > 0:
            p.setPen(QPen(c, 1))
            lines, mid = [], r.center().y()
            for px in range(int(seen.left()), int(seen.right()) + 1):  # the loudest moment under each pixel
                a = int((px - r.left()) / r.width() * len(wave))
                b = max(a + 1, int((px + 1 - r.left()) / r.width() * len(wave)))
                if 0 <= a < len(wave):
                    high = min(1.0, float(wave[a:b].max())) * (r.height() / 2 - 1)
                    lines.append(QLineF(px + 0.5, mid - high, px + 0.5, mid + high))
            p.drawLines(lines)
        if seen.width() > 30:
            p.setPen(QColor(TOKENS["text"]))
            words = p.fontMetrics().elidedText(x["label"], Qt.TextElideMode.ElideRight, int(seen.width()) - 8)
            p.drawText(seen.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, words)

    # -- interaction ---------------------------------------------------------------------------
    def mousePressEvent(self, e):
        sound = self.sound_at(e.position())
        if sound is not None and e.button() == Qt.MouseButton.RightButton:
            self.soundMenu.emit(sound["id"], e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if sound is not None and not sound["line"]:
            f = (e.position().x() - PAD) / self.px_per_frame()
            self._sound_drag = (sound["id"], f, f)
            return
        x, y = e.position().x(), e.position().y()
        near_in = abs(x - self.x_of(self.range_in)) <= 6 and y <= RULER_H
        near_out = abs(x - self.x_of(self.range_out)) <= 6 and y <= RULER_H
        if near_in or near_out:
            self._drag = "in" if near_in and (not near_out or x < self.x_of(self.range_in)) else "out"
            return
        self._drag = "playhead"
        self.setValue(self.frame_at(x))

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._sound_drag is not None:
            who, a, _b = self._sound_drag
            self._sound_drag = (who, a, a + round((x - PAD) / self.px_per_frame() - a))
            self.update()
            return
        if self._drag == "playhead":
            self.setValue(self.frame_at(x))
        elif self._drag == "in":
            self.set_play_range(self.frame_at(x), self.range_out)
        elif self._drag == "out":
            self.set_play_range(self.range_in, self.frame_at(x))
        else:
            m = self.marker_at(x, y)
            s = self.sound_at(e.position())
            if s is not None:
                how = "Its line: say it again from another frame to move it" if s["line"] else "Drag to move it, right-click for its settings"
                QToolTip.showText(e.globalPosition().toPoint(), f"{s['label']}\nFrames {s['from']:.0f} to {s['to']:.0f}. {how}", self)
            if m:
                tip = f"{m['name'] or 'Marker'}  ·  frame {m['frame']}" + (f"\n{m['note']}" if m.get("note") else "")
                QToolTip.showText(e.globalPosition().toPoint(), tip, self)
            near = y <= RULER_H and min(abs(x - self.x_of(self.range_in)), abs(x - self.x_of(self.range_out))) <= 6
            self.setCursor(Qt.SizeHorCursor if near else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _):
        if self._sound_drag is not None:
            who, a, b = self._sound_drag
            self._sound_drag = None
            if b != a:
                for x in self.sounds:  # it stays where it was let go until the mix is made again
                    if x["id"] == who:
                        x["from"], x["to"] = x["from"] + b - a, x["to"] + b - a
                self.soundMoved.emit(who, b - a)
            self.update()
            return
        was, self._drag = self._drag, None
        if was in ("in", "out"):
            self.rangeSet.emit()

    def mouseDoubleClickEvent(self, e):
        m = self.marker_at(e.position().x(), e.position().y())
        self.markerActivated.emit(m["frame"] if m else self.frame_at(e.position().x()))
