# SPDX-License-Identifier: GPL-3.0-or-later
"""The Curves editor: a node's animated channels as curves over frames (Blender's Graph Editor, Houdini's
Animation Editor).

Keys are diamonds. Click one, Shift+click more, drag a box round them, or press A for all. Drag a chosen key to move them all,
on every channel (Shift: value only, Ctrl: frame only). G moves and S scales them with the mouse, as in Blender: X or Y keeps
to one axis, a typed number is exact, a click keeps it and Escape puts everything back. X deletes, Ctrl+C and Ctrl+V copy and
paste at the playhead, Shift+D copies and moves. Right-click for interpolation, handle types and the slider tools (Scale
Average, Push Pull ...). Whatever it changes, on however many channels, is one undo step.

Double-click on a curve to add a key there. Drag the end of a key's handle to bend the curve (Shift: that side alone, a
corner). With several channels each is scaled to fit (N toggles, like Blender's Normalize). Expression channels draw
dash-dot-dot (they cannot be dragged: edit the expression); keyed curves differ by line style as well as colour. Home frames
everything (Fit), B bakes a channel to a key on every frame.

Like every editor here, it only reports edits: the window turns them into the ``set_keyframes``, ``set_keyframe``,
``delete_keyframe`` and ``anim_edit_keys`` commands an agent can call too.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QCursor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QSizePolicy, QWidget

from ..anim import curve as _C
from ..anim import keys as _K
from ..anim import many as _M
from .icons import pixmap
from .theme import TOKENS
from .timeline import label_step

CHANNEL_COLOURS = ("#ffc857", "#c9a7ff", "#f59ac8", "#4cc2ff", "#e6e6e6", "#ff9f5a", "#9be564", "#b8b8ff")
AXIS_COLOURS = {"x": "#ff5c5c", "y": "#7bd88f", "z": "#6cb6ff"}  # Blender's axis colours
KEY_R = 6.0
# curves told apart by line style as well as tone (bible v3 section 5: colour alone fails for colour-blind users)
LINE_STYLES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine, Qt.PenStyle.DashDotLine)
MARGIN = 36.0
LIST_W, LIST_ROW, ROOMY = 150.0, 20.0, 460  # the list of channels beside the curves, where the editor is wide enough for it
CLICK = 3.0  # px the mouse may shake before a click is a drag
SLIDE_PX = 200.0  # px from a slider tool's middle to its end
OWN_KEYS = (Qt.Key.Key_Home, Qt.Key.Key_F, Qt.Key.Key_N, Qt.Key.Key_X, Qt.Key.Key_Y, Qt.Key.Key_Delete, Qt.Key.Key_A, Qt.Key.Key_G,
            Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_B, Qt.Key.Key_T, Qt.Key.Key_V)  # fmt: skip
CHANNEL_NAMES = {"translate": "Location", "rotate": "Rotation", "scale": "Scale",
                 **{f"{k}.{a}": f"{a.upper()} {w}" for a in "xyz" for k, w in (("translate", "Location"), ("rotate", "Rotation"), ("scale", "Scale"))}}


def channel_order(chan: str) -> tuple[int, str]:
    """Location, Rotation and Scale first, as Blender lists them; the others by name."""
    what = chan.partition(".")[0]
    moves = ("translate", "rotate", "scale")
    return (moves.index(what) if what in moves else len(moves), chan)


def shown_channel(chan: str) -> str:
    """A curve's name as Blender has it: X Location for translate.x, X Center for center.x."""
    what, dot, axis = chan.rpartition(".")
    plain = f"{axis.upper()} {what.replace('_', ' ').title()}" if dot and axis in "xyz" else chan.replace("_", " ").title()
    return CHANNEL_NAMES.get(chan, plain)


HANDLE_WORDS = {"free": "Free", "aligned": "Aligned", "vector": "Vector", "auto": "Automatic", "auto_clamped": "Auto Clamped"}


INTERP_TIPS = {"constant": "Holds its value until the next key", "linear": "A straight line to the next key",
               "bezier": "A curve you shape with the handles", "smooth": "Flows through every key without stopping at it; no handles",
               "ease": "Slows down to a stop at every key; no handles"}


class CurveEditor(QWidget):
    keysEdited = Signal(str, str, list)  # node, channel, new keys
    manyEdited = Signal(str, dict)  # node, {channel: new keys}: one undo step
    keyAdded = Signal(str, str, float, float)  # node, channel, frame, value
    keyDeleted = Signal(str, str, float)  # node, channel, frame
    frameRequested = Signal(int)  # click on the ruler: move the playhead
    message = Signal(str)
    chosen = Signal()  # another channel is the active one

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.node: str | None = None
        self.channels: dict[str, dict] = {}  # channel -> {"keys": [...], "expression": str|None, "samples": [...]}
        self.frame = 0
        self.view = [0.0, 48.0, -1.0, 1.0]  # frame min/max, value min/max
        self._grab: dict | None = None  # chosen keys that follow the mouse, by a drag or after G, S or a slider tool
        self._box: dict | None = None  # a box being dragged
        self._bend = None  # (channel, key index, "hl" or "hr", original keys, one side alone)
        self._pan = None
        self._active_key: tuple[str, int] | None = None
        self.picked: set[tuple[str, int]] = set()  # the chosen keys: (channel, index); the active one is among them
        self.fps = 24.0
        self.clip: dict[str, list] = {}  # copied keys
        self.fill_clean: Callable[[QMenu], None] = lambda _m: None  # the window adds the Clean Up menu
        self.user_view = False
        self.normalize = False  # on: with several channels, each is scaled to -1..1 so all are readable
        self.ranges: dict[str, tuple[float, float]] = {}
        self.hidden: set[str] = set()  # the channels switched off in the list

    # -- model ----------------------------------------------------------------------------------------
    @property
    def _active(self) -> tuple[str, int] | None:
        return self._active_key

    @_active.setter
    def _active(self, key: tuple[str, int] | None) -> None:
        was, self._active_key = self._active_key, key
        if (was and was[0]) != (key and key[0]):
            self.chosen.emit()

    @property
    def selected(self) -> tuple[str, int] | None:
        """The active key; choosing one this way chooses it alone."""
        return self._active

    @selected.setter
    def selected(self, key: tuple[str, int] | None) -> None:
        self._active = key
        self.picked = {key} if key is not None else set()

    def rows(self) -> dict[str, list[int]]:
        """The chosen keys, by channel."""
        out: dict[str, list[int]] = {}
        for chan, i in sorted(self.picked):
            if 0 <= i < len(self._keys(chan)):
                out.setdefault(chan, []).append(i)
        return out

    def span(self) -> tuple[float, float] | None:
        """The frames the chosen keys cover, once there are two or more on a channel; else None: everything."""
        rows = self.rows()
        f = [_K.frame(self._keys(c)[i]) for c, mine in rows.items() for i in mine]
        return (min(f), max(f)) if any(len(mine) > 1 for mine in rows.values()) else None

    @property
    def seen(self) -> dict[str, dict]:
        """The channels that are drawn and can be clicked."""
        return {c: v for c, v in self.channels.items() if c not in self.hidden}

    def _keys(self, chan: str) -> list:
        return self.channels.get(chan, {}).get("keys", [])

    def choose(self, rows: dict[str, list[int]]) -> None:
        self.picked = {(c, i) for c, mine in rows.items() for i in mine}
        if self._active not in self.picked:
            self._active = min(self.picked, default=None)
        self.update()

    def select_all(self, on: bool = True) -> None:
        self.choose({c: list(range(len(self._keys(c)))) for c in self.seen} if on else {})

    def set_channels(self, node: str | None, channels: dict[str, dict], frame_range: tuple[float, float]) -> None:
        if node != self.node:
            self.user_view = False
            self.hidden = set()
            self.selected = self._grab = self._box = self._bend = None
        elif self._grab is not None and any(channels.get(c, {}).get("keys") != ks for c, ks in self._grab["was"].items()):
            self._drop(False)  # the keys being dragged were changed by something else
        if self._grab is None:
            self._stay_chosen(channels)
        self.node, self.channels = node, dict(channels)
        if self._grab is not None:  # filled in again under a drag: it goes on
            self._grab["shown"] = {c: self.channels[c] for c in self._grab["rows"]}
            self._follow()
        self._ranges()
        if not self.user_view:
            self.frame_all(frame_range)
        self.update()

    def _stay_chosen(self, channels: dict[str, dict]) -> None:
        """The same keys stay chosen, by their frames, when the channels are filled in again."""
        def find(key):
            chan, i = key
            if not 0 <= i < len(self._keys(chan)):
                return None
            f = _K.frame(self._keys(chan)[i])
            return next(((chan, n) for n, k in enumerate(channels.get(chan, {}).get("keys", [])) if abs(_K.frame(k) - f) < 1e-3), None)

        picked, active = {find(k) for k in self.picked} - {None}, find(self._active) if self._active else None
        self.picked, self._active = picked, active if active in picked else min(picked, default=None)

    def set_frame(self, frame: int) -> None:
        if frame != self.frame:
            self.frame = frame
            self.update()

    def _ranges(self) -> None:
        self.ranges = {}
        for chan, c in self.channels.items():
            vals = [v for _, v in c.get("samples", [])] + [k[1] for k in c.get("keys", [])]
            lo, hi = (min(vals), max(vals)) if vals else (-1.0, 1.0)
            if hi - lo < 1e-9:
                lo, hi = lo - 1.0, hi + 1.0
            self.ranges[chan] = (lo, hi)

    @property
    def normalized(self) -> bool:
        return self.normalize and len(self.channels) > 1

    def norm(self, chan: str | None, v: float) -> float:
        if not self.normalized or chan is None:
            return v
        lo, hi = self.ranges.get(chan, (-1.0, 1.0))
        return (v - lo) / (hi - lo) * 2 - 1

    def denorm(self, chan: str | None, v: float) -> float:
        if not self.normalized or chan is None:
            return v
        lo, hi = self.ranges.get(chan, (-1.0, 1.0))
        return (v + 1) / 2 * (hi - lo) + lo

    def set_normalize(self, on: bool) -> None:
        self.normalize = on
        self.user_view = False
        self.frame_all()

    def frame_all(self, frame_range: tuple[float, float] | None = None) -> None:
        f0, f1 = frame_range or (self.view[0], self.view[1])
        vals = [self.norm(ch, v) for ch, c in self.seen.items() for _, v in c.get("samples", [])]
        vals += [self.norm(ch, k[1]) for ch, c in self.seen.items() for k in c.get("keys", [])]
        frames = [k[0] for c in self.seen.values() for k in c.get("keys", [])]
        if frames:
            f0, f1 = min(f0, *frames), max(f1, *frames)
        lo, hi = (min(vals), max(vals)) if vals else (-1.0, 1.0)
        if hi - lo < 1e-6:
            lo, hi = lo - 1.0, hi + 1.0
        pad = (hi - lo) * 0.12
        self.view = [float(f0), float(max(f1, f0 + 1)), lo - pad, hi + pad]
        self.update()

    # -- mapping ---------------------------------------------------------------------------------------
    def _plot(self) -> QRectF:
        left = MARGIN + 18 + self._list_w()
        return QRectF(left, 20, max(10.0, self.width() - left - 12), max(10.0, self.height() - 34))

    def _list_w(self) -> float:
        return LIST_W if self.channels and self.width() >= ROOMY else 0.0

    def _row_at(self, p: QPointF) -> str | None:
        """The channel whose row of the list is under a point."""
        i = int((p.y() - 20 + self._list_from()) // LIST_ROW)
        return list(self.channels)[i] if p.y() >= 20 and 0 <= i < len(self.channels) else None

    def _list_from(self) -> float:
        """How far the list is scrolled: far enough to show the active channel."""
        over = len(self.channels) * LIST_ROW - (self.height() - 24)
        if over <= 0 or self._active is None or self._active[0] not in self.channels:
            return 0.0
        return min(over, max(0.0, (list(self.channels).index(self._active[0]) + 1) * LIST_ROW - (self.height() - 24)))

    def to_px(self, f: float, v: float, chan: str | None = None) -> QPointF:
        r = self._plot()
        f0, f1, v0, v1 = self.view
        v = self.norm(chan, v)
        return QPointF(r.left() + (f - f0) / (f1 - f0) * r.width(), r.bottom() - (v - v0) / (v1 - v0) * r.height())

    def from_px(self, p: QPointF, chan: str | None = None) -> tuple[float, float]:
        r = self._plot()
        f0, f1, v0, v1 = self.view
        v = v0 + (r.bottom() - p.y()) / r.height() * (v1 - v0)
        return f0 + (p.x() - r.left()) / r.width() * (f1 - f0), self.denorm(chan, v)

    def colour(self, channel: str, i: int) -> QColor:
        axis = channel.rpartition(".")[2] if "." in channel else ""
        axis = axis[1:] if axis in ("rx", "ry", "rz") else axis  # a joint's turn
        return QColor(AXIS_COLOURS.get(axis, CHANNEL_COLOURS[i % len(CHANNEL_COLOURS)]))

    def key_at(self, p: QPointF) -> tuple[str, int] | None:
        mine = self._active[0] if self._active else None  # where curves lie on each other: the active one, then the one on top
        for chan, c in sorted(reversed(self.seen.items()), key=lambda x: x[0] != mine):
            for i, k in enumerate(c.get("keys", [])):
                q = self.to_px(k[0], k[1], chan)
                if abs(q.x() - p.x()) <= KEY_R + 3 and abs(q.y() - p.y()) <= KEY_R + 3:
                    return chan, i
        return None

    def handles(self) -> dict[str, QPointF]:
        """Where the selected key's handles end on screen: {"hl": point, "hr": point}."""
        if self.selected is None or self.selected[0] not in self.channels:
            return {}
        chan, i = self.selected
        keys = self.channels[chan].get("keys", [])
        if not 0 <= i < len(keys):
            return {}
        f, v = float(keys[i][0]), float(keys[i][1])
        return {side: self.to_px(f + dx, v + dy, chan) for side, (dx, dy) in _C.handles_at(keys, i).items()}

    def handle_at(self, p: QPointF) -> str | None:
        return next((s for s, q in self.handles().items() if math.hypot(q.x() - p.x(), q.y() - p.y()) <= KEY_R + 1), None)

    def _redrawn(self, chan: str, keys: list) -> None:
        """The channel shows ``keys`` while they are dragged, its curve too."""
        c = self.channels[chan]
        s = c.get("samples", [])
        if s and keys and not c.get("expression"):
            ch = {"keys": keys, **c["how"]} if c.get("how") else keys  # its modifiers and how it goes on
            s = [(f, float(_C.value_at(ch, float(f)))) for f, _v in s]
        self.channels[chan] = {**c, "keys": keys, "samples": s}

    def curve_at(self, p: QPointF) -> str | None:
        f, _ = self.from_px(p)
        best, dist = None, 12.0
        for chan, c in self.seen.items():
            s = c.get("samples", [])
            if not s:
                continue
            j = min(range(len(s)), key=lambda i: abs(s[i][0] - f))
            d = abs(self.to_px(*s[j], chan).y() - p.y())
            if d < dist:
                best, dist = chan, d
        return best

    # -- drawing ---------------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = TOKENS
        p.fillRect(self.rect(), QColor(t["bg.input"]))
        r = self._plot()
        f0, f1, v0, v1 = self.view
        font = QFont(p.font())
        font.setPixelSize(int(t["size.xs"]))
        p.setFont(font)
        # grid: frames along x, values along y
        fstep = label_step(r.width() / max(1e-6, f1 - f0), self.fps)  # numbered like the Timeline
        vstep = _nice((v1 - v0) / max(2, r.height() / 36))
        p.setPen(QPen(QColor(t["border"]), 1))
        f = math.ceil(f0 / fstep) * fstep
        while f <= f1:
            x = self.to_px(f, 0).x()
            p.setPen(QPen(QColor(t["border"]), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor(t["text.faint"]))
            p.drawText(QRectF(x - 30, 2, 60, 16), Qt.AlignCenter, f"{f:g}")
            f += fstep
        v = math.ceil(v0 / vstep) * vstep
        while v <= v1:
            y = self.to_px(0, v).y()
            p.setPen(QPen(QColor(t["border"]), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(t["text.faint"]))
            if not self.normalized:  # normalized curves share no single value scale
                p.drawText(QRectF(self._list_w(), y - 8, MARGIN + 12, 16), Qt.AlignRight | Qt.AlignVCenter, f"{0.0 if abs(v) < 1e-6 * vstep else v:.4g}")
            v += vstep
        if not self.channels:
            p.setPen(QColor(t["text.faint"]))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Select an animated object. Key a setting with its ◇ button in Properties,\n"
                       "or right-click a field to add an expression.")
        p.setClipRect(r.adjusted(-KEY_R - 2, -KEY_R - 2, KEY_R + 2, KEY_R + 2))
        for i, (chan, c) in enumerate(self.channels.items()):
            if chan in self.hidden:
                continue
            col = self.colour(chan, i)
            s = c.get("samples", [])
            if len(s) > 1:
                path = QPainterPath(self.to_px(*s[0], chan))
                for fv in s[1:]:
                    path.lineTo(self.to_px(*fv, chan))
                pen = QPen(col, 2.0)
                pen.setStyle(Qt.PenStyle.DashDotDotLine if c.get("expression") else self.line_style(i))
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
            for j, k in enumerate(c.get("keys", [])):
                q = self.to_px(k[0], k[1], chan)
                sel = (chan, j) in self.picked
                p.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
                p.setBrush(QColor(t["handle.box"]) if sel else QColor(t["text"]))
                p.drawPolygon(QPolygonF([q + QPointF(0, -KEY_R), q + QPointF(KEY_R, 0), q + QPointF(0, KEY_R),
                                         q + QPointF(-KEY_R, 0)]))
        ends = self.handles()  # the selected key's
        if ends and self.selected:
            chan, j = self.selected
            k = self.channels[chan]["keys"][j]
            q = self.to_px(k[0], k[1], chan)
            p.setPen(QPen(QColor(t["handle.box"]), 1.2))
            p.setBrush(QColor(t["text"]))
            for e in ends.values():
                p.drawLine(q, e)
                p.drawEllipse(e, 3.5, 3.5)
        if self._box is not None:
            p.setPen(QPen(QColor(t["handle.box"]), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(self._box["start"], self._box["at"]).normalized())
        p.setClipping(False)
        if self._grab is not None and self._grab.get("says"):
            p.setPen(QColor(t["text"]))
            p.drawText(QRectF(r.left() + 6, r.bottom() - 18, r.width() - 12, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       self._grab["says"])
        self._draw_list(p, r)
        # playhead
        px = self.to_px(self.frame, 0).x()
        if r.left() <= px <= r.right():
            p.setPen(QPen(QColor(t["tl.playhead"]), 2))
            p.drawLine(QPointF(px, 0), QPointF(px, self.height()))
        p.end()

    def _draw_list(self, p: QPainter, r: QRectF) -> None:
        """Blender's list of channels: an eye, its color, its name; the active one is lit. A narrow editor has the names on its curves."""
        t, wide = TOKENS, self._list_w()
        step = LIST_ROW if wide else min(16.0, (r.height() - 4) / max(1, len(self.channels)))
        y = 20.0 - self._list_from() if wide else r.top() + 2
        if wide:
            p.fillRect(QRectF(0, 0, wide, self.height()), QColor(t["bg.panel"]))
            p.setClipRect(QRectF(0, 20, wide, self.height() - 20))
        for i, chan in enumerate(self.channels):
            label = shown_channel(chan) + (" (expression)" if self.channels[chan].get("expression") else "")
            if self.normalized:
                lo, hi = self.ranges[chan]
                label += f"  {lo:.3g}…{hi:.3g}"
            if not wide:
                p.setPen(self.colour(chan, i))
                p.drawText(QRectF(r.left() + 6, y, 320, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
                y += step
                continue
            if self._active is not None and self._active[0] == chan:
                p.fillRect(QRectF(0, y, wide, step), QColor(t["bg.input"]))
            off = chan in self.hidden
            p.drawPixmap(QPointF(6, y + 3), pixmap("hide_on" if off else "hide_off", "text.faint" if off else "text", 14))
            p.fillRect(QRectF(26, y + 4, 3, step - 8), self.colour(chan, i))
            p.setPen(QColor(t["text.faint"] if off else t["text"]))
            room = QRectF(35, y, wide - 39, step)
            p.drawText(room, Qt.AlignLeft | Qt.AlignVCenter, p.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(room.width())))
            y += step
        p.setClipping(False)

    def _list_click(self, chan: str, eye: bool, shift: bool) -> None:
        """A row of the list: its eye hides the curve, its name chooses all its keys (Shift: these too)."""
        if eye:
            self.hidden ^= {chan}
            self.picked = {k for k in self.picked if k[0] not in self.hidden}
            if self._active not in self.picked:
                self._active = min(self.picked, default=None)
        else:
            self.hidden.discard(chan)
            keys = {(chan, i) for i in range(len(self._keys(chan)))}
            self.picked = self.picked | keys if shift else keys
            self._active = min(keys, default=None)
        self.update()

    # -- interaction -----------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        pos = e.position()
        if self._grab is not None and self._grab["follow"]:  # G, S or a slider tool: a click ends it
            if e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                self._drop(e.button() == Qt.MouseButton.LeftButton)
                return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier):
            self._pan = (pos, list(self.view))
            self.user_view = True
            return
        if e.button() == Qt.RightButton:
            hit = self.key_at(pos)
            if hit:
                if hit in self.picked:
                    self._active = hit
                else:
                    self.selected = hit
                self.update()
                self.key_menu(*hit).popup(e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if pos.x() < self._list_w():
            if (chan := self._row_at(pos)) is not None:
                self._list_click(chan, pos.x() < 24, bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            return
        if pos.y() < self._plot().top():
            self.frameRequested.emit(round(self.from_px(pos)[0]))
            return
        side, hit = self.handle_at(pos), self.key_at(pos)
        if side is not None and hit is not None:  # keys close together: whichever is nearer the mouse
            k, h = self.channels[hit[0]]["keys"][hit[1]], self.handles()[side]
            q = self.to_px(k[0], k[1], hit[0])
            if math.hypot(q.x() - pos.x(), q.y() - pos.y()) <= math.hypot(h.x() - pos.x(), h.y() - pos.y()):
                side = None
        if side is not None and self.selected is not None:
            chan, i = self.selected
            alone = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._bend = (chan, i, side, [_K.copy(k) for k in self.channels[chan]["keys"]], alone)
            return
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if hit is None:
            self._box = {"start": pos, "at": pos, "before": set(self.picked) if shift else set()}
            return
        was = hit in self.picked
        if not was and not shift:
            self.selected = hit
        else:
            self.picked, self._active = self.picked | {hit}, hit
        keep = "value" if shift else "frame" if e.modifiers() & Qt.KeyboardModifier.ControlModifier else ""
        self._take("move", pos, follow=False, axis=keep)
        if self._grab is not None:
            self._grab["click"] = (hit, was, shift)  # what it means if the mouse does not move
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._pan is not None:
            start, view = self._pan
            r = self._plot()
            df = (pos.x() - start.x()) / r.width() * (view[1] - view[0])
            dv = (pos.y() - start.y()) / r.height() * (view[3] - view[2])
            self.view = [view[0] - df, view[1] - df, view[2] + dv, view[3] + dv]
            self.update()
            return
        if self._bend is not None:
            chan, i, side, orig, alone = self._bend
            f, v = self.from_px(pos, chan)
            own = _K.extras(orig[i])
            free = alone or own.get("ht") == "free"
            self._redrawn(chan, _C.with_handle(orig, i, side, f - orig[i][0], v - orig[i][1], align=not free))
            self.update()
            return
        if self._box is not None:
            self._box["at"] = pos
            r = QRectF(self._box["start"], pos).normalized()
            inside = {(c, i) for c in self.seen for i, k in enumerate(self._keys(c)) if r.contains(self.to_px(k[0], k[1], c))}
            self.picked = self._box["before"] | inside
            if self._active not in self.picked:
                self._active = min(self.picked, default=None)
            self.update()
            return
        if self._grab is None:
            over = self.handle_at(pos) or self.key_at(pos)
            self.setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)
            return
        self._grab["at"] = pos
        self._follow()

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            return
        if self._bend is not None:
            chan, _i, _side, orig, _alone = self._bend
            self._bend = None
            keys = self.channels[chan]["keys"]
            if keys != orig and self.node:
                self.keysEdited.emit(self.node, chan, [_K.copy(k) for k in keys])
            return
        if self._box is not None:
            d, self._box = self._box, None
            if (d["at"] - d["start"]).manhattanLength() < CLICK:  # a click on nothing
                self.choose({c: [i for k, i in d["before"] if k == c] for c in self.channels})
            self.update()
            return
        if self._grab is not None and not self._grab["follow"]:
            g = self._grab
            hit, was, shift = g["click"]
            if (g["at"] - g["start"]).manhattanLength() < CLICK:
                self._drop(False)
                if shift and was:
                    self.picked = self.picked - {hit}
                    self._active = min(self.picked, default=None)
                elif not shift:
                    self.selected = hit
                self.update()
            else:
                self._drop(True)

    # -- chosen keys that follow the mouse -----------------------------------------------------------------
    def _take(self, tool: str, pos: QPointF | None = None, follow: bool = True, axis: str = "") -> None:
        """Start ``tool`` ("move", "scale" or one of many.SLIDERS) on the chosen keys."""
        rows = {c: r for c, r in self.rows().items() if not (self.channels[c].get("expression") and not self.channels[c].get("keys"))}
        if not rows or not self.node or self._grab is not None:
            return
        if pos is None:
            pos = QPointF(self.mapFromGlobal(QCursor.pos()))
        self._grab = {"tool": tool, "start": pos, "at": pos, "follow": follow, "axis": axis, "typed": "", "rows": rows, "active": self._active,
                      "was": {c: [_K.copy(k) for k in self._keys(c)] for c in rows}, "shown": {c: self.channels[c] for c in rows}}  # fmt: skip
        if follow:
            self.setFocus()
            self._follow()

    def _typed(self) -> float | None:
        try:
            return float(self._grab["typed"]) if self._grab else None
        except ValueError:
            return None

    def _follow(self) -> None:
        """Show the chosen keys where the mouse, or the number typed, has them now."""
        g = self._grab
        if g is None:
            return
        exact, was, rows, tool = self._typed(), g["was"], g["rows"], g["tool"]
        dx = g["at"].x() - g["start"].x()
        if tool == "move":
            df = 0.0 if g["axis"] == "value" else float(round(self.from_px(g["at"])[0] - self.from_px(g["start"])[0]))
            dv = {c: 0.0 if g["axis"] == "frame" else self.from_px(g["at"], c)[1] - self.from_px(g["start"], c)[1] for c in rows}
            if exact is not None:  # a number is frames, or the value after Y
                df, dv = (0.0, dict.fromkeys(rows, exact)) if g["axis"] == "value" else (exact, dict.fromkeys(rows, 0.0))
            one = next(iter(dv.values()))
            g["says"] = f"Frames {df:+g}" + (f"   Value {one:+.4g}" if len(dv) == 1 or exact is not None else "")
            if g.get("copies"):
                clip = {c: [_K.make(_K.frame(k), _K.value(k) + dv[c], _K.interp(k), **_K.extras(k)) for k in ks]
                        for c, ks in _M.copied(was, rows).items()}  # fmt: skip
                got = _M.pasted(was, clip, min(_K.frame(k) for ks in clip.values() for k in ks) + df)
            else:
                got = _M.move(was, rows, df, dv)
        elif tool == "scale":
            x = exact if exact is not None else max(-10.0, 1.0 + dx / SLIDE_PX)
            time, value = (x if g["axis"] != "value" else 1.0), (x if g["axis"] != "frame" else 1.0)
            ends = {c: [_K.value(was[c][i]) for i in mine] for c, mine in rows.items()}
            middle = {c: (min(v) + max(v)) / 2.0 for c, v in ends.items()}
            g["says"] = f"Scale {x:.3g}" + {"value": " on values", "frame": " in time"}.get(g["axis"], "")
            got = _M.scale(was, rows, time, value, float(self.frame), middle)
        else:
            _label, _tip, none, lo, hi, unit, _fn = _M.SLIDERS[tool]
            x = none + dx / SLIDE_PX * (hi - lo) / 2.0
            if exact is not None:
                x = exact / 100.0 if unit == "%" else exact
            x = min(hi, max(lo, x))
            g["says"] = f"{_label} {x * 100:.0f} %" if unit == "%" else f"{_label} {x:+.1f} frames"
            got = _M.slide(was, rows, tool, x)
        if got is None:
            g["says"] += "   (two keys would land on the same frame)"
            if exact is not None:  # not where a shorter number had them
                for c, keys in was.items():
                    self._redrawn(c, keys)
                self.picked, self._active = {(c, i) for c, mine in rows.items() for i in mine}, g["active"]
        else:
            new, now = got
            for c, keys in new.items():
                self._redrawn(c, keys)
            self.picked = {(c, i) for c, mine in now.items() for i in mine}
            if g["active"] is not None and g["active"][0] in rows:
                c, i = g["active"]
                self._active = (c, now[c][rows[c].index(i)]) if i in rows[c] else self._active
        self.update()

    def _drop(self, keep: bool) -> None:
        """The keys stay where they are now (one undo step), or go back."""
        g, self._grab = self._grab, None
        if g is None:
            return
        if keep:
            self._send({c: self._keys(c) for c in g["rows"] if self._keys(c) != g["was"][c]})
        else:
            for c, shown in g["shown"].items():
                if c in self.channels:
                    self.channels[c] = shown
            self.picked = {(c, i) for c, mine in g["rows"].items() for i in mine}
            self._active = g["active"]
        self.update()

    def _send(self, new: dict[str, list]) -> None:
        """Report new keys: one channel the way it always was, more as one edit."""
        if not new or not self.node:
            return
        new = {c: [_K.copy(k) for k in keys] for c, keys in new.items()}
        if len(new) == 1 and next(iter(new.values())):
            self.keysEdited.emit(self.node, *next(iter(new.items())))
        else:
            self.manyEdited.emit(self.node, new)

    def edit(self, got) -> None:
        """Show and report an edit of many.py: (new keys, which are chosen), or None when it cannot be."""
        if got is None:
            self.message.emit("Two keys would land on the same frame")
            return
        new, now = got
        new = {c: ks for c, ks in new.items() if ks != self._keys(c)}
        for c, keys in new.items():
            self._redrawn(c, keys)
        self.choose(now)
        self._send(new)

    def _all(self) -> dict[str, list]:
        return {c: self._keys(c) for c in self.channels}

    def delete_chosen(self) -> None:
        rows = self.rows()
        if len(self.picked) == 1 and rows and self.node:
            chan, i = next(iter(self.picked))
            self.selected = None
            self.keyDeleted.emit(self.node, chan, float(self.channels[chan]["keys"][i][0]))
        elif rows:
            new = _M.delete(self._all(), rows)
            self.selected = None
            self._send(new)

    def copy(self) -> None:
        if self.rows():
            self.clip = _M.copied(self._all(), self.rows())

    def paste(self) -> None:
        if not self.clip or not self.channels:
            return
        there = {c: self._keys(c) for c in self.channels if not self.channels[c].get("expression")}
        if not set(there) & set(self.clip) and self._active is not None:
            there = {self._active[0]: self._keys(self._active[0])}
        got = _M.pasted(there, self.clip, float(self.frame))
        if got[0]:
            self.edit(got)
        else:
            self.message.emit("None of the copied channels is shown here; choose a key of the channel to paste on")

    def duplicate(self) -> None:
        """Copies of the chosen keys, that follow the mouse (Blender's Shift+D)."""
        rows = self.rows()
        if not rows or self._grab is not None:
            return
        self._take("move")
        if self._grab is not None:
            self._grab["copies"] = True
            self._follow()

    def mouseDoubleClickEvent(self, e):
        if e.button() != Qt.LeftButton or not self.node or e.position().x() < self._list_w():
            return
        chan = self.curve_at(e.position())
        if chan is None:
            self.message.emit("Double-click on a curve to add a key there")
            return
        if self.channels[chan].get("expression") and not self.channels[chan].get("keys"):
            self.message.emit(f"{chan} is driven by an expression; edit it in Properties")
            return
        f, _ = self.from_px(e.position())
        f = float(round(f))
        s = self.channels[chan]["samples"]
        v = min(s, key=lambda fv: abs(fv[0] - f))[1] if s else 0.0
        self.keyAdded.emit(self.node, chan, f, v)

    def wheelEvent(self, e):
        k = 0.87 ** (e.angleDelta().y() / 120.0)
        f, v = self.from_px(e.position())
        f0, f1, v0, v1 = self.view
        if e.position().x() < self._list_w():
            return
        if e.modifiers() & Qt.ControlModifier:  # values only
            self.view = [f0, f1, v + (v0 - v) * k, v + (v1 - v) * k]
        else:
            self.view = [f + (f0 - f) * k, f + (f1 - f) * k, v0, v1]
        self.user_view = True
        self.update()

    def event(self, e) -> bool:
        # copy and paste here are the keys', not the selected object's; so is everything typed while keys follow the mouse
        if e.type() == QEvent.Type.ShortcutOverride:
            ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
            alt_a = e.key() == Qt.Key.Key_A and bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
            if self._grab is not None or alt_a or ctrl and (e.key() == Qt.Key.Key_C and self.picked or e.key() == Qt.Key.Key_V and self.clip):
                e.accept()
                return True
        return super().event(e)

    def _grab_key(self, e) -> None:
        """A key pressed while keys follow the mouse."""
        g, k = self._grab, e.key()
        assert g is not None
        if k == Qt.Key.Key_Escape:
            self._drop(False)
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._drop(True)
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Y) and g["tool"] in ("move", "scale"):
            axis = "frame" if k == Qt.Key.Key_X else "value"
            g["axis"] = "" if g["axis"] == axis else axis
            self._follow()
        elif k == Qt.Key.Key_Backspace:
            g["typed"] = g["typed"][:-1]
            self._follow()
        elif e.text() == "-":  # Blender: the sign, whenever it is pressed
            g["typed"] = g["typed"][1:] if g["typed"].startswith("-") else "-" + g["typed"]
            self._follow()
        elif e.text() and e.text() in "0123456789.":
            g["typed"] += e.text()
            self._follow()

    def keyPressEvent(self, e):
        if self._grab is not None:
            self._grab_key(e)
        elif e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            does = {Qt.Key.Key_C: self.copy, Qt.Key.Key_V: self.paste, Qt.Key.Key_A: self.select_all}.get(e.key())
            if does is not None:
                does()
            else:
                super().keyPressEvent(e)
        elif e.key() in (Qt.Key_Home, Qt.Key_F):
            self.user_view = False
            self.frame_all()
        elif e.key() == Qt.Key_N:
            self.set_normalize(not self.normalize)
        elif e.key() == Qt.Key_B and self.channels:
            self.bake()
        elif e.key() in (Qt.Key_X, Qt.Key_Delete) and self.picked and self.node:
            self.delete_chosen()
        elif e.key() == Qt.Key.Key_A:
            self.select_all(not e.modifiers() & Qt.KeyboardModifier.AltModifier)
        elif e.key() == Qt.Key.Key_T:
            self._ask_kind("Interpolation Mode", self._fill_interpolation)
        elif e.key() == Qt.Key.Key_V:
            self._ask_kind("Handle Type", self._fill_handles)
        elif e.key() == Qt.Key.Key_G and self.picked:
            self._take("move")
        elif e.key() == Qt.Key.Key_S and self.picked:
            self._take("scale")
        elif e.key() == Qt.Key.Key_D and e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.picked:
            self.duplicate()
        else:
            super().keyPressEvent(e)

    @staticmethod
    def line_style(i: int):
        return LINE_STYLES[i % len(LINE_STYLES)]

    def baked(self, chan: str) -> list:
        """A key on every whole frame from the first key to the last, the curve's own value there (evaluated from
        its keys, not the drawn samples): Bake, for a curve that has to leave the app as plain per-frame values."""
        from ..core.animation import evaluate_keys

        keys = self.channels.get(chan, {}).get("keys", [])
        if len(keys) < 2:
            return [_K.copy(k) for k in keys]
        f, last = math.ceil(keys[0][0]), math.floor(keys[-1][0])
        return [[float(g), float(evaluate_keys(keys, float(g))), "linear"] for g in range(int(f), int(last) + 1)]

    def bake(self, chan: str | None = None) -> None:
        chan = chan or (self.selected[0] if self.selected else next(iter(self.channels), None))
        if chan and self.node and chan in self.channels and not self.channels[chan].get("expression"):
            self.keysEdited.emit(self.node, chan, self.baked(chan))

    def key_menu(self, chan: str, i: int) -> QMenu:
        m = QMenu(self)
        m.setToolTipsVisible(True)
        key, rows = self.channels[chan]["keys"][i], self.rows()
        if (chan, i) not in self.picked:
            rows = {chan: [i]}
        n = sum(map(len, rows.values()))
        m.addSection(f"{shown_channel(chan)} @ frame {key[0]:g}" if n == 1 else f"{n} keys")
        self._fill_interpolation(m, rows)
        self._fill_handles(m.addMenu("Handle Type"), rows)
        m.addSeparator()
        if n == 1 and _C.handles_at(self.channels[chan]["keys"], i).keys() == {"hl", "hr"}:
            m.addAction("Smooth Handles", lambda: self._smooth_handles(chan, i))
        pull = m.addMenu("Slider Tools")
        pull.setToolTipsVisible(True)
        for name, (label, tip, *_rest) in _M.SLIDERS.items():
            pull.addAction(label, lambda t=name: self._take(t)).setToolTip(f"{tip}. Move the mouse left and right, then click")
        self.fill_clean(m)
        m.addSeparator()
        m.addAction("Copy", self.copy)
        paste = m.addAction("Paste at the Playhead", self.paste)
        paste.setEnabled(bool(self.clip))
        m.addAction("Bake Channel to Keys", lambda: self.bake(chan))
        m.addAction("Delete Key" if n == 1 else f"Delete {n} Keys", self.delete_chosen)
        return m

    def menu_row(self) -> QWidget:
        """The View, Select, Channel and Key menus over the graph, as in Blender: what the keys do could only be found by key or by
        a right click (testers, round ten)."""
        bar = QWidget(self.parentWidget())
        bar.setObjectName("panel")
        bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 2, 6, 2)
        row.setSpacing(2)
        for word, fill in (("View", self._fill_view), ("Select", self._fill_select), ("Channel", self._fill_channel), ("Key", self._fill_key)):
            b = QPushButton(word)
            b.setFlat(True)
            m = QMenu(b)
            m.setToolTipsVisible(True)
            m.aboutToShow.connect(lambda m=m, fill=fill: (m.clear(), fill(m)))
            b.setMenu(m)
            row.addWidget(b)
        row.addStretch(1)
        return bar

    @staticmethod
    def _row(m: QMenu, word: str, do, on: bool = True, why: str = "") -> QAction:
        a = m.addAction(word)
        a.triggered.connect(lambda _=False: do())
        a.setEnabled(on)
        if not on:
            a.setToolTip(why)
        return a

    def _fill_view(self, m: QMenu) -> None:
        some = "The selected object has no keys yet"
        self._row(m, "Frame All\tHome", lambda: (setattr(self, "user_view", False), self.frame_all()), bool(self.channels), some)
        a = self._row(m, "Normalize\tN", lambda: self.set_normalize(not self.normalize))
        a.setCheckable(True)
        a.setChecked(self.normalize)
        a.setToolTip("Scale each curve to fit")

    def _fill_select(self, m: QMenu) -> None:
        on, why = any(self._keys(c) for c in self.seen), "There are no keys to select"
        self._row(m, "All\tA", self.select_all, on, why)
        self._row(m, "None\tAlt+A", lambda: self.select_all(False), bool(self.picked), "Nothing is selected")
        self._row(m, "Invert", lambda: self.choose({c: [i for i in range(len(self._keys(c))) if (c, i) not in self.picked] for c in self.seen}), on, why)

    def _fill_channel(self, m: QMenu) -> None:
        mine, why = set(self.rows()), "Select a key of the channel first"

        def show(names: set[str]) -> None:
            self.hidden = names
            self.choose({c: v for c, v in self.rows().items() if c not in names})

        self._row(m, "Hide Selected Curves", lambda: show(self.hidden | mine), bool(mine), why)
        self._row(m, "Hide Unselected Curves", lambda: show({c for c in self.channels if c not in mine}), bool(mine), why)
        self._row(m, "Reveal Curves", lambda: show(set()), bool(self.hidden), "Every curve is shown")
        m.addSeparator()
        self._row(m, "Bake Channel to Keys\tB", lambda: self.bake(), bool(self.channels), "The selected object has no keys yet")

    def _fill_key(self, m: QMenu) -> None:
        on, why, rows = bool(self.picked), "Select keys first: click one, or drag a box around them", self.rows()
        self._row(m, "Move\tG", lambda: self._take("move"), on, why)
        self._row(m, "Scale\tS", lambda: self._take("scale"), on, why)
        m.addSeparator()
        self._row(m, "Copy\tCtrl+C", self.copy, on, why)
        self._row(m, "Paste at the Playhead\tCtrl+V", self.paste, bool(self.clip), "Copy keys first")
        self._row(m, "Duplicate\tShift+D", self.duplicate, on, why)
        self._row(m, "Delete\tX", self.delete_chosen, on, why)
        m.addSeparator()
        for word, fill in (("Interpolation Mode\tT", self._fill_interpolation), ("Handle Type\tV", self._fill_handles)):
            sub = m.addMenu(word)
            sub.setToolTipsVisible(True)
            fill(sub, rows)
            sub.setEnabled(on)
        pull = m.addMenu("Slider Tools")
        pull.setToolTipsVisible(True)
        self._fill_pull(pull)
        pull.setEnabled(on)
        self.fill_clean(m)

    def _fill_pull(self, pull: QMenu) -> None:
        for name, (label, tip, *_rest) in _M.SLIDERS.items():
            pull.addAction(label, lambda t=name: self._take(t)).setToolTip(f"{tip}. Move the mouse left and right, then click")

    def _ask_kind(self, title: str, fill) -> None:
        """T and V: a menu under the mouse for the selected keys, as in Blender."""
        if not self.picked:
            self.message.emit("Select keys first: click one, or drag a box around them")
            return
        m = QMenu(title, self)
        m.addSection(title)
        fill(m, self.rows())
        m.popup(QCursor.pos())

    def _fill_interpolation(self, m: QMenu, rows: dict) -> None:
        chosen = [self.channels[c]["keys"][j] for c, mine in rows.items() for j in mine]
        for interp in ("constant", "linear", "bezier", "smooth", "ease"):
            a = m.addAction(interp.capitalize(), lambda it=interp: self.edit(_M.interpolation(self._all(), rows, it)))
            a.setCheckable(True)
            a.setChecked(all(k[2] == interp for k in chosen))
            a.setToolTip(INTERP_TIPS[interp])
        easing = m.addMenu("Easing")
        for name in _K.EASINGS:
            sub = easing.addMenu(name.capitalize())
            for mode, word in (("in", "Ease In"), ("out", "Ease Out"), ("in_out", "Ease In and Out")):
                sub.addAction(word, lambda it=name, md=mode: self.edit(_M.interpolation(self._all(), rows, it, md)))

    def _fill_handles(self, kinds: QMenu, rows: dict) -> None:
        chosen = [self.channels[c]["keys"][j] for c, mine in rows.items() for j in mine]
        for kind, word in HANDLE_WORDS.items():
            a = kinds.addAction(word, lambda k=kind: self.edit(_M.handles(self._all(), rows, k)))
            a.setCheckable(True)
            a.setChecked(bool(chosen) and all(k[2] == "bezier" and _K.extras(k).get("ht", "auto_clamped") == kind for k in chosen))

        if chosen and not any(k[2] == "bezier" for k in chosen):
            kinds.addSection("These keys have no handles yet: a type gives them some")

    def _smooth_handles(self, chan: str, i: int) -> None:
        """Both handles of a key in one line again (after Shift made a corner)."""
        keys = self.channels[chan]["keys"]
        if self.node:
            dx, dy = _C.handles_at(keys, i)["hr"]
            self.keysEdited.emit(self.node, chan, _C.with_handle(keys, i, "hr", dx, dy))


def _nice(x: float) -> float:
    """A round grid step near x: 1, 2 or 5 times a power of ten."""
    if x <= 0 or not math.isfinite(x):
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if x <= m * e:
            return m * e
    return 10 * e
