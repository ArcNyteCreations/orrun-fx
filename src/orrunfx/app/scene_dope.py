# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene Dope Sheet (bible v3 section 5, plan B5): every keyframed node of the scene over the Timeline's span,
with its own frame ruler (numbers, ticks, named markers).

Rows: a Summary row (every key), one row per animated node with an expand arrow, and under an open node one row per
channel with its colour bar and key count. Keys are drawn by interpolation (smooth and linear: a diamond; ease: a
round key; constant: a square with a hold bar to the next key), selected keys amber. A hold bar also joins two keys
that keep the same value. Frames outside the scene range are dimmed, the Timeline's markers run down as faint lines,
and the playhead carries its frame number.

Tool row: Only selected (the selected node's rows alone), Snap (whole frames), Interpolation (for the selected
keys) and the count of selected keys. Click a key to select it (Shift adds), drag on empty space to box-select,
drag a selected key to move the selection (snapped), S or Alt+drag scales the selection's timing round the
playhead, Delete or X removes it. Every edit is one undo step (set_keyframes_many).

Built for big scenes: only the rows on show and the keys inside the visible frames are drawn (bisect into each
channel's sorted frames), so 500 channels x 2,000 keys scroll at 60 fps (tests/app/test_scene_dope.py).
"""

from __future__ import annotations

import bisect
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QToolButton, QVBoxLayout, QWidget

from ..anim import keys as _K
from .stage.glass import colour
from .theme import TOKENS

ROW_H = 18
RULER_H = 20  # the sheet's own frame ruler: numbers, ticks and named markers
LABEL_W = 150  # px of row names at the left (the keys area starts after it)
MAX_ROWS = 10
INTERPS = ("smooth", "linear", "ease", "constant")
AXIS_TOKENS = {"x": "dope.axis.x", "y": "dope.axis.y", "z": "dope.axis.z"}  # Blender's axis colours, softer
SPRITE = 12  # px square a key's picture is drawn into
KEY_SEL = "latch.mark"  # selected keys: the amber the Stage uses for "this one"


@dataclass
class Channel:
    node: str
    chan: str
    keys: list[list]  # [[frame, value, interp], ...] sorted by frame
    frames: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.keys = sorted((_K.make(float(_K.frame(k)), float(_K.value(k)), str(_K.interp(k)), **_K.extras(k))
                            for k in self.keys), key=lambda k: k[0])  # fmt: skip
        self.frames = [k[0] for k in self.keys]


Row = tuple[str, str, str]  # ("summary", "", "") | ("node", node, "") | ("chan", node, chan)
KeyId = tuple[str, str, float]  # (node, channel, frame)


def chan_colour(chan: str) -> QColor:
    """A channel's colour bar: x, y, z components by axis; any other channel a steady hue from its name."""
    axis = chan.rpartition(".")[2]
    if "." in chan and axis in AXIS_TOKENS:
        return colour(str(TOKENS[AXIS_TOKENS[axis]]))
    c = QColor()
    c.setHsv(zlib.crc32(chan.encode()) % 360, 110, 215)
    return c


class DopeModel:
    """The keys and the selection, with every edit as pure data (the widget only draws and asks)."""

    def __init__(self) -> None:
        self.channels: dict[tuple[str, str], Channel] = {}
        self.open: set[str] = set()
        self.selected: set[KeyId] = set()
        self.only: str | None = None  # Only selected: this node's rows alone
        self._cache: dict = {}  # merged keys of node and summary rows (dropped when the keys change)

    # -- data ------------------------------------------------------------------------------------
    def set_graph(self, nodes: dict) -> None:
        """Take every animated channel of the graph's nodes ({id: node dict with "anim"})."""
        self.channels = {(nid, ch): Channel(nid, ch, keys) for nid, n in sorted(nodes.items())
                         for ch, keys in sorted((n.get("anim") or {}).items()) if keys}
        self._cache = {}
        self.selected = {k for k in self.selected if (k[0], k[1]) in self.channels
                         and any(abs(f - k[2]) < 1e-6 for f in self.channels[(k[0], k[1])].frames)}
        self.open &= self.nodes()

    def nodes(self) -> set[str]:
        got = self._cache.get("nodes")
        if got is None:
            got = self._cache["nodes"] = {n for n, _ in self.channels}
        return got

    def rows(self) -> list[Row]:
        key = ("rows", self.only, frozenset(self.open))
        got = self._cache.get(key)
        if got is not None:
            return got
        out: list[Row] = [("summary", "", "")]
        for node in sorted(self.nodes()):
            if self.only is not None and node != self.only:
                continue
            out.append(("node", node, ""))
            if node in self.open:
                out += [("chan", node, ch) for (n, ch) in sorted(self.channels) if n == node]
        self._cache[key] = out
        return out

    def row_channels(self, row: Row) -> list[Channel]:
        kind, node, chan = row
        if kind == "chan":
            return [self.channels[(node, chan)]]
        return [c for (n, _), c in sorted(self.channels.items())
                if (kind == "summary" and (self.only is None or n == self.only)) or n == node]

    def _merged(self, row: Row) -> tuple[list[float], list[str]]:
        """A node or summary row's keys merged by frame (sorted frames, the first channel's interpolation), kept
        until the keys change: the summary of 500 channels x 2,000 keys is built once, not on every paint."""
        key = (row, self.only)
        got = self._cache.get(key)
        if got is None:
            merged: dict[float, str] = {}
            for c in reversed(self.row_channels(row)):
                merged.update(zip(c.frames, (k[2] for k in c.keys)))
            frames = sorted(merged)
            got = (frames, [merged[f] for f in frames])
            self._cache[key] = got
        return got

    def keys_in(self, row: Row, lo: float, hi: float) -> list[tuple[float, str, bool]]:
        """(frame, interp, selected) of the keys a row shows between frames lo and hi; node and summary rows merge
        keys on the same frame (selected if any of them is)."""
        if row[0] == "chan":
            c = self.channels[(row[1], row[2])]
            a, b = bisect.bisect_left(c.frames, lo), bisect.bisect_right(c.frames, hi)
            return [(k[0], k[2], (c.node, c.chan, k[0]) in self.selected) for k in c.keys[a:b]]
        frames, interps = self._merged(row)
        a, b = bisect.bisect_left(frames, lo), bisect.bisect_right(frames, hi)
        if not self.selected:
            return [(frames[i], interps[i], False) for i in range(a, b)]
        sel = {f for (n, _c, f) in self.selected if row[0] == "summary" and (self.only is None or n == self.only)
               or n == row[1]}
        return [(frames[i], interps[i], frames[i] in sel) for i in range(a, b)]

    def holds(self, c: Channel, lo: float, hi: float) -> list[tuple[float, float]]:
        """Frame spans where the value does not change: a constant key to the next, or two keys with one value."""
        a = max(0, bisect.bisect_left(c.frames, lo) - 1)
        b = min(len(c.keys), bisect.bisect_right(c.frames, hi) + 1)
        out = []
        for k0, k1 in zip(c.keys[a:b], c.keys[a + 1:b]):
            if k0[2] == "constant" or abs(k0[1] - k1[1]) < 1e-9:
                out.append((k0[0], k1[0]))
        return out

    # -- selection -------------------------------------------------------------------------------
    def keys_of(self, row: Row, frames: set[float] | None = None) -> set[KeyId]:
        return {(c.node, c.chan, f) for c in self.row_channels(row) for f in c.frames if frames is None or f in frames}

    def select(self, row: Row, frame: float, add: bool) -> None:
        ids = self.keys_of(row, {frame})
        if add:
            self.selected ^= ids if ids <= self.selected else ids - self.selected
        else:
            self.selected = ids

    def box(self, rows: list[Row], lo: float, hi: float, add: bool) -> None:
        ids = set()
        for r in rows:
            for c in self.row_channels(r):
                a, b = bisect.bisect_left(c.frames, lo), bisect.bisect_right(c.frames, hi)
                ids |= {(c.node, c.chan, f) for f in c.frames[a:b]}
        self.selected = (self.selected | ids) if add else ids

    def select_all(self) -> None:
        self.selected = {(c.node, c.chan, f) for c in self.channels.values() for f in c.frames}

    # -- edits: each returns {(node, chan): new keys} for the channels it changes --------------------
    def _remap(self, fn: Callable[[float], float], snap: bool) -> dict[tuple[str, str], list[list]]:
        out = {}
        for key, c in self.channels.items():
            if not any((c.node, c.chan, f) in self.selected for f in c.frames):
                continue
            moved = {}
            for k in c.keys:  # the moved keys first: one lands on (replaces) a key already on that frame
                if (c.node, c.chan, k[0]) in self.selected:
                    f = fn(k[0])
                    if snap:
                        f = float(round(f))
                    moved[f] = _K.make(f, k[1], k[2], **_K.extras(k))
            for k in c.keys:  # unselected keys stay unless a moved key took their frame
                if (c.node, c.chan, k[0]) not in self.selected and k[0] not in moved:
                    moved[k[0]] = _K.copy(k)
            out[key] = [moved[f] for f in sorted(moved)]
        return out

    def move(self, df: float, snap: bool = True) -> dict:
        return self._remap(lambda f: f + df, snap)

    def scale(self, factor: float, pivot: float, snap: bool = True) -> dict:
        return self._remap(lambda f: pivot + (f - pivot) * factor, snap)

    def set_interp(self, interp: str) -> dict:
        if interp not in INTERPS:
            raise ValueError(f"interpolation must be one of {INTERPS}")
        out = {}
        for key, c in self.channels.items():
            if any((c.node, c.chan, f) in self.selected for f in c.frames):
                out[key] = [_K.make(k[0], k[1], interp if (c.node, c.chan, k[0]) in self.selected else k[2], **_K.extras(k))
                            for k in c.keys]  # fmt: skip
        return out

    def delete(self) -> dict:
        out = {}
        for key, c in self.channels.items():
            if any((c.node, c.chan, f) in self.selected for f in c.frames):
                out[key] = [_K.copy(k) for k in c.keys if (c.node, c.chan, k[0]) not in self.selected]
        return out

    def after(self, edits: dict, df: float = 0.0, factor: float = 1.0, pivot: float = 0.0, snap: bool = True) -> None:
        """Keep the selection on the keys an edit moved (their new frames)."""
        def to(f):
            g = pivot + (f - pivot) * factor + df
            return float(round(g)) if snap else g
        self.selected = {(n, ch, to(f)) for (n, ch, f) in self.selected if (n, ch) in edits}


class SceneDopeSheet(QWidget):
    """The rows and keys. ``ruler`` is the TimelineWidget: its span, playhead, scene range and markers (the keys area
    maps the same frames, right of the names). ``on_keys(edits)`` sends {(node, chan): keys}; ``on_seek(frame)``."""

    def __init__(self, ruler, on_keys: Callable[[dict], None], on_seek: Callable[[int], None], parent=None):
        super().__init__(parent)
        self.setObjectName("sceneDopeSheet")
        self.ruler, self.on_keys, self.on_seek = ruler, on_keys, on_seek
        self.model = DopeModel()
        self.snap = True
        self.row_scroll = 0
        self._drag: dict | None = None
        self.on_changed: Callable[[], None] = lambda: None  # the tool row's count follows the selection
        self._sprites: dict = {}
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)

    # -- mapping: the Timeline's frame span over the keys area (right of the names) --------------------
    def px_per_frame(self) -> float:
        return max(1e-6, (self.width() - LABEL_W - 8) / max(1, self.ruler.maximum() - self.ruler.minimum()))

    def x_of(self, frame: float) -> float:
        return LABEL_W + (frame - self.ruler.minimum()) * self.px_per_frame()

    def frame_at(self, x: float) -> float:
        return (x - LABEL_W) / self.px_per_frame() + self.ruler.minimum()

    def visible_rows(self) -> list[Row]:
        rows = self.model.rows()
        return rows[:1] + rows[1 + self.row_scroll:][: MAX_ROWS - 1]

    def wanted_height(self) -> int:
        return RULER_H + ROW_H * min(MAX_ROWS, len(self.model.rows())) + 4

    def row_at(self, y: float) -> Row | None:
        if y < RULER_H:
            return None
        i = int((y - RULER_H) // ROW_H)
        rows = self.visible_rows()
        return rows[i] if 0 <= i < len(rows) else None

    def key_at(self, x: float, y: float) -> tuple[Row, float] | None:
        row = self.row_at(y)
        if row is None or x < LABEL_W:
            return None
        f0, f1 = self.frame_at(x - 6), self.frame_at(x + 6)
        hits = self.model.keys_in(row, f0, f1)
        if not hits:
            return None
        best = min(hits, key=lambda h: abs(self.x_of(h[0]) - x))
        return row, best[0]

    # -- painting ------------------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        rows = self.visible_rows()
        lo, hi = self.frame_at(LABEL_W), self.frame_at(w)
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        text, dim = colour(str(TOKENS.get("text.value", TOKENS["text"]))), colour(str(TOKENS.get("text.key", TOKENS["text"])))
        # scene range: frames outside it dimmed
        shade = colour(str(TOKENS["dope.dim"]))
        xa, xb = self.x_of(self.ruler.range_in), self.x_of(self.ruler.range_out)
        if xa > LABEL_W:
            p.fillRect(QRectF(LABEL_W, 0, xa - LABEL_W, h), shade)
        if xb < w:
            p.fillRect(QRectF(xb, 0, w - xb, h), shade)
        for m in getattr(self.ruler, "markers", []):  # markers run down the rows as faint lines
            x = self.x_of(float(m["frame"]))
            if LABEL_W <= x <= w:
                p.setPen(QPen(colour(str(TOKENS["dope.marker"])), 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, 0), QPointF(x, h))
        sel_c = colour(str(TOKENS[KEY_SEL]))
        self._ruler(p, w, lo, hi, dim)
        ppf = self.px_per_frame()
        base = LABEL_W - self.ruler.minimum() * ppf  # x = base + frame * ppf (x_of, inlined for big scenes)
        for i, row in enumerate(rows):
            y = RULER_H + i * ROW_H
            if i % 2:
                p.fillRect(QRectF(0, y, w, ROW_H), colour(str(TOKENS["dope.row.alt"])))
            kind, node, chan = row
            # the name column
            if kind == "chan":
                p.fillRect(QRectF(16, y + 3, 3, ROW_H - 6), chan_colour(chan))
                n = len(self.model.channels[(node, chan)].keys)
                p.setPen(dim)
                p.drawText(QRectF(24, y, LABEL_W - 60, ROW_H), Qt.AlignmentFlag.AlignVCenter, chan)
                p.drawText(QRectF(LABEL_W - 40, y, 34, ROW_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, str(n))
            else:
                arrow = "" if kind == "summary" else ("▾ " if node in self.model.open else "▸ ")
                p.setPen(text)
                p.drawText(QRectF(4, y, LABEL_W - 8, ROW_H), Qt.AlignmentFlag.AlignVCenter,
                           "Summary" if kind == "summary" else arrow + node)
            # hold bars (channel rows), then the keys
            if kind == "chan":
                c = self.model.channels[(node, chan)]
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour(str(TOKENS["dope.hold"])))
                for a, b in self.model.holds(c, lo, hi):
                    xa, xb = max(LABEL_W, self.x_of(a)), min(w, self.x_of(b))
                    if xb > xa:
                        p.drawRect(QRectF(xa, y + ROW_H / 2 - 2, xb - xa, 4))
            small = kind != "chan"
            last_x = -99.0
            for f, interp, sel in self.model.keys_in(row, lo, hi):
                x = base + f * ppf
                if x < LABEL_W or (x - last_x < 3.0 and not sel):  # keys closer than a few pixels: draw one
                    continue
                last_x = x
                spr = self._sprite(interp, sel, small, sel_c)
                p.drawPixmap(QPointF(x - SPRITE / 2, y + ROW_H / 2 - SPRITE / 2), spr)
        # the playhead and its frame number
        x = self.x_of(self.ruler.value())
        if x >= LABEL_W:
            p.setPen(QPen(colour(str(TOKENS["accent"])), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            tag = str(self.ruler.value())
            tw = p.fontMetrics().horizontalAdvance(tag) + 8
            r = QRectF(x - tw / 2, 1, tw, 13)
            p.fillRect(r, colour(str(TOKENS["accent"])))
            p.setPen(QColor("white"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, tag)
        if self._drag and self._drag.get("kind") == "box":
            a, b = self._drag["start"], self._drag["at"]
            p.setPen(QPen(colour(str(TOKENS["dope.box.edge"])), 1, Qt.PenStyle.DashLine))
            p.setBrush(colour(str(TOKENS["dope.box.fill"])))
            p.drawRect(QRectF(a, b).normalized())
        p.end()

    def _ruler(self, p: QPainter, w: int, lo: float, hi: float, dim: QColor) -> None:
        """Frame numbers and ticks (a step that keeps numbers about 60 px apart), named markers as flags."""
        p.fillRect(QRectF(0, 0, w, RULER_H), colour(str(TOKENS["dope.ruler"])))
        ppf = self.px_per_frame()
        step = next((s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000) if s * ppf >= 60), 10000)
        minor = max(1, step // 5)
        f = int(lo) - int(lo) % minor
        p.setPen(dim)
        while f <= hi + 1:
            x = self.x_of(f)
            if x >= LABEL_W:
                big = f % step == 0
                p.drawLine(QPointF(x, RULER_H - (8 if big else 4)), QPointF(x, RULER_H))
                if big:
                    p.drawText(QRectF(x + 2, 0, 50, RULER_H - 6), Qt.AlignmentFlag.AlignVCenter, str(f))
            f += minor
        for m in getattr(self.ruler, "markers", []):
            x = self.x_of(float(m["frame"]))
            if LABEL_W <= x <= w:
                p.setBrush(colour(str(TOKENS[KEY_SEL])))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(QPolygonF([QPointF(x, RULER_H), QPointF(x - 4, RULER_H - 6), QPointF(x + 4, RULER_H - 6)]))
                p.setPen(dim)
                p.drawText(QRectF(x + 5, RULER_H - 14, 90, 12), Qt.AlignmentFlag.AlignVCenter, str(m.get("name", "")))

    def _sprite(self, interp: str, sel: bool, small: bool, sel_c: QColor) -> QPixmap:
        """One key's picture, drawn once per look and blitted (thousands of keys a frame)."""
        dpr = self.devicePixelRatioF()
        k = (interp, sel, small, dpr)
        spr = self._sprites.get(k)
        if spr is None:
            spr = QPixmap(int(SPRITE * dpr), int(SPRITE * dpr))
            spr.setDevicePixelRatio(dpr)
            spr.fill(Qt.GlobalColor.transparent)
            q = QPainter(spr)
            q.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._key(q, SPRITE / 2, SPRITE / 2, interp, sel, small, sel_c)
            q.end()
            self._sprites[k] = spr
        return spr

    @staticmethod
    def _key(p: QPainter, x: float, y: float, interp: str, sel: bool, small: bool, sel_c: QColor) -> None:
        r = 3.5 if small else 5.0
        fill = sel_c if sel else (colour(str(TOKENS["dope.key.small"])) if small else colour(str(TOKENS["dope.key"])))
        p.setPen(QPen(colour(str(TOKENS["dope.key.edge"])), 1))
        p.setBrush(fill)
        if interp == "constant":
            p.drawRect(QRectF(x - r + 1, y - r + 1, 2 * r - 2, 2 * r - 2))
        elif interp == "ease":
            p.drawEllipse(QPointF(x, y), r - 0.5, r - 0.5)
        else:
            p.drawPolygon(QPolygonF([QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r), QPointF(x - r, y)]))

    # -- mouse and keys -----------------------------------------------------------------------------
    def _send(self, edits: dict, **after) -> None:
        if not edits:
            return
        self.model.after(edits, snap=self.snap, **after)
        self.on_keys(edits)
        self.update()
        self.on_changed()

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        if pos.y() < RULER_H and pos.x() >= LABEL_W:  # the ruler: go to that frame
            self.on_seek(int(round(self.frame_at(pos.x()))))
            return
        add = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        row = self.row_at(pos.y())
        if row is not None and pos.x() < LABEL_W:
            if row[0] == "node":  # the expand arrow (anywhere on the name)
                self.model.open ^= {row[1]}
                self.resized()
                self.update()
            return
        hit = self.key_at(pos.x(), pos.y())
        if hit is not None:
            row, f = hit
            ids = self.model.keys_of(row, {f})
            if not (ids <= self.model.selected) or add:
                self.model.select(row, f, add)
            mode = "scale" if e.modifiers() & Qt.KeyboardModifier.AltModifier else "move"
            self._drag = {"kind": mode, "from": self.frame_at(pos.x()), "at": self.frame_at(pos.x()),
                          "x0": pos.x()}
        else:
            if not add:
                self.model.selected = set()
            self._drag = {"kind": "box", "start": pos, "at": pos, "add": add}
        self.update()
        self.on_changed()

    def mouseMoveEvent(self, e) -> None:
        if not self._drag:
            return
        pos = e.position()
        if self._drag["kind"] == "box":
            self._drag["at"] = pos
        else:
            self._drag["at"] = self.frame_at(pos.x())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d, self._drag = self._drag, None
        if not d:
            return
        if d["kind"] == "box":
            r = QRectF(d["start"], d["at"]).normalized()
            if r.width() < 3 and r.height() < 3:
                self.update()
                return
            rows = [row for i, row in enumerate(self.visible_rows())
                    if r.top() < RULER_H + (i + 1) * ROW_H and r.bottom() > RULER_H + i * ROW_H]
            self.model.box(rows, self.frame_at(r.left()), self.frame_at(r.right()), d["add"])
            self.update()
            self.on_changed()
        elif d["kind"] == "move":
            df = d["at"] - d["from"]
            if self.snap:
                df = float(round(df))
            if abs(df) > 1e-6:
                self._send(self.model.move(df, self.snap), df=df)
        else:  # scale round the playhead, by how far the drag went
            pivot = float(self.ruler.value())
            a, b = d["from"] - pivot, d["at"] - pivot
            if abs(a) > 1e-6 and abs(b - a) > 1e-6:
                self.scale(b / a)

    def scale(self, factor: float) -> None:
        pivot = float(self.ruler.value())
        self._send(self.model.scale(factor, pivot, self.snap), factor=factor, pivot=pivot)

    def move_keys(self, df: float) -> None:
        self._send(self.model.move(df, self.snap), df=df)

    def set_interp(self, interp: str) -> None:
        self._send(self.model.set_interp(interp))

    def delete_selected(self) -> None:
        edits = self.model.delete()
        if edits:
            self.model.selected = set()
            self.on_keys(edits)
            self.update()
            self.on_changed()

    def mouseDoubleClickEvent(self, e) -> None:
        hit = self.key_at(e.position().x(), e.position().y())
        if hit is not None:
            self.on_seek(int(round(hit[1])))

    def keyPressEvent(self, e) -> None:
        k = e.key()
        if k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_X):
            self.delete_selected()
        elif k == Qt.Key.Key_A and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.model.select_all()
            self.update()
            self.on_changed()
        elif k == Qt.Key.Key_S and self.model.selected:
            self.scale(2.0 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.5)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.model.selected:
            self.move_keys(-1.0 if k == Qt.Key.Key_Left else 1.0)
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e) -> None:
        n = len(self.model.rows())
        step = -1 if e.angleDelta().y() > 0 else 1
        self.row_scroll = max(0, min(self.row_scroll + step, max(0, n - MAX_ROWS)))
        self.update()

    def resized(self) -> None:  # the window sets this: the Timeline strip follows the rows
        self.setFixedHeight(self.wanted_height())


class SceneDopePanel(QWidget):
    """The tool row over the sheet: Only selected, Snap, Interpolation, and the selected keys' count."""

    def __init__(self, ruler, on_keys, on_seek, parent=None):
        super().__init__(parent)
        self.setObjectName("sceneDopePanel")
        self.sheet = SceneDopeSheet(ruler, on_keys, on_seek, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        tools = QHBoxLayout()
        tools.setContentsMargins(4, 0, 4, 0)
        self.only_btn = QToolButton()
        self.only_btn.setText("Only selected")
        self.only_btn.setCheckable(True)
        self.only_btn.setObjectName("dopeOnlySelected")
        self.only_btn.setToolTip("Show the selected node's keys alone")
        self.snap_btn = QToolButton()
        self.snap_btn.setText("Snap")
        self.snap_btn.setCheckable(True)
        self.snap_btn.setChecked(True)
        self.snap_btn.setObjectName("dopeSnap")
        self.snap_btn.setToolTip("Moved and scaled keys land on whole frames")
        self.interp_btn = QToolButton()
        self.interp_btn.setText("Interpolation")
        self.interp_btn.setObjectName("dopeInterp")
        self.interp_btn.setToolTip("How the curve leaves the selected keys")
        self.interp_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.interp_btn)
        for name in INTERPS:
            menu.addAction(name.capitalize(), lambda n=name: self.sheet.set_interp(n))
        self.interp_btn.setMenu(menu)
        self.status = QLabel("")
        self.status.setObjectName("dopeStatus")
        for wdg in (self.only_btn, self.snap_btn, self.interp_btn):
            # the Stage writes tool words in caps, wider than Qt's hint for the word as typed (real-app shot, B9)
            f = wdg.font()
            f.setBold(True)
            from PySide6.QtGui import QFontMetrics

            wdg.setMinimumWidth(QFontMetrics(f).horizontalAdvance(wdg.text().upper()) + 28)
            tools.addWidget(wdg)
        tools.addStretch(1)
        tools.addWidget(self.status)
        lay.addLayout(tools)
        lay.addWidget(self.sheet)
        self.selected_node: str | None = None
        self.only_btn.toggled.connect(self._only)
        self.snap_btn.toggled.connect(lambda on: setattr(self.sheet, "snap", on))
        self.sheet.on_changed = self._count
        self._count()

    def _only(self, on: bool) -> None:
        self.sheet.model.only = self.selected_node if on else None
        self.sheet.resized()
        self.sheet.update()

    def set_graph(self, nodes: dict, selected: str | None) -> None:
        self.selected_node = selected if selected in nodes else None
        self.sheet.model.set_graph(nodes)
        if self.only_btn.isChecked():
            self.sheet.model.only = self.selected_node
        self.sheet.resized()
        self.setVisible(bool(self.sheet.model.channels))
        self.sheet.update()
        self._count()

    def _count(self) -> None:
        n = len(self.sheet.model.selected)
        self.status.setText(f"{n} key{'s' if n != 1 else ''} selected" if n else "")
        self.interp_btn.setEnabled(n > 0)

    def wanted_height(self) -> int:
        return self.sheet.wanted_height() + 26 if not self.isHidden() else 0


__all__ = ["DopeModel", "SceneDopePanel", "SceneDopeSheet", "chan_colour"]
