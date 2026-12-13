# SPDX-License-Identifier: GPL-3.0-or-later
"""The Dope Sheet (A7): a posed character's keys, under the timeline ruler in the Timeline drawer.

One row for the whole pose and one per joint any key turns. A key is a diamond tinted by how much room
its tightest joint has left (steel, amber, red: the Pose tool's colours), so a pose at the body's limit
shows on the timeline before anyone plays it. The rows share the ruler's frame-to-x mapping, so a
diamond sits exactly under its frame.

Click a key to go to it; Shift+click adds keys to the selection (or takes one out). Drag retimes the
selected keys together (Ctrl: a copy of the one dragged); Alt+drag stretches or squeezes their timing around
the playhead; Delete (or X) removes them. The right-click menu also moves or copies a key to the playhead,
pastes it there mirrored (left and right swapped) and selects every key. Every edit is one undo step through
the engine's char_rig_* commands. The widget only draws and asks; MainWindow sends the commands.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from .rig_controls import nice, token_for
from .stage.glass import colour
from .theme import TOKENS

ROW_H = 18
DELETE_KEYS = (Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_X)  # keymap.py, context timeline
MAX_ROWS = 7  # rows shown at once; the wheel scrolls the rest
R = 5.0  # diamond half size, px
NAMES = {
    "pose_row": "Pose",
    "empty": "No keys yet: pose the character and Key pose",
    "delete": "Delete key",
    "move_here": "Move key to the playhead",
    "copy_here": "Copy key to the playhead",
    "mirror_here": "Paste mirrored at the playhead",
    "select_all": "Select all keys",
    "delete_many": "Delete {n} keys",
}


class DopeSheet(QWidget):
    """Rows of pose keys for one character. ``ruler`` is the TimelineWidget whose mapping it shares;
    ``on_edit(command, **args)`` sends a char_rig_* edit; ``on_seek(frame)`` moves the playhead."""

    def __init__(self, ruler, on_edit: Callable[..., None], on_seek: Callable[[int], None], parent=None):
        super().__init__(parent)
        self.ruler = ruler
        self.on_edit = on_edit
        self.on_seek = on_seek
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.name: str | None = None
        self.fps = 24.0
        self.keys: list[dict] = []  # char_rig_keys "keys"
        self.joints: list[str] = []
        self.selected: float | None = None  # time of the key clicked last
        self.extra: list[float] = []  # times of the other selected keys (Shift+click)
        self.scroll = 0
        self._drag: dict | None = None
        self.hide()

    # -- data ----------------------------------------------------------------------------------
    def set_keys(self, name: str | None, info: dict | None, fps: float) -> None:
        """Show ``name``'s keys (``info`` as char_rig_keys answers), or hide with no character."""
        self.name, self.fps = name, float(fps)
        self.keys = list(info["keys"]) if info else []
        self.joints = list(info["joints"]) if info else []
        if self.selected is not None and not any(abs(k["time"] - self.selected) < 1e-4 for k in self.keys):
            self.selected = None
        self.extra = [t for t in self.extra if any(abs(k["time"] - t) < 1e-4 for k in self.keys)]
        self.scroll = max(0, min(self.scroll, len(self.joints) + 1 - MAX_ROWS))
        self.setFixedHeight(self.wanted_height() if name else 0)
        self.setVisible(name is not None)
        self.update()

    def rows(self) -> list[str | None]:
        """None is the whole-pose row, then one per joint, scrolled."""
        allrows: list[str | None] = [None, *self.joints]
        return allrows[:1] + allrows[1 + self.scroll:][: MAX_ROWS - 1]

    def wanted_height(self) -> int:
        return ROW_H * min(MAX_ROWS, 1 + len(self.joints)) + 4

    def frame_of(self, key: dict) -> float:
        return float(key["time"]) * self.fps

    def selection(self) -> list[float]:
        """Times of every selected key, earliest first (keys an undo took away meanwhile left out)."""
        out = [t for t in self.extra if any(abs(k["time"] - t) < 1e-4 for k in self.keys)]
        if (self.selected is not None and not any(abs(t - self.selected) < 1e-4 for t in out)
                and any(abs(k["time"] - self.selected) < 1e-4 for k in self.keys)):
            out.append(self.selected)
        return sorted(out)

    def is_selected(self, time: float) -> bool:
        return any(abs(t - time) < 1e-4 for t in self.selection())

    def select_all(self) -> None:
        self.extra = [k["time"] for k in self.keys]
        self.selected = self.extra[-1] if self.extra else None
        self.update()

    def landing(self, time: float) -> float:
        """Where the key at ``time`` lands (frames) in the drag under way."""
        d = self._drag
        f = time * self.fps
        if not d or not d["moved"] or not self.is_selected(time):
            return f
        if d["scale"] is not None:
            return round(d["pivot"] + d["scale"] * (f - d["pivot"]))
        return f + d["to"] - d["from"]

    # -- geometry ------------------------------------------------------------------------------
    def key_at(self, x: float, y: float) -> tuple[dict, str | None] | None:
        row = int((y - 2) // ROW_H)
        rows = self.rows()
        if not 0 <= row < len(rows):
            return None
        joint = rows[row]
        best = None
        for k in self.keys:
            if joint is not None and joint not in k["joints"]:
                continue
            d = abs(self.ruler.x_of(self.frame_of(k)) - x)
            if d <= R + 3 and (best is None or d < best[0]):
                best = (d, k)
        return (best[1], joint) if best else None

    # -- painting ------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = TOKENS
        w = self.width()
        p.fillRect(self.rect(), colour(t["bg.track"]))
        font = QFont(p.font())
        font.setPixelSize(t["size.xs"])
        p.setFont(font)
        x0, x1 = self.ruler.x_of(self.ruler.minimum()), self.ruler.x_of(self.ruler.maximum())
        for i, joint in enumerate(self.rows()):
            y = 2 + i * ROW_H
            line = QColor(t["border"])
            p.setPen(QPen(line, 1))
            p.drawLine(QPointF(x0, y + ROW_H - 0.5), QPointF(x1, y + ROW_H - 0.5))
            p.setPen(QColor(t["text.dim"] if joint is None else t["text.faint"]))
            label = NAMES["pose_row"] if joint is None else nice(joint)
            if joint is None and not self.keys:
                label = NAMES["empty"]
            # the row's name at the right end, where keys are rarest (frame 0 often holds the first key)
            p.drawText(QRectF(x0, y, x1 - x0 - 4, ROW_H), Qt.AlignRight | Qt.AlignVCenter, label)
            for k in self.keys:
                if joint is not None and joint not in k["joints"]:
                    continue
                room = k["room"] if joint is None else k["joint_room"].get(joint, 1.0)
                self._diamond(p, self.ruler.x_of(self.frame_of(k)), y + ROW_H / 2, token_for(room),
                              self.is_selected(k["time"]))
        if self._drag and self._drag.get("moved"):  # where the dragged keys land
            c = QColor(t["handle.hot"])
            moving = [self._drag["key"]] if self._drag["copy"] else [k for k in self.keys if self.is_selected(k["time"])]
            for k in moving:
                x = self.ruler.x_of(self.landing(k["time"]) if not self._drag["copy"] else self._drag["to"])
                p.setPen(QPen(c, 1, Qt.DashLine))
                p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
                for i, joint in enumerate(self.rows()):
                    if joint is None or joint in k["joints"]:
                        self._diamond(p, x, 2 + i * ROW_H + ROW_H / 2, "handle.hot", True)
        x = self.ruler.x_of(self.ruler.value())  # the playhead runs on through the rows
        p.setPen(QPen(QColor(t["tl.playhead"]), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def _diamond(self, p: QPainter, x: float, y: float, token: str, selected: bool) -> None:
        c = QColor(TOKENS[token])
        p.setPen(QPen(QColor(TOKENS["text"] if selected else TOKENS["bg.app"]), 1.5 if selected else 1))
        p.setBrush(c)
        r = R + (1 if selected else 0)
        p.drawPolygon(QPolygonF([QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r), QPointF(x - r, y)]))

    # -- interaction ---------------------------------------------------------------------------
    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        hit = self.key_at(x, y)
        if e.button() == Qt.RightButton:
            if hit:
                if not self.is_selected(hit[0]["time"]):
                    self.selected, self.extra = hit[0]["time"], []
                self.update()
                self.menu(hit[0]).exec(e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        mods = e.modifiers()
        if hit is None:
            self.selected, self.extra = None, []
            self.on_seek(self.ruler.frame_at(x))
            self.update()
            return
        k = hit[0]
        if mods & Qt.ShiftModifier:  # add to the selection, or take out
            if self.is_selected(k["time"]):
                self.extra = [t for t in self.selection() if abs(t - k["time"]) >= 1e-4]
                self.selected = self.extra[-1] if self.extra else None
            else:
                self.extra = self.selection()
                self.selected = k["time"]
            self.update()
            return
        if not self.is_selected(k["time"]):
            self.extra = []
        self.selected = k["time"]
        scale = bool(mods & Qt.AltModifier)
        pivot = float(self.ruler.value())
        self._drag = {"key": k, "from": round(self.frame_of(k)), "to": round(self.frame_of(k)), "moved": False,
                      "copy": bool(mods & Qt.ControlModifier) and not scale, "pivot": pivot, "alt": scale,
                      "scale": None if not scale or abs(self.frame_of(k) - pivot) < 0.5 else 1.0}  # fmt: skip
        if not scale:
            self.on_seek(round(self.frame_of(k)))
        self.update()

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        d = self._drag
        if d is not None:
            to = self.ruler.frame_at(x)
            if to != d["to"]:
                d["to"] = to
                d["moved"] = to != d["from"]
                if d["scale"] is not None:
                    d["scale"] = (to - d["pivot"]) / (self.frame_of(d["key"]) - d["pivot"])
                    d["moved"] = d["moved"] and d["scale"] > 1e-3
                self.update()
            return
        hit = self.key_at(x, y)
        if hit:
            QToolTip.showText(e.globalPosition().toPoint(), self.tip(*hit), self)
        else:
            QToolTip.hideText()

    def mouseReleaseEvent(self, _):
        d, self._drag = self._drag, None
        if d and d["alt"] and d["scale"] is None:  # Alt on the key at the playhead: nothing to stretch around
            d = None
        if d and d["moved"]:
            times = self.selection()
            if d["copy"] or len(times) <= 1 and d["scale"] is None:
                to = d["to"] / self.fps
                cmd = "char_rig_copy_key" if d["copy"] else "char_rig_move_key"
                self.on_edit(cmd, name=self.name, time=d["key"]["time"], to=to)
                self.selected, self.extra = to, []
                self.on_seek(d["to"])
            elif d["scale"] is not None:
                self.on_edit("char_rig_scale_keys", name=self.name, times=times, factor=d["scale"],
                             pivot=d["pivot"] / self.fps, fps=self.fps)
                self.extra = [self.landing_after(t, d) for t in times]
                self.selected = self.landing_after(d["key"]["time"], d)
            else:
                by = (d["to"] - d["from"]) / self.fps
                self.on_edit("char_rig_move_keys", name=self.name, times=times, by=by)
                self.extra = [t + by for t in times]
                self.selected = d["key"]["time"] + by
                self.on_seek(d["to"])
        self.update()

    def landing_after(self, time: float, d: dict) -> float:
        return round(d["pivot"] + d["scale"] * (time * self.fps - d["pivot"])) / self.fps

    def event(self, e):
        # Delete on a selected key deletes the key, not the selected object (the window's shortcut)
        if (e.type() == QEvent.ShortcutOverride and e.key() in DELETE_KEYS
                and (self.selected is not None or self.extra)):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() in DELETE_KEYS and self.selection() and self.name:
            self.delete_selected()
            return
        super().keyPressEvent(e)

    def delete_selected(self) -> None:
        times = self.selection()
        if times and self.name:
            if len(times) == 1:
                self.on_edit("char_rig_delete_key", name=self.name, time=times[0])
            else:
                self.on_edit("char_rig_delete_keys", name=self.name, times=times)
            self.selected, self.extra = None, []

    def to_playhead(self, key: dict, copy: bool, mirror: bool = False) -> None:
        to = self.ruler.value() / self.fps
        if abs(to - key["time"]) < 1e-4 and not mirror:
            return
        if mirror:
            self.on_edit("char_rig_copy_key", name=self.name, time=key["time"], to=to, mirror=True)
        else:
            self.on_edit("char_rig_copy_key" if copy else "char_rig_move_key", name=self.name, time=key["time"], to=to)
        self.selected, self.extra = to, []

    def menu(self, key: dict) -> QMenu:
        m = QMenu(self)
        n = len(self.selection())
        m.addAction(NAMES["delete"] if n <= 1 else NAMES["delete_many"].format(n=n), self.delete_selected)
        m.addAction(NAMES["move_here"], lambda: self.to_playhead(key, False))
        m.addAction(NAMES["copy_here"], lambda: self.to_playhead(key, True))
        m.addAction(NAMES["mirror_here"], lambda: self.to_playhead(key, True, mirror=True))
        m.addSeparator()
        m.addAction(NAMES["select_all"], self.select_all)
        return m

    def tip(self, key: dict, joint: str | None) -> str:
        frame = round(self.frame_of(key))
        if joint is None:
            n = len(key["joints"])
            text = f"Frame {frame} · {n} joint{'' if n == 1 else 's'} turned"
            if key.get("tightest"):
                text += f"\nTightest: {nice(key['tightest'])}, {max(0, round(100 * key['room']))}% room"
                if key.get("why"):
                    text += f" · {key['why']}"
            return text
        room = key["joint_room"].get(joint, 1.0)
        return f"Frame {frame} · {nice(joint)} · {max(0, round(100 * room))}% room"

    def wheelEvent(self, e):
        if len(self.joints) + 1 <= MAX_ROWS:
            return super().wheelEvent(e)
        step = -1 if e.angleDelta().y() > 0 else 1
        self.scroll = max(0, min(self.scroll + step, len(self.joints) + 1 - MAX_ROWS))
        self.update()


__all__ = ["NAMES", "DopeSheet"]
