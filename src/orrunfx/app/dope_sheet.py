# SPDX-License-Identifier: GPL-3.0-or-later
"""The Dope Sheet (A7): a posed character's keys, under the timeline ruler in the Timeline drawer.

One row for the whole pose and one per joint any key turns. A key is a diamond tinted by how much room
its tightest joint has left (steel, amber, red: the Pose tool's colours), so a pose at the body's limit
shows on the timeline before anyone plays it. The rows share the ruler's frame-to-x mapping, so a
diamond sits exactly under its frame.

Click a key to go to it; drag it to retime it (Ctrl: a copy); Delete (or X) removes the selected key; the
right-click menu also moves or copies it to the playhead. Every edit is one undo step through the
engine's char_rig_* commands. The widget only draws and asks; MainWindow sends the commands.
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
        self.selected: float | None = None  # time of the selected key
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
                              abs(k["time"] - (self.selected if self.selected is not None else -1)) < 1e-4)
        if self._drag and self._drag.get("moved"):  # where the dragged key lands
            f = self._drag["to"]
            c = QColor(t["handle.hot"])
            p.setPen(QPen(c, 1, Qt.DashLine))
            x = self.ruler.x_of(f)
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            for i, joint in enumerate(self.rows()):
                if joint is None or joint in self._drag["key"]["joints"]:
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
                self.selected = hit[0]["time"]
                self.update()
                self.menu(hit[0]).exec(e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if hit is None:
            self.selected = None
            self.on_seek(self.ruler.frame_at(x))
            self.update()
            return
        k = hit[0]
        self.selected = k["time"]
        self._drag = {"key": k, "from": round(self.frame_of(k)), "to": round(self.frame_of(k)), "moved": False,
                      "copy": bool(e.modifiers() & Qt.ControlModifier)}  # fmt: skip
        self.on_seek(round(self.frame_of(k)))
        self.update()

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._drag is not None:
            to = self.ruler.frame_at(x)
            if to != self._drag["to"]:
                self._drag["to"] = to
                self._drag["moved"] = to != self._drag["from"]
                self.update()
            return
        hit = self.key_at(x, y)
        if hit:
            QToolTip.showText(e.globalPosition().toPoint(), self.tip(*hit), self)
        else:
            QToolTip.hideText()

    def mouseReleaseEvent(self, _):
        d, self._drag = self._drag, None
        if d and d["moved"]:
            to = d["to"] / self.fps
            self.selected = to
            cmd = "char_rig_copy_key" if d["copy"] else "char_rig_move_key"
            self.on_edit(cmd, name=self.name, time=d["key"]["time"], to=to)
            self.on_seek(d["to"])
        self.update()

    def event(self, e):
        # Delete on a selected key deletes the key, not the selected object (the window's shortcut)
        if (e.type() == QEvent.ShortcutOverride and e.key() in DELETE_KEYS
                and self.selected is not None):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() in DELETE_KEYS and self.selected is not None and self.name:
            self.delete_selected()
            return
        super().keyPressEvent(e)

    def delete_selected(self) -> None:
        if self.selected is not None and self.name:
            self.on_edit("char_rig_delete_key", name=self.name, time=self.selected)
            self.selected = None

    def to_playhead(self, key: dict, copy: bool) -> None:
        to = self.ruler.value() / self.fps
        if abs(to - key["time"]) < 1e-4:
            return
        self.on_edit("char_rig_copy_key" if copy else "char_rig_move_key", name=self.name, time=key["time"], to=to)
        self.selected = to

    def menu(self, key: dict) -> QMenu:
        m = QMenu(self)
        m.addAction(NAMES["delete"], self.delete_selected)
        m.addAction(NAMES["move_here"], lambda: self.to_playhead(key, False))
        m.addAction(NAMES["copy_here"], lambda: self.to_playhead(key, True))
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
