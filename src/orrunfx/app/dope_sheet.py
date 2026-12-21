# SPDX-License-Identifier: GPL-3.0-or-later
"""The Dope Sheet (A7): a posed character's keys, under the timeline ruler in the Timeline drawer.

One row for the whole pose, one per control (limb: a chain of turning joints such as an arm, a leg or a
finger; click its name to open its joints' rows), and one per keyed muscle channel. A key is a diamond tinted
by how much room its tightest joint has left (steel, amber, red: the Pose tool's colours), so a pose at the
body's limit shows on the timeline before anyone plays it; a muscle key is a dot, and its row shows the
channel's curve. The rows share the ruler's frame-to-x mapping, so a diamond sits exactly under its frame.

An edit made in a limb's or a joint's row moves, copies or deletes only that limb's part of the keys, so a limb
can lead or trail the rest of the body (the first such edit turns the character's whole-pose keys into per-joint
keys, blend "channels", with the same playback).

Click a key to go to it; Shift+click adds keys to the selection (or takes one out). Drag retimes the
selected keys together (Ctrl: a copy of the one dragged); Alt+drag stretches or squeezes their timing around
the playhead; Delete (or X) removes them. The right-click menu also moves or copies a key to the playhead,
pastes it there mirrored (left and right swapped) and selects every key. Every edit is one undo step through
the engine's char_rig_* commands. The widget only draws and asks; MainWindow sends the commands.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from ..anim import keys as _K
from .rig_controls import nice, token_for
from .stage.glass import colour
from .theme import TOKENS

ROW_H = 18
DELETE_KEYS = (Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_X)  # keymap.py, context timeline
MAX_ROWS = 8  # rows shown at once; the wheel scrolls the rest
INDENT = 14  # px: a limb's joint rows sit in from its row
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
    "open": "▾ ",
    "closed": "▸ ",
    "muscle_row": "Muscle · {m}",
}
Row = tuple[str, object]  # ("pose", None) | ("limb", limb name) | ("joint", name) | ("muscle", name)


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
        self.limbs: list[dict] = []  # char_rig_keys "limbs": {"name", "joints"} each
        self.muscles: dict[str, list] = {}  # keyed muscle channels: {muscle: [[time s, value, interp], ...]}
        self.channels = False  # a limb's row edits that limb alone (not with an older shot's Euler blend)
        self.open: set[str] = set()  # limbs whose joint rows show (by name, kept across refreshes)
        self.selected: float | None = None  # time of the key clicked last
        self.extra: list[float] = []  # times of the other selected keys (Shift+click)
        self.scope: Row = ("pose", None)  # the row the selection was made in
        self.scroll = 0
        self._drag: dict | None = None
        self.hide()

    # -- data ----------------------------------------------------------------------------------
    def set_keys(self, name: str | None, info: dict | None, fps: float) -> None:
        """Show ``name``'s keys (``info`` as char_rig_keys answers), or hide with no character."""
        if name != self.name:
            self.open, self.scope = set(), ("pose", None)
        self.name, self.fps = name, float(fps)
        self.keys = list(info["keys"]) if info else []
        self.joints = list(info["joints"]) if info else []
        self.limbs = list((info or {}).get("limbs") or [{"name": j, "joints": [j]} for j in self.joints])
        self.muscles = dict((info or {}).get("muscles") or {})
        # a limb's row edits that limb alone ("limits" keys turn into per-joint keys on the first such edit);
        # Euler-blended older shots edit whole keys
        self.channels = (info or {}).get("blend", "limits") != "euler"
        if self.scope not in self.all_rows() and self.scope[0] != "pose":  # its limb or channel is gone
            self.scope, self.selected, self.extra = ("pose", None), None, []
        times = self._times()
        if self.selected is not None and not any(abs(t - self.selected) < 1e-4 for t in times):
            self.selected = None
        self.extra = [t for t in self.extra if any(abs(x - t) < 1e-4 for x in times)]
        self.scroll = max(0, min(self.scroll, len(self.all_rows()) - MAX_ROWS))
        self.setFixedHeight(self.wanted_height() if name else 0)
        self.setVisible(name is not None)
        self.update()

    def all_rows(self) -> list[Row]:
        """The whole-pose row, each limb (its joints' rows under it when open) and each keyed muscle."""
        out: list[Row] = [("pose", None)]
        for limb in self.limbs:
            if len(limb["joints"]) == 1:
                out.append(("joint", limb["joints"][0]))
                continue
            out.append(("limb", limb["name"]))
            if limb["name"] in self.open:
                out += [("joint", j) for j in limb["joints"]]
        out += [("muscle", m) for m in self.muscles]
        return out

    def rows(self) -> list[Row]:
        """The rows on show: the whole-pose row stays at the top, the rest scroll."""
        allrows = self.all_rows()
        return allrows[:1] + allrows[1 + self.scroll:][: MAX_ROWS - 1]

    def wanted_height(self) -> int:
        return ROW_H * min(MAX_ROWS, len(self.all_rows())) + 4

    def row_joints(self, row: Row) -> list[str] | None:
        """The joints a row stands for (None: the whole pose; a muscle row has none)."""
        kind, ident = row
        if kind == "limb":
            return next((list(g["joints"]) for g in self.limbs if g["name"] == ident), [])
        if kind == "joint":
            return [ident]
        return [] if kind == "muscle" else None

    def row_keys(self, row: Row) -> list[dict]:
        """The keys a row shows: pose keys (char_rig_keys) or, in a muscle row, {"time", "value"} dicts."""
        if row[0] == "muscle":
            return [{"time": float(k[0]), "value": float(k[1]), "muscle": row[1]} for k in self.muscles.get(row[1], [])]
        js = self.row_joints(row)
        return [k for k in self.keys if js is None or any(j in k["joints"] for j in js)]

    def _times(self) -> list[float]:
        return [k["time"] for k in self.row_keys(self.scope)]

    def frame_of(self, key: dict) -> float:
        return float(key["time"]) * self.fps

    def selection(self) -> list[float]:
        """Times of every selected key in the selection's row, earliest first (keys an undo took away left out)."""
        times = self._times()
        out = [t for t in self.extra if any(abs(x - t) < 1e-4 for x in times)]
        if (self.selected is not None and not any(abs(t - self.selected) < 1e-4 for t in out)
                and any(abs(x - self.selected) < 1e-4 for x in times)):
            out.append(self.selected)
        return sorted(out)

    def is_selected(self, time: float, row: Row | None = None) -> bool:
        if row is not None and not self._in_scope(row):
            return False
        return any(abs(t - time) < 1e-4 for t in self.selection())

    def _in_scope(self, row: Row) -> bool:
        """A key drawn in ``row`` is part of the selection made in the scope row (the pose row's keys hold every
        joint; a limb's hold its joints)."""
        if row == self.scope:
            return True
        if self.scope[0] == "muscle" or row[0] == "muscle":
            return False
        mine, theirs = self.row_joints(self.scope), self.row_joints(row)
        if mine is None or not self.channels:
            return True
        return theirs is not None and set(theirs) <= set(mine)

    def select_all(self) -> None:
        self.extra = self._times()
        self.selected = self.extra[-1] if self.extra else None
        self.update()

    def _scope_args(self) -> dict:
        """Extra arguments for a pose-key edit made in the selection's row: that limb's joints (per-joint keys)."""
        js = self.row_joints(self.scope)
        return {"joints": js} if js and self.channels else {}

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
    def row_at(self, y: float) -> Row | None:
        i = int((y - 2) // ROW_H)
        rows = self.rows()
        return rows[i] if 0 <= i < len(rows) else None

    def key_at(self, x: float, y: float) -> tuple[dict, Row] | None:
        row = self.row_at(y)
        if row is None:
            return None
        best = None
        for k in self.row_keys(row):
            d = abs(self.ruler.x_of(self.frame_of(k)) - x)
            if d <= R + 3 and (best is None or d < best[0]):
                best = (d, k)
        return (best[1], row) if best else None

    def label(self, row: Row) -> str:
        kind, ident = row
        if kind == "pose":
            return NAMES["pose_row"] if self.keys or self.muscles else NAMES["empty"]
        if kind == "limb":
            return (NAMES["open"] if ident in self.open else NAMES["closed"]) + ident
        if kind == "muscle":
            return NAMES["muscle_row"].format(m=str(ident).replace("_", " "))
        return nice(ident)

    def _label_hit(self, x: float, row: Row) -> bool:
        """Is x over the row's name (drawn at the right end)?"""
        x1 = self.ruler.x_of(self.ruler.maximum())
        w = QFontMetrics(self._font()).horizontalAdvance(self.label(row))
        return x1 - 4 - w - 4 <= x <= x1

    def _font(self) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(TOKENS["size.xs"])
        return f

    # -- painting ------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = TOKENS
        p.fillRect(self.rect(), colour(t["bg.track"]))
        p.setFont(self._font())
        x0, x1 = self.ruler.x_of(self.ruler.minimum()), self.ruler.x_of(self.ruler.maximum())
        for i, row in enumerate(self.rows()):
            y = 2 + i * ROW_H
            kind = row[0]
            p.setPen(QPen(QColor(t["border"]), 1))
            p.drawLine(QPointF(x0, y + ROW_H - 0.5), QPointF(x1, y + ROW_H - 0.5))
            p.setPen(QColor(t["text.dim"] if kind in ("pose", "limb") else t["text.faint"]))
            # the row's name at the right end, where keys are rarest (frame 0 often holds the first key)
            indent = INDENT if kind == "joint" and any(row[1] in g["joints"] and len(g["joints"]) > 1
                                                       for g in self.limbs) else 0  # fmt: skip
            p.drawText(QRectF(x0, y, x1 - x0 - 4 - indent, ROW_H), Qt.AlignRight | Qt.AlignVCenter, self.label(row))
            if kind == "muscle":
                self._muscle_row(p, row, y)
                continue
            js = self.row_joints(row)
            for k in self.row_keys(row):
                if js is None:
                    room = k["room"]
                else:
                    room = min(k["joint_room"].get(j, 1.0) for j in js if j in k["joints"])
                self._diamond(p, self.ruler.x_of(self.frame_of(k)), y + ROW_H / 2, token_for(room),
                              self.is_selected(k["time"], row))
        if self._drag and self._drag.get("moved"):  # where the dragged keys land
            c = QColor(t["handle.hot"])
            keys = self.row_keys(self.scope)
            moving = [self._drag["key"]] if self._drag["copy"] else [k for k in keys if self.is_selected(k["time"])]
            for k in moving:
                x = self.ruler.x_of(self.landing(k["time"]) if not self._drag["copy"] else self._drag["to"])
                p.setPen(QPen(c, 1, Qt.DashLine))
                p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
                for i, row in enumerate(self.rows()):
                    if self._in_scope(row) and (row[0] == "muscle" or row[0] == "pose"
                                                or any(j in k.get("joints", ()) for j in self.row_joints(row) or ())):
                        self._diamond(p, x, 2 + i * ROW_H + ROW_H / 2, "handle.hot", True)
        x = self.ruler.x_of(self.ruler.value())  # the playhead runs on through the rows
        p.setPen(QPen(QColor(t["tl.playhead"]), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def _muscle_row(self, p: QPainter, row: Row, y: float) -> None:
        """A muscle channel: its curve (0 at the row's foot, 1 at its head) and a dot per key."""
        from ..core.animation import evaluate_keys

        keys = self.muscles.get(row[1], [])
        if not keys:
            return
        c = QColor(TOKENS["rig.muscle"])
        lo, hi = self.ruler.minimum(), self.ruler.maximum()
        step = max(1, (hi - lo) // 200)
        pts = [QPointF(self.ruler.x_of(f), y + ROW_H - 3 - (ROW_H - 6) * evaluate_keys(keys, f / self.fps))
               for f in range(lo, hi + 1, step)]  # fmt: skip
        c.setAlphaF(0.6)
        p.setPen(QPen(c, 1.2))
        p.drawPolyline(QPolygonF(pts))
        for k in self.row_keys(row):
            sel = self.is_selected(k["time"], row)
            p.setPen(QPen(QColor(TOKENS["text"] if sel else TOKENS["bg.app"]), 1.5 if sel else 1))
            p.setBrush(QColor(TOKENS["rig.muscle"]))
            yy = y + ROW_H - 3 - (ROW_H - 6) * k["value"]
            r = R - 1 + (1 if sel else 0)
            p.drawEllipse(QPointF(self.ruler.x_of(self.frame_of(k)), yy), r, r)

    def _diamond(self, p: QPainter, x: float, y: float, token: str, selected: bool) -> None:
        c = QColor(TOKENS[token])
        p.setPen(QPen(QColor(TOKENS["text"] if selected else TOKENS["bg.app"]), 1.5 if selected else 1))
        p.setBrush(c)
        r = R + (1 if selected else 0)
        p.drawPolygon(QPolygonF([QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r), QPointF(x - r, y)]))

    # -- interaction ---------------------------------------------------------------------------
    def toggle(self, limb: int | str) -> None:
        """Open or close a limb's joint rows (by its name, or its place in ``limbs``)."""
        name = self.limbs[limb]["name"] if isinstance(limb, int) else limb
        self.open ^= {name}
        self.scroll = max(0, min(self.scroll, len(self.all_rows()) - MAX_ROWS))
        self.setFixedHeight(self.wanted_height())
        self.resized()
        self.update()

    def resized(self) -> None:
        """Tell the window the rows' height changed (it grows the Timeline strip). Set by MainWindow."""

    def _pick(self, k: dict, row: Row, add: bool) -> None:
        if row != self.scope:  # a key in another row starts a new selection there
            self.scope, self.extra, self.selected = row, [], None
            add = False
        if add:
            if self.is_selected(k["time"]):
                self.extra = [t for t in self.selection() if abs(t - k["time"]) >= 1e-4]
                self.selected = self.extra[-1] if self.extra else None
            else:
                self.extra = self.selection()
                self.selected = k["time"]
            return
        if not self.is_selected(k["time"]):
            self.extra = []
        self.selected = k["time"]

    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        hit = self.key_at(x, y)
        if e.button() == Qt.RightButton:
            if hit:
                if hit[1] != self.scope or not self.is_selected(hit[0]["time"]):
                    self._pick(hit[0], hit[1], False)
                self.update()
                self.menu(hit[0]).exec(e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        mods = e.modifiers()
        row = self.row_at(y)
        if hit is None:
            if row is not None and row[0] == "limb" and self._label_hit(x, row):
                self.toggle(row[1])
                return
            self.selected, self.extra = None, []
            self.on_seek(self.ruler.frame_at(x))
            self.update()
            return
        k, row = hit
        if mods & Qt.ShiftModifier:  # add to the selection, or take out
            self._pick(k, row, True)
            self.update()
            return
        self._pick(k, row, False)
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
            if self.scope[0] == "muscle":
                self._muscle_retime(times, d)
            elif d["copy"] or len(times) <= 1 and d["scale"] is None:
                to = d["to"] / self.fps
                cmd = "char_rig_copy_key" if d["copy"] else "char_rig_move_key"
                self.on_edit(cmd, name=self.name, time=d["key"]["time"], to=to, **self._scope_args())
                self.selected, self.extra = to, []
                self.on_seek(d["to"])
            elif d["scale"] is not None:
                self.on_edit("char_rig_scale_keys", name=self.name, times=times, factor=d["scale"],
                             pivot=d["pivot"] / self.fps, fps=self.fps, **self._scope_args())
                self.extra = [self.landing_after(t, d) for t in times]
                self.selected = self.landing_after(d["key"]["time"], d)
            else:
                by = (d["to"] - d["from"]) / self.fps
                self.on_edit("char_rig_move_keys", name=self.name, times=times, by=by, **self._scope_args())
                self.extra = [t + by for t in times]
                self.selected = d["key"]["time"] + by
                self.on_seek(d["to"])
        self.update()

    def _muscle_retime(self, times: list[float], d: dict) -> None:
        """Drag in a muscle row: the channel's selected keys move (Ctrl: the one dragged is copied) or stretch."""
        muscle = self.scope[1]
        keys = [_K.copy(k) for k in self.muscles.get(muscle, [])]
        if d["copy"]:
            moved = [_K.make(d["to"] / self.fps, k[1], k[2], **_K.extras(k))
                     for k in keys if abs(k[0] - d["key"]["time"]) < 1e-4]
            stay = keys
        else:
            picked = [k for k in keys if any(abs(k[0] - t) < 1e-4 for t in times)]
            stay = [k for k in keys if k not in picked]
            if d["scale"] is not None:
                moved = [_K.make(self.landing_after(k[0], d), k[1], k[2], **_K.extras(k)) for k in picked]
            else:
                by = (d["to"] - d["from"]) / self.fps
                moved = [_K.make(k[0] + by, k[1], k[2], **_K.extras(k)) for k in picked]
        if any(k[0] < -1e-6 for k in moved):
            return
        stay = [k for k in stay if all(abs(k[0] - m[0]) > 1e-4 for m in moved)]
        self.on_edit("char_rig_muscle_keys", name=self.name, muscle=muscle, keys=sorted([*stay, *moved], key=_K.frame))
        self.extra = [m[0] for m in moved]
        self.selected = self.extra[-1] if self.extra else None
        self.on_seek(d["to"])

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
            if self.scope[0] == "muscle":
                muscle = self.scope[1]
                left = [k for k in self.muscles.get(muscle, []) if all(abs(k[0] - t) >= 1e-4 for t in times)]
                self.on_edit("char_rig_muscle_keys", name=self.name, muscle=muscle, keys=left)
            elif len(times) == 1:
                self.on_edit("char_rig_delete_key", name=self.name, time=times[0], **self._scope_args())
            else:
                self.on_edit("char_rig_delete_keys", name=self.name, times=times, **self._scope_args())
            self.selected, self.extra = None, []

    def to_playhead(self, key: dict, copy: bool, mirror: bool = False) -> None:
        to = self.ruler.value() / self.fps
        if abs(to - key["time"]) < 1e-4 and not mirror:
            return
        if self.scope[0] == "muscle":
            muscle = self.scope[1]
            keys = [_K.copy(k) for k in self.muscles.get(muscle, [])]
            src = next((k for k in keys if abs(k[0] - key["time"]) < 1e-4), None)
            if src is None:
                return
            keys = [k for k in keys if abs(k[0] - to) >= 1e-4 and (copy or k is not src)]
            new = _K.make(to, src[1], src[2], **_K.extras(src))
            self.on_edit("char_rig_muscle_keys", name=self.name, muscle=muscle, keys=sorted([*keys, new], key=_K.frame))
        elif mirror:
            self.on_edit("char_rig_copy_key", name=self.name, time=key["time"], to=to, mirror=True)
        else:
            self.on_edit("char_rig_copy_key" if copy else "char_rig_move_key", name=self.name, time=key["time"], to=to,
                         **self._scope_args())
        self.selected, self.extra = to, []

    def menu(self, key: dict) -> QMenu:
        m = QMenu(self)
        n = len(self.selection())
        m.addAction(NAMES["delete"] if n <= 1 else NAMES["delete_many"].format(n=n), self.delete_selected)
        m.addAction(NAMES["move_here"], lambda: self.to_playhead(key, False))
        m.addAction(NAMES["copy_here"], lambda: self.to_playhead(key, True))
        if self.scope[0] == "pose" or not self.channels and self.scope[0] != "muscle":
            m.addAction(NAMES["mirror_here"], lambda: self.to_playhead(key, True, mirror=True))
        m.addSeparator()
        m.addAction(NAMES["select_all"], self.select_all)
        return m

    def tip(self, key: dict, row: Row) -> str:
        frame = round(self.frame_of(key))
        kind, ident = row
        if kind == "muscle":
            return f"Frame {frame} · {str(ident).replace('_', ' ')} · {round(100 * key['value'])}% on"
        if kind == "pose":
            n = len(key["joints"])
            text = f"Frame {frame} · {n} joint{'' if n == 1 else 's'} turned"
            if key.get("tightest"):
                text += f"\nTightest: {nice(key['tightest'])}, {max(0, round(100 * key['room']))}% room"
                if key.get("why"):
                    text += f" · {key['why']}"
            return text
        js = [j for j in self.row_joints(row) if j in key["joints"]]
        room = min((key["joint_room"].get(j, 1.0) for j in js), default=1.0)
        what = ident if kind == "limb" else nice(ident)
        return f"Frame {frame} · {what} · {max(0, round(100 * room))}% room"

    def wheelEvent(self, e):
        n = len(self.all_rows())
        if n <= MAX_ROWS:
            return super().wheelEvent(e)
        step = -1 if e.angleDelta().y() > 0 else 1
        self.scroll = max(0, min(self.scroll + step, n - MAX_ROWS))
        self.update()


__all__ = ["NAMES", "DopeSheet"]
