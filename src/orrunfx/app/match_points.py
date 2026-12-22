# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Match Points: place the same named points on two bodies, side by side (docs/plans/match-points.md).

The window asks for each point by name, first on the body that stays, then on the source. Left-click places it,
dragging a dot moves it, right-clicking a dot removes it; every one is an undo step of the scene. Dragging the body
turns it, the middle or right button moves the view, the wheel zooms. Check finds the fold under
each breast and measures the match there;
Move Shape writes the changed body to a new OBJ.

Both views are ray cast on the CPU, so the picture needs no GPU and a click is the exact point of skin under it.
Everything goes through the engine's match commands (``core/match_commands.py``).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..character.match import points as PT
from .theme import TOKENS
from .ui_results import UiResults

SIDE_NAMES = {"a": "Body that stays", "b": "Source body"}
CLICK_SLOP = 4  # px a press may move and still be a click
DOT = 9  # px, a dot's radius
COARSE = 4  # one ray per this many pixels while the view moves
DOT_TOKENS = {PT.ANCHOR: "state.cooking"}
VIEWS = {"Front": (0.0, 0.0), "Left": (90.0, 0.0), "Right": (-90.0, 0.0), "Below": (0.0, -50.0)}


class Body:
    """A body file ready to draw: its surface query, normals, colours. Made off the UI thread."""

    def __init__(self, path: str):
        from ..character.match import mesh as MM
        from ..character.match import surface as S

        b = MM.load_body(path)
        first, inv = MM.weld(b.V)
        self.mesh, self.query = b, S.query(b.V, b.F)
        self.N = S.vertex_normals(b.V[first], inv[b.F])[inv]
        P = b.V[np.unique(b.F)]
        self.lo, self.hi = P.min(0), P.max(0)
        up = b.height_axis
        self.up = np.eye(3)[up]
        self.front = np.array([0.0, 0.0, 1.0]) if up == 1 else np.array([0.0, -1.0, 0.0])
        self.height = b.height
        self.has_colour = any(i is not None for i in b.images) and len(b.VT) > 0

    def shade(self, face: np.ndarray, bary: np.ndarray, look: np.ndarray, colour: bool) -> np.ndarray:
        """(n, 3) uint8 for hits: a lamp a little above the eye, on the file's colour or plain grey."""
        n = np.einsum("mk,mkc->mc", bary, self.N[self.mesh.F[face]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        lamp = -look + 0.5 * self.up
        lamp /= np.linalg.norm(lamp)
        lit = 0.25 + 0.75 * np.abs(n @ lamp)
        base = np.full((len(face), 3), 185.0)
        if colour and self.has_colour:
            b = self.mesh
            for m, img in enumerate(b.images):
                i = np.flatnonzero((b.M[face] == m) & (b.FT[face, 0] >= 0))
                if img is None or not len(i):
                    continue
                uv = np.einsum("mk,mkc->mc", bary[i], b.VT[b.FT[face[i]]])
                h, w = img.shape[:2]
                x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
                y = np.clip((1.0 - uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
                px = img[y, x].astype(np.float64)
                base[i] = px * (255.0 if img.dtype.kind == "f" else 1.0)
        return np.clip(base * lit[:, None], 0, 255).astype(np.uint8)


class BodyView(QWidget):
    """One body, turned and zoomed on its own, with its dots."""

    clicked = Signal(object)  # a place on the skin, file coordinates
    moved = Signal(str, object)  # a dot let go somewhere else
    removed = Signal(str)

    def __init__(self, side: str, parent=None):
        super().__init__(parent)
        self.side = side
        self.body: Body | None = None
        self.message = "No body yet"
        self.kind = "chest"  # what the match is about: where a first look goes
        self.dots: dict[str, tuple[int, str, np.ndarray]] = {}  # name -> (number, role, place)
        self.active: str | None = None
        self.colour = True
        self.turn, self.tilt = 0.0, 0.0  # degrees
        self.centre, self.span = np.zeros(3), 1.0  # what is in the middle, and the height of the view
        self._image: QImage | None = None
        self._press = self._last = None
        self._drag: str | None = None
        self._drag_at: np.ndarray | None = None
        self._fine = QTimer(self)
        self._fine.setSingleShot(True)
        self._fine.setInterval(120)
        self._fine.timeout.connect(lambda: self.render_now(1))
        self.setMinimumSize(200, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(SIDE_NAMES[side])

    # -- the camera --------------------------------------------------------------------------------------
    def set_body(self, body: Body | None, message: str = "") -> None:
        self.body, self.message, self._image = body, message, None
        if body is not None:
            self.home()
        self.update()

    def home(self) -> None:
        """The chest, or the face for lips, from the front."""
        b = self.body
        if b is None:
            return
        face = self.kind == "mouth"
        self.centre = (b.lo + b.hi) / 2 + b.up * (0.42 if face else 0.22) * b.height
        self.span = (0.16 if face else 0.5) * b.height
        self.set_view("Front")

    def set_view(self, name: str) -> None:
        self.turn, self.tilt = VIEWS[name]
        self.redraw()

    def frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(right, up, look) of the view."""
        b = self.body
        assert b is not None
        side = np.cross(b.up, b.front)
        t, e = np.radians(self.turn), np.radians(self.tilt)
        out = np.cos(t) * b.front + np.sin(t) * side  # from the body towards the eye
        look = -(np.cos(e) * out + np.sin(e) * b.up)
        right = np.cos(t) * side - np.sin(t) * b.front
        return right, np.cross(right, look), look

    def _rays(self, x: np.ndarray, y: np.ndarray):
        assert self.body is not None
        right, up, look = self.frame()
        k = self.span / max(1, self.height())
        o = (self.centre + ((x - self.width() / 2) * k)[:, None] * right
             + ((self.height() / 2 - y) * k)[:, None] * up - look * 2.0 * self.body.height)
        return o, look

    def pixel(self, p: np.ndarray) -> tuple[float, float]:
        right, up, _ = self.frame()
        k = max(1, self.height()) / self.span
        d = np.asarray(p) - self.centre
        return self.width() / 2 + float(d @ right) * k, self.height() / 2 - float(d @ up) * k

    def skin_at(self, x: float, y: float) -> np.ndarray | None:
        """The place on the skin under a pixel."""
        if self.body is None:
            return None
        o, look = self._rays(np.array([x], float), np.array([y], float))
        t, f, _ = self.body.query.ray(o, look)
        return None if f[0] < 0 else o[0] + t[0] * look

    def hidden(self, p: np.ndarray) -> bool:
        """Whether other skin lies in front of a dot."""
        at = self.skin_at(*self.pixel(p))
        return self.body is not None and at is not None and float((np.asarray(p) - at) @ self.frame()[2]) > 0.01 * self.body.height

    # -- drawing -----------------------------------------------------------------------------------------
    def redraw(self) -> None:
        """A coarse picture now, the full one once the view rests."""
        self.render_now(COARSE)
        self._fine.start()

    def render_now(self, step: int) -> None:
        if self.body is None or self.width() < 2 or self.height() < 2:
            return
        xs, ys = np.arange(step / 2, self.width(), step), np.arange(step / 2, self.height(), step)
        gx, gy = np.meshgrid(xs, ys)
        o, look = self._rays(gx.ravel(), gy.ravel())
        _, f, bary = self.body.query.ray(o, look)
        bg = QColor(TOKENS["bg.track"])
        img = np.empty((len(f), 3), np.uint8)
        img[:] = (bg.red(), bg.green(), bg.blue())
        hit = np.flatnonzero(f >= 0)
        img[hit] = self.body.shade(f[hit], bary[hit], look, self.colour)
        img = np.ascontiguousarray(img.reshape(len(ys), len(xs), 3))
        self._image = QImage(img.data, len(xs), len(ys), 3 * len(xs), QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(TOKENS["bg.track"]))
        if self.body is None or self._image is None:
            p.setPen(QColor(TOKENS["text.dim"]))
            p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self.message)
            p.end()
            return
        p.drawImage(self.rect(), self._image)
        for name, (number, role, at) in self.dots.items():
            if name == self._drag and self._drag_at is not None:
                at = self._drag_at
            c = QPointF(*self.pixel(at))
            colour = QColor(TOKENS[DOT_TOKENS[role]])
            if self.hidden(at):
                colour.setAlpha(70)
            p.setPen(QPen(QColor("white") if name == self.active else colour, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, DOT, DOT)
            p.setBrush(colour)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(c, 2.0, 2.0)
            p.setPen(colour)
            p.drawText(c + QPointF(DOT + 2, -DOT + 4), str(number))
        p.end()

    # -- the mouse ---------------------------------------------------------------------------------------
    def dot_at(self, x: float, y: float) -> str | None:
        best, near = None, DOT + 3.0
        for name, (_, _, at) in self.dots.items():
            px, py = self.pixel(at)
            d = float(np.hypot(px - x, py - y))
            if d < near and not self.hidden(at):
                best, near = name, d
        return best

    def mousePressEvent(self, e):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.body is None:
            return
        self._press = self._last = e.position()
        self._button = e.button()
        self._moving = False
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = self.dot_at(e.position().x(), e.position().y())

    def mouseMoveEvent(self, e):
        if self._press is None or self.body is None:
            return
        pos = e.position()
        if not self._moving and (pos - self._press).manhattanLength() <= CLICK_SLOP:
            return
        self._moving = True
        d, self._last = pos - self._last, pos
        if self._drag is not None:
            at = self.skin_at(pos.x(), pos.y())
            if at is not None:
                self._drag_at = at
            self.update()
        elif self._button == Qt.MouseButton.LeftButton:
            self.turn = (self.turn - 0.4 * d.x()) % 360.0
            self.tilt = float(np.clip(self.tilt + 0.4 * d.y(), -89.0, 89.0))
            self.redraw()
        else:
            right, up, _ = self.frame()
            k = self.span / max(1, self.height())
            self.centre = self.centre - d.x() * k * right + d.y() * k * up
            self.redraw()

    def mouseReleaseEvent(self, e):
        if self._press is None:
            return
        x, y = e.position().x(), e.position().y()
        drag, at, moving = self._drag, self._drag_at, self._moving
        self._press = self._drag = self._drag_at = None
        if moving:
            if drag is not None and at is not None and drag in self.dots:  # an undo may have taken it meanwhile
                number, role, _ = self.dots[drag]
                self.dots[drag] = (number, role, at)  # stays put until the scene answers
                self.moved.emit(drag, at)
            self.update()
        elif self._button == Qt.MouseButton.RightButton:
            name = self.dot_at(x, y)
            if name:
                self.removed.emit(name)
        elif self._button == Qt.MouseButton.LeftButton and drag is None:
            place = self.skin_at(x, y)
            if place is not None:
                self.clicked.emit(place)

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if self.body is None or not steps:
            return
        right, up, _ = self.frame()
        x, y = e.position().x() - self.width() / 2, self.height() / 2 - e.position().y()
        k0 = self.span / max(1, self.height())
        self.span = float(np.clip(self.span * 1.2 ** -steps, 0.005 * self.body.height, 3.0 * self.body.height))
        k = k0 - self.span / max(1, self.height())
        self.centre = self.centre + x * k * right + y * k * up  # what is under the mouse stays there
        self.redraw()
        e.accept()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.body is not None:
            self.redraw()


class MatchPoints(QWidget):
    """The window. ``win`` is the main window: its engine holds the points and its queue runs the commands."""

    def __init__(self, win):
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setObjectName("matchPoints")
        self.setWindowTitle("Match Points")
        self.resize(1280, 800)
        self.results = UiResults(self, "match-points")
        self.name: str | None = None
        self.chosen: str | None = None  # a point picked in the list instead of the next one
        self.answer: dict | None = None  # the last check, while the points are still the ones it checked
        self._unread: set[str] = set()  # sides whose file could not be read: opening the window tries again
        self._loaded: dict[str, tuple] = {}  # side -> (path, sha256) shown or on its way
        self._starting = ""
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        self.picker = QComboBox()
        self.picker.setAccessibleName("Match")
        self.picker.activated.connect(lambda _i: self.show_match(self.picker.currentText()))
        self.kind = QComboBox()
        for key, label in PT.LIST_LABELS.items():
            self.kind.addItem(label, key)
        self.kind.setAccessibleName("What to match")
        self.kind.setToolTip("What the next new match is for: it decides which points are asked")
        self.new_btn = QPushButton("New Match…")
        self.new_btn.clicked.connect(lambda: self.new_match())
        self.colour_btn = QPushButton("Colours")
        self.colour_btn.setCheckable(True)
        self.colour_btn.setChecked(True)
        self.colour_btn.setToolTip("The bodies' own colour maps, or plain grey to see the shape better")
        self.colour_btn.toggled.connect(self._set_colour)
        self.match_undo_btn, self.match_redo_btn = QPushButton("Undo"), QPushButton("Redo")
        self.match_undo_btn.clicked.connect(lambda: win.act_undo.trigger())
        self.match_redo_btn.clicked.connect(lambda: win.act_redo.trigger())
        self.match_save_btn = QPushButton("Save")
        self.match_save_btn.setToolTip("Save the scene, its points included (Ctrl+S)")
        self.match_save_btn.clicked.connect(lambda: win.act_save_quick.trigger())
        for x in (self.picker, self.kind, self.new_btn, self.colour_btn, self.match_undo_btn, self.match_redo_btn, self.match_save_btn):
            top.addWidget(x)
        top.addStretch(1)
        lay.addLayout(top)

        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        self.prompt.setStyleSheet(f"font-size: 15px; color: {TOKENS['text.hi']}; padding: 6px 0;")
        lay.addWidget(self.prompt)

        mid = QHBoxLayout()
        self.views: dict[str, BodyView] = {}
        self.heights: dict[str, QDoubleSpinBox] = {}
        self.view_buttons: dict[tuple[str, str], QPushButton] = {}
        for side in PT.SIDES:
            col = QVBoxLayout()
            head = QHBoxLayout()
            head.addWidget(QLabel(SIDE_NAMES[side]))
            head.addStretch(1)
            v = BodyView(side)
            for name in VIEWS:
                b = QPushButton(name)
                b.setToolTip(f"Look at the {SIDE_NAMES[side].lower()} from this side")
                b.clicked.connect(lambda _c=False, v=v, name=name: v.set_view(name))
                self.view_buttons[side, name] = b
                head.addWidget(b)
            h = QDoubleSpinBox()
            h.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            h.setRange(0.05, 100.0)
            h.setDecimals(3)
            h.setSuffix(" m tall")
            h.setKeyboardTracking(False)
            h.setAccessibleName(f"Height of the {SIDE_NAMES[side].lower()}")
            h.setToolTip("Change it if the file's units were read wrong")
            h.valueChanged.connect(lambda x, side=side: self._height(side, x))
            self.heights[side] = h
            head.addWidget(h)
            v.clicked.connect(lambda p, side=side: self.place(side, p))
            v.moved.connect(lambda name, p, side=side: self._send("match_set_point", point=name, side=side,
                                                                  position=[float(x) for x in p]))
            v.removed.connect(lambda name, side=side: self._send("match_remove_point", point=name, side=side))
            self.views[side] = v
            col.addLayout(head)
            col.addWidget(v, 1)
            mid.addLayout(col, 3)
        self.spots = QListWidget()
        self.spots.setAccessibleName("Points")
        self.spots.setFixedWidth(330)
        self.spots.itemClicked.connect(lambda it: self.choose(it.data(Qt.ItemDataRole.UserRole)))
        mid.addWidget(self.spots)
        lay.addLayout(mid, 1)

        self.said = QLabel()
        self.said.setWordWrap(True)
        lay.addWidget(self.said)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.check_btn = QPushButton("Check")
        self.check_btn.setToolTip("Match the bodies from your points and measure how far off the fold under the breast, or the line between the lips, lands")
        self.check_btn.clicked.connect(lambda: self._work("match_check", "Matching the bodies (about a minute, longer for a very dense sculpt)…"))
        self.part = QComboBox()
        self.part.addItem("Whole breasts", "breasts")
        self.part.addItem("Nipples only", "nipples")
        self.part.setAccessibleName("What to move")
        self.part.setToolTip("Nipples only moves 4 cm of skin round each one; the body keeps its own breasts")
        self.nipple_size = QSpinBox()
        self.nipple_size.setRange(40, 125)
        self.nipple_size.setValue(100)
        self.nipple_size.setSingleStep(5)
        self.nipple_size.setPrefix("Size ")
        self.nipple_size.setSuffix(" %")
        self.nipple_size.setAccessibleName("Nipple size")
        self.nipple_size.setToolTip("How large the nipples come out, next to the source's own")
        self.nipple_size.setEnabled(False)
        self.smooth = QCheckBox("Smooth the body")
        self.smooth.setToolTip("Rounds the whole body's coarse triangles, so its skin matches the moved part. "
                               "Fingers, toes and ears stay as they are. "
                               "The new file has up to 16 times as many")
        self.part.currentIndexChanged.connect(lambda: self.nipple_size.setEnabled(self.part.currentData() == "nipples"))
        self.move_btn = QPushButton("Move Shape…")
        self.move_btn.clicked.connect(lambda: self.move_shape())
        foot.addWidget(self.check_btn)
        foot.addWidget(self.part)
        foot.addWidget(self.nipple_size)
        foot.addWidget(self.smooth)
        foot.addWidget(self.move_btn)
        lay.addLayout(foot)
        # the main window's own keys do not reach a second window
        for keys, act in ((QKeySequence.StandardKey.Undo, win.act_undo), (QKeySequence.StandardKey.Redo, win.act_redo),
                          (QKeySequence.StandardKey.Save, win.act_save_quick)):
            QShortcut(QKeySequence(keys), self).activated.connect(act.trigger)
        self.reload()

    # -- the scene's side --------------------------------------------------------------------------------
    def match(self) -> dict | None:
        return next((m for m in self.win.engine.scene.matches if m["name"] == self.name), None)

    def current(self) -> str | None:
        """The point being asked for: the one picked in the list, else the next unplaced one."""
        m = self.match()
        if m is None:
            return None
        nxt = PT.next_point(m)
        return self.chosen or (nxt[0] if nxt else None)

    def show_match(self, name: str | None) -> None:
        if name != self.name:
            self.chosen = self.answer = None
            self.said.setText("")
        self.name = name
        self.reload()

    def retry(self) -> None:
        """Read again the files that could not be read (they may be back)."""
        for side in self._unread:
            self._loaded.pop(side, None)
        self._unread.clear()
        self.reload()

    def reload(self) -> None:
        """Show what the scene holds now (after any command, undo, or another scene)."""
        names = [m["name"] for m in self.win.engine.scene.matches]
        if self.name not in names:
            self.name, self.chosen, self.answer = names[-1] if names else None, None, None
            self.said.setText("")
        self.picker.blockSignals(True)
        self.picker.clear()
        self.picker.addItems(names)
        self.picker.setCurrentIndex(names.index(self.name) if self.name else -1)
        self.picker.blockSignals(False)
        m = self.match()
        self.picker.setEnabled(bool(names))
        self.spots.clear()
        if m is None:
            self.prompt.setText("Reading the bodies…" if self._starting else
                                "Start with New Match: pick the body that stays, then the one a shape comes from.")
            for v in self.views.values():
                v.dots = {}
                v.set_body(None, "No body yet")
            self._loaded = {}
            for w in (self.check_btn, self.move_btn, *self.heights.values()):
                w.setEnabled(False)
            return
        spots, now = PT.spots(m["list"]), self.current()
        doubt = {(d["side"], d["point"]) for d in PT.doubts(m)}
        for w in (self.part, self.nipple_size):
            w.setVisible(m["list"] == "chest")
        for side, v in self.views.items():
            if v.kind != m["list"]:
                v.kind = m["list"]
                v.home()
            at = m["points"]
            v.dots = {s.key: (i + 1, s.role, np.array(at[s.key][side], float)) for i, s in enumerate(spots)
                      if side in at.get(s.key, {})}
            v.active = now
            self._load(side, m[side])
            self._show_height(side, m)
            v.update()
        for i, s in enumerate(spots):
            have = m["points"].get(s.key, {})
            state = "✓" if len(have) == 2 else "½" if have else "○"
            if any((side, s.key) in doubt for side in PT.SIDES):
                state = "?"
            it = QListWidgetItem(f"{state}  {i + 1}. {s.label}")
            it.setData(Qt.ItemDataRole.UserRole, s.key)
            it.setToolTip(s.hint)
            self.spots.addItem(it)
            if s.key == now:
                self.spots.setCurrentItem(it)
        self.prompt.setText(self._ask(m, now))
        ready = PT.next_point(m) is None
        self.check_btn.setEnabled(ready)
        self.move_btn.setEnabled(ready and self.answer is not None)
        self.move_btn.setText("Move Shape…" if self.answer is None or self.answer["passed"] else "Move Shape Anyway…")

    def _ask(self, m: dict, now: str | None) -> str:
        if now is None:
            why = [f"{SIDE_NAMES[d['side']]}: {d['why']}." for d in PT.doubts(m)]
            return "All points are placed. " + (("Look at these again: " + " ".join(why)) if why else "Press Check.")
        spots = PT.spots(m["list"])
        i = next(i for i, s in enumerate(spots) if s.key == now)
        s, have = spots[i], m["points"].get(now, {})
        missing = [SIDE_NAMES[x].lower() for x in PT.SIDES if x not in have]
        where = f"Click it on the {missing[0]}" if missing else "Placed on both; drag its dot to move it"
        whose = " Left and right are the body's own." if now.startswith(("left_", "right_")) else ""
        return f"{i + 1} of {len(spots)}: {s.label}. {s.hint}. {where}.{whose}"

    def _load(self, side: str, at: dict) -> None:
        key = (at["path"], at["sha256"])
        if self._loaded.get(side) == key:
            return
        self._loaded[side] = key
        self.views[side].set_body(None, f"Reading {Path(at['path']).name}…")
        job, results = self.results.job(side), self.results

        def work():
            from ..character.match import mesh as MM

            body, why = None, ""
            try:
                if MM.file_hash(at["path"]) != at["sha256"]:
                    raise ValueError("the file has changed since its points were placed; start a new match")
                body = Body(at["path"])
            except Exception as e:  # noqa: BLE001  any reader's error belongs in the view, not in a dead thread
                why = f"Could not show {Path(at['path']).name}: {e}"
            results.post(self._body_ready, side, body, why, kind=side, job=job)

        threading.Thread(target=work, name=f"match-body-{side}", daemon=True).start()

    def _body_ready(self, side: str, body: Body | None, why: str) -> None:
        self.views[side].set_body(body, why)
        if body is None:
            self._unread.add(side)
        m = self.match()
        if m is not None:
            self._show_height(side, m)

    def _show_height(self, side: str, m: dict) -> None:
        body, box = self.views[side].body, self.heights[side]
        box.setEnabled(body is not None)
        if body is not None:
            box.blockSignals(True)
            box.setValue(body.height * m[side]["scale"])
            box.blockSignals(False)

    # -- what the artist does ----------------------------------------------------------------------------
    def _send(self, command: str, **args) -> None:
        if self.match() is not None:
            self.win.send(command, match=self.name, **args)

    def _set_colour(self, on: bool) -> None:
        for v in self.views.values():
            v.colour = on
            v.redraw()

    def _height(self, side: str, metres: float) -> None:
        self._send("match_set_height", side=side, height=float(metres))

    def choose(self, key: str) -> None:
        self.chosen = key
        self.reload()

    def place(self, side: str, p) -> None:
        """A click on the skin: the asked-for point goes there. A placed one is dragged, not clicked away."""
        m, now = self.match(), self.current()
        if m is None or now is None:
            return
        have = m["points"].get(now, {})
        if side in have or now in self.views[side].dots:
            other = "b" if side == "a" else "a"
            self.said.setText("That point is already on this body: drag its dot to move it." if other in have else
                              f"Now click the same spot on the {SIDE_NAMES[other].lower()}.")
            return
        self.said.setText("")
        number = [s.key for s in PT.spots(m["list"])].index(now) + 1
        role = next(s.role for s in PT.spots(m["list"]) if s.key == now)
        self.views[side].dots[now] = (number, role, np.asarray(p, float))  # at once; the scene confirms it
        self.views[side].update()
        self._send("match_set_point", point=now, side=side, position=[float(x) for x in p])
        if len(have) == 1:
            self.chosen = None  # finished: back to asking for the next one

    def new_match(self, keep: str | None = None, take: str | None = None) -> None:
        for_what = "Bodies (*.obj *.gltf *.glb)"
        if keep is None:
            keep, _ = QFileDialog.getOpenFileName(self, "The body that stays", "", for_what)
        if keep and take is None:
            take, _ = QFileDialog.getOpenFileName(self, "The body a shape comes from", str(Path(keep).parent), for_what)
        if not keep or not take:
            return
        used, k = {m["name"] for m in self.win.engine.scene.matches}, 1
        while f"match{k}" in used:
            k += 1
        self._starting = f"match{k}"
        self.prompt.setText("Reading the bodies…")
        self.win.send("match_start", name=self._starting, keep=keep, take=take, points=self.kind.currentData())

    def _work(self, command: str, text: str, **args) -> None:
        self.said.setText(text)
        self.check_btn.setEnabled(False)
        self.move_btn.setEnabled(False)
        self._send(command, **args)

    def move_shape(self, path: str | None = None) -> None:
        if self.answer is None:
            return
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Write the changed body to a new file", "", "OBJ (*.obj)",
                                                  options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            path = path if path.lower().endswith(".obj") else f"{path}.obj"
            self._work("match_transfer", "Moving the shape…", out=path, even_if_off=not self.answer["passed"],
                       smooth=2 if self.smooth.isChecked() else 0,
                       **({} if self.answer["list"] == "mouth" else {
                           "part": self.part.currentData(),
                           "size": self.nipple_size.value() / 100 if self.nipple_size.isEnabled() else 1.0}))

    # -- the engine's answers ----------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        """A command finished (the main window passes every one that can touch a match)."""
        if name == "match_start":
            self.name, self._starting, self.chosen, self.answer = result["name"], "", None, None
        elif name == "match_check":
            if result["match"] == self.name:
                self.answer = result
                self.said.setText(self.verdict(result))
        elif name == "match_transfer":
            folded = result["report"]["turned_over"]
            warn = f" {folded} triangles folded over: look at the edge of the moved part." if folded else ""
            lost = result["not_kept"]
            left = f" The file's {' and '.join(lost)} are not in it." if lost else ""
            self.said.setText(f"Wrote {result['path']}.{warn}{left} {self.verdict(result['check'])}")
        elif name not in ("get_match",):
            self.answer = None  # the points may have changed: check again
        self.reload()

    def on_failed(self, name: str, why: str) -> None:
        self._starting = ""
        self.said.setText(why)
        self.reload()

    @staticmethod
    def verdict(answer: dict) -> str:
        if answer["list"] == "mouth":
            if answer["unchecked"]:
                return "Not checked: no clear line between the lips was found on both faces."
            return (f"Check {'passed' if answer['passed'] else 'failed'}: the line between the lips is up to "
                    f"{answer['worst_mm']:.1f} mm off (limit {answer['limit_mm']:g} mm).")
        if not answer["points"]:
            return "Not checked: no clear fold under the breast was found on both bodies."
        rows = ", ".join(f"{r['name']} {r['off_mm']:.1f} mm" for r in answer["points"])
        if answer["unchecked"] and answer["worst_mm"] <= answer["limit_mm"]:
            return (f"Not fully checked: no clear fold was found under the {' and '.join(answer['unchecked'])} breast. "
                    f"{rows}.")
        head = (f"Check passed: the fold is at most {answer['worst_mm']:.1f} mm off" if answer["passed"] else
                f"Check failed: the fold is up to {answer['worst_mm']:.1f} mm off")
        return f"{head} (limit {answer['limit_mm']:g} mm). {rows}."

    def closeEvent(self, e):
        super().closeEvent(e)
        self.win.setFocus()
