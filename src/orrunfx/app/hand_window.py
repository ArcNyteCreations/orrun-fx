# SPDX-License-Identifier: GPL-3.0-or-later
"""The hand window (docs/POSING.md, "The hand window"): a person's hand, posed by hand.

It floats over the app and stays open while you work. On the left the person's own hand with a dot on every knuckle: drag one down to
bend it, sideways to spread the finger. On the right a slider for all fingers, each finger, the spread and the wrist; below, ready
shapes as pictures of this very hand. Everything shows on the body at once and is keyed when it is let go, one undo step."""

from __future__ import annotations

from typing import Any
import threading

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..character import controls as CT
from .head_window import TILE, Tile, _image
from .pose_page import HAND_WORDS, _button, _faint
from .slider_field import NumberBox
from .stage import dialogs as DLG
from .stage.paint import colour as qcolor
from .theme import TOKENS
from .ui_results import UiResults
from .widgets import PropPanel, box_up, section_head

SIZE = 380  # px of the picture
TURN = 0.8  # degrees a knuckle turns for a pixel of the mouse
COLUMNS = 7


class HandPad(QWidget):
    """The hand with its dots."""

    dragged = Signal(str, float, float)  # joint, pixels to the right and down since it was taken
    let_go = Signal()
    zeroed = Signal(str)
    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("hand_pad")
        self.setFixedSize(SIZE, SIZE)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("The hand, with a dot on every knuckle")
        self.picture: QImage | None = None
        self.at: dict[str, QPointF] = {}
        self.colours: dict[str, str] = {}  # joint -> token
        self.over: str | None = None
        self.held: str | None = None
        self.on: str | None = None
        self._from, self._by, self._moved = QPointF(), QPointF(), False

    def near(self, p: QPointF) -> str | None:
        best = min(((float(np.hypot(q.x() - p.x(), q.y() - p.y())), j) for j, q in self.at.items()), default=None)
        return best[1] if best and best[0] < 12 else None

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if self.picture is not None:
            p.drawImage(QRectF(self.rect()), self.picture)
        p.setPen(QPen(qcolor(str(TOKENS["rig.dot.edge"])), 1.5))
        for j, at in self.at.items():
            hot = j in (self.over, self.held)
            p.setBrush(QColor(str(TOKENS["handle.hot" if hot else self.colours.get(j, "rig.middle")])))
            r = 6.5 if hot or j == self.on else 5.0
            p.drawEllipse(at, r, r)
        p.end()

    def mousePressEvent(self, e) -> None:
        j = self.near(e.position())
        if e.button() == Qt.MouseButton.LeftButton and j is not None:
            self.held = self.on = j
            self._from, self._by, self._moved = e.position(), QPointF(), False
            self.picked.emit(j)
            self.update()

    def mouseMoveEvent(self, e) -> None:
        if self.held is None:
            j = self.near(e.position())
            if j != self.over:
                self.over = j
                self.setCursor(Qt.CursorShape.PointingHandCursor if j else Qt.CursorShape.ArrowCursor)
                self.setToolTip(f"{CT.label(j)}: drag to bend or spread. Shift: finer. Double click: straight" if j else "")
                self.update()
            return
        k = 0.25 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        self._by += (e.position() - self._from) * k
        self._from, self._moved = e.position(), True
        self.dragged.emit(self.held, self._by.x(), self._by.y())

    def mouseReleaseEvent(self, _e) -> None:
        held, self.held = self.held, None
        if held is not None and self._moved:
            self.let_go.emit()
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        j = self.near(e.position())
        if j is not None:
            self.held = None
            self.zeroed.emit(j)


class HandWindow(DLG.StageDialog):
    def __init__(self, win):
        super().__init__(win, "pose_hlt")
        self.win = win
        self.setObjectName("hand_window")
        self.setModal(False)
        self.side = "l"
        self.lim: Any = None  # whose hands the pictures are of
        self.drawers: dict[str, Any] = {}  # side -> character.part_picture.HandPicture
        self.tiles: dict[str, Tile] = {}
        self.tile_pictures: dict[tuple[str, bool, str], QImage] = {}
        self._ways: dict[str, tuple] = {}
        self._drawing = threading.Event()
        self._again = False
        self.results = UiResults(self, name="hand-results")
        self._next = QTimer(self)
        self._next.setSingleShot(True)
        self._next.setInterval(10)
        self._next.timeout.connect(self._draw)
        self._build()
        self.resize(780, 720)

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 12)
        lay.setSpacing(8)
        self.note = _faint()
        lay.addWidget(self.note)
        self.page = QWidget()
        lay.addWidget(self.page, 1)
        v = QVBoxLayout(self.page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        left = QVBoxLayout()
        self.pad = HandPad()
        self.pad.dragged.connect(self._drag)
        self.pad.let_go.connect(lambda: self._end())
        self.pad.zeroed.connect(self._straight)
        self.pad.picked.connect(lambda j: self.win.rig.pick(j))
        left.addWidget(self.pad)
        tools = QHBoxLayout()
        tools.setSpacing(4)
        self.side_btns = {s: _button(CT.SIDES[s], f"Their {CT.SIDES[s].lower()} hand", lambda _on, s=s: self.show_side(s), f"hand_side_{s}", s == "l") for s in "lr"}
        self.face_btns = {f: _button(f, tip, lambda _on: self.refresh(), f"hand_{f.lower()}", f == "Palm")
                          for f, tip in (("Palm", "Seen on its palm"), ("Back", "Seen on its back"))}  # fmt: skip
        for i, group in enumerate((self.side_btns, self.face_btns)):
            g = QButtonGroup(self)
            if i:
                tools.addSpacing(10)
            for b in group.values():
                g.addButton(b)
                tools.addWidget(b)
        tools.addStretch(1)
        self.both = QCheckBox("X-Axis Mirror")
        self.both.setToolTip("What one hand does, the other does too")
        tools.addWidget(self.both)
        left.addLayout(tools)
        row.addLayout(left)
        right = QVBoxLayout()

        def group(title: str) -> QGridLayout:
            g = QGridLayout()
            g.setColumnStretch(1, 1)
            g.setHorizontalSpacing(8)
            box = PropPanel(title)
            box.body_layout.addLayout(g)
            right.addWidget(box)
            return g

        g = group("Fingers")
        self.sliders: dict[str, QSlider] = {}
        rows = [("curl", "Curl", "Every finger, flat to this body's tight fist"), *((f, HAND_WORDS[f], f"{HAND_WORDS[f]}: flat to closed") for f in CT.HAND),
                ("spread", "Spread", "Fingers together to wide apart")]  # fmt: skip
        for i, (key, word, tip) in enumerate(rows, 1):
            g.addWidget(QLabel(word), i, 0)
            s = self._slider(key, tip, 0, 100)
            g.addWidget(s, i, 1)
            g.addWidget(NumberBox(s, words=lambda x: f"{x}%"), i, 2)
        g = group("Wrist")
        for i, (key, word, tip) in enumerate((("flexion", "Bend", "Back to forward"), ("radial_deviation", "Tilt", "To the little finger or to the thumb"))):
            g.addWidget(QLabel(word), i, 0)
            s = self._slider(key, f"Wrist: {tip.lower()}", -100, 100)
            g.addWidget(s, i, 1)
            g.addWidget(NumberBox(s, words=lambda x: f"{x}%"), i, 2)
        right.addStretch(1)
        row.addLayout(right, 1)
        v.addLayout(row)
        v.addWidget(section_head("Hand Poses"))
        shelf = QGridLayout()
        shelf.setSpacing(4)
        for i, shape in enumerate(CT.SHAPES):
            b = Tile(shape)
            b.setFixedSize(b.sizeHint())
            b.setCheckable(False)
            b.setObjectName(f"hand_shape_{shape}")
            b.setAccessibleName(f"Hand: {shape}")
            b.setToolTip(f"The hand goes into it, keyed at this frame: {shape.lower()}")
            b.clicked.connect(lambda _on=False, s=shape: self.press(s))
            shelf.addWidget(b, i // COLUMNS, i % COLUMNS)
            self.tiles[shape] = b
        shelf.setColumnStretch(COLUMNS, 1)
        v.addLayout(shelf)
        v.addStretch(1)
        box_up(v)

    def _slider(self, key: str, tip: str, lo: int, hi: int) -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setObjectName(f"hand_{key}")
        s.setToolTip(tip)
        s.setAccessibleName(tip)
        s.valueChanged.connect(lambda x: self._slid(key, float(x)))
        s.sliderReleased.connect(lambda: self._end())
        self.sliders[key] = s
        return s

    # -- whose hand -----------------------------------------------------------------------------------------------------
    @property
    def palm(self) -> bool:
        return self.face_btns["Palm"].isChecked()

    def open(self, side: str | None = None) -> None:
        self.show()
        if side:
            self.side = side
        self.reload()
        self.raise_()

    def show_side(self, side: str) -> None:
        self.side = side
        self.reload()

    def reload(self) -> None:
        """The body the Pose tool holds, as it is."""
        rig = self.win.rig
        ok = rig.on and rig.lim is not None and rig.q is not None and CT.has_hand(rig.lim, self.side)
        self.page.setVisible(ok)
        self.note.setVisible(not ok)
        for s, b in self.side_btns.items():
            b.setChecked(s == self.side)
        self.setWindowTitle(f"{rig.name}: {CT.SIDES[self.side]} Hand" if ok else "Hand")
        if not ok:
            self.note.setText("This body has no fingers to pose." if rig.on and rig.lim is not None else "Pick a person and switch the pose controls on to work on their hands.")
            self.lim = None
            return
        if self.lim is not rig.lim:
            self.lim, self.drawers, self.tile_pictures = rig.lim, {}, {}
        if self.side not in self.drawers:
            threading.Thread(target=self._load, args=(rig.lim, self.side, self.results.job("load")), daemon=True, name="hand-load").start()
        self.refresh()

    def _load(self, lim, side: str, job: int) -> None:
        """(worker)"""
        from ..character.part_picture import HandPicture
        from ..scene.usd_character import triangulate

        try:
            made = HandPicture(lim, side, triangulate(lim.ch.body.face_counts, lim.ch.body.face_indices))
        except Exception as e:  # noqa: BLE001 - the sliders still work without a picture
            self.results.post(self.win.notice, f"No picture of the hand: {e}", 6000, kind="load", job=job)
            return
        self.results.post(self._loaded, lim, side, made, kind="load", job=job)

    def _loaded(self, lim, side: str, made) -> None:
        if lim is self.lim:
            self.drawers[side] = made
            self.refresh()

    # -- what it does now ---------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """The dots, sliders and picture as the body stands."""
        rig = self.win.rig
        if self.lim is None or rig.lim is not self.lim or rig.q is None:
            return
        lim, q, side = self.lim, np.asarray(rig.q, float), self.side
        now = CT.read_hand(lim, q, side)
        values = {**{f: 100 * v for f, v in now["curl"].items()}, "curl": 100 * float(np.mean(list(now["curl"].values()))), "spread": 100 * now["spread"]}
        for d in ("flexion", "radial_deviation"):
            k = lim._index.get((f"{side}_wrist", d))
            self.sliders[d].setEnabled(k is not None)
            if k is not None:
                values[d] = 100 * q[k] / max(float(lim.range_hi[k] if q[k] > 0 else -lim.range_lo[k]), 1.0)
        for key, v in values.items():
            s = self.sliders[key]
            if not s.isSliderDown():
                with QSignalBlocker(s):
                    s.setValue(round(v))
        d = self.drawers.get(side)
        if d is not None:
            t = d.spot(d.placed(q, self.palm)[1], SIZE)
            self.pad.at = {j: QPointF(*map(float, t[i])) for i, j in enumerate(lim.sk.joints) if CT.group(j) == f"{CT.SIDES[side]} hand" and CT.dofs_at(lim, j)}
            self.pad.colours = {j: self._colour(j) for j in self.pad.at}
        self.pad.update()
        for shape, b in self.tiles.items():
            got = self.tile_pictures.get((side, self.palm, shape))
            if got is not b.picture:
                b.picture = got
                b.update()
        self._again = True
        self._next.start()

    def _colour(self, joint: str) -> str:
        from .rig_controls import NEAR, side_token, token_for

        room = self.win.rig.room.get(joint, 1.0)
        return side_token(joint) if room >= NEAR else token_for(room)

    def _draw(self) -> None:
        d = self.drawers.get(self.side)
        if d is None or not self.isVisible() or self.win.rig.q is None or self._drawing.is_set():
            return
        todo, q, size, soft = None, np.array(self.win.rig.q, float), SIZE, 1 if self.win.rig.dragging else 2
        if not self._again:  # the hand is drawn: now a tile that has no picture yet
            todo = next((s for s in self.tiles if (self.side, self.palm, s) not in self.tile_pictures), None)
            if todo is None:
                return
            q, size, soft = CT.hand_shape(self.lim, np.zeros(self.lim.D), self.side, todo), TILE, 2
        self._again = False
        self._drawing.set()
        threading.Thread(target=self._drawn, args=(d, q, size, soft, self.palm, (self.side, self.palm, todo)), daemon=True, name="hand-picture").start()

    def _drawn(self, d, q, size: int, soft: int, palm: bool, what) -> None:
        """(worker)"""
        try:
            got = d.draw(q, size, soft, palm)
        except Exception:  # noqa: BLE001 - no picture this time, the dots stay
            got = np.zeros((size, size, 4), np.uint8)
        self._drawing.clear()
        self.results.post(self._picture, d, got, what)

    def _picture(self, d, rgba, what) -> None:
        side, palm, shape = what
        if d is self.drawers.get(side):
            if shape is not None:
                self.tile_pictures[what] = _image(rgba)
                if (side, palm) == (self.side, self.palm):
                    self.tiles[shape].picture = self.tile_pictures[what]
                    self.tiles[shape].update()
            elif (side, palm) == (self.side, self.palm):
                self.pad.picture = _image(rgba)
                self.pad.update()
        self._next.start()

    # -- moving it ----------------------------------------------------------------------------------------------------------
    def _edit(self, change) -> None:
        """Show the pose ``change(q)`` makes; with Both hands the other hand takes it over."""
        lim, side = self.lim, self.side
        if lim is None:
            return
        other = {"l": "r", "r": "l"}[side]
        both = self.both.isChecked() and CT.has_hand(lim, other)

        def pose(q):
            q = np.array(change(q), float)
            if both:
                for k, (j, d) in enumerate(lim.dofs):
                    twin = lim._index.get((f"{other}_{j[2:]}", d))
                    if twin is not None and j.startswith(f"{side}_") and (CT.group(j).endswith("hand") or j == f"{side}_wrist"):
                        q[twin] = q[k]
            return q

        self.win.rig.edit(pose)

    def _end(self) -> None:
        self.win.rig.end_edit()
        self._ways = {}

    def _slid(self, key: str, v: float) -> None:
        lim, side = self.lim, self.side
        if lim is None:
            return
        if key in ("flexion", "radial_deviation"):
            k = lim._index[f"{side}_wrist", key]

            def change(q):
                q[k] = v / 100 * float(lim.range_hi[k] if v > 0 else -lim.range_lo[k])
                return q
        elif key == "spread":
            change = lambda q: CT.set_hand(lim, q, side, spread=v / 100)  # noqa: E731
        else:
            change = lambda q: CT.set_hand(lim, q, side, v / 100 if key == "curl" else {key: v / 100})  # noqa: E731
        self._edit(change)
        if not self.sliders[key].isSliderDown():  # an arrow key or a click beside the handle
            self._end()

    def ways(self, joint: str) -> tuple[tuple[int, float] | None, tuple[int, float] | None]:
        """((place in the pose, degrees for a pixel to the right), (the same for a pixel down)) of a knuckle, as it stands."""
        if joint in self._ways:
            return self._ways[joint]
        lim, d = self.lim, self.drawers[self.side]
        ks = dict((name, k) for k, name in CT.dofs_at(lim, joint))
        q = np.array(self.win.rig.q, float)
        tip = max((i for i, n in enumerate(lim.sk.joints) if n.startswith(joint[:-1])), key=lambda i: lim.sk.joints[i][-1].isdigit() * 10 + i)

        def across(k: int) -> float:
            """Which way the finger's tip goes on the picture when the angle grows."""
            a = q.copy()
            a[k] += 5.0
            return float(d.spot(d.placed(a, self.palm)[1], SIZE)[tip, 0] - d.spot(d.placed(q, self.palm)[1], SIZE)[tip, 0])

        sign = lambda k: TURN * (1.0 if across(k) >= 0 else -1.0)  # noqa: E731
        bend, fan = ks.get("flexion"), ks.get("spread")
        if CT.bare(joint)[1].startswith("thumb"):  # it closes across the palm, and comes forward from it
            out = (bend, sign(bend)) if bend is not None else None, (ks["abduction"], TURN) if "abduction" in ks else None
        else:
            out = (fan, 0.5 * sign(fan)) if fan is not None else None, (bend, TURN) if bend is not None else None
        self._ways[joint] = out
        return out

    def _drag(self, joint: str, right: float, down: float) -> None:
        if self.side not in self.drawers:
            return
        lim, ways = self.lim, self.ways(joint)

        def change(q):
            for way, px in zip(ways, (right, down), strict=True):
                if way is not None:
                    k, by = way
                    q[k] = float(np.clip(q[k] + by * px, min(lim.range_lo[k], q[k]), max(lim.range_hi[k], q[k])))
            return q

        self._edit(change)

    def _straight(self, joint: str) -> None:
        def change(q):
            q[[k for k, _d in CT.dofs_at(self.lim, joint)]] = 0.0
            return q

        self._edit(change)
        self._end()

    def press(self, shape: str) -> None:
        self._edit(lambda q: CT.hand_shape(self.lim, q, self.side, shape))
        self._end()


__all__ = ["HandPad", "HandWindow"]
