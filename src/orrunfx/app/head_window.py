# SPDX-License-Identifier: GPL-3.0-or-later
"""The head window (docs/POSING.md, "The head window"): a person's face, moved by hand, by ready expressions and by speech.

It floats over the app and stays open while you work. On the left the person's own face from the front with a dot on every part that
moves; on the right a slider for every face shape; below, expressions as pictures of this very face with a strength, and what talking
needs: the mouth's shapes, a voice line, blinks and where the eyes look. A dot or slider shows on the body at once and is keyed when it
is let go, one undo step (character/face_rig.py, character/perform.py)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSlider,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..character import body_look
from ..character import face as F
from ..character import face_rig as FR
from ..character import wrinkles as W
from .pose_page import _button, _faint
from .slider_field import NumberBox
from .stage import dialogs as DLG
from .stage.paint import colour as qcolor
from .theme import TOKENS
from .ui_results import UiResults
from .widgets import PropPanel
from .widgets import RealSpinBox

SIZE = 380  # px of the picture
REACH = 34.0  # px a dot travels from the middle to the end of a way
TILE = 84  # px of an expression's picture
COLUMNS = 7
SIDE_TOKEN = {"Left": "rig.left", "Right": "rig.right", "": "rig.middle"}
WAY_WORD = {"up": "up", "down": "down", "left": "to their left", "right": "to their right"}


def _image(rgba: np.ndarray) -> QImage:
    h, w = rgba.shape[:2]
    return QImage(np.ascontiguousarray(rgba).data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


class FacePad(QWidget):
    """The face with its dots."""

    moved = Signal(str, float, float, bool)  # dot, across, up, let go
    zeroed = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("face_pad")
        self.setFixedSize(SIZE, SIZE)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("The face, with a dot on every part that moves")
        self.picture: QImage | None = None
        self.home: dict[str, QPointF] = {}
        self.at: dict[str, tuple[float, float]] = {}
        self.over: str | None = None
        self.held: str | None = None
        self.on: str | None = None
        self._from = QPointF()
        self._was = (0.0, 0.0)

    def spot(self, dot: str) -> QPointF:
        x, y = self.at.get(dot, (0.0, 0.0))
        return self.home[dot] + QPointF(x * REACH, -y * REACH)

    def near(self, p: QPointF) -> str | None:
        best = min(((float(np.hypot(q.x() - p.x(), q.y() - p.y())), d) for d in self.home for q in [self.spot(d)]), default=None)
        return best[1] if best and best[0] < 12 else None

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if self.picture is not None:
            p.drawImage(QRectF(self.rect()), self.picture)
        for d, home in self.home.items():
            at = self.spot(d)
            c = QColor(str(TOKENS["handle.hot" if d in (self.over, self.held) else SIDE_TOKEN[FR.DOTS[d].side]]))
            if d in (self.held, self.over, self.on):  # how far it goes, each way it can
                for pen in (QPen(qcolor(str(TOKENS["rig.dot.track"])), 3), QPen(c, 1)):
                    p.setPen(pen)
                    for way, (axis, sign) in FR.WAYS.items():
                        if getattr(FR.DOTS[d], way):
                            p.drawLine(home, home + (QPointF(sign * REACH, 0) if axis == 0 else QPointF(0, -sign * REACH)))
            r = 6.0 if d in (self.held, self.over, self.on) else 4.5
            p.setPen(QPen(qcolor(str(TOKENS["rig.dot.edge"])), 1.5))
            p.setBrush(c)
            p.drawEllipse(at, r, r)
        p.end()

    def mousePressEvent(self, e) -> None:
        d = self.near(e.position())
        if e.button() != Qt.MouseButton.LeftButton or d is None:
            return
        self.held = self.on = d
        self._from, self._was = e.position(), self.at.get(d, (0.0, 0.0))
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self.held is None:
            d = self.near(e.position())
            if d != self.over:
                self.over = d
                self.setCursor(Qt.CursorShape.PointingHandCursor if d else Qt.CursorShape.ArrowCursor)
                self.setToolTip(self.words(d) if d else "")
                self.update()
            return
        k = 0.25 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
        by = (e.position() - self._from) * (k / REACH)
        self.go(self.held, self._was[0] + by.x(), self._was[1] - by.y(), False)

    def mouseReleaseEvent(self, _e) -> None:
        d, self.held = self.held, None
        if d is not None and self.at.get(d, (0.0, 0.0)) != self._was:
            self.moved.emit(d, *self.at[d], True)
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        d = self.near(e.position())
        if d is not None:
            self.held = None
            self.zeroed.emit(d)

    def go(self, d: str, x: float, y: float, done: bool) -> None:
        """Put a dot as far as it goes that way."""
        dot = FR.DOTS[d]
        lim = lambda v, plus, minus: float(np.clip(v, -1.0 if minus else 0.0, 1.0 if plus else 0.0))  # noqa: E731
        self.at[d] = lim(x, dot.left, dot.right), lim(y, dot.up, dot.down)
        self.moved.emit(d, *self.at[d], done)
        self.update()

    def words(self, d: str) -> str:
        ways = [WAY_WORD[w] for w in FR.WAYS if getattr(FR.DOTS[d], w)]
        return f"{FR.DOTS[d].name}: drag {', '.join(ways[:-1]) + ' or ' + ways[-1] if len(ways) > 1 else ways[0]}. Shift: finer. Double click: back to rest"


class Tile(QToolButton):
    """A picture with its name under it, to press."""

    def __init__(self, text: str):
        super().__init__()
        self.picture: QImage | None = None
        self.setText(text)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        return QSize(TILE + 8, TILE + 22)

    minimumSizeHint = sizeHint

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        lit = self.isChecked() or self.hasFocus()
        p.setPen(QPen(QColor(str(TOKENS["active"] if lit else TOKENS["border"])), 2 if lit else 1))
        p.setBrush(QColor(str(TOKENS["bg.raised" if self.underMouse() else "bg.panel"])))
        p.drawRect(r)
        if self.picture is not None:
            p.drawImage(QRectF(0.5 * (self.width() - TILE), 3, TILE, TILE), self.picture)
        p.setPen(QColor(str(TOKENS["text"])))
        under = QRectF(3, self.height() - 19, self.width() - 6, 17)
        p.drawText(under, Qt.AlignmentFlag.AlignCenter, p.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, int(under.width())))
        p.end()


class HeadWindow(DLG.StageDialog):
    def __init__(self, win):
        super().__init__(win, "person")
        self.win = win
        self.setObjectName("head_window")
        self.setModal(False)
        self.name: str | None = None
        self.package: tuple | None = None
        self.face: F.Face | None = None
        self.drawer = None  # character.part_picture.FacePicture
        self.weights = np.zeros(0)
        self.trying: dict[str, float] = {}
        self.busy = ""
        self.picked: tuple[str, str] | None = None  # the tile last pressed: ("expression" or "mouth", its name)
        self.ready: dict = {"expressions": {}, "mouths": {}, "own": {}}
        self.tiles: dict[tuple[str, str], Tile] = {}
        self._to_draw: list[tuple[str, str]] = []
        self._drawing = threading.Event()
        self._again = False
        self.results = UiResults(self, name="head-results")
        self._next = QTimer(self)
        self._next.setSingleShot(True)
        self._next.setInterval(15)
        self._next.timeout.connect(self._draw)
        self._build()
        win.slider.valueChanged.connect(self._frame_changed)
        self.resize(880, 830)
        self.pad.setFocus()

    # -- how it is laid out ---------------------------------------------------------------------------------------------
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
        self.pad = FacePad()
        self.pad.moved.connect(self._dot)
        self.pad.zeroed.connect(lambda d: (self._try(FR.put(d, 0.0, 0.0, self.both.isChecked())), self._keep()))
        left.addWidget(self.pad)
        tools = QHBoxLayout()
        self.both = QCheckBox("X-Axis Mirror")
        self.both.setToolTip("What one side does, the other does too; the eyes look the same way")
        self.both.setChecked(True)
        self.over = RealSpinBox()
        self.over.setRange(0.0, 10.0)
        self.over.setSingleStep(0.1)
        self.over.setValue(0.3)
        self.over.setSuffix(" s")
        self.over.setPrefix("over ")
        self.over.setToolTip("How long the face takes to get there, ending at the playhead")
        self.over.setAccessibleName("How long the face takes to get there")
        tools.addWidget(self.both)
        tools.addStretch(1)
        tools.addWidget(self.over)
        tools.addWidget(_button("Reset Face", "Every part of the face back to rest at the playhead", self.rest, "face_rest"))
        left.addLayout(tools)
        row.addLayout(left)
        row.addWidget(self._sliders(), 1)
        v.addLayout(row)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("face_tabs")
        self.tabs.addTab(self._expressions(), "Expressions")
        self.tabs.addTab(self._talking(), "Speech")
        self.tabs.addTab(self._eyes(), "Eyes")
        self.creases = self._creases()
        self.tabs.addTab(self.creases, "Wrinkles")
        v.addWidget(self.tabs, 1)

    def _sliders(self) -> QWidget:
        """A row for every shape: those with a left and a right have one slider each, as they lie on the picture."""
        inner = QWidget()
        page = QVBoxLayout(inner)
        page.setContentsMargins(0, 0, 8, 0)
        page.setSpacing(4)
        self.sliders: dict[str, QSlider] = {}
        for group, shapes in FR.SLIDERS.items():
            box, g, r = PropPanel(group), QGridLayout(), 0
            g.setHorizontalSpacing(8)
            g.setVerticalSpacing(4)
            g.setColumnStretch(1, 1)
            g.setColumnStretch(2, 1)
            box.body_layout.addLayout(g)
            page.addWidget(box)
            if group == "Brows":
                for col, word in ((1, "Right"), (2, "Left")):
                    lab = _faint(word)
                    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    g.addWidget(lab, r, col)
            r += 1
            for shape, word in shapes.items():
                g.addWidget(QLabel(word), r, 0)
                pair = FR.paired(shape)
                for col, name in ((1, f"{shape}Right"), (2, f"{shape}Left")) if pair else ((1, shape),):
                    s = QSlider(Qt.Orientation.Horizontal)
                    s.setRange(0, 100)
                    s.setObjectName(f"face_{name}")
                    side = " (left)" if pair and col == 2 else " (right)" if pair else ""
                    s.setToolTip(f"{group}: {word.lower()}{side}")
                    s.setAccessibleName(f"{group}: {word}{side}")
                    s.valueChanged.connect(lambda x, n=name: self._slid(n, x / 100.0))
                    s.sliderReleased.connect(self._keep)
                    g.addWidget(s, r, col, 1, 1 if pair else 2)
                    self.sliders[name] = s
                r += 1
        page.addStretch(1)
        area = QScrollArea()
        area.setObjectName("face_sliders")
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setMinimumWidth(330)
        area.setWidget(inner)
        return area

    def _strength(self, kind: str) -> tuple[QHBoxLayout, QSlider]:
        row, s = QHBoxLayout(), QSlider(Qt.Orientation.Horizontal)
        s.setRange(0, 100)
        s.setValue(100)
        s.setFixedWidth(260)
        s.setObjectName(f"face_{kind}_strength")
        s.setToolTip("How strong: move it before or after you pick one")
        s.setAccessibleName("Strength")
        s.valueChanged.connect(lambda _v: self._stronger(kind))
        s.sliderReleased.connect(lambda: self._stronger(kind, True))
        row.addWidget(QLabel("Strength"))
        row.addWidget(s)
        row.addWidget(NumberBox(s, words=lambda x: f"{x}%"))
        row.addStretch(1)
        return row, s

    def _shelf(self) -> tuple[QScrollArea, QGridLayout]:
        inner, g = QWidget(), QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(4)
        inner.setLayout(g)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setMinimumHeight(TILE + 40)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        return area, g

    def _expressions(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row, self.how = self._strength("expression")
        row.addWidget(_button("Save Expression…", "Keep the face as it is now as an expression of your own, for anyone in any scene", self.save, "face_save"))
        self.drop_btn = _button("Delete", "Throw the picked expression of your own away", self.drop, "face_drop")
        row.addWidget(self.drop_btn)
        v.addLayout(row)
        area, self.shelf = self._shelf()
        v.addWidget(area, 1)
        return w

    def _talking(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row, self.how_mouth = self._strength("mouth")
        v.addLayout(row)
        area, self.mouths = self._shelf()
        v.addWidget(area, 1)
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        self.line, self.voice = QLineEdit(), QLineEdit()
        self.line.setPlaceholderText("Text")
        self.line.setToolTip("Typed lines need the qwen3-tts and audio2face downloads (Help > Components)")
        self.voice.setPlaceholderText("A calm older man, low and warm")
        self.voice.setToolTip("Describe the voice; it is made up and copies nobody")
        for i, (word, box) in enumerate((("Line", self.line), ("Voice", self.voice))):
            box.setAccessibleName(word)
            box.textChanged.connect(lambda _t: self._say_ready())
            g.addWidget(QLabel(word), i, 0)
            g.addWidget(box, i, 1)
        self.say_btn = _button("Generate", "Makes the voice and moves the face to it, from the playhead", self.say, "face_say")
        self.sound_btn = _button("Load Sound…", "A recording (WAV): the face moves to it. Needs the audio2face download", self.say_file, "face_sound")
        g.addWidget(self.say_btn, 0, 2)
        g.addWidget(self.sound_btn, 1, 2)
        v.addLayout(g)
        self.lines = QListWidget()
        self.lines.setObjectName("face_lines")
        self.lines.setAccessibleName("Dialogue")
        self.lines.setMaximumHeight(60)
        self.lines.currentRowChanged.connect(lambda _i: self._say_ready())
        self.unsay_btn = _button("Remove Line", "The picked line, its sound and its lip movement", self.unsay, "face_unsay")
        v.addWidget(self.lines)
        v.addWidget(self.unsay_btn, 0, Qt.AlignmentFlag.AlignLeft)
        return w

    def _eyes(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(_button("Add Blinks", "Adds natural, uneven blinks over the playback range", self.blink, "face_blinks"))
        row.addWidget(_button("Track To…", "Click a place in the view: from the playhead the eyes go first, then the head", self.look, "face_look"))
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(_faint("Drag the dot on an eye to turn it, and the dots above and below it for the lids."))
        v.addStretch(1)
        return w

    def _creases(self) -> QWidget:
        """How strongly an imported face's skin creases as it moves; only for a body whose file has moving wrinkles."""
        w, g = QWidget(), QGridLayout()
        g.setColumnStretch(1, 1)
        w.setLayout(g)
        self.wrinkles = W.settings_of(None)
        self.crease_at = QComboBox()
        for r in W.REGIONS:
            self.crease_at.addItem(r.replace("_", " ").title(), r)
        self.crease_at.currentIndexChanged.connect(lambda _i: self._show_region())

        def slider(name: str, tip: str, lo: float, send) -> QSlider:
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(round(100 * lo), 200)
            s.setObjectName(f"face_{name}")
            s.setToolTip(tip)
            s.valueChanged.connect(lambda _v: None if s.isSliderDown() else send())
            s.sliderReleased.connect(send)
            return s

        self.crease = slider("crease", "How strongly the skin creases as the face moves. Seen in Rendered view and in renders", 0.0,
                             lambda: self._crease(strength=self.crease.value() / 100.0))  # fmt: skip
        self.crease_one = slider("crease_one", "Times the strength of all", 0.0, lambda: self._crease_here("regions", self.crease_one))
        self.crease_curve = slider("crease_curve", "To the right its creases come later in the move, to the left sooner", W.CURVE_RANGE[0],
                                   lambda: self._crease_here("curves", self.crease_curve))  # fmt: skip
        self.crease_at.setToolTip("The part of the face the two below are for")
        for i, (word, box) in enumerate((("Strength", self.crease), ("Region", self.crease_at), ("Region Strength", self.crease_one),
                                         ("Region Curve", self.crease_curve))):  # fmt: skip
            box.setAccessibleName(f"Wrinkles: {word.lower()}")
            g.addWidget(QLabel(word), i, 0)
            g.addWidget(box, i, 1)
            if isinstance(box, QSlider):
                g.addWidget(NumberBox(box, lambda v: 100 * v, lambda t: f"{t / 100:.2f}"), i, 2)
        g.setRowStretch(4, 1)
        return w

    def _show_creases(self, c) -> None:
        look = body_look.reopen(str(Path(c.package).parent / body_look.FOLDER))
        self.tabs.setTabVisible(self.tabs.indexOf(self.creases), look is not None and bool(look.creases))
        self.wrinkles = W.settings_of(c.wrinkles)
        with QSignalBlocker(self.crease):
            self.crease.setValue(round(100 * self.wrinkles["strength"]))
        self._show_region()

    def _show_region(self) -> None:
        r = self.crease_at.currentData()
        for s, what in ((self.crease_one, "regions"), (self.crease_curve, "curves")):
            with QSignalBlocker(s):
                s.setValue(round(100 * self.wrinkles[what][r]))

    def _crease(self, **what) -> None:
        if self.name is not None:
            self.win.send("character_wrinkles", name=self.name, **what)

    def _crease_here(self, what: str, s: QSlider) -> None:
        self._crease(**{what: {self.crease_at.currentData(): s.value() / 100.0}})

    # -- whose face -----------------------------------------------------------------------------------------------------
    def person(self):
        return next((c for c in self.win.engine.scene.characters if c.name == self.name), None)

    def open(self, name: str | None) -> None:  # ty: ignore[incompatible-method-override]
        self.show()
        self.pick(name)
        self.raise_()

    def pick(self, name: str | None) -> None:
        """Work on this person's face."""
        if name is None or not any(c.name == name for c in self.win.engine.scene.characters):
            name = self.name if self.person() is not None else None
        if name != self.name:
            self._let_go()
            self.picked = None
        self.name = name
        self.setWindowTitle(f"{name}: Head" if name else "Head")
        self.reload()

    def reload(self) -> None:
        """Show the scene as it is."""
        c = self.person()
        face, why = None, "Pick a person in the view to work on their face."
        if c is not None:
            why = f"{c.name}'s face can't move. People made in the app have one that can, and so do bodies imported from an FBX that holds face shapes."
            try:
                face = F.find(c.package)
            except (OSError, ValueError, KeyError) as e:
                why = f"{c.name}'s face can't be read: {e}"
        self.face = face
        self.page.setVisible(face is not None)
        self.note.setVisible(face is None)
        self.note.setText("" if face is not None else why)
        if face is None or c is None:
            self.package = None
            return
        stamp = (c.package, Path(c.package).stat().st_mtime_ns)
        if stamp != self.package:
            self.package, self.drawer = stamp, None
            self.pad.picture, self.pad.home = None, {}
            threading.Thread(target=self._load, args=(c, face, self.results.job("load")), daemon=True, name="head-load").start()
        ready = self.win.engine.list_face_expressions()
        if ready != self.ready or not self.tiles:
            self.ready = ready
            self._tiles()
        self.lines.clear()
        for x in c.speech:
            it = QListWidgetItem(x.get("text") or x["name"])
            it.setData(Qt.ItemDataRole.UserRole, x["name"])
            self.lines.addItem(it)
        self.lines.setVisible(bool(c.speech))
        self.unsay_btn.setVisible(bool(c.speech))
        self._say_ready()
        self._show_creases(c)
        self.refresh()

    def _load(self, c, face, job: int) -> None:
        """(worker) What the pictures are drawn from."""
        from ..character.part_picture import FacePicture
        from ..scene.usd_character import triangulate
        from ..solvers.character import load_character

        try:
            b = load_character(c).body
            made = FacePicture(b.points, triangulate(b.face_counts, b.face_indices), face)
            spots = {d: made.spot(face.rest[[i]], SIZE)[0] for d, i in FR.places(face).items()}
        except Exception as e:  # noqa: BLE001 - the sliders still work without a picture
            self.results.post(self.win.notice, f"No picture of the face: {e}", 6000, kind="load", job=job)
            return
        self.results.post(self._loaded, made, spots, kind="load", job=job)

    def _loaded(self, made, spots) -> None:
        self.drawer = made
        self.pad.home = {d: QPointF(float(p[0]), float(p[1])) for d, p in spots.items()}
        self._to_draw = list(self.tiles)
        self.refresh()

    def _tiles(self) -> None:
        for g in (self.shelf, self.mouths):
            while (it := g.takeAt(0)) is not None:
                if it.widget() is not None:
                    it.widget().deleteLater()  # ty: ignore[missing-union-attribute]
        self.tiles = {}
        every = {"expression": [*self.ready["expressions"], *self.ready["own"]], "mouth": list(self.ready["mouths"])}
        for (kind, names), g in zip(every.items(), (self.shelf, self.mouths), strict=True):
            for i, n in enumerate(names):
                b = Tile(n if n in self.ready["own"] else n.capitalize() if kind == "expression" else n)
                b.setFixedSize(b.sizeHint())
                b.setAccessibleName(f"{kind}: {n}")
                b.setObjectName(f"face_{kind}_{n}")
                b.setToolTip(f"The {'face' if kind == 'expression' else 'mouth'} reaches it at the playhead and holds it until the next one")
                b.clicked.connect(lambda _on=False, k=kind, n=n: self.press(k, n))
                g.addWidget(b, i // COLUMNS, i % COLUMNS)
                self.tiles[kind, n] = b
            g.setColumnStretch(COLUMNS, 1)
            g.setRowStretch(len(names) // COLUMNS + 1, 1)
        self._to_draw = list(self.tiles)
        self._mark()
        self._next.start()

    def _shapes(self, kind: str, n: str) -> dict[str, float]:
        return self.ready["mouths"][n] if kind == "mouth" else {**self.ready["own"], **self.ready["expressions"]}[n]

    def _mark(self) -> None:
        for k, b in self.tiles.items():
            b.setChecked(k == self.picked)
        self.drop_btn.setEnabled(bool(self.picked and self.picked[0] == "expression" and self.picked[1] in self.ready["own"]))

    # -- what the face does now -----------------------------------------------------------------------------------------------
    def _time(self) -> float:
        return float(self.win.slider.value()) / float(self.win.engine.scene.settings.fps)

    def _frame_changed(self, _f) -> None:
        if self.isVisible() and self.face is not None and not self.pad.held:
            self.refresh()

    def refresh(self) -> None:
        """The dots, sliders and picture as the face is at the playhead, with what is being tried on top."""
        c = self.person()
        if c is None or self.face is None:
            return
        w = F.weights_at(c, self.face, self._time())
        for n, v in self.trying.items():
            if n in self.face.index:
                w[self.face.index[n]] = v
        self.weights = w
        now = dict(zip(self.face.names, w.tolist(), strict=True))
        for d in FR.DOTS:
            if d != self.pad.held:
                self.pad.at[d] = FR.read(d, now)
        for n, s in self.sliders.items():
            if not s.isSliderDown():
                with QSignalBlocker(s):
                    s.setValue(round(100 * now.get(n, 0.0)))
            s.setEnabled(n in self.face.index)
        self.pad.update()
        self._next.start()

    def _draw(self) -> None:
        """Have the next picture drawn, off the window's thread: the big one first, then the tiles that have none yet."""
        if self.drawer is None or self.face is None or not self.isVisible():
            return
        if self._drawing.is_set():
            self._again = True
            return
        todo: tuple[str, str] | None = None
        w, size, soft = self.weights, SIZE, 1 if self.trying else 2
        if not self._again and getattr(self, "_shown", None) is not None and np.array_equal(self._shown[0], w) and self._shown[1:] == (id(self.drawer), soft):
            while self._to_draw and todo is None:
                k = self._to_draw.pop(0)
                todo = k if k in self.tiles else None
            if todo is None:
                return
            w, size, soft = self.face.vector(self._shapes(*todo)), TILE, 2
        else:
            self._shown = (w.copy(), id(self.drawer), soft)
        self._again = False
        self._drawing.set()
        threading.Thread(target=self._drawn, args=(self.drawer, w.copy(), size, soft, todo), daemon=True, name="head-picture").start()

    def _drawn(self, drawer, w, size: int, soft: int, tile) -> None:
        """(worker)"""
        try:
            got = drawer.draw(w, size, soft)
        except Exception:  # noqa: BLE001 - a face with broken numbers: no picture, the dots stay
            got = None
        self._drawing.clear()
        self.results.post(self._picture, drawer, got, tile)

    def _picture(self, drawer, rgba, tile) -> None:
        if drawer is self.drawer and rgba is not None:
            if tile is None:
                self.pad.picture = _image(rgba)
                self.pad.update()
            elif tile in self.tiles:
                self.tiles[tile].picture = _image(rgba)
                self.tiles[tile].update()
        self._next.start()

    # -- moving it ----------------------------------------------------------------------------------------------------------
    def _try(self, shapes: dict[str, float]) -> None:
        """Show these shapes on the face, here and on the body, without a key."""
        self.trying.update(shapes)
        self.win.rig.face_try = dict(self.trying) if self.win.rig.name == self.name else {}
        self.refresh()
        self.win.rig._show_flesh()

    def _let_go(self) -> None:
        self.trying = {}
        self.win.rig.face_try = {}

    def _keep(self) -> None:
        """Key what was tried."""
        got, name = {n: round(v, 4) for n, v in self.trying.items() if self.face is not None and n in self.face.index}, self.name
        self._let_go()
        if got and name is not None:
            self.win._graph_edit("face_shapes", name=name, shapes=got, frame=float(self.win.slider.value()), seconds=self.over.value())

    def _dot(self, dot: str, x: float, y: float, done: bool) -> None:
        self._try(FR.put(dot, x, y, self.both.isChecked()))
        if done:
            self._keep()

    def _slid(self, shape: str, v: float) -> None:
        got = {shape: v}
        if self.both.isChecked():
            twin = FR.other(shape)
            if twin.startswith(("eyeLookIn", "eyeLookOut")):  # the eyes look the same way
                twin = twin.replace("In", "§").replace("Out", "In").replace("§", "Out")
            got[twin] = v
        self._try(got)
        if not self.sliders[shape].isSliderDown():  # an arrow key or a click beside the handle
            self._keep()

    def rest(self) -> None:
        if self.face is None:
            return
        self.picked = None
        self._mark()
        self._try({n: 0.0 for n in self.face.names if self.weights[self.face.index[n]] > 0 or self._keyed(n)})
        self._keep()

    def _keyed(self, shape: str) -> bool:
        c = self.person()
        return c is not None and F.CHANNEL + shape in c.channels

    def press(self, kind: str, n: str) -> None:
        """Give them this expression or mouth shape at the playhead."""
        self.picked = (kind, n)
        self._mark()
        self._give()

    def _give(self) -> None:
        if self.picked is None or self.name is None:
            return
        self._let_go()
        kind, n = self.picked
        how = self.how if kind == "expression" else self.how_mouth
        at = {"name": self.name, "frame": float(self.win.slider.value()), "amount": how.value() / 100.0, "seconds": self.over.value()}
        self.win._graph_edit("face_expression", expression=n, **at) if kind == "expression" else self.win._graph_edit("face_mouth", shape=n, **at)

    def _stronger(self, kind: str, done: bool = False) -> None:
        """The strength moved: the picked one follows."""
        if self.picked is None or self.picked[0] != kind:
            return
        s = self.how if kind == "expression" else self.how_mouth
        if done or not s.isSliderDown():
            self._give()
            return
        every = self.ready["mouths"].values() if kind == "mouth" else (*self.ready["expressions"].values(), *self.ready["own"].values())
        used = {m for e in every for m in e}
        self._try({m: 0.0 for m in used if self._keyed(m)} | {m: v * s.value() / 100.0 for m, v in self._shapes(*self.picked).items()})

    # -- your own, talking, eyes -----------------------------------------------------------------------------------------------
    def save(self) -> None:
        if self.name is None:
            return
        n = DLG.ask_name(self, "Save this face", "Name", go="Save")
        if not n or not n.strip():
            return
        taken = n.strip() in self.ready["own"]
        if taken and not DLG.confirm(self, "Replace it?", f"There is an expression called {n.strip()} already.", "Replace"):
            return
        self.keep_as(n.strip(), taken)

    def keep_as(self, n: str, overwrite: bool = False) -> None:
        self.win.send("save_face_expression", name=self.name, expression=n, frame=float(self.win.slider.value()), overwrite=overwrite)

    def drop(self) -> None:
        if self.picked is not None and self.picked[1] in self.ready["own"] and \
                DLG.confirm(self, "Delete it?", f"{self.picked[1]} goes for good. Faces that use it keep their keys.", "Delete", danger=True):
            self.win.send("delete_face_expression", expression=self.picked[1])
            self.picked = None

    def send(self, command: str, **args) -> None:
        if self.name is not None and not self.busy:
            self.busy = command
            self._say_ready()
            self.win.send(command, name=self.name, **args)

    def _say_ready(self) -> None:
        free = not self.busy
        self.say_btn.setText("Making the voice…" if self.busy == "character_say" else "Generate")
        self.say_btn.setEnabled(free and bool(self.line.text().strip() and self.voice.text().strip()))
        self.sound_btn.setEnabled(free)
        self.unsay_btn.setEnabled(free and self.lines.currentRow() >= 0)

    def say(self) -> None:
        self.send("character_say", text=self.line.text().strip(), voice=self.voice.text().strip(), frame=self.win.slider.value())

    def say_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "A line they say", "", "Sound (*.wav)")
        if path:
            self.send("character_say", sound=path, text=self.line.text().strip(), frame=self.win.slider.value())

    def unsay(self) -> None:
        it = self.lines.currentItem()
        if it is not None:
            self.send("character_stop_saying", line=it.data(Qt.ItemDataRole.UserRole))

    def blink(self) -> None:
        self.send("face_blink", start=self.win.slider.range_in, end=self.win.slider.range_out)

    def look(self) -> None:
        p = self.win.person_panel
        if p.name != self.name:
            p.pick(self.name)
        p.wait_for("character_look_at")
        self.win.notice("Click the place to look at in the view. Esc leaves it.", 6000)

    # -- what the window tells it ----------------------------------------------------------------------------------------------
    def on_done(self, name: str) -> None:
        """A command finished."""
        if name == self.busy:
            self.busy = ""
        if self.isVisible():
            self.reload()

    def on_failed(self, message: str) -> None:
        if message.partition(":")[0] == self.busy:
            self.busy = ""
            self._say_ready()

    def closeEvent(self, e) -> None:
        self._let_go()
        super().closeEvent(e)


__all__ = ["FacePad", "HeadWindow"]
