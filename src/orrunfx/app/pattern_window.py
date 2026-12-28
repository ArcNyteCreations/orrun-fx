# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Import Pattern: a picture of stones, scales or plates in a window of its own. Circle the patterned part, let the stones be read,
put right what was read wrong with clicks, and grow it on a person or copy it onto the same places of the face (docs/PATTERNS.md).

A pattern is a file (character/pattern.py), not part of the scene: it is kept after each change, with an undo of its own here. What
goes on a person is one command and one undo step of the scene."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..character import pattern as P
from ..character import pattern_tools as T
from ..character.hide import FIRST_AREAS, HEAD_AREAS
from ..photo import models
from .photo_window import PHOTOS, Sheet, _path, _spin
from .ui_results import UiResults
from .widgets import box_up, section_head

TOOLS = (
    ("look", "Look", "Drag to move the picture, wheel to zoom", ""),
    ("circle", "Circle Area", "Drag round the part that has the pattern; Read Stones then looks only there", "loop"),
    ("add", "Add", "Click a stone that was missed", ""),
    ("remove", "Remove", "Click an outline that is no stone", ""),
    ("keep", "Keep", "Click an orange outline that is right", ""),
    ("join", "Join", "Drag from one outline to another that belongs to the same stone", "line"),
    ("split", "Split", "Drag a line right across an outline that holds two stones", "line"),
    ("draw", "Draw", "Drag round a stone to outline it by hand", "loop"),
    ("pin", "Pin Face", "Click the place the line above asks for, to copy the stones onto a face", ""),
)
# what is asked for on the face, in this order (the person's own left is on the picture's right)
PINS = ("left eye", "right eye", "nose tip", "chin", "brow", "left temple", "right temple")
FEWEST_PINS = 4
MOST_UNDO = 60


class _Stopped(Exception):
    pass


class PatternWindow(QWidget):
    """``win`` is the main window: its engine holds the people and its queue runs the commands."""

    def __init__(self, win):
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setObjectName("patternWindow")
        self.setWindowTitle("Import Pattern")
        self.resize(1240, 820)
        self.setAcceptDrops(True)
        self.results = UiResults(self, "pattern")
        self.path = ""  # the picture shown
        self.pattern: dict | None = None  # what was read, as it is kept
        self.area: list[list[list[float]]] = []  # outlines in the picture as shown
        self.pins: dict[str, list[float]] = {}
        self.tool = "look"
        self.busy = ""  # what a thread works on
        self.stop = threading.Event()
        self._shrunk = 1.0  # the picture as shown over the file's own size
        self._before: list[dict] = []
        self._after: list[dict] = []
        self._asked = ""  # the command the scene is asked for
        lay = QVBoxLayout(self)
        lay.addLayout(self._top())
        self.prompt = QLabel()
        self.prompt.setObjectName("patternPrompt")
        self.prompt.setWordWrap(True)
        lay.addWidget(self.prompt)
        mid = QHBoxLayout()
        self.sheet = Sheet("Picture of the pattern")
        self.sheet.clicked.connect(self._click)
        self.sheet.dragged.connect(self._drag)
        self.sheet.looped.connect(self._loop)
        self.sheet.moved.connect(self._pin_moved)
        self.sheet.removed.connect(self._pin_removed)
        mid.addWidget(self.sheet, 1)
        side = QScrollArea()
        side.setWidgetResizable(True)
        side.setFixedWidth(320)
        side.setWidget(self._side())
        mid.addWidget(side)
        lay.addLayout(mid, 1)
        self.said = QLabel()
        self.said.setObjectName("patternSaid")
        self.said.setWordWrap(True)
        lay.addWidget(self.said)
        for keys, run in ((QKeySequence.StandardKey.Undo, self.undo), (QKeySequence.StandardKey.Redo, self.redo)):
            QShortcut(QKeySequence(keys), self).activated.connect(run)
        self.pick_tool("look")

    # -- building -----------------------------------------------------------------------------------------------------------
    def _button(self, text: str, name: str, tip: str, run, check: bool = False) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName(name)
        b.setToolTip(tip)
        b.setCheckable(check)
        b.clicked.connect(lambda _=False: run())
        return b

    @staticmethod
    def _faint(text: str = "") -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("faint")
        lab.setWordWrap(True)
        return lab

    def _top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.picker = QComboBox()
        self.picker.setAccessibleName("Pattern")
        self.picker.setToolTip("The patterns you have")
        self.picker.activated.connect(lambda _i: self.show_pattern(self.picker.currentData()))
        self.open_btn = self._button("Open Image…", "patternOpen", "A picture with the pattern in it: a drawing, a photo, a render", self.open_picture)
        self.fit_btn = self._button("Fit", "patternFit", "The whole picture", lambda: self.sheet.fit())
        self.undo_btn = self._button("Undo", "patternUndo", "Undo the last change to the pattern (Ctrl+Z)", self.undo)
        self.redo_btn = self._button("Redo", "patternRedo", "Redo", self.redo)
        self.models_btn = self._button("Get Photo Models…", "patternModels", "SAM 2.1 outlines the stones. It is downloaded once", lambda: self.win.show_components())
        for x in (self.picker, self.open_btn, self.fit_btn, self.undo_btn, self.redo_btn, self.models_btn):
            row.addWidget(x)
        row.addStretch(1)
        return row

    def _side(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(section_head("Detect Stones"))
        self.name_ = QLineEdit()
        self.name_.setObjectName("patternName")
        self.name_.setAccessibleName("Name")
        self.name_.setPlaceholderText("Name of the pattern")
        v.addWidget(self.name_)
        self.about_px = _spin("patternPixels", 0.0, 2000.0, 0.0, "About how many pixels of the picture a stone is across. Leave it at the least to have it found", " px", 0)
        self.about_px.setPrefix("Stone Size ")
        self.about_px.setSpecialValueText("Stone Size: Auto")
        v.addWidget(self.about_px)
        row = QHBoxLayout()
        self.read_btn = self._button("Detect Stones", "primary", "Outlines every stone in the circled area. Takes a minute or two", self.read)
        self.stop_btn = self._button("Stop", "patternStop", "Stop reading", self.stop.set)
        row.addWidget(self.read_btn, 1)
        row.addWidget(self.stop_btn)
        v.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setAccessibleName("Reading")
        v.addWidget(self.bar)
        v.addWidget(section_head("Tools"))
        g = QGridLayout()
        self.tools: dict[str, QPushButton] = {}
        group = QButtonGroup(page)
        for i, (key, word, tip, _drag) in enumerate(TOOLS):
            b = self.tools[key] = self._button(word, f"patternTool_{key}", tip, lambda key=key: self.pick_tool(key), True)
            group.addButton(b)
            g.addWidget(b, i // 3, i % 3)
        v.addLayout(g)
        self.clear_btn = self._button("Use Whole Image", "patternWhole", "Forget the circled areas and read all of the picture", self.whole)
        v.addWidget(self.clear_btn)
        self.keep_btn = self._button("Accept All", "patternKeepAll", "Every orange outline is a stone", lambda: self._fix("keep all"))
        v.addWidget(self.keep_btn)
        self.counts = self._faint()
        v.addWidget(self.counts)
        v.addWidget(section_head("Apply to Character"))
        self.across = _spin("patternAcross", 1.0, 500.0, 14.0, "How far a usual stone is across on a body", " mm", 1)
        self.across.setPrefix("Stone Size ")
        self.across.valueChanged.connect(lambda x: self._say("across", x / 1000))
        self.gap = _spin("patternGap", 0.0, 100.0, 8.0, "How wide the seams between stones are, in hundredths of a stone", " %", 1)
        self.gap.setPrefix("Seam Width ")
        self.gap.valueChanged.connect(lambda x: self._say("gap", x / 100))
        v.addWidget(self.across)
        v.addWidget(self.gap)
        self.who = QComboBox()
        self.who.setAccessibleName("Person")
        self.who.setToolTip("Who the stones go on")
        self.who.activated.connect(lambda _i: self.reload())
        v.addWidget(self.who)
        self.grow_btn = self._button("Generate Strips", "patternGrow", "New stones like these over the person's arms and legs. The Person page's Stones tab has every area", self.grow)
        v.addWidget(self.grow_btn)
        self.copy_btn = self._button("Copy Onto the Face", "patternCopy", "The picture's own stones on the same places of the face. Pin the eyes, the nose and the chin first", self.copy)
        v.addWidget(self.copy_btn)
        self.pins_btn = self._button("Clear Pins", "patternPinsClear", "Forget the places of the face", self.clear_pins)
        v.addWidget(self.pins_btn)
        v.addStretch(1)
        box_up(v)
        return page

    # -- what is shown --------------------------------------------------------------------------------------------------------
    def reload(self) -> None:
        d, work = self.pattern, bool(self.busy or self._asked)
        names = P.names()
        self.picker.clear()
        for n, about in names.items():
            self.picker.addItem(n, n)
            self.picker.setItemData(self.picker.count() - 1, about, Qt.ItemDataRole.ToolTipRole)
        self.picker.setPlaceholderText("Not read yet")
        self.picker.setCurrentIndex(next((i for i, n in enumerate(names) if d and P.same(n, d["name"])), -1))
        held = self.who.currentData() or getattr(self.win, "selected", None)
        people = [c.name for c in self.win.engine.scene.characters if c.package]
        self.who.clear()
        for n in people:
            self.who.addItem(n, n)
        self.who.setCurrentIndex(people.index(held) if held in people else 0 if people else -1)
        self.models_btn.setVisible(not models.available())
        self.read_btn.setEnabled(bool(self.path) and not work and models.available())
        self.stop_btn.setEnabled(self.busy == "read")
        self.bar.setVisible(self.busy == "read")
        own = d is not None and bool(d.get("picture"))
        for k, b in self.tools.items():
            b.setEnabled(k == "look" or bool(self.path) and (k == "circle" or own) and not work)
        self.clear_btn.setEnabled(bool(self.area) and not work)
        self.keep_btn.setEnabled(own and not work and P.measures(d)["wants_a_look"] > 0)
        self.undo_btn.setEnabled(bool(self._before) and not work)
        self.redo_btn.setEnabled(bool(self._after) and not work)
        for s, k, times in ((self.across, "across", 1000), (self.gap, "gap", 100)):
            s.setEnabled(d is not None and not work)
            s.blockSignals(True)
            if d is not None:
                s.setValue(d[k] * times)
            s.blockSignals(False)
        self.grow_btn.setEnabled(d is not None and bool(people) and not work)
        self.copy_btn.setEnabled(own and bool(people) and len(self.pins) >= FEWEST_PINS and not work)
        self.pins_btn.setEnabled(bool(self.pins) and not work)
        self.who.setEnabled(bool(people))
        self.counts.setText(self._counted())
        self._draw_marks()
        self.prompt.setText(self._ask())

    def _counted(self) -> str:
        if self.pattern is None:
            return ""
        m = P.measures(self.pattern)
        guess = f" {m['wants_a_look']} in orange are guesses: keep, fix or remove them." if m["wants_a_look"] else ""
        return f"{m['stones']} stones.{guess}"

    def _ask(self) -> str:
        if self.busy == "read":
            return "Reading the stones…"
        if self.busy or self._asked:
            return "Working…"
        if not self.path and self.pattern is None:
            return "Open a picture that has the pattern, or drop one here."
        if self.path and not models.available():
            return "Reading stones needs the photo models: press Get Photo Models."
        if self.tool == "pin":
            left = [n for n in PINS if n not in self.pins]
            if not left:
                return "All places are pinned: press Copy Onto the Face."
            more = "" if len(self.pins) < FEWEST_PINS else " Or press Copy Onto the Face now."
            return f"Click the {left[0]}. Left and right are the face's own.{more}"
        if self.tool == "look" and self.pattern is None:
            return "Circle the part that has the pattern, then press Detect Stones."
        return next(t[2] for t in TOOLS if t[0] == self.tool) + "."

    def _draw_marks(self) -> None:
        s, rings = self.sheet, []
        for r in self.area:
            rings.append(("text.hi", _path([r]), False))
        if self.pattern is not None and self.pattern.get("picture"):
            sure, guess = [], []
            turn = 2 * np.pi * np.arange(len(self.pattern["stones"][0]["r"])) / len(self.pattern["stones"][0]["r"])
            way = np.stack([np.cos(turn), np.sin(turn)], 1)
            for x in self.pattern["stones"]:
                (guess if x.get("by") == "seams" else sure).append(np.asarray(x["at"]) + way * np.asarray(x["r"])[:, None])
            for token, them in (("axis.y", sure), ("state.cooking", guess)):
                if them:
                    rings.append((token, _path(them), False))
        s.rings = rings
        s.points = [(self.pins[n][0], self.pins[n][1], n) for n in PINS if n in self.pins] if self.tool == "pin" else []
        s.points_move = self.tool == "pin"
        s.drags = "" if self.busy else next(t[3] for t in TOOLS if t[0] == self.tool)
        s.update()

    def pick_tool(self, key: str) -> None:
        self.tool = key
        self.tools[key].setChecked(True)
        self.reload()

    # -- pictures and patterns ------------------------------------------------------------------------------------------------
    def open_picture(self, path: str = "") -> None:
        if self.busy:
            return
        if not path:
            path = QFileDialog.getOpenFileName(self, "Open a Picture", str(Path(self.path).parent) if self.path else "", PHOTOS)[0]
        if path and self._show_file(path):
            self.pattern, self.area, self.pins = None, [], {}
            self._before, self._after = [], []
            self.name_.setText(Path(path).stem[:40])
            self.said.setText("")
            self.pick_tool("circle")

    def _show_file(self, path: str) -> bool:
        try:
            rgb, _key, self._shrunk = T.picture(path)
        except ValueError as e:
            self.said.setText(str(e))
            return False
        self.path = path
        self.sheet.show_picture(rgb, (rgb.shape[1], rgb.shape[0]))
        return True

    def show_pattern(self, name: str | None) -> None:
        if self.busy or not name:
            return
        try:
            d = P.find(name)
        except (OSError, ValueError, KeyError) as e:
            self.said.setText(str(e))
            self.reload()
            return
        self.pattern, self.area, self.pins = d, [], {}
        self._before, self._after = [], []
        self.name_.setText(d["name"])
        self.said.setText(d.get("about", ""))
        if not d.get("picture") or not self._show_file(d["picture"]):
            self.path = ""
            self.sheet.show_picture(None, (0, 0), "This pattern has no picture here. It can still be grown on a person.")
        self.pick_tool("look")

    def whole(self) -> None:
        self.area = []
        self.reload()

    # -- work beside the app ------------------------------------------------------------------------------------------------
    def _beside(self, what: str, make, done) -> None:
        job, results = self.results.job("work"), self.results
        self.busy = what
        self.stop.clear()

        def run():
            got, why = None, ""
            try:
                got = make()
            except _Stopped:
                why = "Stopped."
            except Exception as e:  # noqa: BLE001 - any reason belongs in the window, not in a dead thread
                why = str(e) or type(e).__name__
            results.post(self._landed, got, why, done, kind="work", job=job)

        threading.Thread(target=run, name=f"pattern-{what}", daemon=True).start()
        self.reload()

    def _landed(self, got, why: str, done) -> None:
        self.busy = ""
        if why:
            self.said.setText(why[0].upper() + why[1:])
        else:
            done(got)
        self.reload()

    def read(self) -> None:
        name = self.name_.text().strip()
        if not self.path or self.busy:
            return
        try:
            P.slug(name)
            if any(P.same(n, name) and not (P.folder() / f"{P.slug(n)}.json").is_file() for n in P.names()):
                raise ValueError(f"{name} is a ready pattern: pick another name")
            if (P.folder() / f"{P.slug(name)}.json").is_file() and not (self.pattern and P.same(self.pattern["name"], name)):
                raise ValueError(f"There is a pattern named {name} already: pick another name, or open that one to read it again")
        except ValueError as e:
            self.said.setText(str(e))
            return
        path, area, size, across = self.path, [[[v / self._shrunk for v in p] for p in r] for r in self.area], self.about_px.value(), self.across.value() / 1000
        results, stop = self.results, self.stop

        def progress(done: float, what: str) -> None:
            if stop.is_set():
                raise _Stopped
            results.post(self._progress, done, what)

        self.bar.setValue(0)
        self.said.setText("")
        self._beside("read", lambda: T.read(path, name, area or None, size, across, progress), self._read)

    def _progress(self, done: float, what: str) -> None:
        if self.busy == "read":
            self.bar.setValue(round(100 * done))
            self.prompt.setText(f"{what}…")

    def _read(self, d: dict) -> None:
        self._keep(d)
        self.tool = "look"
        self.tools["look"].setChecked(True)

    def _keep(self, d: dict, step: bool = True) -> None:
        """This is the pattern now, in its file too."""
        try:
            P.save(d)
        except (OSError, ValueError) as e:
            self.said.setText(f"It can't be saved: {e}")
            return
        if step:
            if self.pattern is not None and self.pattern.get("picture"):
                self._before = [*self._before[1 - MOST_UNDO :], self.pattern]
            self._after = []
        self.pattern = d
        self.win.pattern_changed(d["name"])

    def undo(self) -> None:
        if self._before and not self.busy and self.pattern is not None:
            self._after.append(self.pattern)
            self._keep(self._before.pop(), False)
            self.reload()

    def redo(self) -> None:
        if self._after and not self.busy and self.pattern is not None:
            self._before.append(self.pattern)
            self._keep(self._after.pop(), False)
            self.reload()

    def _say(self, k: str, value: float) -> None:
        if self.pattern is not None and not self.busy and abs(self.pattern[k] - value) > 1e-9:
            self._keep({**self.pattern, k: value, **({"gap_by": "hand"} if k == "gap" else {})})
            self.reload()

    def _fix(self, do: str, **what) -> None:
        if self.pattern is None or self.busy:
            return
        d = self.pattern
        self.said.setText("")
        self._beside("fix", lambda: T.edited(d, do, **what), self._keep)

    # -- the mouse ----------------------------------------------------------------------------------------------------------
    def _click(self, x: float, y: float, _other: bool) -> None:
        if self.busy:
            return
        if self.tool in ("add", "remove", "keep"):
            self._fix(self.tool, at=[x, y])
        elif self.tool == "pin":
            left = [n for n in PINS if n not in self.pins]
            if left:
                self.pins[left[0]] = [x, y]
                self.reload()

    def _drag(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.tool == "join":
            self._fix("join", places=[[x0, y0], [x1, y1]])
        elif self.tool == "split":
            self._fix("split", start=[x0, y0], end=[x1, y1])

    def _loop(self, ring: list) -> None:
        if self.busy or len(ring) < 3:
            return
        if self.tool == "circle":
            self.area.append(ring)
            self.reload()
        elif self.tool == "draw":
            self._fix("draw", ring=ring)

    def _shown_pin(self, i: int) -> str | None:
        there = [n for n in PINS if n in self.pins]
        return there[i] if i < len(there) else None

    def _pin_moved(self, i: int, x: float, y: float) -> None:
        if n := self._shown_pin(i):
            self.pins[n] = [x, y]
            self.reload()

    def _pin_removed(self, i: int) -> None:
        if n := self._shown_pin(i):
            del self.pins[n]
            self.reload()

    def clear_pins(self) -> None:
        self.pins = {}
        self.reload()

    # -- on a person ----------------------------------------------------------------------------------------------------------
    def _send(self, said: str, **args) -> None:
        name = self.who.currentData()
        if name is None or self.pattern is None or self._asked or self.busy:
            return
        self._asked = "character_hide"
        self.said.setText(said.format(name=name))
        self.win.send("character_hide", name=name, pattern=self.pattern["name"], **args)
        self.reload()

    def grow(self) -> None:
        c = next((c for c in self.win.engine.scene.characters if c.name == self.who.currentData()), None)
        if c is not None:
            worn = c.hide.get("areas")
            self._send("Growing stones on {name}…", **({} if worn else {"areas": {a: {} for a in FIRST_AREAS}}))

    def copy(self) -> None:
        c = next((c for c in self.win.engine.scene.characters if c.name == self.who.currentData()), None)
        if c is not None:  # the rest of the head grows round them
            more = {a: {} for a in HEAD_AREAS if a not in c.hide.get("areas", {})}
            self._send("Copying the stones onto {name}'s face…", copies={"places": {k: list(v) for k, v in self.pins.items()}}, areas=more or None)

    @property
    def waits(self) -> bool:
        """Whether a command it sent isn't answered yet."""
        return bool(self._asked)

    def on_done(self, name: str, result) -> None:
        """A command finished that may have touched a person or a pattern."""
        if name == "character_hide" and self._asked:
            self._asked = ""
            self.said.setText(f"{result['name']} now has {result.get('stones', 0)} stones. The Person page's Stones tab changes each area.")
        self.reload()

    def on_failed(self, message: str) -> None:
        name, _, why = message.partition(":")
        if name == self._asked:
            self._asked = ""
            self.said.setText(why.strip() or name)
            self.reload()

    # -- the window -----------------------------------------------------------------------------------------------------------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.open_picture(urls[0])

    def closeEvent(self, e):
        self.stop.set()
        super().closeEvent(e)
        self.win.setFocus()
