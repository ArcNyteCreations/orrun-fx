# SPDX-License-Identifier: GPL-3.0-or-later
"""Render > Story: shots, titles, subtitles and sound put together into one video (docs/STORY.md).

A window of its own: the film above, its settings beside it, the strip of cards below (story_strip.py). It changes the engine's story
(story/edit.py), the same one the story commands change, so an AI's script and the window work on one thing. Making the film runs in a
process of its own (``--story``), so the app stays free and a stopped film goes on where it was."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QRectF, QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)  # fmt: skip

from ..core.render_options import Option, n
from ..story import model as M
from ..story import options as O
from ..story import sources
from ..story.edit import Editor
from . import icons
from .option_form import OptionForm
from .story_player import Painter, Sound
from .story_strip import MARGIN, Strip, clock_text
from .theme import TOKENS
from .ui_results import UiResults
from .widgets import icon_button

SUBTITLE_ITEM = {
    "start": Option("Time", n("Starts at", "s", -O.LONG, O.LONG, (0.0, 60.0), 0.1, 3, "Of the card it stays with, or of the story"), 0.0),
    "seconds": Option("Time", n("Shows for", "s", 0.001, O.LONG, (0.1, 20.0), 0.1, 3), 2.0),
}  # fmt: skip
PREVIEW, PLAYING = 540, 360  # px, how high the frame is drawn
STORIES = f"Stories (*{M.ENDING})"


def _files(endings) -> str:
    return " ".join(f"*{x}" for x in endings)


def worker_command(args: list[str]) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--story", *args]
    return [sys.executable, "-m", "orrunfx.app", "--story", *args]


class Screen(QWidget):
    """The film's frame, as large as there is room."""

    def __init__(self):
        super().__init__()
        self.setObjectName("storyScreen")
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image: QImage | None = None
        self.hint = ""

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(TOKENS["bg.app"]))
        if self.image is not None:
            k = min(self.width() / self.image.width(), self.height() / self.image.height())
            w, h = self.image.width() * k, self.image.height() * k
            p.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.image)
        if self.hint:
            p.setPen(QColor(TOKENS["text.dim"]))
            p.drawText(self.rect().adjusted(24, 24, -24, -24), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.hint)
        p.end()


class StoryWindow(QWidget):
    def __init__(self, win):
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setObjectName("storyWindow")
        self.setAcceptDrops(True)
        self.resize(1280, 800)
        self.at = 0.0  # seconds, the playhead
        self.selected = ""
        self.seen: tuple = ()  # the story as last shown: (which editor, how many changes)
        self.version = 0
        self.lay = M.layout(M.Story())
        self.now = M.Story()
        self.playing: tuple[float, float] | None = None  # (clock, playhead) when it began
        self.mixed: tuple[int, object] | None = None  # (which version, its sound)
        self.job: QProcess | None = None
        self.stop_file: Path | None = None
        self.film: Path | None = None
        self.results = UiResults(self, "story-results")
        self.painter = Painter(self.results, self._framed, self._pictured, self._waved, self.say_trouble)
        self.sound = Sound()
        self._build()
        self._keys()
        self.watch = QTimer(self)  # commands (an AI's script) change the story too
        self.watch.setInterval(250)
        self.watch.timeout.connect(self.refresh)
        self.tick = QTimer(self)
        self.tick.setInterval(15)
        self.tick.timeout.connect(self._ticked)
        self.typed = QTimer(self)  # a pause in typing is one step
        self.typed.setSingleShot(True)
        self.typed.setInterval(1200)
        self.typed.timeout.connect(self._write)
        self.refresh()

    # -- the story --------------------------------------------------------------------------------------------------
    @property
    def editor(self) -> Editor:
        e = self.win.engine
        if e.story is None:
            e.story = Editor()
        return e.story

    def do(self, fn, *a, **kw):
        """One change of the story: shows it, saves it when it has a file; says why when it is refused. None then."""
        try:
            got = fn(*a, **kw)
        except (M.StoryError, ValueError, OSError) as e:
            self.say_trouble(str(e))
            self.refresh(again=True)
            return None
        self.say("")
        self.refresh()
        return True if got is None else got

    def refresh(self, again: bool = False, fresh: bool = False) -> None:
        """Shows the story as it is now."""
        e = self.editor
        if e.path is not None and e.unsaved and e.changes:
            try:
                e.save()
            except M.StoryError as err:
                self.say_trouble(str(err))
        seen = (id(e), e.changes, e.path)
        if seen == self.seen and not again and not fresh:
            return
        if self.seen and self.seen[0] != id(e):  # another story altogether
            self.selected, self.at, self.film, fresh = "", 0.0, None, True
            self.strip.pictures.clear()
            self.strip.waves.clear()
        self.seen = seen
        self.version += 1
        self.now = e.copy()
        self.lay = M.layout(self.now)
        self.stop()
        ids = {x["id"] for w in ("cards", "texts", "sounds", "subtitles") for x in getattr(self.now, w)}
        if self.selected not in ids:
            self.selected = ""
        self.strip.load(self.now, self.lay)
        self.strip.selected = self.selected
        self.painter.show(self.version, self.now, e.path, fresh)
        self._settings()
        self.setWindowTitle(f"{e.path.stem if e.path else 'New story'} – Story – Orrun FX")
        empty = not self.now.cards
        self.view.hint = "" if not empty else "Put your shots here.\n\nAdd Shot takes saved scenes, videos and pictures. You can drop files on this window too."
        if empty:
            self.view.image = None
        self.view.update()
        for b in (self.story_play_btn, self.draft_btn, self.film_btn, self.shots_btn, self.slider):
            b.setEnabled(not empty)
        self.story_undo_btn.setEnabled(bool(e.done))
        self.story_redo_btn.setEnabled(bool(e.undone))
        with QSignalBlocker(self.slider):
            self.slider.setMaximum(max(self.lay.frames - 1, 0))
        self._chosen()
        self.go(self.at)

    def item(self) -> tuple[str, dict] | None:
        return self.now.find(self.selected) if self.selected else None

    # -- building ---------------------------------------------------------------------------------------------------
    def _build(self) -> None:
        from PySide6.QtWidgets import QSlider

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(4)
        lay.addLayout(top)

        def b(icon, tip, slot, text="", bar=top):
            if text:
                w = QPushButton(icons.icon(icon), text)
                w.setToolTip(tip)
                w.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space plays
                w.clicked.connect(lambda _=False: slot())
            else:
                w = icon_button(icon, tip, lambda _=False: slot())
            bar.addWidget(w)
            return w

        b("file_new", "New Story", self.new)
        b("file_folder", "Open Story  (Ctrl+O)", self.open)
        b("export", "Save Story As  (Ctrl+Shift+S): it saves itself from then on", self.save_as)
        top.addSpacing(12)
        b("add", "Add saved scenes, videos and pictures as cards", self.add_files, "Add Shot")
        self.scene_btn = b("scene", "Add the scene that is open in Orrun FX, as it was last saved", self.add_open_scene, "Add This Scene")
        b("window", "Add a card with words on a plain background", self.add_title, "Title")
        b("text", "Write over the picture, from the playhead on", self.add_text, "Text")
        b("console", "Write what is said, from the playhead on", self.add_subtitle, "Subtitle")
        b("import", "Read subtitles from an .srt or .vtt file", self.read_subtitles)
        b("ff", "Add music or a sound, from the playhead on", self.add_sound, "Sound")
        top.addSpacing(12)
        self.story_undo_btn = b("loop_back", "Undo  (Ctrl+Z)", self.undo)
        self.story_redo_btn = b("loop_forwards", "Redo  (Ctrl+Y)", self.redo)
        top.addStretch(1)
        self.shots_btn = b("render_still", "Render one small picture of every scene, so that the cards show their shots", lambda: self.make("--stills"), "Card Pictures")
        self.draft_btn = b("render_animation", "Make a small, quick film to judge the timing", lambda: self.make("--draft"), "Draft")
        self.film_btn = b("render_animation", "Render what is missing and make the film: one video with sound", lambda: self.make(), "Make Film")

        self.split = QSplitter(Qt.Orientation.Vertical)
        lay.addWidget(self.split, 1)
        upper = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(upper)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(4)
        self.view = Screen()
        ll.addWidget(self.view, 1)
        play = QHBoxLayout()
        play.setSpacing(8)
        ll.addLayout(play)
        self.story_play_btn = b("play", "Play or Pause  (Space)", self.toggle, bar=play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Playhead")
        self.slider.valueChanged.connect(lambda i: self.scrub(i / self.lay.fps))
        play.addWidget(self.slider, 1)
        self.time = QLabel()
        play.addWidget(self.time)
        upper.addWidget(left)

        side = QWidget()
        side.setMinimumWidth(320)
        self.side = QVBoxLayout(side)
        self.side.setContentsMargins(4, 0, 0, 0)
        self.side.setSpacing(4)
        self.title = QLabel()
        self.title.setObjectName("h2")
        self.side.addWidget(self.title)
        self.form_box = QWidget()
        self.form_lay = QVBoxLayout(self.form_box)
        self.form_lay.setContentsMargins(0, 0, 0, 0)
        self.form_lay.setSpacing(4)
        self.side.addWidget(self.form_box, 1)
        self.form: OptionForm | None = None
        self.name: QLineEdit | None = None
        self.words: QPlainTextEdit | None = None
        self.stay: QComboBox | None = None
        self.moves: QLineEdit | None = None
        self.moves_of: QComboBox | None = None
        self.shown: tuple = ()
        self.looks = False  # the form shows how subtitles look
        upper.addWidget(side)
        upper.setStretchFactor(0, 3)
        upper.setStretchFactor(1, 1)
        upper.setSizes([900, 380])

        lower = QWidget()
        lw = QVBoxLayout(lower)
        lw.setContentsMargins(0, 0, 0, 0)
        lw.setSpacing(4)
        tools = QHBoxLayout()
        tools.setSpacing(4)
        lw.addLayout(tools)
        self.on_item = [
            b("split_horizontal", "Split the selected card at the playhead  (S)", self.cut, "Split", tools),
            b("add", "Copy  (Ctrl+D)", self.copy, "Copy", tools),
            b("file_refresh", "Another file for this card or sound, its settings kept", self.exchange, "Exchange File", tools),
            b("trash", "Remove  (Delete)", self.remove, "Remove", tools),
        ]  # fmt: skip
        tools.addStretch(1)
        b("options", "Settings of the whole story: size, sound, file, subtitles", lambda: self.pick(""), "Story Settings", tools)
        b("zoom_all", "See the whole story  (Home)", self.fit, bar=tools)
        self.strip = Strip()
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setWidget(self.strip)
        lw.addWidget(self.area, 1)
        self.split.addWidget(lower)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([500, 260])
        s = self.strip
        s.picked.connect(self.pick)
        s.scrubbed.connect(self.scrub)
        s.moved_card.connect(lambda id, at: self.do(self.editor.move, id, at))
        s.moved_item.connect(self.move_item)
        s.trimmed.connect(lambda id, side, by: self.do(self.editor.trim, id, side, by))
        s.zoomed.connect(self.zoom)
        s.opened.connect(self.show_item)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        lay.addLayout(foot)
        self.said = QLabel()
        self.said.setWordWrap(True)
        foot.addWidget(self.said, 1)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(240)
        self.bar.hide()
        foot.addWidget(self.bar)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Stop; finished frames are kept")
        self.stop_btn.clicked.connect(lambda: self.stop_job())
        self.stop_btn.hide()
        foot.addWidget(self.stop_btn)
        self.open_btn = QPushButton("Open Film")
        self.open_btn.clicked.connect(lambda: self.film and QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.film))))
        self.open_btn.hide()
        foot.addWidget(self.open_btn)

    def _keys(self) -> None:
        for key, slot in (("Space", self.toggle), ("Delete", self.remove), ("Backspace", self.remove), ("S", self.cut), ("Ctrl+D", self.copy), ("Ctrl+Z", self.undo),
                          ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+O", self.open), ("Ctrl+S", self.save), ("Ctrl+Shift+S", self.save_as),
                          ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)), ("Home", self.fit), ("Esc", lambda: self.pick(""))):  # fmt: skip
            QShortcut(QKeySequence(key), self).activated.connect(slot)

    # -- saying things ----------------------------------------------------------------------------------------------
    def say(self, text: str, trouble: bool = False) -> None:
        self.said.setStyleSheet(f"color: {TOKENS['state.error']};" if trouble else "")
        self.said.setText(text)

    def say_trouble(self, text: str) -> None:
        self.say(text, True)

    # -- settings of what is selected -------------------------------------------------------------------------------
    def _settings(self) -> None:
        """The form for the selected thing; kept, with its tab, while it shows the same kind of thing."""
        got = self.item()
        if got is None:
            shown, name = ("look" if self.looks else "story",), "Subtitles" if self.looks else "Story"
            if self.looks:
                tables = [("look", O.SUBTITLE, {**O.defaults(O.SUBTITLE), **self.now.subtitle_look})]
            else:
                tables = [("story", O.STORY, {k: self.now.setting(k) for k in O.STORY})]
        else:
            what, x = got
            shown = (what, x["id"], x.get("kind", ""))
            name = {"cards": {"scene": "Shot", "video": "Video", "picture": "Picture", "sequence": "Pictures", "title": "Title"}.get(x.get("kind", ""), "Card"),
                    "texts": "Text", "sounds": "Sound", "subtitles": "Subtitle"}[what]  # fmt: skip
            if what == "subtitles":
                tables = [("item", SUBTITLE_ITEM, x)]
            else:
                tables = [("item", {k: o for k, o in M.table_of(x).items() if k != "text"}, M.full(x))]
        self.title.setText(name)
        if shown == self.shown and self.form is not None:
            self.form.load(tables[0][2])
            self._load_rest(got)
            return
        self.typed.stop()
        self.shown = shown
        while self.form_lay.count():
            taken = self.form_lay.takeAt(0)
            if taken is not None and (w := taken.widget()) is not None:
                w.hide()
                w.deleteLater()
        self.name = self.words = self.stay = self.moves = self.moves_of = None
        if got is not None:
            what, x = got
            if "name" in x:
                self.name = QLineEdit()
                self.name.setPlaceholderText("Name")
                self.name.setAccessibleName("Name")
                self.name.editingFinished.connect(self._renamed)
                self.form_lay.addWidget(self.name)
            if what in ("texts", "subtitles") or x.get("kind") == "title":
                self.words = QPlainTextEdit()
                self.words.setAccessibleName("Words")
                self.words.setPlaceholderText("Write here")
                self.words.setFixedHeight(72)
                self.words.textChanged.connect(self.typed.start)
                self.form_lay.addWidget(self.words)
            if what != "cards":
                self.stay = QComboBox()
                self.stay.setToolTip("It moves along with that card, or keeps its moment of the story")
                self.stay.setAccessibleName("Stays with")
                self.stay.activated.connect(self._stays)
                self.form_lay.addWidget(self.stay)
        _, table, values = tables[0]
        self.form = OptionForm(table, values, self._changed_look if shown == ("look",) else self._changed, "storyForm")
        self.form_lay.addWidget(self.form, 1)
        movable = [k for k in table if k in O.MOVES] if got is not None and got[0] != "subtitles" else []
        if movable:
            row = QHBoxLayout()
            row.setSpacing(4)
            box = QWidget()
            box.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            self.moves_of = QComboBox()
            self.moves_of.setAccessibleName("Setting that changes over time")
            for k in movable:
                self.moves_of.addItem(table[k].spec.label, k)
            self.moves_of.currentIndexChanged.connect(lambda _i: self._load_moves())
            self.moves = QLineEdit()
            self.moves.setPlaceholderText("Over time: 0:1 2.5:3")
            self.moves.setToolTip("Seconds of the card and the value then: 0:1 2.5:1.3 goes from 1 to 1.3 in two and a half seconds. Empty: it stays.")
            self.moves.editingFinished.connect(self._moved)
            row.addWidget(self.moves_of, 1)
            row.addWidget(self.moves, 2)
            self.form_lay.addWidget(box)
        if got is None:
            look = QPushButton("How Subtitles Look")
            look.setCheckable(True)
            look.setChecked(self.looks)
            look.toggled.connect(self._look)
            self.form_lay.addWidget(look)
        self._load_rest(got)

    def _load_rest(self, got) -> None:
        if got is None:
            return
        _, x = got
        if self.name is not None and self.name.text() != x["name"]:
            self.name.setText(x["name"])
        text = x["text"] if got[0] == "subtitles" else M.full(x).get("text", "")
        if self.words is not None and self.words.toPlainText() != text and not self.typed.isActive():
            with QSignalBlocker(self.words):
                self.words.setPlainText(text)
        if self.stay is not None:
            self.stay.clear()
            self.stay.addItem("Stays at its moment of the story", "")
            for c in self.now.cards:
                self.stay.addItem(f"Stays with {c.get('name') or c['id']}", c["id"])
            self.stay.setCurrentIndex(max(self.stay.findData(x.get("card", "")), 0))
        if self.moves is not None:
            self._load_moves()

    def _load_moves(self) -> None:
        got = self.item()
        if got is not None and self.moves is not None and self.moves_of is not None:
            self.moves.setText(got[1].get("keys", {}).get(self.moves_of.currentData(), ""))

    def _look(self, on: bool) -> None:
        """The story's own settings, or how all its subtitles look."""
        self.looks = on
        self._settings()

    def _changed_look(self, key: str, value) -> None:
        self.do(self.editor.subtitle_look, **{key: value})

    def _changed(self, key: str, value) -> None:
        if self.selected:
            self.do(self.editor.change, self.selected, {key: value})
        else:
            self.do(self.editor.settings, **{key: value})

    def _renamed(self) -> None:
        got = self.item()
        if got is not None and self.name is not None and self.name.text() != got[1]["name"]:
            self.do(self.editor.change, self.selected, name=self.name.text())

    def _write(self) -> None:
        """What was typed becomes part of the story."""
        self.typed.stop()
        got = self.item()
        if got is None or self.words is None:
            return
        text = self.words.toPlainText()
        if text != (got[1]["text"] if got[0] == "subtitles" else M.full(got[1]).get("text", "")):
            self.do(self.editor.change, self.selected, {"text": text})

    def _moved(self) -> None:
        got = self.item()
        if got is None or self.moves is None or self.moves_of is None:
            return
        key, text = self.moves_of.currentData(), self.moves.text().strip()
        if text != got[1].get("keys", {}).get(key, ""):
            self.do(self.editor.change, self.selected, keys={key: text})

    def _stays(self, _i: int) -> None:
        """On another card, at the same moment of the film."""
        got = self.item()
        if got is None or self.stay is None:
            return
        x, card = got[1], self.stay.currentData()
        was, slot = M.starts(x, self.lay), self.lay.slot(card) if card else None
        begin = slot.at / self.lay.fps if slot is not None else 0.0
        start = {} if was is None else {"start": round(was - begin, 6)}
        self.do(self.editor.change, self.selected, start, card=card)

    # -- selecting and moving about ---------------------------------------------------------------------------------
    def flush(self) -> None:
        if self.typed.isActive():
            self._write()

    def pick(self, id: str) -> None:
        self.flush()
        self.selected = self.strip.selected = id
        self.looks = False
        self.strip.update()
        self._settings()
        self._chosen()
        box = next((b for b in self.strip.boxes if b.id == id and b.off < 0), None)
        if box is not None and not self.playing and not box.a <= self.at < box.b:
            self.go((box.a + box.b) / 2)  # see what you picked

    def _chosen(self) -> None:
        got = self.item()
        what = got[0] if got else ""
        for b, ok in zip(self.on_item, (what == "cards", bool(what), bool(got and got[1].get("file")), bool(what)), strict=True):
            b.setEnabled(ok)

    def show_item(self, id: str) -> None:
        box = next((b for b in self.strip.boxes if b.id == id), None)
        if box is not None:
            self.go(box.a)
        if self.words is not None:
            self.words.setFocus()
            self.words.selectAll()

    def scrub(self, t: float) -> None:
        self.stop()
        self.go(t)

    def step(self, frames: int) -> None:
        self.scrub((round(self.at * self.lay.fps) + frames) / self.lay.fps)

    def go(self, t: float) -> None:
        fps = self.lay.fps
        i = min(max(int(t * fps + 1e-6), 0), max(self.lay.frames - 1, 0))
        self.at = i / fps if self.playing is None else t
        self.strip.at = self.at
        self.strip.update()
        with QSignalBlocker(self.slider):
            self.slider.setValue(i)
        self.time.setText(f"{clock_text(i / fps)} / {clock_text(self.lay.seconds)}")
        if self.lay.frames:
            self.painter.frame(i, PLAYING if self.playing else PREVIEW)

    def zoom(self, times: float, x: float) -> None:
        bar = self.area.horizontalScrollBar()
        t, at = self.strip.t_of(x), x - bar.value()
        self.strip.set_scale(self.strip.scale * times)
        self.strip.resize(self.strip.minimumSize().expandedTo(self.area.viewport().size()))
        bar.setMaximum(max(self.strip.width() - self.area.viewport().width(), 0))
        bar.setValue(int(self.strip.x_of(t) - at))

    def fit(self) -> None:
        if self.lay.seconds:
            self.strip.set_scale((self.area.viewport().width() - 2 * MARGIN - 84) / self.lay.seconds)

    def _framed(self, i: int, image: QImage, rendered: bool) -> None:
        if self.now.cards:
            self.view.hint = "" if rendered else "This shot is not rendered yet. Card Pictures, Draft and Make Film render it."
            self.view.image = image
            self.view.update()

    def _pictured(self, id: str, image: QImage | None) -> None:
        self.strip.pictures[id] = image
        self.strip.update()

    def _waved(self, id: str, wave) -> None:
        self.strip.waves[id] = wave
        self.strip.update()

    # -- playing ----------------------------------------------------------------------------------------------------
    def toggle(self) -> None:
        if self.playing is not None:
            self.stop()
        elif self.lay.frames:
            self.flush()
            if self.at >= (self.lay.frames - 1.5) / self.lay.fps:
                self.at = 0.0
            if self.mixed is not None and self.mixed[0] == self.version:
                self._play(self.mixed[1])
                return
            self.say("Getting the sound ready…")
            story, base, version, job = self.now, self.editor.base, self.version, self.results.job("mix")

            def work():
                from ..story import sound

                try:
                    mixed = sound.mix(story, None, base)
                except Exception as e:  # noqa: BLE001 - said in the window; the picture plays alone
                    self.results.post(self.say_trouble, str(e), kind="mix", job=job)
                    mixed = None
                self.results.post(self._ready, version, mixed, kind="mix", job=job)

            threading.Thread(target=work, name="story-mix", daemon=True).start()

    def _ready(self, version: int, mixed) -> None:
        if version == self.version:
            if mixed is not None:
                self.mixed = (version, mixed)
                self.say("")
            self._play(mixed)

    def _play(self, mixed) -> None:
        self.playing = (time.perf_counter(), self.at)
        if mixed is not None and self.isVisible():
            self.sound.play(mixed, self.at)
        self.tick.start()
        self._play_look()

    def _play_look(self) -> None:
        self.story_play_btn.setIcon(icons.icon("pause" if self.playing else "play"))

    def stop(self) -> None:
        self.results.job("mix")  # one still being mixed must not start by itself
        if self.playing is None:
            return
        self.playing = None
        self.tick.stop()
        self.sound.stop()
        self._play_look()
        self.go(self.at)

    def _ticked(self) -> None:
        if self.playing is None:
            return
        t = self.playing[1] + time.perf_counter() - self.playing[0]
        if t >= self.lay.seconds:
            self.at = self.lay.seconds
            self.stop()
        elif int(t * self.lay.fps) != int(self.at * self.lay.fps):
            self.go(t)

    # -- files ------------------------------------------------------------------------------------------------------
    def _home(self) -> str:
        e = self.editor
        return str(e.base or (Path(self.win.scene_path).parent if self.win.scene_path else Path.home()))

    def may_leave(self) -> bool:
        """Asks about a story that has no file yet. True: go on."""
        self.flush()
        e = self.editor
        if e.path is not None and e.unsaved:  # a script changed it while the window was closed
            return bool(self.do(e.save)) or self.ask() == "discard"
        if not e.unsaved or not (e.story.cards or e.story.sounds or e.story.texts or e.story.subtitles):
            return True
        choice = self.ask()
        return choice == "discard" or (choice == "save" and self.save_as())

    def ask(self) -> str:
        box = QMessageBox(QMessageBox.Icon.Question, "Save Story", "Save this story?" if self.editor.path else "Save this story? It has no file yet.", parent=self)
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton("Don't Save", QMessageBox.ButtonRole.DestructiveRole)
        box.setEscapeButton(box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole))
        box.exec()
        return "save" if box.clickedButton() is save else "discard" if box.clickedButton() is drop else "cancel"

    def new(self) -> None:
        if self.may_leave():
            self.win.engine.story = Editor()
            self.refresh()

    def open(self, path: str = "") -> bool:
        if not self.may_leave():
            return False
        path = path or QFileDialog.getOpenFileName(self, "Open Story", self._home(), STORIES)[0]
        if not path:
            return False
        try:
            self.win.engine.story = Editor.open(path)
        except M.StoryError as e:
            self.say_trouble(str(e))
            return False
        self.say("")
        self.refresh()
        self.fit()
        return True

    def save(self) -> bool:
        self.flush()
        return self.save_as() if self.editor.path is None else bool(self.do(self.editor.save))

    def save_as(self, path: str = "") -> bool:
        self.flush()
        path = path or QFileDialog.getSaveFileName(self, "Save Story As", str(Path(self._home()) / f"story{M.ENDING}"), STORIES)[0]
        return bool(path and self.do(self.editor.save, path))

    def undo(self) -> None:
        self.flush()
        if self.editor.done:
            self.do(self.editor.undo)

    def redo(self) -> None:
        if self.editor.undone:
            self.do(self.editor.redo)

    # -- adding and changing ----------------------------------------------------------------------------------------
    def _next(self) -> int:
        """New cards go after the selected one, else to the end."""
        ids = [c["id"] for c in self.now.cards]
        return ids.index(self.selected) + 1 if self.selected in ids else -1

    def add_files(self, files: list[str] | None = None, at: int | None = None, when: float | None = None) -> None:
        self.flush()
        if files is None:
            kinds = f"Shots ({_files((*sources.SCENES, *sources.VIDEOS, *sources.PICTURES))})"
            files = QFileDialog.getOpenFileNames(self, "Add Shots", self._home(), kinds)[0]
        at = self._next() if at is None else at
        first, last = not self.now.cards, ""
        for f in files:
            if Path(f).suffix.lower() in sources.SOUNDS:
                got = self.do(self.editor.add_sound, f, settings={"start": round(self.at if when is None else when, 3)})
            else:
                got = self.do(self.editor.add, f, at)
                at += at >= 0 and got is not None
            if got is None:
                return
            last = str(got)
        if last:
            self.pick(last)
        if first:
            self.fit()

    def add_open_scene(self) -> None:
        if not self.win.scene_path:
            self.say_trouble("Save the open scene first: a card is a saved scene.")
            return
        self.add_files([str(self.win.scene_path)])

    def add_title(self) -> None:
        self.flush()
        first = not self.now.cards
        if id := self.do(self.editor.add, "", self._next(), "", {"text": "Title"}):
            self._picked_words(id)
        if first:
            self.fit()

    def _picked_words(self, id) -> None:
        self.pick(str(id))
        self.show_item(str(id))

    def _under(self) -> tuple[str, float]:
        """(the card at the playhead, where in it)"""
        now = self.lay.showing(round(self.at * self.lay.fps))
        return (now[-1].card["id"], round(self.at - now[-1].at / self.lay.fps, 3)) if now else ("", round(self.at, 3))

    def add_text(self) -> None:
        self.flush()
        card, start = self._under()
        if id := self.do(self.editor.add_text, "Text", card, {"start": start}):
            self._picked_words(id)

    def add_subtitle(self) -> None:
        self.flush()
        card, start = self._under()
        if id := self.do(self.editor.add_subtitle, "What is said", start, 2.0, card):
            self._picked_words(id)

    def read_subtitles(self) -> None:
        self.flush()
        if path := QFileDialog.getOpenFileName(self, "Read Subtitles", self._home(), "Subtitles (*.srt *.vtt)")[0]:
            self.do(self.editor.read_subtitles, path)

    def add_sound(self) -> None:
        if files := QFileDialog.getOpenFileNames(self, "Add Sound", self._home(), f"Sounds ({_files(sources.SOUNDS)})")[0]:
            self.add_files(files)

    def exchange(self) -> None:
        got = self.item()
        if got is None or not got[1].get("file"):
            return
        kinds = {"scene": sources.SCENES, "video": sources.VIDEOS, "picture": sources.PICTURES, "sequence": sources.PICTURES}.get(got[1].get("kind", ""), sources.SOUNDS)
        if path := QFileDialog.getOpenFileName(self, "Exchange File", self._home(), f"Files ({_files(kinds)})")[0]:
            self.do(self.editor.exchange, self.selected, path)

    def move_item(self, id: str, by: float) -> None:
        what, x = self.now.find(id)
        start = x["start"] if what == "subtitles" else M.full(x)["start"]
        self.do(self.editor.change, id, {"start": round(start + by, 3)})

    def cut(self) -> None:
        self.flush()
        got = self.item()
        slot = self.lay.slot(self.selected) if got and got[0] == "cards" else None
        if slot is None:
            now = self.lay.showing(round(self.at * self.lay.fps))
            slot = now[-1] if now else None
        if slot is not None and (new := self.do(self.editor.split, slot.card["id"], round(self.at - slot.at / self.lay.fps, 6))):
            self.pick(str(new))

    def copy(self) -> None:
        self.flush()
        if self.selected and (new := self.do(self.editor.duplicate, self.selected)):
            self.pick(str(new))

    def remove(self) -> None:
        if self.selected:
            self.typed.stop()
            self.do(self.editor.remove, self.selected)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        p = self.strip.mapFrom(self, e.position().toPoint())
        on = p.y() >= 0
        e.acceptProposedAction()
        stories = [f for f in files if f.lower().endswith(M.ENDING)]
        if stories:
            self.open(stories[0])
        elif files:
            self.add_files(files, self.strip.place_at(p.x()) if on else -1, self.strip.t_of(p.x()) if on else None)

    # -- the film ---------------------------------------------------------------------------------------------------
    def make(self, how: str = "") -> None:
        """The film (a draft with ``--draft``, only card pictures with ``--stills``), in a process of its own."""
        if self.job is not None or not self.save():
            return
        from ..render.orrun import worker_env

        path = self.editor.path
        assert path is not None
        self.how = how
        self.stop_file = Path(tempfile.mkdtemp(prefix="orrun-story-")) / "stop"
        cmd = worker_command([str(path), *([how] if how else []), "--stop-file", str(self.stop_file)])
        env = QProcessEnvironment()
        try:
            own = worker_env()
        except ImportError:  # no renderer here: a film of videos and pictures needs none
            own = dict(os.environ)
        for k, v in own.items():
            env.insert(k, v)
        self.job = QProcess(self)
        self.job.setProcessEnvironment(env)
        self.job.readyReadStandardError.connect(self._heard)
        self.job.finished.connect(lambda _code, _status: self._done())
        self.job.errorOccurred.connect(lambda err: self._done() if err == QProcess.ProcessError.FailedToStart else None)
        self.job.start(cmd[0], cmd[1:])
        self.bar.setRange(0, 0)
        self.bar.show()
        self.stop_btn.setEnabled(True)
        self.stop_btn.show()
        self.open_btn.hide()
        self._making()
        self.say({"--stills": "Rendering a picture for every card…", "--draft": "Making a draft…"}.get(how, "Making the film…"))

    def _making(self) -> None:
        for b in (self.draft_btn, self.film_btn, self.shots_btn):
            b.setEnabled(self.job is None and bool(self.now.cards))

    def _heard(self) -> None:
        if self.job is None:
            return
        for line in bytes(self.job.readAllStandardError().data()).decode("utf-8", "replace").splitlines():
            head, _, text = line.partition("] ")
            done, _, total = head[1:].partition("/")
            if line.startswith("[") and done.isdigit() and total.isdigit():
                self.bar.setRange(0, int(total))
                self.bar.setValue(int(done))
                self.say(text)

    def _done(self) -> None:
        job, self.job = self.job, None
        if job is None:
            return
        lines = bytes(job.readAllStandardOutput().data()).decode("utf-8", "replace").strip()
        try:
            got = json.loads(lines)
        except ValueError:
            got = {"ok": False, "error": "the film's process ended before it was done"}
        job.deleteLater()
        self.bar.hide()
        self.stop_btn.hide()
        self._making()
        if got.get("ok"):
            if out := got.get("output"):
                self.film = Path(str(out))
                self.open_btn.setVisible(self.film.is_file())
                self.say(f"{'The draft' if self.how else 'The film'} is ready: {out}")
            else:
                self.say("Every card has its picture.")
        elif self.stop_file is not None and self.stop_file.exists():
            self.say("Stopped. Finished frames are kept; it goes on from them next time.")
        else:
            self.say_trouble(str(got.get("error", "the film was not made")))
        if self.stop_file is not None:
            self.stop_file.unlink(missing_ok=True)
            self.stop_file.parent.rmdir()
            self.stop_file = None
        self.refresh(fresh=True)
        self.learn()

    def stop_job(self) -> None:
        if self.job is not None and self.stop_file is not None:
            self.stop_file.touch()
            self.stop_btn.setEnabled(False)
            self.say("Stopping after this frame…")

    def learn(self) -> None:
        """Scenes and files may have changed: how long and large they are, and what is said in them, is read again."""
        e, story, job = self.editor, self.editor.copy(), self.results.job("facts")
        if not story.cards and not story.sounds:
            return
        base = e.base

        def work():
            from ..story.export import refresh

            try:
                ids = refresh(story, base)
            except Exception as err:  # noqa: BLE001 - said in the window
                self.results.post(self.say_trouble, str(err), kind="facts", job=job)
                return
            found = {}
            for id in ids:
                x = story.find(id)[1]
                found[id] = (x["file"], x["facts"])
            if found:
                self.results.post(self._learned, e, found, kind="facts", job=job)

        threading.Thread(target=work, name="story-facts", daemon=True).start()

    def _learned(self, e: Editor, found: dict) -> None:
        e.learn(found)
        self.refresh(fresh=True)

    # -- the window -------------------------------------------------------------------------------------------------
    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh(fresh=True)
        self.learn()
        self.watch.start()
        QTimer.singleShot(0, self, self.fit)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.flush()
        self.stop()
        self.watch.stop()

    def shutdown(self) -> None:
        """The app closes: nothing may land here any more. A film being made stops; its finished frames are there next time."""
        self.flush()
        self.stop()
        self.watch.stop()
        self.results.close()
        self.painter.close()
        if self.job is not None:
            job, self.job = self.job, None
            if self.stop_file is not None:
                self.stop_file.touch()
            if not job.waitForFinished(3000):
                job.kill()
                job.waitForFinished(2000)


__all__ = ["StoryWindow", "worker_command"]
