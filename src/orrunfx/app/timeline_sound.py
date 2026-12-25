# SPDX-License-Identifier: GPL-3.0-or-later
"""The timeline's sound: the lines characters say and the scene's own sounds, played with the picture, in short pieces while
scrubbing, and drawn as waves under the frame ruler (docs/SOUND.md).

Files are read and mixed on a thread; the window only gets the finished track. While it plays, :meth:`TimelineSound.frame_now` says
which frame belongs to what is heard, which Sync to Audio and Frame Dropping follow."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPoint
from PySide6.QtWidgets import QFileDialog, QMenu

from ..audio import strips as ST
from ..audio.mixdown import CLICK, RATE, lay, read
from ..scene.object_props import PropDef
from .clean_panel import SettingsDialog
from .story_player import WAVE
from .ui_results import UiResults

PIECE = 1024  # samples sent at a time: how soon a stop is heard
SCRUB = 0.1  # seconds heard at a frame while scrubbing, or one frame when that is longer
IDLE = 3.0  # seconds without sound after which the speakers are given back
SOUND_FILES = "Sounds (*.wav *.mp3 *.ogg *.flac *.m4a *.aac *.aiff *.opus *.mp4 *.mov *.mkv *.webm)"


def speakers():
    """The computer's own output as a context manager with ``write(channels by samples, rate)``; None without one."""
    from pedalboard.io import AudioStream

    name = AudioStream.default_output_device_name
    return AudioStream(output_device_name=name, sample_rate=RATE) if name else None


class Speaker:
    """Plays one thing at a time on a thread that keeps the speakers open between pieces. Without speakers nothing is heard and
    nothing else changes."""

    def __init__(self, opens: Callable = speakers):
        self.opens = opens
        self.wake = threading.Condition()
        self.what: tuple[np.ndarray, float, float | None] | None = None  # (samples, second it goes on from, when that was asked for)
        self.turn = 0
        self.over = False
        self.thread: threading.Thread | None = None

    def play(self, x: np.ndarray, at: float = 0.0, began: float | None = None) -> None:
        """``x`` from second ``at``. With ``began`` (time.perf_counter) it catches up on what opening the speakers took."""
        with self.wake:
            self.what, self.turn = (x, at, began), self.turn + 1
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="timeline-sound", daemon=True)
                self.thread.start()
            self.wake.notify()

    def stop(self) -> None:
        with self.wake:
            self.what, self.turn = None, self.turn + 1
            self.wake.notify()

    def close(self) -> None:
        with self.wake:
            self.over, self.turn = True, self.turn + 1
            self.wake.notify()
        if self.thread is not None:
            self.thread.join(2.0)

    def _run(self) -> None:
        while True:
            with self.wake:
                while self.what is None and not self.over:
                    self.wake.wait()
                if self.over:
                    return
            try:
                out = self.opens()
                if out is None:
                    raise OSError("no speakers")
                with out:
                    self._write(out)
            except Exception:  # noqa: BLE001 - no speakers, or another program has them: the picture plays alone
                with self.wake:
                    self.what = None

    def _write(self, out) -> None:
        """Until nothing was asked for in a while."""
        while True:
            with self.wake:
                if self.what is None and not self.over:
                    self.wake.wait(IDLE)
                if self.what is None or self.over:
                    return
                (x, at, began), turn, self.what = self.what, self.turn, None
            k = max(0, int(round((at + (time.perf_counter() - began if began is not None else 0.0)) * RATE)))
            while k < len(x) and turn == self.turn:
                out.write(np.ascontiguousarray(x[k : k + PIECE].T, np.float32), RATE)
                k += PIECE


def mixed_of(sounds: list[dict], fps: float, get: Callable[[str], np.ndarray]) -> tuple[np.ndarray, list[dict], list[str]]:
    """(the track from frame 0, a row for each sound: its frames and wave, what could not be read)."""
    rows, parts, bad = [], [], []
    n = RATE // WAVE
    for x in sounds:
        try:
            at, y = ST.heard(x, fps, get)
        except (OSError, ValueError) as e:
            bad.append(str(e))
            at, y = int(round(x.get("start", 0.0) * RATE / fps)), np.zeros((0, 2), np.float32)
        loud = np.abs(y).max(1) if len(y) else np.zeros(0, np.float32)
        rows.append({"id": x["id"], "label": x.get("text") or ST.label(x), "line": "text" in x, "mute": bool(x.get("mute")), "from": at / RATE * fps,
                     "to": (at + len(y)) / RATE * fps, "wave": np.pad(loud, (0, -len(loud) % n)).reshape(-1, n).max(1)})  # fmt: skip
        if not x.get("mute"):
            parts.append((at, y))
    total = np.zeros((max((at + len(y) for at, y in parts), default=0), 2), np.float32)
    for at, y in parts:
        lay(total, y, at)
    peak = float(np.abs(total).max(initial=0.0))
    return (total / np.float32(peak) if peak > 1.0 else total), rows, bad


class TimelineSound(QObject):
    """What the window plays. ``on_rows(rows)`` when the timeline's sounds changed, ``on_trouble(text)`` for a file that can't be read."""

    def __init__(self, win, on_rows: Callable[[list[dict]], None], on_trouble: Callable[[str], None], speaker: Speaker | None = None):
        super().__init__(win)
        self.win, self.on_rows, self.on_trouble = win, on_rows, on_trouble
        self.results = UiResults(self, "timeline-sound")
        self.speaker = speaker or Speaker()
        self.mixed: np.ndarray = np.zeros((0, 2), np.float32)
        self.rows: list[dict] = []
        self.on, self.scrubbing = True, True
        self.fps = 24.0
        self.seen = ""
        self.loading = False
        self.files: dict[str, tuple[float, np.ndarray]] = {}  # decoded: path -> (when it was written, samples)
        self.start: tuple[float, float] | None = None  # (frame, moment) playing began

    # -- the track -------------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """Mix again when what is heard changed."""
        scene = self.win.engine.scene
        sounds, fps = [*ST.lines(scene), *(dict(x) for x in scene.sounds)], float(scene.settings.fps)
        now = json.dumps([sounds, fps, [self._written(x["file"]) for x in sounds]])
        if now == self.seen:
            return
        self.seen = now
        job = self.results.job("mix")
        if not sounds:
            self.files = {}
            self._ready(np.zeros((0, 2), np.float32), [], [], fps, {})
            return
        self.loading = True
        files = dict(self.files)

        def work() -> None:
            kept: dict[str, tuple[float, np.ndarray]] = {}

            def get(path: str) -> np.ndarray:
                if path not in kept:
                    when = self._written(path)
                    was = files.get(path)
                    kept[path] = was if was is not None and was[0] == when else (when, read(path))
                return kept[path][1]

            try:
                got = mixed_of(sounds, fps, get)
            except Exception as e:  # noqa: BLE001 - said in the window; the timeline goes on without sound
                got = np.zeros((0, 2), np.float32), [], [str(e) or type(e).__name__]
            self.results.post(self._ready, *got, fps, kept, job=job, kind="mix")

        threading.Thread(target=work, name="timeline-mix", daemon=True).start()

    @staticmethod
    def _written(path: str) -> float:
        try:
            return Path(ST.path_of(path)).stat().st_mtime
        except OSError:
            return 0.0

    def _ready(self, mixed: np.ndarray, rows: list[dict], bad: list[str], fps: float, files: dict) -> None:
        self.mixed, self.rows, self.fps, self.files, self.loading = mixed, rows, fps, files, False
        self.on_rows(rows)
        for why in dict.fromkeys(bad):
            self.on_trouble(why)
        if self.start is not None:  # changed while it plays: go on with the new one
            self.play(self.frame_now())

    # -- playing -----------------------------------------------------------------------------------------------------------
    @property
    def audible(self) -> bool:
        return self.on and len(self.mixed) > 0

    def play(self, frame: float) -> None:
        """From this frame on. The clock runs without sound too."""
        self.fps = float(self.win.engine.scene.settings.fps) or 24.0
        now = time.perf_counter()
        self.start = (float(frame), now)
        if self.audible:
            self.speaker.play(self.mixed, frame / self.fps, now)
        else:  # its last sound was taken off or muted while it played
            self.speaker.stop()

    def stop(self) -> None:
        if self.start is not None:
            self.start = None
            self.speaker.stop()

    def frame_now(self) -> float:
        """The frame that belongs to what is heard now."""
        if self.start is None:
            return float(self.win.slider.value())
        frame, moment = self.start
        return frame + (time.perf_counter() - moment) * self.fps

    def piece(self, frame: float) -> np.ndarray:
        """What is heard of a frame while scrubbing, with soft ends."""
        a = int(round(frame / self.fps * RATE))
        x = np.array(self.mixed[a : a + int(max(SCRUB, 1.0 / self.fps) * RATE)], np.float32)
        k = min(4 * CLICK, len(x) // 2)
        if k:
            ramp = (np.arange(k, dtype=np.float32) / k)[:, None]
            x[:k] *= ramp
            x[-k:] *= ramp[::-1]
        return x

    def scrub(self, frame: float) -> None:
        if self.start is None and self.audible and self.scrubbing:
            x = self.piece(frame)
            if x.any():
                self.speaker.play(x)

    def close(self) -> None:
        self.results.close()
        self.start = None
        self.speaker.close()

    # -- what the timeline asks for -------------------------------------------------------------------------------------------
    def add(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self.win, "Add Sound", "", SOUND_FILES)
        for f in files:
            self.win._sound_edit("add_sound", file=f, frame=float(self.win.slider.value()))

    def move(self, id_: str, by: float) -> None:
        x = self._own(id_)
        if x is not None and by:
            self.win._sound_edit("set_sound", sound=id_, values={"start": ST.of(x, "start") + by})

    def _own(self, id_: str) -> dict | None:
        return next((x for x in self.win.engine.scene.sounds if x["id"] == id_), None)

    def menu(self, id_: str, at: QPoint | None = None) -> QMenu:
        """Right-click on a sound of the timeline."""
        m = QMenu(self.win)
        x = self._own(id_)
        if x is None:  # a character's line
            who, _, line = id_.partition("/")
            m.addSection(f"{who} says")
            m.addAction("Remove Line", lambda: self.win._graph_edit("character_stop_saying", name=who, line=line))
        else:
            m.addSection(ST.label(x))
            m.addAction("Sound Settings…", lambda: self.settings(id_))
            a = m.addAction("Mute", lambda: self.win._sound_edit("set_sound", sound=id_, values={"mute": not ST.of(x, "mute")}))
            a.setCheckable(True)
            a.setChecked(ST.of(x, "mute"))
            here = float(self.win.slider.value())
            m.addAction("Move Start to the Playhead", lambda: self.move(id_, here - ST.of(x, "start") - ST.of(x, "offset_start")))
            m.addAction("Remove Sound", lambda: self.win._sound_edit("remove_sound", sound=id_))
        if at is not None:
            m.popup(at)
        return m

    def settings(self, id_: str):
        x = self._own(id_)
        if x is None:
            return None
        rows = []
        for key, word, tip, step in (
            ("name", "Name", "What the timeline calls it", 0.0),
            ("start", "Start", "The frame its file starts at", 1.0),
            ("offset_start", "Strip Offset Start", "Frames left out at its beginning; the rest stays where it is", 1.0),
            ("offset_end", "Strip Offset End", "Frames left out at its end", 1.0),
            ("volume", "Volume", "1 is as recorded", 0.1),
            ("pan", "Pan", "-1 left, 1 right", 0.1),
        ):
            kind, default, lo, hi = ST.FIELDS[key]
            p = PropDef(key, word, "OBJECT", "Sound", "text" if kind == "text" else "float", default, "none", help=tip, lo=lo, hi=hi, step=step, most=200)
            rows.append((p, ST.of(x, key)))
        dlg = SettingsDialog(self.win, "Sound Settings", ST.path_of(x["file"]).name, rows,
                             lambda values: self.win._sound_edit("set_sound", sound=id_, values=values))  # fmt: skip
        dlg.open()
        return dlg


__all__ = ["Speaker", "TimelineSound", "mixed_of"]
