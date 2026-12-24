# SPDX-License-Identifier: GPL-3.0-or-later
"""The threads behind the Story window (story_panel.py): one draws frames and card pictures, one plays the sound."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage

from ..story import model as M
from .ui_results import UiResults

CARD_HIGH = 96  # px, a card's picture on the strip
WAVE = 50  # loudest moments a second of a sound's drawn wave


def image_of(picture: np.ndarray) -> QImage:
    a = np.ascontiguousarray((np.clip(picture, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def loud(file: str) -> np.ndarray:
    """The loudest sample of each fiftieth of a second."""
    from ..audio import mixdown as X

    x = np.abs(X.read(file)).max(1)
    n = X.RATE // WAVE
    return np.pad(x, (0, -len(x) % n)).reshape(-1, n).max(1)


class Painter:
    """Draws the newest frame asked for, and between frames the pictures of the cards. Results come through ``results``:
    ``on_frame(i, image, whether its shots are rendered)``, ``on_card(id, image or None)``,
    ``on_wave(id, how loud its file is, WAVE times a second)`` and ``on_trouble(text)``, all on the window's thread."""

    def __init__(self, results: UiResults, on_frame, on_card, on_wave, on_trouble):
        self.results, self.on_frame, self.on_card, self.on_wave, self.on_trouble = results, on_frame, on_card, on_wave, on_trouble
        self.wake = threading.Condition()
        self.story: tuple[int, M.Story, Path | None] | None = None  # (which version, the story, its file)
        self.want: tuple[int, int] | None = None  # (frame, how high)
        self.fresh = False  # rendered frames may have changed: draw every card again
        self.over = False
        self.idle = True  # nothing left to draw (tests wait for it)
        self.thread: threading.Thread | None = None

    def show(self, version: int, story: M.Story, path: Path | None, fresh: bool = False) -> None:
        self._ask(story=(version, story, path), fresh=fresh)

    def frame(self, i: int, high: int) -> None:
        self._ask(want=(i, high))

    def _ask(self, story=None, want=None, fresh: bool = False) -> None:
        with self.wake:
            self.story = story or self.story
            self.want = want or self.want
            self.fresh |= fresh
            self.idle = False
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="story-painter", daemon=True)
                self.thread.start()
            self.wake.notify()

    def close(self) -> None:
        with self.wake:
            self.over = True
            self.wake.notify()
        if self.thread is not None:
            self.thread.join(5.0)

    def _run(self) -> None:
        from ..story import shots as S
        from ..story.compose import Composer

        version, story, path, found = -1, None, None, None
        composers: dict[int, Composer] = {}  # by height
        drawn: dict[str, str] = {}  # what each card's picture was drawn from
        cards: list[M.Slot] = []
        sounds: list[dict] = []
        waves: dict[str, np.ndarray] = {}  # by file
        waved: dict[str, str] = {}  # which file each sound was drawn from

        def composer(high: int) -> Composer:
            if high not in composers:
                assert story is not None
                composers[high] = Composer(story, path.parent if path else None, found, high, blank=True)
            return composers[high]

        def there(s: M.Slot, j: int) -> bool:
            """Whether that picture of the card is rendered, or needs no rendering."""
            return s.card["kind"] != "scene" or (found is not None and story is not None and found.file(s.card, M.picked(s, j, story.fps)[0]).is_file())

        while True:
            with self.wake:
                while not (self.over or self.want or self.fresh or cards or sounds or (self.story and self.story[0] != version)):
                    self.idle = True
                    self.wake.wait()
                if self.over:
                    break
                new = self.story if self.story and (self.fresh or self.story[0] != version) else None
                want, self.want = self.want, None
                if self.fresh:
                    drawn.clear()
                    waved.clear()
                    waves.clear()
                self.fresh = False
            try:
                if new is not None:
                    for c in composers.values():
                        c.close()
                    composers.clear()
                    cards = []
                    version, story, path = new
                    found = S.Found(story, path) if path else None
                    cards = [s for s in M.layout(story).slots if drawn.get(s.card["id"]) != json.dumps(s.card, sort_keys=True)]
                    sounds = [x for x in story.sounds if waved.get(x["id"]) != str(M.full_path(x["file"], path.parent if path else None))]
                if story is None:
                    continue
                if want is not None:
                    c = composer(want[1])
                    if c.frames:
                        i = min(max(want[0], 0), c.frames - 1)
                        self.results.post(self.on_frame, i, image_of(c.frame(i)), all(there(s, i - s.at) for s in c.lay.showing(i)))
                elif cards:
                    s = cards.pop(0)
                    drawn[s.card["id"]] = json.dumps(s.card, sort_keys=True)
                    img = image_of(composer(CARD_HIGH).card(s, s.n // 2)) if there(s, s.n // 2) else None
                    self.results.post(self.on_card, s.card["id"], img)
                elif sounds:
                    x = sounds.pop(0)
                    file = waved[x["id"]] = str(M.full_path(x["file"], path.parent if path else None))
                    if file not in waves:
                        waves[file] = loud(file)
                    self.results.post(self.on_wave, x["id"], waves[file])
            except Exception as e:  # noqa: BLE001 - a broken file is said in the window; the thread goes on with the next ask
                self.results.post(self.on_trouble, str(e) or type(e).__name__)
        for c in composers.values():
            c.close()


class Sound:
    """The story's sound through the computer's speakers, from a moment on. Without speakers the picture plays alone."""

    PIECE = 2400  # samples sent at a time: how soon a stop is heard

    def __init__(self):
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None

    def play(self, mixed: np.ndarray, at: float) -> None:
        self.stop()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(mixed, at, self.stopped, time.perf_counter()), name="story-sound", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()

    def _run(self, mixed, at: float, stopped: threading.Event, began: float) -> None:
        from ..audio.mixdown import RATE

        try:
            from pedalboard.io import AudioStream

            name = AudioStream.default_output_device_name
            if not name:
                return
            with AudioStream(output_device_name=name, sample_rate=RATE) as out:
                k = int((at + time.perf_counter() - began) * RATE)  # opening the speakers took a moment: the picture went on
                while k < len(mixed) and not stopped.is_set():
                    out.write(np.ascontiguousarray(mixed[k : k + self.PIECE].T, np.float32), RATE)
                    k += self.PIECE
        except Exception:  # noqa: BLE001 - no speakers, or taken by another program: play the picture alone
            return
