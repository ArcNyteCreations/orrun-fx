# SPDX-License-Identifier: GPL-3.0-or-later
"""One frame of a story as a picture: the cards on show, how one leads into the next, the texts and the subtitles. The export, the
preview and the tests all read it here."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from . import draw as D
from . import model as M
from . import options as O
from . import sources, words

KEPT = 12  # pictures held at once


def frame_size(story: M.Story, height: int = 0) -> tuple[int, int]:
    """(width, height) of the video, or of a draft ``height`` pixels high; even, as video has to be."""
    w, h = story.size
    if height and height < h:
        w, h = max(2, round(w * height / h)), height
    return max(2, w - w % 2), max(2, h - h % 2)


class Composer:
    """Draws the frames of ``story``. ``shots`` (shots.py) knows the kept frames of its scenes; ``height`` makes a smaller picture;
    ``blank`` shows a grey picture where a scene's frame is not rendered yet, in place of a StoryError."""

    def __init__(self, story: M.Story, base=None, shots=None, height: int = 0, blank: bool = False):
        self.story, self.base, self.shots, self.blank = story, base, shots, blank
        self.lay = M.layout(story)
        self.w, self.h = frame_size(story, height)
        self.shrink = self.h / story.size[1]
        self.look = {**O.defaults(O.SUBTITLE), **story.subtitle_look}
        self.said = M.subtitles(story, self.lay) if story.setting("subtitles_shown") else []
        self.texts = []
        for t in story.texts:
            a = M.starts(t, self.lay)
            if a is None:
                continue
            b = a + float(M.full(t)["seconds"])
            if t.get("card"):  # a card's text comes and goes with it
                slot = self.lay.slot(t["card"])
                assert slot is not None
                lo, hi = slot.at / self.lay.fps, (slot.at + slot.n) / self.lay.fps
                a, b = max(a, lo), min(b, hi)
            if b > a:
                self.texts.append((t, a, b))
        self._kept: OrderedDict = OrderedDict()
        self._videos: dict[str, sources.Video] = {}

    def close(self) -> None:
        for v in self._videos.values():
            v.close()
        self._videos.clear()

    def __enter__(self) -> Composer:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def frames(self) -> int:
        return self.lay.frames

    # -- where pictures come from -----------------------------------------------------------------------------------
    def _once(self, key, make):
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key]
        got = self._kept[key] = make()
        while len(self._kept) > KEPT:
            self._kept.popitem(last=False)
        return got

    def _font(self, s: dict) -> dict:
        return {**s, "font": M.font_of(s["font"], self.base)}

    def _source(self, slot: M.Slot, k: int) -> np.ndarray:
        """The card's picture number ``k`` (model.picked), as its file has it."""
        card = slot.card
        kind = card["kind"]
        path = M.full_path(card["file"], self.base)
        if kind == "scene":
            if self.shots is None:
                raise M.StoryError(f"{card['id']}: a scene's frames need rendering first")
            file = self.shots.file(card, k)
            if not file.is_file():
                if self.blank:
                    return np.full((9, 16, 3), 0.18, np.float32)
                raise M.StoryError(f"{card['id']}: frame {k} of {path.name} is not rendered yet")
            return self._once(str(file), lambda: sources.read_picture(file))
        if kind == "video":
            v = self._videos.get(str(path))
            if v is None:
                v = self._videos[str(path)] = sources.Video(path)
            return v.at(float(M.full(card)["from"]) + (k + 0.25) / M.source_fps(card))  # (files round their times)
        if kind == "sequence":
            path = sources.numbered(path, k)
        return self._once(str(path), lambda: sources.read_picture(path))

    def _picture(self, slot: M.Slot, j: int) -> tuple[np.ndarray, float]:
        """(the picture a card shows at its own frame ``j``, how wide its pixels are)."""
        card = slot.card
        if card["kind"] == "picture":
            return self._source(slot, 0), 1.0
        a, b, mix = M.picked(slot, j, self.lay.fps)
        img = self._source(slot, a)
        if mix > 0.0 and b != a:
            img = D.mixed(img, self._source(slot, b), mix)
        v = self._videos.get(str(M.full_path(card["file"], self.base))) if card["kind"] == "video" else None
        return img, v.pixel if v is not None else 1.0

    def _scale(self, slot: M.Slot, j: int) -> float:
        """How large one of its pixels shows: a scene is rendered at the size it shows, files have their own."""
        if slot.card["kind"] != "scene" or self.shots is None:
            return self.shrink
        return self.shots.scale(slot.card, M.picked(slot, j, self.lay.fps)[0], self.h)

    # -- a card -----------------------------------------------------------------------------------------------------
    def _background(self, s: dict) -> np.ndarray:
        top = np.array(O.rgb(s["background"]), np.float32)
        low = np.array(O.rgb(s["background_low"]), np.float32) if s.get("background_low") else top
        y = ((np.arange(self.h, dtype=np.float32) + 0.5) / self.h)[:, None, None]
        return np.broadcast_to(top + (low - top) * y, (self.h, self.w, 3)).astype(np.float32)

    def card(self, slot: M.Slot, j: int) -> np.ndarray:
        """The card alone at its own frame ``j``, with its fades."""
        fps = self.lay.fps
        t = j / fps
        s = M.at(slot.card, t)
        if slot.card["kind"] == "title":
            img = self._background(s)
            patch, solid = words.shown(self._font(s), t, slot.n / fps, self.w, self.h)
            img = words.onto(img, patch, solid)
        else:
            src, pixel = self._picture(slot, j)
            img, cover = D.place(src, self.w, self.h, s, pixel, self._scale(slot, j))
            img = D.colour(img, s)
            if s["opacity"] < 1.0:
                cover = np.float32(s["opacity"]) if cover is None else cover * np.float32(s["opacity"])
            if cover is not None:
                img = D.over(self._background(s), img, cover)
        fade = 1.0
        if s["fade_in"] > 0.0:
            fade = min(fade, t / s["fade_in"])
        if s["fade_out"] > 0.0:
            fade = min(fade, (slot.n - 1 - j) / fps / s["fade_out"])
        if fade < 1.0:
            img = D.over(np.array(O.rgb(s["fade_colour"]), np.float32), img, fade)
        return img

    # -- the frame --------------------------------------------------------------------------------------------------
    def frame(self, i: int) -> np.ndarray:
        """Frame ``i`` of the video: (h, w, 3) from 0 to 1."""
        if not 0 <= i < self.lay.frames:
            raise M.StoryError(f"the story's frames are 0 to {self.lay.frames - 1}, not {i}")
        now = self.lay.showing(i)
        img = self.card(now[-1], i - now[-1].at)
        if len(now) == 2:
            before, after = now
            img = D.change(self.card(before, i - before.at), img, (i - after.at + 1) / (after.over + 1), M.full(after.card))
        t = i / self.lay.fps + 1e-6
        for x, a, b in self.texts:
            if a <= t < b:
                patch, solid = words.shown(self._font(M.at(x, t - a)), t - a, b - a, self.w, self.h)
                img = words.onto(img, patch, solid)
        rows = [r for r in self.said if r[0] <= t < r[1]]
        if rows:
            a, b = min(r[0] for r in rows), max(r[1] for r in rows)
            patch, solid = words.shown(self._font({**self.look, "text": "\n".join(r[2] for r in rows)[:words.MOST]}), t - a, b - a, self.w, self.h)
            img = words.onto(img, patch, solid)
        return img
