# SPDX-License-Identifier: GPL-3.0-or-later
"""What a story sounds like: the lines and sounds of its cards, music and effects, mixed to one stereo track (audio/mixdown.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..audio import mixdown as X
from . import model as M
from . import shots


def _over_time(item: dict, name: str, n: int):
    """A setting for each of ``n`` samples: one number, unless it has keys."""
    keys = item.get("keys", {}).get(name)
    if not keys or n == 0:
        return np.float32(M.full(item)[name])
    t = np.arange(0, n + X.RATE // 100, X.RATE // 100)
    return np.interp(np.arange(n), t, M.value(keys, t / X.RATE)).astype(np.float32)


def _dressed(x: np.ndarray, item: dict, s: dict) -> np.ndarray:
    """The sound with an item's own settings, fades included."""
    x = X.shaped(x, *(float(s[k]) for k in ("pitch", "bass", "middle", "treble", "echo", "echo_seconds")))
    x = X.sides(x, _over_time(item, "pan", len(x)), bool(s["mono"]))
    g = X.ramp(len(x), float(s["sound_fade_in"]), float(s["sound_fade_out"])) * _over_time(item, "volume", len(x))
    return x * g[:, None]


def _closed(x: np.ndarray, start: bool, end: bool) -> np.ndarray:
    """The ends that cut through a sound close softly."""
    if len(x) < 4 * X.CLICK or not (start or end):
        return x
    x = np.array(x, np.float32)
    k = (np.arange(X.CLICK, dtype=np.float32) / X.CLICK)[:, None]
    if start:
        x[: X.CLICK] *= k
    if end:
        x[-X.CLICK :] *= k[::-1]
    return x


def of_scene(scene, first: int, last: int, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(what is said, the shot's own sound file) in the scene's frames ``first`` to ``last``. The sound file starts with frame 0."""
    from ..audio.strips import lay_all
    from ..core import render_options as RO

    n = X.samples(seconds)
    said, under = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
    for file, at, volume in shots.lines(scene, range(first, last + 1)):
        X.lay(said, X.read(file) * np.float32(volume), int(round(at * X.RATE)))
    lay_all(under, scene.sounds, first, float(scene.settings.fps), X.read)
    if file := str(RO.of(scene.render)["video_sound"]).strip().strip('"'):
        X.lay(under, X.read(file, first / float(scene.settings.fps), seconds), 0)
    return said, under


def of_card(slot: M.Slot, lay: M.Layout, base, scenes: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(speech, everything else) of a card as long as the card, None when it makes no sound."""
    card, s = slot.card, M.full(slot.card)
    if card["kind"] not in ("scene", "video") or s["silent"] or not card.get("facts", {}).get("sound"):
        return None
    path, k = M.full_path(card["file"], base), slot.clock
    if card["kind"] == "scene":
        if path not in scenes:
            scenes[path] = shots.read_scene(path)
        parts = list(of_scene(scenes[path], int(s["first"]), int(s["last"]), k.length))
        cut = s["first"] > 0, True
    else:
        parts = [np.zeros((0, 2), np.float32), X.read(path, float(s["from"]), k.length)]
        cut = s["from"] > 0.0, bool(s["to"])
    n = X.samples(slot.n / lay.fps)
    out = []
    for x in parts:
        if not x.any():
            out.append(np.zeros((n, 2), np.float32))
            continue
        x = _closed(x, *cut)
        if k.reverse:
            x = X._long(x, X.samples(k.length))[::-1]
        if k.points:
            points = [(k.hold_start + p, min(max(v, 0.0), k.length)) for p, v in k.points]
            if s["keep_pitch"] and not (k.smooth and len(points) > 2):
                y = X.through(x, points, n)
            else:
                y = X.along(x, replace(k, reverse=False).source, n, bool(s["keep_pitch"]))
        else:
            y = np.zeros((n, 2), np.float32)
            X.lay(y, X.faster(x, k.speed, bool(s["keep_pitch"])), X.samples(k.hold_start))
        out.append(_dressed(y, card, s))
    return out[0], out[1]


def of_sound(item: dict, at: float, base, end: float) -> np.ndarray:
    """A sound laid on the story ``at`` a second of it that ends at ``end``."""
    s = M.full(item)
    path, speed = M.full_path(item["file"], base), float(s["speed"])
    most = float(s["seconds"]) or max(end - at, 0.0)
    x = X.read(path, float(s["from"]), None if s["repeat"] else most * speed + 0.1)
    x = X.faster(x, speed, bool(s["keep_pitch"]))
    n = X.samples(most) if s["repeat"] or s["seconds"] else min(len(x), X.samples(most))
    if s["repeat"] and 0 < len(x) < n:
        x = np.tile(x, (-(-n // len(x)), 1))
    return _dressed(_closed(x[:n], s["from"] > 0.0, len(x) > n), item, s)


def mix(story: M.Story, lay: M.Layout | None = None, base: Path | str | None = None) -> np.ndarray:
    """(n, 2) at 48 kHz, exactly as long as the pictures."""
    lay = lay or M.layout(story)
    n = X.samples(lay.seconds)
    speech, other, gives = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32), []
    scenes: dict = {}
    try:
        for i, slot in enumerate(lay.slots):
            got = of_card(slot, lay, base, scenes)
            if got is None:
                continue
            m = len(got[0])
            g = np.ones(m, np.float32)
            after = lay.slots[i + 1].over if i + 1 < len(lay.slots) else 0
            if a := min(X.samples(slot.over / lay.fps), m):  # sounds cross while pictures do, equally loud all through
                g[:a] *= np.sin(0.5 * np.pi * np.arange(a) / a)
            if b := min(X.samples(after / lay.fps), m):
                g[m - b :] *= np.cos(0.5 * np.pi * np.arange(b) / b)
            for total, x in zip((speech, other), got, strict=True):
                X.lay(total, x * g[:, None], int(round(slot.at / lay.fps * X.RATE)))
        for t in story.sounds:
            at = M.starts(t, lay)
            if at is None or at >= lay.seconds:
                continue
            x, s = of_sound(t, at, base, lay.seconds), M.full(t)
            if s["gives_way"] > 0.0 and not s["speech"]:
                gives.append((x, int(round(at * X.RATE)), float(s["gives_way"])))
            else:
                X.lay(speech if s["speech"] else other, x, int(round(at * X.RATE)))
    except X.SoundError as e:
        raise M.StoryError(str(e)) from None
    if gives:
        heard = X.speaking(speech)
        for x, at, db in gives:
            track = np.zeros_like(other)
            X.lay(track, x, at)
            other += track * (10.0 ** (-db * heard / 20.0))[:, None].astype(np.float32)
    return X.finished((speech + other) * np.float32(story.setting("volume")), float(story.setting("loudness")))


def silent(story: M.Story, lay: M.Layout) -> bool:
    """Whether nothing in the story makes a sound."""
    cards = any(s.card.get("facts", {}).get("sound") and not M.full(s.card).get("silent") for s in lay.slots)
    return not cards and not any(M.starts(t, lay) is not None for t in story.sounds)
