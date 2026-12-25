# SPDX-License-Identifier: GPL-3.0-or-later
"""The sounds of a scene's timeline: music, recordings and effects laid at a frame, beside the lines characters say (docs/SOUND.md).

``Scene.sounds`` is a list of plain dicts: ``id``, ``file`` and what :data:`FIELDS` holds, defaults left out. The settings are those of
a sound strip in Blender: the file starts at ``start``, and the offsets leave out its beginning or end without moving the rest.
They play in the app and go into rendered videos; they never change a simulation."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .mixdown import RATE, lay, read, sides

# setting: (kind, default, least, most)
FIELDS: dict[str, tuple] = {
    "name": ("text", "", 0, 200),
    "start": ("number", 0.0, -1e6, 1e6),
    "offset_start": ("number", 0.0, 0.0, 1e6),
    "offset_end": ("number", 0.0, 0.0, 1e6),
    "volume": ("number", 1.0, 0.0, 100.0),
    "pan": ("number", 0.0, -1.0, 1.0),
    "mute": ("yes", False, 0, 1),
}
MOST = 1000  # sounds of one scene


def of(x: dict, key: str):
    return x.get(key, FIELDS[key][1])


def check(x: Any) -> dict:
    """A checked copy of a sound, without what says nothing. ValueError says what is wrong."""
    if not isinstance(x, dict) or not isinstance(x.get("id"), str) or not x["id"] or not isinstance(x.get("file"), str) or not x["file"].strip():
        raise ValueError(f"a sound has an id and a file, got {x!r}")
    out = {"id": x["id"], "file": x["file"]}
    for k, v in x.items():
        if k in out:
            continue
        if k not in FIELDS:
            raise ValueError(f"a sound has no setting {k!r}; it has {', '.join(FIELDS)}")
        kind, default, lo, hi = FIELDS[k]
        if kind == "text":
            if not isinstance(v, str) or len(v) > hi:
                raise ValueError(f"a sound's {k} is a text of at most {hi} letters")
        elif kind == "yes":
            if not isinstance(v, bool):
                raise ValueError(f"a sound's {k} is true or false; got {v!r}")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"a sound's {k} is a number from {lo:g} to {hi:g}; got {v!r}")
        else:
            v = float(v)
        if v != default:
            out[k] = v
    return out


def check_all(rows: Any) -> list[dict]:
    if not isinstance(rows, list) or len(rows) > MOST:
        raise ValueError(f"sounds is a list of at most {MOST}")
    out = [check(x) for x in rows]
    if len({x["id"] for x in out}) != len(out):
        raise ValueError("two sounds have the same id")
    return out


def path_of(file: str) -> Path:
    return Path(str(file).strip().strip('"')).expanduser()


def label(x: dict) -> str:
    return of(x, "name") or path_of(x["file"]).stem


def heard(x: dict, fps: float, get: Callable[[str], np.ndarray]) -> tuple[int, np.ndarray]:
    """(the sample of the timeline it starts at, its sound from there on) of one sound: cut by its offsets, panned, at its volume."""
    y = get(str(path_of(x["file"])))
    a = min(len(y), int(round(of(x, "offset_start") * RATE / fps)))
    b = max(a, len(y) - int(round(of(x, "offset_end") * RATE / fps)))
    at = int(round(of(x, "start") * RATE / fps)) + a
    return at, sides(y[a:b], of(x, "pan")) * np.float32(of(x, "volume"))


def lay_all(total: np.ndarray, sounds: list[dict], frame: float, fps: float, get: Callable[[str], np.ndarray] = read) -> np.ndarray:
    """``total`` (samples from ``frame`` on) with every sound that isn't muted on it."""
    first = int(round(frame * RATE / fps))
    for x in sounds:
        if not of(x, "mute"):
            at, y = heard(x, fps, get)
            lay(total, y, at - first)
    return total


def lines(scene) -> list[dict]:
    """The lines characters say, as sounds: {"id" (character/line), "file", "start" (scene frames), "volume", "mute", "text"}."""
    out, fps = [], float(scene.settings.fps)
    for c in getattr(scene, "characters", ()):
        muted = {ly["name"] for ly in c.layers if ly.get("mute")}
        for x in c.speech:
            out.append({"id": f"{c.name}/{x['name']}", "file": str(x["sound"]), "start": float(x["start"]) * fps / float(c.fps),
                        "volume": float(x.get("volume", 1.0)), "mute": x["name"] in muted, "text": str(x.get("text") or "")})  # fmt: skip
    return out
