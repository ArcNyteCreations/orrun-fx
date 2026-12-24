# SPDX-License-Identifier: GPL-3.0-or-later
"""The lines characters say, as the sound of a rendered video (docs/plans/talking-character.md)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RATE = 48_000


def lines_of(scene, frames) -> list[tuple[str, float, float]]:
    """(sound file, seconds after the video starts, volume) of every line heard in a video of the scene ``frames``. A
    line whose face layer is muted is silent; one that began before the video is heard from its middle on."""
    at = np.asarray(list(frames), float)
    if not len(at):
        return []
    fps = float(scene.settings.fps)
    out = []
    for c in getattr(scene, "characters", ()):
        muted = {ly["name"] for ly in c.layers if ly.get("mute")}
        for x in c.speech:
            f = float(x["start"]) * fps / float(c.fps)
            if x["name"] in muted or f > at[-1] + 1:
                continue
            # the picture that shows the line's first frame (a video may leave frames out)
            i = np.interp(f, at, np.arange(len(at))) if f >= at[0] else f - at[0]
            out.append((str(x["sound"]), float(i) / fps, float(x.get("volume", 1.0))))
    return out


def mix(lines, seconds: float, out: Path, under: str = "") -> Path:
    """The ``lines`` (``lines_of``) as one stereo WAV ``seconds`` long at ``out``, over the sound file ``under`` if given. Quietened
    as a whole if it would clip."""
    from .. import wav

    n = max(1, int(round(seconds * RATE)))
    total = np.zeros((n, 2))
    for path, start, volume in [*lines, *([(under, 0.0, 1.0)] if under.strip() else [])]:
        x, rate = wav.read(Path(str(path).strip().strip('"')).expanduser())
        x = _to_rate(np.asarray(x, float), rate)
        i = int(round(start * RATE))
        a, b = max(i, 0), min(i + len(x), n)
        if b > a:
            total[a:b] += volume * x[a - i:b - i]
    peak = np.abs(total).max()
    return wav.write(out, total / peak if peak > 1.0 else total, RATE, 24)


def _to_rate(x: np.ndarray, rate: int) -> np.ndarray:
    from ..foley.render import _resample

    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    return _resample(x.T, rate, RATE).T
