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


def sounds_of(scene, frames) -> list[tuple]:
    """Everything heard in a video of the scene ``frames``: the lines (``lines_of``) and the timeline's own sounds, each of those
    (sound file, the second it is first heard at, volume, {"cut_start", "cut_end": seconds left out at its ends, "pan"})."""
    from .. import strips as ST

    at = np.asarray(list(frames), float)
    out: list[tuple] = list(lines_of(scene, frames))
    if not len(at):
        return out
    fps = float(scene.settings.fps)
    for x in getattr(scene, "sounds", ()):
        f = ST.of(x, "start")
        begins = f + ST.of(x, "offset_start")
        if ST.of(x, "mute") or begins > at[-1] + 1:
            continue
        i = np.interp(begins, at, np.arange(len(at))) if begins >= at[0] else begins - at[0]  # as for a line
        more = {"cut_start": ST.of(x, "offset_start") / fps, "cut_end": ST.of(x, "offset_end") / fps, "pan": ST.of(x, "pan")}
        out.append((str(ST.path_of(x["file"])), float(i) / fps, ST.of(x, "volume"), more))
    return out


def mix(lines, seconds: float, out: Path, under: str = "") -> Path:
    """The ``lines`` (``sounds_of``) as one stereo WAV ``seconds`` long at ``out``, over the sound file ``under`` if given. Quietened
    as a whole if it would clip."""
    from .. import wav

    n = max(1, int(round(seconds * RATE)))
    total = np.zeros((n, 2))
    for path, start, volume, *more in [*lines, *([(under, 0.0, 1.0)] if under.strip() else [])]:
        x = _sound(path)
        if more:
            from ..mixdown import sides

            m = more[0]
            x = sides(x[int(round(m["cut_start"] * RATE)) : max(0, len(x) - int(round(m["cut_end"] * RATE)))], m["pan"])
        i = int(round(start * RATE))
        a, b = max(i, 0), min(i + len(x), n)
        if b > a:
            total[a:b] += volume * x[a - i:b - i]
    peak = np.abs(total).max()
    return wav.write(out, total / peak if peak > 1.0 else total, RATE, 24)


def problem(lines, under: str = "") -> str:
    """Why these sounds can't go into a video ("" when they can): asked before the first frame is rendered."""
    if not lines:
        return ""
    for path in dict.fromkeys([*(x[0] for x in lines), *([under] if under.strip() else [])]):
        try:
            _sound(path)
        except (OSError, ValueError) as e:
            return f"the sound {path!r} can't be read: {e}"
    return ""


def _sound(path) -> np.ndarray:
    """A sound file as (n, 2) at RATE: WAV as it is, anything else (MP3, AAC, FLAC ...) through PyAV."""
    from .. import wav

    p = Path(str(path).strip().strip('"')).expanduser()
    if not p.is_file():
        raise ValueError("it is not there")
    try:
        x, rate = wav.read(p)
        return _to_rate(np.asarray(x, float), rate)
    except ValueError:
        pass
    try:
        import av
        import av.audio.resampler as AR

        with av.open(str(p)) as f:
            # channels are kept: FFmpeg makes mono quieter as it doubles it
            rs = AR.AudioResampler(format="fltp", layout=f.streams.audio[0].codec_context.layout, rate=RATE)
            got = [a.to_ndarray().T for frame in f.decode(audio=0) for a in rs.resample(frame)]
            got += [a.to_ndarray().T for a in rs.resample(None)]
    except ImportError:
        raise ValueError("only WAV files can be read without PyAV (pip install av)") from None
    except (av.error.FFmpegError, IndexError) as e:
        raise ValueError(f"it holds no sound this app can read ({e})") from None
    return _to_rate(np.concatenate(got).astype(float), RATE) if got else np.zeros((0, 2))


def _to_rate(x: np.ndarray, rate: int) -> np.ndarray:
    from ..foley.render import _resample

    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    return _resample(x.T, rate, RATE).T
