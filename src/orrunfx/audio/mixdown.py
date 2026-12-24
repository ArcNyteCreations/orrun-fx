# SPDX-License-Identifier: GPL-3.0-or-later
"""Sounds of any file put together as one stereo track: read, retimed, shaped and laid where they belong (docs/STORY.md "Sound").
Everything is (n, 2) 32-bit floats at 48 kHz."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

RATE = 48_000
CEILING = 10.0 ** (-1.0 / 20.0)  # the loudest sample when a level is asked for
CLICK = 48  # samples a cut takes to close, so that it doesn't click


class SoundError(ValueError):
    pass


def samples(seconds: float) -> int:
    return max(0, int(round(seconds * RATE)))


def read(path, start: float = 0.0, seconds: float | None = None) -> np.ndarray:
    """The sound of a file (a video too) from ``start`` seconds on, for ``seconds`` or to its end; shorter when the file is."""
    import av

    path = Path(path).expanduser()
    if not path.is_file():
        raise SoundError(f"there is no sound file {str(path)!r}")
    if path.suffix.lower() == ".wav":
        from . import wav

        try:
            x, rate = wav.read(path)
        except ValueError:
            pass  # a kind of WAV only the decoder below knows
        else:
            a = int(round(start * rate))
            b = len(x) if seconds is None else min(len(x), a + int(math.ceil(seconds * rate)))
            return _to_rate(_stereo(x[a:b]), rate)
    want = None if seconds is None else samples(seconds)
    first = samples(start)
    parts: list[np.ndarray] = []
    try:
        with av.open(str(path)) as f:
            if not f.streams.audio:
                raise SoundError(f"{path.name} holds no sound")
            s = f.streams.audio[0]
            s.codec_context.thread_type = "AUTO"
            zero = 0.0  # sound that starts after the picture does stays that much later
            if f.streams.video:
                v = f.streams.video[0]
                zero = float((v.start_time or 0) * v.time_base) if v.time_base else 0.0
            elif s.start_time and s.time_base:
                zero = float(s.start_time * s.time_base)
            if start > 1.0 and s.time_base:
                f.seek(int((start - 0.5 + zero) / float(s.time_base)), stream=s, backward=True, any_frame=False)
            one = s.codec_context.channels == 1  # (mono turned to stereo there would come out 3 dB quieter)
            to = av.AudioResampler(format="fltp", layout="mono" if one else "stereo", rate=RATE)
            at, begun = 0, False  # which sample of the file the next one is
            for frame in f.decode(s):
                if not begun:
                    begun = True
                    at = int(round((float(frame.pts or 0) * float(frame.time_base or 0) - zero) * RATE))
                    if at > first:
                        parts.append(np.zeros((at - first if want is None else min(at - first, want), 2), np.float32))
                for a in to.resample(frame):
                    x = _pair(a)
                    skip = max(0, first - at)
                    at += len(x)
                    if skip < len(x):
                        parts.append(x[skip:])
                if want is not None and at - first >= want:
                    break
            else:
                for a in to.resample(None) if begun else ():
                    parts.append(_pair(a)[max(0, first - at) :])
    except (OSError, ValueError) as e:
        raise e if isinstance(e, SoundError) else SoundError(f"can't read the sound of {path}: {e}") from None
    out = np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)
    return out if want is None else out[:want]


def _pair(a) -> np.ndarray:
    x = a.to_ndarray().T.astype(np.float32)
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x


def _stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.shape[1] == 1:
        return np.repeat(x, 2, 1)
    if x.shape[1] == 6:  # front left, right, centre, low, back left, right
        side = 0.7071 * x[:, 2:3] + 0.7071 * x[:, 4:6]
        return x[:, :2] + side
    return x[:, :2]


def _to_rate(x: np.ndarray, rate: int) -> np.ndarray:
    from .foley.render import _resample

    return x if rate == RATE or not len(x) else _resample(x.T, rate, RATE).T.astype(np.float32)


# -- time ------------------------------------------------------------------------------------------------------------
def faster(x: np.ndarray, speed: float, keep_pitch: bool = True) -> np.ndarray:
    """The sound at another speed."""
    if speed == 1.0 or not len(x):
        return x
    n = max(1, int(round(len(x) / speed)))
    if not keep_pitch:
        return moved(x, np.arange(n) * speed, speed)
    import pedalboard

    return _long(pedalboard.time_stretch(np.ascontiguousarray(x.T), RATE, speed).T, n)


def _long(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros((n - len(x), x.shape[1]), np.float32)])


def moved(x: np.ndarray, places: np.ndarray, fastest: float) -> np.ndarray:
    """The sound as it is heard at ``places`` (in its samples, any way through it), like a tape: faster is higher."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import butter, sosfiltfilt

    if fastest > 1.0 and len(x) > 64:  # what would be too high to hear must not come back as something else
        x = sosfiltfilt(butter(8, 0.45 / fastest, output="sos", fs=1.0), x, axis=0).astype(np.float32)
    return np.stack([map_coordinates(x[:, c], places[None], order=3, mode="constant", cval=0.0) for c in range(x.shape[1])], 1).astype(np.float32)


def along(x: np.ndarray, source: Callable[[np.ndarray], np.ndarray], n: int, keep_pitch: bool = True) -> np.ndarray:
    """``n`` samples of the sound as ``source`` (seconds -> seconds of ``x``) goes through it, at speeds that may change. Where it stands
    still there is silence."""
    if not len(x) or n <= 0:
        return np.zeros((max(n, 0), 2), np.float32)
    t = np.arange(n) / RATE
    place = np.asarray(source(t), float) * RATE
    speed = np.gradient(place) if n > 1 else np.ones(1)
    out = _windows(x, place, n) if keep_pitch else moved(x, place, float(np.abs(speed).max()))
    going = (np.abs(speed) > 0.02).astype(np.float32)
    if not going.all():
        k = np.ones(2 * CLICK + 1, np.float32) / (2 * CLICK + 1)
        going = np.minimum(np.convolve(np.pad(going, CLICK, "edge"), k, "valid"), 1.0) * (going > 0)
        out = out * going[:, None]
    return out


def through(x: np.ndarray, points, n: int) -> np.ndarray:
    """``n`` samples of the sound along straight ``points`` (second, second of ``x``), each stretch at its own speed with the pitch kept."""
    out = np.zeros((n, 2), np.float32)
    for i, ((t0, s0), (t1, s1)) in enumerate(zip(points[:-1], points[1:], strict=True)):
        speed = (s1 - s0) / (t1 - t0)
        if abs(speed) <= 0.02:
            continue
        a, b = samples(t0), min(samples(t1), n)
        more = CLICK if i + 2 < len(points) else 0  # runs on into the next while that one comes in
        lo, hi = (s0, s1 + speed * more / RATE) if speed > 0 else (s1 + speed * more / RATE, s0)
        y = x[max(samples(lo), 0) : max(samples(hi), 0)]
        y = _long(faster(y if speed > 0 else y[::-1], abs(speed)), b - a + more)
        g = np.ones(len(y), np.float32)
        k = min(CLICK, len(y) // 2)
        if i > 0:
            g[:k] *= np.arange(k) / k
        if more:
            g[-k:] *= 1.0 - np.arange(k) / k
        lay(out, y * g[:, None], a)
    return out


def _windows(x: np.ndarray, place: np.ndarray, n: int, size: int = 2048, look: int = 480) -> np.ndarray:
    """Overlapping pieces, each taken within 10 ms of where the time says, at the spot that goes on best from the piece before
    (WSOLA, Verhelst and Hercke 1993): the pitch stays, and time never drifts."""
    from scipy.signal import correlate

    hop = size // 2
    win = np.hanning(size + 1)[:-1].astype(np.float32)[:, None]
    pad = size + look + 1
    y = np.pad(x, ((pad, pad), (0, 0)))
    mono = y.mean(1)
    out = np.zeros((n + 2 * size, x.shape[1]), np.float32)
    last = None
    for a in range(-hop, n, hop):  # each piece's middle is where it belongs
        mid = min(max(a + hop, 0), n - 1)
        at = int(round(place[mid])) - hop + pad
        at = min(max(at, look), len(y) - size - look - 1)
        if last is not None:
            follow = last + hop
            if abs(follow - at) <= 1:
                at = follow
            elif follow + size <= len(y):
                want = mono[follow : follow + size]
                got = correlate(mono[at - look : at + look + size], want, "valid")
                at += int(np.argmax(got)) - look
        at = min(max(at, 0), len(y) - size)
        out[a + hop : a + hop + size] += y[at : at + size] * win
        last = at
    return out[hop : hop + n]


# -- shape -----------------------------------------------------------------------------------------------------------
def shaped(x: np.ndarray, pitch: float = 0.0, bass: float = 0.0, middle: float = 0.0, treble: float = 0.0, echo: float = 0.0, echo_seconds: float = 0.3) -> np.ndarray:
    """Pitch (semitones), three bands (dB) and an echo."""
    if not len(x):
        return x
    if pitch:
        import pedalboard

        x = _long(pedalboard.time_stretch(np.ascontiguousarray(x.T), RATE, 1.0, pitch).T, len(x))
    if bass or middle or treble:
        import pedalboard as P

        board = P.Pedalboard([P.LowShelfFilter(250.0, bass, 0.7071), P.PeakFilter(1000.0, middle, 0.7071), P.HighShelfFilter(4000.0, treble, 0.7071)])
        x = board(np.ascontiguousarray(x.T), RATE).T
    if echo > 0.0:
        d = max(1, samples(echo_seconds))
        x = np.array(x, np.float32)
        for a in range(d, len(x), d):  # each stretch hears the one before, echoes and all
            b = min(a + d, len(x))
            x[a:b] += echo * x[a - d : a - d + b - a]
    return x


def sides(x: np.ndarray, pan, mono: bool = False) -> np.ndarray:
    """Left to right from -1 to 1 (a number or one for each sample): the far side gets quieter, the near one stays."""
    if mono:
        x = np.repeat(x.mean(1, keepdims=True), 2, 1)
    p = np.asarray(pan, np.float32)
    if not p.any():
        return x
    return x * np.stack([np.minimum(1.0, 1.0 - p), np.minimum(1.0, 1.0 + p)], -1).astype(np.float32)


def ramp(n: int, fade_in: float, fade_out: float) -> np.ndarray:
    """(n,) straight fades in seconds: 0 at the first sample, and at the one after the last."""
    k = np.arange(n, dtype=np.float32)
    g = np.ones(n, np.float32)
    if fade_in > 0.0:
        g = np.minimum(g, k / (fade_in * RATE))
    if fade_out > 0.0:
        g = np.minimum(g, (n - k) / (fade_out * RATE))
    return g


def lay(total: np.ndarray, x: np.ndarray, at: int) -> None:
    """Adds ``x`` to ``total`` from its sample ``at`` on; what sticks out is left out."""
    a, b = max(at, 0), min(at + len(x), len(total))
    if b > a:
        total[a:b] += x[a - at : b - at]


# -- all of it -------------------------------------------------------------------------------------------------------
def speaking(x: np.ndarray, quiet: float = -45.0, gap: float = 0.5, before: float = 0.15, after: float = 0.4) -> np.ndarray:
    """(n,) from 0 to 1: where the sound ``x`` is heard, rising ``before`` it starts, falling ``after`` it ends, up all through gaps
    shorter than ``gap`` seconds."""
    hop = RATE // 100
    k = -(-len(x) // hop)
    if not k:
        return np.zeros(0, np.float32)
    power = (np.pad(x, ((0, k * hop - len(x)), (0, 0))) ** 2).mean(1).reshape(k, hop).mean(1)
    on = np.flatnonzero(power > 10.0 ** (quiet / 10.0))
    if not len(on):
        return np.zeros(len(x), np.float32)
    split = np.flatnonzero(np.diff(on) * hop / RATE > gap)
    starts, ends = on[np.r_[0, split + 1]] * hop / RATE, (on[np.r_[split, len(on) - 1]] + 1) * hop / RATE
    env = np.zeros(k + 1)
    t = np.arange(k + 1) * hop / RATE
    for a, b in zip(starts, ends, strict=True):
        env = np.maximum(env, np.interp(t, [a - before, a, b, b + after], [0.0, 1.0, 1.0, 0.0]))
    return np.interp(np.arange(len(x)) / RATE, t, env).astype(np.float32)


def finished(x: np.ndarray, loudness: float = 0.0) -> np.ndarray:
    """The whole at a loudness (LUFS; 0 as it is); quieter all through where it would clip."""
    from .voice.loudness import integrated

    peak = float(np.abs(x).max(initial=0.0))
    if peak <= 0.0:
        return x
    gain, most = 1.0, 1.0
    if loudness < 0.0 and np.isfinite(now := integrated(x.T, RATE)):
        gain, most = 10.0 ** ((loudness - now) / 20.0), CEILING
    gain = min(gain, most / peak)
    return x if gain == 1.0 else x * np.float32(gain)
