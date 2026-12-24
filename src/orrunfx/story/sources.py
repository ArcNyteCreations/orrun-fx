# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a card's pictures come from: a scene's kept frames, a video, a picture or a numbered row of them."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np

from .model import StoryError

PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".avif", ".dpx", ".jp2", ".tga", ".gif")
VIDEOS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mpg", ".mpeg", ".ogv", ".mts", ".m2ts", ".wmv")
SCENES = (".orrun", ".json")
SOUNDS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma")


def _av():
    import av

    return av


def kind_of(path) -> str:
    """The kind of card a file makes: scene, video, picture or sequence."""
    end = Path(path).suffix.lower()
    if end in SCENES:
        return "scene"
    if end in VIDEOS:
        return "video"
    if end in PICTURES:
        return "sequence" if "#" in Path(path).name else "picture"
    raise StoryError(f"{Path(path).name!r} can't be a card; scenes (.orrun), videos ({' '.join(VIDEOS)}) and pictures ({' '.join(PICTURES)}) can")


def _upright(frame, img: np.ndarray) -> np.ndarray:
    """Phones film sideways and say so."""
    turn = int(round(float(getattr(frame, "rotation", 0) or 0) / 90.0)) % 4
    return np.rot90(img, turn) if turn else img


def as_numbers(frame) -> np.ndarray:
    """A decoded frame as display values (h, w, 3 or 4), in the colours its file says."""
    f = frame.format
    bits = max((c.bits for c in f.components), default=8)
    clear = any(c.is_alpha for c in f.components) or f.name == "pal8"
    kind = ("rgba64le" if clear else "rgb48le") if bits > 8 else ("rgba" if clear else "rgb24")
    more = {}
    if not f.is_rgb and f.name not in ("gray", "gray16le", "gray16be", "pal8"):
        space = int(frame.colorspace)
        more["src_colorspace"] = 1 if space == 1 or (space == 2 and frame.height >= 720) else 5  # unsaid: BT.709 when it is HD, else BT.601
    img = frame.reformat(format=kind, **more).to_ndarray()
    if bits > 8 and img.dtype != np.uint16:
        img = img.view(np.uint16)
    return _upright(frame, np.asarray(img, np.float32) / np.float32(65535.0 if bits > 8 else 255.0))


def read_picture(path) -> np.ndarray:
    try:
        av = _av()
        with av.open(str(path)) as f:
            if not f.streams.video:
                raise StoryError(f"{path} holds no picture")
            for frame in f.decode(video=0):
                return as_numbers(frame)
    except StoryError:
        raise
    except (OSError, ValueError) as e:  # (PyAV's own errors are both)
        raise StoryError(f"can't read the picture {path}: {e}") from None
    raise StoryError(f"{path} holds no picture")


class Video:
    """A video's pictures by time, read forwards as they are asked for; going back starts at the full picture before."""

    def __init__(self, path):
        self.path = str(path)
        try:
            self.f = _av().open(self.path)
        except (OSError, ValueError) as e:
            raise StoryError(f"can't read the video {path}: {e}") from None
        if not self.f.streams.video:
            self.f.close()
            raise StoryError(f"{path} holds no pictures")
        s = self.stream = self.f.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        self.base = s.time_base or Fraction(1, 90000)
        self.start = float((s.start_time or 0) * self.base)
        self.fps = float(s.average_rate or s.guessed_rate or 24)
        self.pixel = float(s.sample_aspect_ratio or 1) or 1.0
        long = s.duration * self.base if s.duration else (Fraction(self.f.duration, 1_000_000) if self.f.duration else 0)
        self.seconds = float(long) or 1.0 / self.fps
        self.kept: OrderedDict = OrderedDict()  # pts -> picture
        self.decoder: Iterator = iter(())
        self.now = None  # the frame on show
        self.ahead = None  # the frame after the newest kept one, not turned into numbers yet

    def _seconds(self, frame) -> float:
        return float((frame.pts or 0) * self.base) - self.start

    def _from(self, t: float) -> None:
        self.f.seek(int((max(t, 0.0) + self.start) / self.base), stream=self.stream, backward=True, any_frame=False)
        self.decoder = iter(self.f.decode(self.stream))
        self.ahead = next(self.decoder, None)
        self.now = None

    def at(self, t: float) -> np.ndarray:
        """The picture on show ``t`` seconds in."""
        got = [k for k in self.kept if k[0] <= t + 1e-6 < k[1]]
        if got:
            return self.kept[got[0]]
        now = self.now
        if now is None or t < self._seconds(now) or t > self._seconds(now) + 3.0:
            self._from(t)
        behind = []  # what lies between the full picture and here: playing backwards asks for it next
        while self.ahead is not None and (self.now is None or self._seconds(self.ahead) <= t + 1e-6):
            if self.now is not None:
                behind.append((self.now, self._seconds(self.ahead)))
            self.now = self.ahead
            self.ahead = next(self.decoder, None)
        if self.now is None:
            raise StoryError(f"{self.path} has no picture at {t:.2f} s")
        for frame, end in behind[-12:]:
            self._keep(frame, end)
        return self._keep(self.now, self._seconds(self.ahead) if self.ahead is not None else 1e12)

    def _keep(self, frame, end: float) -> np.ndarray:
        img = as_numbers(frame)
        self.kept[self._seconds(frame), end] = img
        while len(self.kept) > 16:
            self.kept.popitem(last=False)
        return img

    def close(self) -> None:
        self.f.close()


def facts(path, kind: str) -> dict:
    """What a story keeps about a file: length, rate, size, whether it sounds."""
    path = Path(path)
    if kind == "sequence":
        have = numbers(path)
        img = read_picture(numbered(path, have[0]))
        return {"width": img.shape[1], "height": img.shape[0], "frames": have[-1] - have[0] + 1}
    if not path.is_file():
        raise StoryError(f"there is no file {str(path)!r}")
    if kind == "picture":
        img = read_picture(path)
        return {"width": img.shape[1], "height": img.shape[0]}
    if kind == "video":
        v = Video(path)
        try:
            img = v.at(0.0)
            return {"fps": v.fps, "seconds": v.seconds, "width": int(round(img.shape[1] * v.pixel)), "height": img.shape[0], "sound": bool(v.f.streams.audio)}
        finally:
            v.close()
    if kind == "sound":
        try:
            with _av().open(str(path)) as f:
                if not f.streams.audio:
                    raise StoryError(f"{path.name} holds no sound")
                s = f.streams.audio[0]
                long = float(s.duration * s.time_base) if s.duration else (f.duration or 0) / 1e6
                return {"seconds": long, "sound": True}
        except (OSError, ValueError) as e:
            raise e if isinstance(e, StoryError) else StoryError(f"can't read the sound {path}: {e}") from None
    raise StoryError(f"no such kind of file: {kind}")


def numbered(path, k: int) -> Path:
    """``shot_####.png`` and 12 -> ``shot_0012.png``."""
    from ..render.orrun import frame_path

    p = Path(path)
    return p.with_name(frame_path(p.name, k))


def numbers(path) -> list[int]:
    """The numbers of the pictures a ``shot_####.png`` stands for, in order."""
    p = Path(path)
    m = re.search(r"#+", p.name)
    if m is None:
        raise StoryError(f"a row of pictures is named like shot_####.png, not {p.name!r}")
    like = re.compile(re.escape(p.name[: m.start()]) + r"(\d{" + str(len(m[0])) + r",})" + re.escape(p.name[m.end() :]) + r"\Z")
    try:
        out = sorted(int(x[1]) for f in p.parent.iterdir() if (x := like.match(f.name)))
    except OSError:
        out = []
    if not out:
        raise StoryError(f"there are no pictures named {p}")
    return out
