# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures and light profiles that values read (docs/VALUES.md "Pictures"): the pixels as numbers, and how a place between them is
read. ``simkit/shaders/matgraph.slang`` ``mg_image`` reads the same way.

A source is a tuple of text and numbers, so that a look can be written down: ``("image", path, "colour" or "data", stamp)`` or
``("ies", path, "", stamp)``. The stamp changes when the file does."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from .values import ValueError_

WRAPS = ("repeat", "hold the edge", "nothing outside", "mirror")
MOST_PIXELS = 8192 * 8192
_KEEP = 1 << 30  # bytes of pictures kept
_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
IES_WATTS = 4.0 * math.pi / 177.83  # Cycles' scale from candela (its lamps are in watts of white light)
IES_SIZE = (73, 181)  # a profile as a picture: every 5 degrees round, every degree down to up


class PictureError(ValueError_):
    pass


@dataclass(frozen=True)
class Picture:
    """Stands for a picture's pixels where only its size is asked for."""

    shape: tuple[int, int]

    def __len__(self) -> int:
        return 4 * self.shape[0] * self.shape[1]


def source(kind: str, path: str, space: str = "") -> tuple:
    p = Path(path.strip().strip('"')).expanduser()
    try:
        if not p.is_file():
            raise OSError
        st = p.stat()
    except (OSError, ValueError):
        raise PictureError(f"there is no file {path!r}") from None
    return (kind, str(p), space, f"{st.st_mtime_ns:x}-{st.st_size:x}")


def texels(src: tuple) -> np.ndarray:
    """(h, w, 4) float32, linear light, row 0 at the bottom (v = 0)."""
    src = tuple(src)
    if src in _cache:
        _cache.move_to_end(src)
        return _cache[src]
    kind, path, space, _stamp = src
    try:
        a = _ies(Path(path).read_text("latin-1")) if kind == "ies" else _image(path, space)
    except OSError as e:
        raise PictureError(f"can't read {path!r}: {e}") from None
    a = np.ascontiguousarray(a, np.float32)
    a.flags.writeable = False
    _cache[src] = a
    while len(_cache) > 1 and sum(x.nbytes for x in _cache.values()) > _KEEP:
        _cache.popitem(last=False)
    return a


def to_screen(c: np.ndarray) -> np.ndarray:
    """Linear light as a screen's numbers: what the attribute Cd holds."""
    c = np.maximum(np.asarray(c, float), 0.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_packed: OrderedDict[tuple, tuple] = OrderedDict()


def packed(src: tuple) -> tuple[np.ndarray, int]:
    """A picture as the renderer holds it: (numbers, how they are packed), read back by matgraph.slang ``mg_texel``.

    A picture of 8 bits a channel stays that: red, green and blue in one number (a float holds 24 bits exactly), and after all of
    those the see-through part, three pixels to a number, when it has one. ``how``: 0 four plain numbers a pixel, else 1, plus 2
    with a see-through part, plus 4 when the colours are a screen's. What is read back is the same either way."""
    src = tuple(src)
    if src in _packed:
        _packed.move_to_end(src)
        return _packed[src]
    a = texels(src)
    got = a.reshape(-1), 0
    for screen in (False, True) if src[2] == "data" else (True, False):
        c = to_screen(a[..., :3]) if screen else a[..., :3]
        b = np.rint(np.concatenate([np.clip(c, 0, 1), np.clip(a[..., 3:], 0, 1)], -1) * 255.0).astype(np.uint8)
        back = b.astype(np.float32) / np.float32(255.0)
        if screen:
            back[..., :3] = to_linear(back[..., :3])
        if np.abs(back - a).max(initial=0.0) > 1e-6:
            continue
        b = b.reshape(-1, 4).astype(np.uint32)
        n = b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16
        see = bool((b[:, 3] < 255).any())
        if see:
            s = np.pad(b[:, 3], (0, -len(b) % 3)).reshape(-1, 3)
            n = np.concatenate([n, s[:, 0] | s[:, 1] << 8 | s[:, 2] << 16])
        got = n.astype(np.float32), 1 + 2 * see + 4 * screen
        break
    got[0].flags.writeable = False
    _packed[src] = got
    while len(_packed) > 1 and sum(x[0].nbytes for x in _packed.values()) > _KEEP:
        _packed.popitem(last=False)
    return got


def _image(path: str, space: str) -> np.ndarray:
    if path.lower().endswith(".hdr"):
        from ..look.lighting import read_hdr

        try:
            rgb = read_hdr(path)
        except ValueError as e:
            raise PictureError(str(e)) from None
        return np.concatenate([rgb, np.ones_like(rgb[..., :1])], -1)[::-1]
    from PySide6.QtGui import QImage, QImageReader

    reader = QImageReader(path)
    size = reader.size()
    if size.width() * size.height() > MOST_PIXELS:
        raise PictureError(f"{path!r} has more than {MOST_PIXELS // 1_000_000} million pixels")
    im = reader.read()
    if im.isNull():
        raise PictureError(f"{path!r} is not a picture this app can read ({reader.errorString()})")
    im = im.convertToFormat(QImage.Format.Format_RGBA64)  # (8 bits become 16 exactly: x 257)
    h, w = im.height(), im.width()
    a = np.frombuffer(im.constBits(), np.uint16, count=im.bytesPerLine() // 2 * h).reshape(h, -1)[:, : 4 * w].reshape(h, w, 4)
    a = a.astype(np.float32) / 65535.0
    if space != "data":
        a[..., :3] = to_linear(a[..., :3])
    return a[::-1]


def _ies(text: str) -> np.ndarray:
    """An IES LM-63 light profile, type C: u round the lamp from +y towards +x, v from straight down to straight up."""
    lines = text.splitlines()
    at = next((k for k, x in enumerate(lines) if x.strip().upper().startswith("TILT=")), None)
    if at is None:
        raise PictureError("this is not an IES light profile (no TILT line)")
    tilt = lines[at].split("=", 1)[1].strip().upper()
    try:
        n = [float(x) for x in " ".join(lines[at + 1:]).replace(",", " ").split()]
        if tilt == "INCLUDE":
            n = n[2 + 2 * int(n[1]):]
        k, nv, nh, kind = n[2] * n[10] * n[11], int(n[3]), int(n[4]), int(n[5])
        if kind != 1:
            raise PictureError("only IES profiles of type C can be read")
        if nv < 1 or nh < 1 or nv * nh > 4_000_000:
            raise PictureError("this IES profile is broken")
        v, h = np.array(n[13:13 + nv]), np.array(n[13 + nv:13 + nv + nh])
        c = np.array(n[13 + nv + nh:13 + nv + nh + nv * nh]).reshape(nh, nv) * k * IES_WATTS
    except (IndexError, ValueError) as e:
        raise e if isinstance(e, PictureError) else PictureError("this IES profile is broken") from None
    if not (np.isfinite(c).all() and (np.diff(v) > 0).all() and (np.diff(h) > 0).all()):
        raise PictureError("this IES profile is broken")
    w, rows = IES_SIZE
    down, turn = np.linspace(0.0, 180.0, rows), np.linspace(0.0, 360.0, w)
    if nh > 1:  # a part of the way round, mirrored to all of it
        if h[0] >= 89.9 and h[-1] <= 270.1:  # from 90 to 270 degrees: the same as 0 to 180 turned on
            h, turn = h - 90.0, np.mod(turn - 90.0, 360.0)
        if h[-1] <= 90.1:
            h, c = np.concatenate([h, 180.0 - h[-2::-1]]), np.concatenate([c, c[-2::-1]])
        if h[-1] <= 180.1:
            h, c = np.concatenate([h, 360.0 - h[-2::-1]]), np.concatenate([c, c[-2::-1]])
    full = len(h) > 2 and h[-1] - h[0] >= 359.9
    col = np.stack([_cubic(down, v, x, 0.0, 0.0) for x in c])
    out = np.stack([_cubic(turn, h, y, y[-2] if full else 0.0, y[1] if full else 0.0) for y in col.T])
    return np.repeat(out[..., None], 4, -1)


def _cubic(x: np.ndarray, at: np.ndarray, y: np.ndarray, before: float, after: float) -> np.ndarray:
    """``y`` between the places ``at`` as Cycles reads a profile: a cubic through the four around ``x``, 0 outside."""
    if len(at) == 1:
        return np.full(len(x), y[0])
    k = np.clip(np.searchsorted(at, x, side="right") - 1, 0, len(at) - 2)
    t = np.clip((x - at[k]) / (at[k + 1] - at[k]), 0.0, 1.0)
    p = np.concatenate([[before], y, [after]])
    a, b, c, d = p[k], p[k + 1], p[k + 2], p[k + 3]
    got = 0.5 * (((d + 3.0 * (b - c) - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d)) * t + (c - a)) * t + b
    return np.where((x < at[0] - 1e-9) | (x > at[-1] + 1e-9), 0.0, np.maximum(got, 0.0))


def read(src: tuple, wrap: int, smooth: int, uv: np.ndarray) -> np.ndarray:
    """(n, 4) numbers of a picture at ``uv`` (n, 2)."""
    a = texels(src)
    h, w = a.shape[:2]
    x, y = (uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5) if smooth else (np.floor(uv[:, 0] * w), np.floor(uv[:, 1] * h))
    x, y = (np.clip(np.nan_to_num(q), -1e9, 1e9) for q in (x, y))
    i, j = np.floor(x), np.floor(y)
    fx, fy = (x - i)[:, None], (y - j)[:, None]
    px = partial(_texel, a, wrap)
    if not smooth:
        return px(i, j)
    return ((px(i, j) * (1 - fx) + px(i + 1, j) * fx) * (1 - fy) + (px(i, j + 1) * (1 - fx) + px(i + 1, j + 1) * fx) * fy).astype(np.float32)


def _texel(a: np.ndarray, wrap: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    i, j = i.astype(np.int64), j.astype(np.int64)
    if wrap == 0:
        return a[j % h, i % w]
    if wrap == 3:
        i, j = i % (2 * w), j % (2 * h)
        return a[np.minimum(j, 2 * h - 1 - j), np.minimum(i, 2 * w - 1 - i)]
    got = a[np.clip(j, 0, h - 1), np.clip(i, 0, w - 1)]
    if wrap == 2:
        got = np.where(((i < 0) | (j < 0) | (i >= w) | (j >= h))[:, None], np.float32(0), got)
    return got
