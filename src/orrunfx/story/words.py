# SPDX-License-Identifier: GPL-3.0-or-later
"""Titles, texts and subtitles as pictures: the letters lie where the 3D text puts them (core/letters.py), with an outline, a shadow
and a box behind."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from ..core import letters as L
from . import options as O
from .model import StoryError

UP = 4  # looks this many times per pixel each way
MOST = 2000  # letters drawn at once


@dataclass
class Patch:
    """A part of the frame: ``rgb`` (h, w, 3) already times ``alpha`` (h, w), its top left corner at (x, y) pixels."""

    x: int
    y: int
    rgb: np.ndarray
    alpha: np.ndarray


def _fill(rings: list[np.ndarray], w: int, h: int) -> np.ndarray:
    """(h, w) how much of each pixel the rings cover; y goes up from the bottom row."""
    cross = np.zeros((h * UP, w * UP + 1), np.int32)
    if rings:
        a = np.concatenate(rings) * UP
        b = np.concatenate([np.roll(r, -1, 0) for r in rings]) * UP
        way = np.sign(b[:, 1] - a[:, 1]).astype(int)
        lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
        r0 = np.clip(np.ceil(lo - 0.5), 0, h * UP).astype(int)
        r1 = np.clip(np.ceil(hi - 0.5), 0, h * UP).astype(int)
        n = np.maximum(r1 - r0, 0)
        e = np.repeat(np.arange(len(a)), n)
        rows = r0[e] + np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n)
        x = a[e, 0] + (rows + 0.5 - a[e, 1]) * (b[e, 0] - a[e, 0]) / (b[e, 1] - a[e, 1])
        np.add.at(cross, (rows, np.clip(np.ceil(x - 0.5), 0, w * UP).astype(int)), way[e])
    inside = (np.cumsum(cross, 1)[:, : w * UP] != 0).astype(np.float32)[::-1]
    return inside.reshape(h, UP, w, UP).mean((1, 3))


@lru_cache(maxsize=4096)
def _rings(face, ch: str, steps: int, slant: float, thicker: float) -> tuple[np.ndarray, ...]:
    c = L.outlines(face, ch, steps, slant, thicker)
    return () if c is None else tuple(np.asarray(r, float) / L.SCALE for r in c.to_polygons())


def check_font(name: str) -> None:
    """StoryError when there is no such font."""
    try:
        L.face(name.strip())
    except ValueError as e:
        raise StoryError(f"{e}; a font is one of the app's own (empty: Inter) or a .ttf, .otf, .ttc or .woff file") from None


def _page(s: dict, W: int, H: int):
    text, marks = L.marked(s["text"].replace("\r\n", "\n").replace("\r", "\n"))
    if len(text) > MOST:
        raise StoryError(f"a text holds {len(text):,} letters; {MOST:,} is the most in one picture")
    name = s["font"].strip()
    check_font(name)
    f = L.face(name)
    own = L.own_files(name) is not None
    heavy = None
    if own and (s["bold"] or any(m.bold for m in marks)):
        base = name or "Inter"
        heavy = L.face(base + " Bold") if L.own_files(base + " Bold") else None
    marks = [replace(m, bold=m.bold or s["bold"], italic=m.italic or s["italic"]) for m in marks]
    st = L.Styles(marks, bold=heavy)
    size = s["size"] * 0.01 * H
    room = (s["wrap"] * W, 0.0) if s["wrap"] > 0 else (0.0, 0.0)
    page = L.lay_out(f, text, size, s["letter_spacing"], 1.0, s["line_spacing"], s["align"], "first line", room, styles=st)
    return f, page, st, size


def draw(s: dict, W: int, H: int, letters: int | None = None) -> Patch | None:
    """The text with the settings ``s`` (options.py's text settings) in a ``W`` × ``H`` frame, None when nothing shows. ``letters``: only the first
    so many, each where it is in the whole text."""
    if not s["text"].strip() or letters == 0:
        return None
    f, page, st, size = _page(s, W, H)
    if not page.letters:
        return None
    # the block of lines: what gets anchored and boxed. A wrapped text's lines are aligned in the wrap width, so its own width is measured
    n = len(page.letters)
    solid = np.array([not c.isspace() for c in page.letters])
    if not solid.any():
        return None
    at = np.asarray(page.at)
    left, right = float(at[solid, 0].min()), float((at[:, 0] + page.wide)[solid].max())
    top = float(at[:, 1].max()) + f.up * size
    low = float(at[:, 1].min()) - f.down * size
    ox = s["x"] * W - {"left": left, "middle": 0.5 * (left + right), "right": right}[s["anchor_x"]]
    oy = s["y"] * H - {"top": top, "middle": 0.5 * (top + low), "bottom": low}[s["anchor_y"]]
    margin = s["box_margin"] * size
    line = s["outline"] * size
    far, blur = s["shadow_far"] * size, s["shadow_blur"] * size
    grow = 2 + 0.3 * size + line + (far + 3 * blur if s["shadow"] else 0.0)
    if s["box"]:
        grow = max(grow, margin + 2)
    x0, x1 = max(int(math.floor(left + ox - grow)), 0), min(int(math.ceil(right + ox + grow)), W)
    y0, y1 = max(int(math.floor(low + oy - grow)), 0), min(int(math.ceil(top + oy + grow)), H)  # from the bottom
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = x1 - x0, y1 - y0
    move = np.array([ox - x0, oy - y0])
    steps = 3 if size < 24 else 6 if size < 120 else 12
    last = n if letters is None else min(letters, n)

    def cover(thicker: float) -> np.ndarray:
        rings = []
        for i in range(last):
            c = page.letters[i]
            if c.isspace():
                continue
            face, ch, k, lean, fat = st.cut(f, i, c)
            k *= f.unit_ratio(face) * size
            rings += [r * k + at[i] + move for r in _rings(face, ch, steps, L.SLOPE * lean, L.FAT * fat + thicker / k)]
        for i in range(last):
            if st.marks[i].under and page.letters[i] != "\n":
                a, b = at[i, 0], at[i, 0] + page.wide[i]
                y = at[i, 1] - 0.1 * size
                t = 0.03 * size + thicker
                rings.append(np.array([[a - thicker, y - t], [b + thicker, y - t], [b + thicker, y + t], [a - thicker, y + t]]) + move)
        return _fill(rings, w, h)

    fill = cover(0.0)
    edge = cover(line) if line > 0 else None
    rgb, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)

    def lay(mask, colour: str, opacity: float) -> None:
        nonlocal rgb, alpha
        m = (mask * opacity).astype(np.float32)
        rgb = rgb * (1.0 - m[..., None]) + np.array(O.rgb(colour), np.float32) * m[..., None]
        alpha = alpha * (1.0 - m) + m

    if s["box"]:
        lay(_box(w, h, (left + move[0] - margin, h - (top + move[1] + margin), right + move[0] + margin, h - (low + move[1] - margin)), s["box_round"]), s["box_colour"], s["box_opacity"])
    if s["shadow"]:
        from scipy.ndimage import gaussian_filter, shift

        t = math.radians(s["shadow_angle"])
        m = shift(edge if edge is not None else fill, (-math.sin(t) * far, math.cos(t) * far), order=1, prefilter=False)
        if blur > 0:
            m = gaussian_filter(m, 0.5 * blur)
        lay(np.clip(m, 0.0, 1.0), s["shadow_colour"], s["shadow_opacity"])
    if edge is not None:
        lay(edge, s["outline_colour"], 1.0)
    lay(fill, s["colour"], 1.0)
    return Patch(x0, H - y1, rgb, alpha)


def _box(w: int, h: int, box, round_: float) -> np.ndarray:
    x0, y0, x1, y1 = box
    r = round_ * 0.5 * min(x1 - x0, y1 - y0)
    X, Y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dx = np.abs(X - 0.5 * (x0 + x1)) - 0.5 * (x1 - x0) + r
    dy = np.abs(Y - 0.5 * (y0 + y1)) - 0.5 * (y1 - y0) + r
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    return np.clip(0.5 - d, 0.0, 1.0)


# -- in time ---------------------------------------------------------------------------------------------------------
_kept: OrderedDict = OrderedDict()
_LOOK = ("text", "font", "bold", "italic", "size", "colour", "line_spacing", "letter_spacing", "align", "x", "y", "anchor_x", "anchor_y", "wrap", "shadow", "shadow_colour",
         "shadow_opacity", "shadow_angle", "shadow_far", "shadow_blur", "outline", "outline_colour", "box", "box_colour", "box_opacity", "box_margin", "box_round")  # fmt: skip


def shown(s: dict, t: float, long: float, W: int, H: int) -> tuple[Patch | None, float]:
    """(the text, how solid it is) ``t`` seconds after it appears; it stays for ``long``."""
    solid, count, s = float(s["text_opacity"]), None, dict(s)
    come, go = float(s["appear_seconds"]), float(s["leave_seconds"])
    if s["appear"] != "at once" and come > 0 and t < come:
        f = max(t, 0.0) / come
        if s["appear"] == "typed":
            count = int(math.floor(f * len(L.marked(s["text"])[0]) + 1e-6))
        else:
            solid *= f
            if s["appear"] == "rise":
                s["y"] = s["y"] - (1.0 - f) ** 2 * 0.006 * s["size"]
    if go > 0 and t > long - go:
        solid *= max(0.0, (long - t) / go)
    if solid <= 0.0:
        return None, 0.0
    key = (W, H, count, *(s[k] for k in _LOOK))
    if key not in _kept:
        _kept[key] = draw(s, W, H, count)
        while len(_kept) > 24:
            _kept.popitem(last=False)
    else:
        _kept.move_to_end(key)
    return _kept[key], solid


def onto(img: np.ndarray, patch: Patch | None, solid: float = 1.0) -> np.ndarray:
    """The picture with the text on it (a new one, unless there is nothing to draw)."""
    if patch is None or solid <= 0.0:
        return img
    out = np.array(img, np.float32)
    h, w = patch.alpha.shape
    part = out[patch.y : patch.y + h, patch.x : patch.x + w]
    part *= 1.0 - patch.alpha[..., None] * np.float32(solid)
    part += patch.rgb * np.float32(solid)
    return out
