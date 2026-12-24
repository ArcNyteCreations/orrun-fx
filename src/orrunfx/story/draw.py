# SPDX-License-Identifier: GPL-3.0-or-later
"""What happens to one picture of a story: placed in the frame, coloured, and led into the next. Pictures are display values from 0
to 1, (h, w, 3) or with alpha (h, w, 4), 32-bit floats, first row on top."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import options as O

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# -- resizing --------------------------------------------------------------------------------------------------------
def _cubic(x, b: float, c: float):
    x = np.abs(x)
    near = ((12 - 9 * b - 6 * c) * x**3 + (-18 + 12 * b + 6 * c) * x**2 + (6 - 2 * b)) / 6
    far = ((-b - 6 * c) * x**3 + (6 * b + 30 * c) * x**2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


KERNELS = {  # (reach in source pixels, weight)
    "box": (0.5, lambda x: (np.abs(x) <= 0.5).astype(float)),
    "bilinear": (1.0, lambda x: np.maximum(1.0 - np.abs(x), 0.0)),
    "cubic": (2.0, lambda x: _cubic(x, 1 / 3, 1 / 3)),  # Mitchell and Netravali's
    "smooth": (2.0, lambda x: _cubic(x, 1.0, 0.0)),  # B-spline
}


@lru_cache(maxsize=64)
def _weights(n_out: int, n_in: int, scale: float, start: float, lo: float, hi: float, kind: str):
    """One axis of a resize as a sparse matrix: output pixel i lies at source place (i + 0.5 - start) / scale; the source counts
    from ``lo`` to ``hi`` (pixels, a crop may cut through one). Rows sum to how much of the output pixel is covered."""
    from scipy.sparse import csr_matrix

    place = (np.arange(n_out) + 0.5 - start) / scale
    wide = max(1.0, 1.0 / scale)  # shrinking averages everything that falls into a pixel
    if kind == "auto":
        kind = "cubic" if scale > 1.0 else "bilinear"
    if kind == "nearest":
        k = np.floor(place).astype(int)
        ok = (place >= lo) & (place < hi) & (k >= 0) & (k < n_in)
        return csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), k[ok])), (n_out, n_in)), ok.astype(np.float32)
    reach, f = KERNELS[kind]
    half = int(math.ceil(reach * wide)) + 1
    k = np.floor(place).astype(int)[:, None] + np.arange(-half, half + 1)[None]
    w = f((k + 0.5 - place[:, None]) / wide)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    seen = (k >= math.floor(lo)) & (k < math.ceil(hi)) & (k >= 0) & (k < n_in)
    w = np.where(seen, w, 0.0)
    total = w.sum(1, keepdims=True)
    w = np.where(np.abs(total) > 1e-6, w / np.where(np.abs(total) > 1e-6, total, 1.0), 0.0)  # the colour at an edge is the picture's own
    left, right = lo * scale + start, hi * scale + start  # the edge itself is as sharp as the pixels allow
    cover = np.clip(np.minimum(np.arange(n_out) + 1.0, right) - np.maximum(np.arange(n_out, dtype=float), left), 0.0, 1.0)
    cover = np.where(np.abs(total[:, 0]) > 1e-6, cover, 0.0)
    rows = np.repeat(np.arange(n_out), k.shape[1])
    keep = w.ravel() != 0
    return csr_matrix((w.ravel()[keep].astype(np.float32), (rows[keep], k.ravel()[keep])), (n_out, n_in)), cover.astype(np.float32)


def resize(img: np.ndarray, w: int, h: int, sx: float, sy: float, x: float, y: float, box=None, kind: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    """``img`` drawn ``sx``, ``sy`` times as large with its top left corner at (``x``, ``y``) of a ``w`` × ``h`` frame: (colour, how much of
    each pixel it covers). ``box``: the part of it that shows (left, top, right, bottom in its pixels)."""
    H, W, C = img.shape
    l, t, r, b = box or (0.0, 0.0, float(W), float(H))
    X, cx = _weights(w, W, round(sx, 9), round(x, 6), l, r, kind)
    Y, cy = _weights(h, H, round(sy, 9), round(y, 6), t, b, kind)
    src = img.astype(np.float32, copy=False)
    if C == 4:
        src = np.concatenate([src[..., :3] * src[..., 3:], src[..., 3:]], 2)
    a = np.asarray(Y @ src.reshape(H, W * C)).reshape(h, W, C)
    a = np.asarray(X @ a.transpose(1, 0, 2).reshape(W, h * C)).reshape(w, h, C).transpose(1, 0, 2)
    cover = cy[:, None] * cx[None]
    if C == 4:
        alpha = np.clip(a[..., 3], 0.0, 1.0)
        rgb = np.where(alpha[..., None] > 1e-5, a[..., :3] / np.maximum(alpha[..., None], 1e-5), 0.0)
        return np.clip(rgb, 0.0, 1.0), cover * alpha
    return np.clip(a, 0.0, 1.0), cover


def _some_left(a: float, b: float, n: int) -> tuple[float, float]:
    """A crop from both sides (it can move) that leaves one of ``n`` pixels at least."""
    k = (1.0 - 1.0 / n) / (a + b) if a + b > 1.0 - 1.0 / n else 1.0
    return a * k, b * k


def place(img: np.ndarray, w: int, h: int, s: dict, pixel: float = 1.0, own: float = 1.0) -> tuple[np.ndarray, np.ndarray | None]:
    """A card's picture in the story's frame by its settings: (colour, coverage or None for all of it). ``pixel``: how wide a pixel of
    the picture is, for squeezed video; ``own``: how large its own size is drawn, for drafts."""
    H, W = img.shape[:2]
    if s["flip_x"]:
        img = img[:, ::-1]
    if s["flip_y"]:
        img = img[::-1]
    left, right = _some_left(s["crop_left"], s["crop_right"], W)
    top, bottom = _some_left(s["crop_top"], s["crop_bottom"], H)
    crop = (left * W, top * H, W - right * W, H - bottom * H)
    cw, ch = (crop[2] - crop[0]) * pixel, crop[3] - crop[1]  # what is left of it is what gets fitted
    fx, fy = w / cw, h / ch
    if s["fit"] == "fit":
        fx = fy = min(fx, fy)
    elif s["fit"] == "fill":
        fx = fy = max(fx, fy)
    elif s["fit"] == "original":
        fx = fy = own
    bw, bh = cw * fx, ch * fy  # its size and corner before zoom and turn
    bx, by = 0.5 * (w - bw), 0.5 * (h - bh)
    if abs(fx * pixel - 1.0) < 1e-9 and abs(fy - 1.0) < 1e-9:  # pixel for pixel: never half a pixel off
        bx, by = math.floor(bx), math.floor(by)
    zx, zy = s["zoom"] * s["zoom_x"], s["zoom"] * s["zoom_y"]
    px, py = bx + s["origin_x"] * bw, by + (1.0 - s["origin_y"]) * bh  # what it zooms and turns about
    sx, sy = fx * pixel * zx, fy * zy
    x = px + (bx - px) * zx - crop[0] * sx + s["move_x"] * w
    y = py + (by - py) * zy - crop[1] * sy - s["move_y"] * h
    turn = s["turn"] % 360.0
    if not turn:
        whole = crop == (0.0, 0.0, W, H) and (W, H) == (w, h) and abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9 and abs(x) < 1e-6 and abs(y) < 1e-6
        if whole:  # nothing to do: the picture as it is
            return (img, None) if img.shape[2] == 3 else (img[..., :3], img[..., 3])
        rgb, cover = resize(img, w, h, sx, sy, x, y, crop, s["filter"])
        return rgb, None if cover.min() >= 1.0 else cover
    return _turned(img, w, h, sx, sy, x, y, crop, s["filter"], turn, px + s["move_x"] * w, py - s["move_y"] * h)


def _turned(img, w, h, sx, sy, x, y, crop, kind, turn, px, py):
    """Resized as it lies first, on a sheet that holds all of it the frame can see, then turned."""
    from scipy.ndimage import map_coordinates

    c, si = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) - (px, py)
    back = corners @ np.array([[c, si], [-si, c]]) + (px, py)  # where the frame's corners are on the unturned sheet
    lo = np.floor(np.maximum(back.min(0), (x + crop[0] * sx, y + crop[1] * sy))) - 2
    hi = np.ceil(np.minimum(back.max(0), (x + crop[2] * sx, y + crop[3] * sy))) + 2
    if (hi <= lo).any():
        return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    n = (hi - lo).astype(int)
    rgb, cover = resize(img, int(n[0]), int(n[1]), sx, sy, x - lo[0], y - lo[1], crop, kind)
    X, Y = np.meshgrid(np.arange(w) + 0.5 - px, np.arange(h) + 0.5 - py)
    U = c * X - si * Y + px - lo[0] - 0.5
    V = si * X + c * Y + py - lo[1] - 0.5
    order = 0 if kind == "nearest" else 1
    pre = np.concatenate([rgb * cover[..., None], cover[..., None]], 2)
    out = np.stack([map_coordinates(pre[..., k], (V, U), order=order, mode="constant", prefilter=False) for k in range(4)], 2)
    a = np.clip(out[..., 3], 0.0, 1.0)
    return np.clip(np.where(a[..., None] > 1e-5, out[..., :3] / np.maximum(a[..., None], 1e-5), 0.0), 0.0, 1.0).astype(np.float32), a.astype(np.float32)


# -- colour ----------------------------------------------------------------------------------------------------------
def to_light(x):
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4)


def to_screen(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055)


@lru_cache(maxsize=256)
def _table(text: str) -> np.ndarray:
    from ..render.picture import _curve

    points = O.pairs(text)
    x = np.linspace(0.0, 1.0, 4096)
    return (np.full(4096, points[0][1]) if len(points) < 2 else _curve(points, x)).astype(np.float32)


@lru_cache(maxsize=256)
def _balance(kelvin: float, tint: float) -> np.ndarray:
    from ..render.picture import balance

    # against the same light at rest, so that 6500 and 0 are no change at all
    return (np.linalg.inv(balance(6500.0, 0.0)) @ balance(kelvin, tint)).astype(np.float32)


def colour(img: np.ndarray, s: dict) -> np.ndarray:
    """The colour settings of a card on its picture (h, w, 3). At rest, the very same picture."""
    out = img
    if s["temperature"] != 6500.0 or s["tint"] != 0.0:
        out = to_screen(np.maximum(to_light(out) @ _balance(float(s["temperature"]), float(s["tint"])).T, 0.0))
    if s["brightness"] != 1.0:
        out = out * np.float32(s["brightness"])
    lift, gamma, gain = (np.array([s[f"{k}_{c}"] for c in "rgb"], np.float32) for k in ("lift", "gamma", "gain"))
    if lift.any() or (gamma != 1).any() or (gain != 1).any():
        out = np.maximum(gain * (out + lift * (1.0 - out)), 0.0) ** (1.0 / gamma)
    if s["bright"] or s["contrast"]:
        c = s["contrast"]
        out = (out - 0.5) * np.float32((1.0 + c) / (1.0 - c) if c > 0 else 1.0 + c) + np.float32(0.5 + s["bright"])
    if s["saturation"] != 1.0:
        grey = (out @ LUMA)[..., None]
        out = grey + (out - grey) * np.float32(s["saturation"])
    for key, channels in (("curve", (0, 1, 2)), ("curve_red", (0,)), ("curve_green", (1,)), ("curve_blue", (2,))):
        if s[key].strip():
            t = _table(s[key])
            out = np.array(out, np.float32)
            for k in channels:
                out[..., k] = np.interp(np.clip(out[..., k], 0.0, 1.0), np.linspace(0.0, 1.0, len(t)), t)
    return out if out is img else np.clip(out, 0.0, 1.0).astype(np.float32)


def over(back, img: np.ndarray, alpha) -> np.ndarray:
    """``img`` on ``back`` (a picture or one colour); ``alpha`` is a number or (h, w)."""
    a = np.asarray(alpha, np.float32)
    a = a[..., None] if a.ndim == 2 else a
    back = np.asarray(back, np.float32)
    return back + (img - back) * a


def mixed(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    """``f`` of the way from the picture ``a`` to ``b``, with or without alpha."""
    if a.shape != b.shape:  # (one of a row of pictures can lack alpha)
        a, b = (np.concatenate([x, np.ones((*x.shape[:2], 1), np.float32)], 2) if x.shape[2] == 3 else x for x in (a, b))
        if a.shape != b.shape:
            return a if f < 0.5 else b
    return a + (b - a) * np.float32(f)


# -- changes ---------------------------------------------------------------------------------------------------------
def _edge(d, soft: float):
    """How much of the new picture shows at the distance ``d`` past the edge."""
    if soft <= 0.0:
        return (d > 0).astype(np.float32)
    x = np.clip(d / soft + 0.5, 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(np.float32)


def wipe(kind: str, w: int, h: int, f: float, angle: float, soft: float, inward: bool) -> np.ndarray:
    """(h, w): how much of the new picture shows when ``f`` of the change has gone by; exactly 0 at 0 and 1 at 1."""
    X, Y = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, 0.5 - (np.arange(h) + 0.5) / h)
    X = X * (w / h)  # round things stay round
    half = 0.5 * w / h
    a = math.radians(angle)
    if kind in ("wipe", "double wipe"):
        reach = abs(math.cos(a)) * half + abs(math.sin(a)) * 0.5
        d = (X * math.cos(a) + Y * math.sin(a)) / max(reach, 1e-9)  # -1 to 1 in the direction it goes
        d = (d + 1.0) * 0.5 if kind == "wipe" else np.abs(d)
        if inward:
            d = 1.0 - d
    elif kind == "iris":
        d = np.hypot(X, Y) / math.hypot(half, 0.5)
        if inward:
            d = 1.0 - d
    else:  # clock: a hand that starts at the angle and goes round
        turn = (math.radians(angle) - np.arctan2(Y, X)) / (2.0 * math.pi)
        d = (turn if not inward else -turn) % 1.0
    soft = float(soft)
    return _edge(f * (1.0 + soft) - 0.5 * soft - d, soft)


def change(a: np.ndarray, b: np.ndarray, f: float, s: dict) -> np.ndarray:
    """From the picture ``a`` to ``b``, ``f`` (0 to 1) of the way, as the card of ``b`` says."""
    if f <= 0.0:
        return a
    if f >= 1.0:
        return b
    kind = s["change"]
    if kind == "crossfade":
        return a + (b - a) * np.float32(f)
    if kind == "light crossfade":
        x = to_light(a)
        return to_screen(x + (to_light(b) - x) * f).astype(np.float32)
    if kind == "dip":
        c = np.array(O.rgb(s["change_colour"]), np.float32)
        return a + (c - a) * np.float32(2.0 * f) if f < 0.5 else c + (b - c) * np.float32(2.0 * f - 1.0)
    h, w = a.shape[:2]
    if kind in ("slide", "push"):
        g = f * f * (3.0 - 2.0 * f)
        t = math.radians(s["change_angle"])
        dx, dy = math.cos(t), -math.sin(t)
        far = min(w / max(abs(dx), 1e-9), h / max(abs(dy), 1e-9))  # until the last corner is out
        x, y = dx * far, dy * far
        nx, ny = int(round((g - 1.0) * x)), int(round((g - 1.0) * y))
        out = np.zeros_like(a)
        _paste(out, a, *((int(round(g * x)), int(round(g * y))) if kind == "push" else (0, 0)))
        _paste(out, b, nx, ny)
        return out
    m = wipe(kind, w, h, f, s["change_angle"], s["change_soft"], s["change_inward"])[..., None]
    return a + (b - a) * m


def _paste(out, img, x: int, y: int) -> None:
    h, w = out.shape[:2]
    if abs(x) < w and abs(y) < h:
        out[max(y, 0) : h + min(y, 0), max(x, 0) : w + min(x, 0)] = img[max(-y, 0) : h - max(y, 0), max(-x, 0) : w - max(x, 0)]
