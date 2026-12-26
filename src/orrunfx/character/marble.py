# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin that looks like marble (docs/plans/stone-hide.md): cloudy mineral bands and thin, faint veins painted into the colour of
whatever skin a body has. Light still goes through it as through skin. Everything is by place on the resting body, so the
bands stay on the skin as it moves."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
from typing import Any

import numpy as np

VERSION = 1  # raise it when the paint changes: painted skins are kept on disk
PART = 1 << 17  # texels at a time
USUAL = 0.3  # how light a skin is that changes nothing
GONE = ("skin_epi", "skin_derm", "colour")  # what says a skin's colour


def _to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _hash(i: np.ndarray, seed: int) -> np.ndarray:
    """A number from -1 to 1 for each whole place (n, 3)."""
    h = (i[..., 0] * 73856093) ^ (i[..., 1] * 19349663) ^ (i[..., 2] * 83492791) ^ (seed * 2654435761 & 0x7FFFFFFF)
    h = h.astype(np.uint32)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x45D9F3B)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x45D9F3B)
    h ^= h >> np.uint32(16)
    return (h.astype(np.float32) * np.float32(2.0**-31)) - np.float32(1)


def noise(p: np.ndarray, seed: int) -> np.ndarray:
    """Smooth noise, about -1 to 1, one lump a unit."""
    p = np.asarray(p, np.float32)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(len(p), np.float32)
    for k in range(8):
        c = np.array([k & 1, k >> 1 & 1, k >> 2 & 1])
        out += _hash(i + c, seed) * np.prod(np.where(c, f, 1 - f), axis=1)
    return out


def cloud(p: np.ndarray, seed: int, octaves: int = 4) -> np.ndarray:
    out, size = np.zeros(len(p), np.float32), 1.0
    for k in range(octaves):
        out += noise(p * 2.03**k + 17.1 * k, seed + k) * size
        size *= 0.5
    return out


def paint(p: np.ndarray, below: np.ndarray, m: dict, seed: int = 0) -> np.ndarray:
    """The colours (n, 3), linear, of skin that shows ``below`` at the resting places ``p`` (n, 3), metres. ``m``: ``hide.MARBLE``'s settings."""
    q = np.asarray(p, np.float32) / np.float32(m["scale"])
    warp = np.stack([cloud(q * 0.7 + 31.0 * k, seed + 40 + k, 3) for k in range(3)], 1)
    w = q + 0.9 * warp
    stone, band, vein = (_to_linear(np.array(m[k], float)) for k in ("colour", "band_colour", "vein_colour"))
    # bands: soft where one mineral runs into the next, a finer grain inside
    run = 0.5 + 0.5 * np.sin(2 * np.pi * (0.35 * w[:, 0] + 0.5 * w[:, 1] + 0.75 * w[:, 2]) + 1.6 * cloud(w * 0.8, seed + 50, 4))
    t = np.clip(run**2.2 * (0.75 + 0.5 * cloud(q * 3.1, seed + 60, 3)), 0, 1)[:, None] * m["bands"]
    c = stone * (1 - t) + band * t
    c = c * (1 + 0.05 * cloud(q * 6.0, seed + 70, 3))[:, None]
    if m["veins"] > 0:
        # a vein runs where a noise passes nought; it thins out and stops where another one says
        line = np.zeros(len(q), np.float32)
        for k, (size, wide) in enumerate(((0.55, 0.030), (1.3, 0.045))):
            n = cloud((q + 0.45 * warp) * size, seed + 80 + 10 * k, 2)
            here = np.clip(0.75 + 1.2 * noise(q * 0.6, seed + 85 + 10 * k), 0, 1)
            line = np.maximum(line, np.exp(-((n / wide) ** 2)) * here * (1 - 0.4 * k))
        v = (m["veins"] * line)[:, None]
        c = c * (1 - v) + vein * v
    # lips, folds and spots of the skin beneath still show a little
    below = np.asarray(below, float)
    c = c * np.clip(below.mean(1, keepdims=True) / USUAL, 0.3, 1.6) ** 0.2
    return below + (np.clip(c, 0, 1) - below) * m["amount"]


def key(m: dict, seed: int) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps([VERSION, m, seed], sort_keys=True).encode()).hexdigest()[:20]


def vertex_colours(rest: np.ndarray, rgb: np.ndarray, m: dict, seed: int = 0) -> np.ndarray:
    """(V, 3) uint8 sRGB for the live views, from what they showed."""
    return np.round(255 * _to_srgb(paint(rest, _to_linear(np.asarray(rgb, float) / 255.0), m, seed))).astype(np.uint8)


def painted(st: Any, m: dict, seed: int = 0, exact: bool = False):
    """The skin store ``st`` with marble in place of its own colour, to be drawn as exactly that (``SkinParams(exact=True)``). ``exact``: its
    colour tiles are its colour; otherwise its skin values are."""
    from ..unified import bricks as B
    from . import skin_optics as SO
    from .recipe_maps import _tile_lines

    chs, level = st.tile_channels, st.levels[0]
    brick, facing = st.tile_layout()
    r = (chs.get("colour") or chs["skin_epi"]).r
    n = r * r
    out = copy.copy(st)  # the shape's arrays are shared
    out.levels = [copy.copy(lv) for lv in st.levels]
    for lv in out.levels:
        lv.tiles, lv._decoded = {k: v for k, v in lv.tiles.items() if k not in GONE}, {}
    out.tile_channels = {k: v for k, v in chs.items() if k not in GONE}
    out.drawn = None
    plain = _to_srgb(_to_linear(np.array(m["colour"]))) * 255
    ch = B.TileChannel("colour", "bc7", r, "srgb", tuple(float(x) for x in plain))

    lo, hi = np.array([SO.RANGES["melanin"], SO.RANGES["blood"]]).T
    shown = _skin_colours(*(chs[k].physical(np.array([chs[k].default]))[0] for k in ("skin_epi", "skin_derm"))) if "skin_epi" in chs else None

    def read(name: str, t: np.ndarray) -> np.ndarray:
        return _sized(chs[name].physical(st._decode_tiles(level, chs[name], t)), r)

    def some(a: int) -> np.ndarray:
        t = np.arange(a, min(a + PART // n, len(brick)))
        p = _tile_lines(st, brick[t], facing[t], r).reshape(-1, 3)
        if (exact or "skin_epi" not in chs) and "colour" in chs:
            below = _to_linear(read("colour", t) / 255.0)
        else:
            e, d = read("skin_epi", t), read("skin_derm", t)
            below = shown(np.stack([np.log(np.clip(e[:, 0], lo[0], hi[0])), np.log(np.clip(d[:, 0], lo[1], hi[1]))], 1))
            if "colour" in chs and chs["colour"].default[0] >= 254:  # pigment painted over a creator's skin
                below = below * _to_linear(read("colour", t) / 255.0)
        return out.encode_texels(ch, (255 * _to_srgb(paint(p, below, m, seed))).reshape(-1, n, 3))

    with ThreadPoolExecutor(min(4, cpu_count() or 1)) as pool:
        out.put_blocks(ch, np.concatenate(list(pool.map(some, range(0, len(brick), PART // n)))))
    return out


def _skin_colours(epi: np.ndarray, derm: np.ndarray):
    """Linear colours of skin by the logarithms of its melanin and blood, the rest of it as usual on this body."""
    from scipy.interpolate import RegularGridInterpolator

    from . import skin_optics as SO

    a, b = (np.linspace(*np.log(SO.RANGES[k]), 24) for k in ("melanin", "blood"))
    A, B = (np.exp(x.ravel()) for x in np.meshgrid(a, b, indexing="ij"))
    one = np.ones(len(A))
    six = np.stack([A, epi[1] * one, B, derm[1] * one, epi[2] * one, derm[2] * one], 1)
    return RegularGridInterpolator((a, b), _to_linear(SO.lab_to_srgb(SO.lab(six))).reshape(24, 24, 3), bounds_error=False, fill_value=None)


def _sized(texels: np.ndarray, r: int) -> np.ndarray:
    """Tiles' texels (t, s*s, c) at r x r a tile, as (t*r*r, c)."""
    x = np.asarray(texels, np.float32)
    s = round(x.shape[1] ** 0.5)
    x = x.reshape(len(x), s, s, -1)
    if s < r:
        x = x.repeat(r // s, 1).repeat(r // s, 2)
    elif s > r:
        x = x.reshape(len(x), r, s // r, r, s // r, x.shape[-1]).mean((2, 4))
    return x.reshape(-1, x.shape[-1])
