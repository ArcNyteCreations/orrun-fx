# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin that looks like marble (docs/plans/stone-hide.md): cloudy mineral bands and thin, faint veins painted into the colour of
whatever skin a body has. Light still goes through it as through skin. Everything is by place on the resting body, so the
bands stay on the skin as it moves."""

from __future__ import annotations

import copy
import hashlib
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
from typing import Any

import numpy as np

GROOVE = 0.010  # metres from stone to stone: skin in narrower grooves is dark
VERSION = 13  # raise it when the paint changes: painted skins are kept on disk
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


def round_eyes(p: np.ndarray, c: np.ndarray, m: dict, eyes: np.ndarray, seed: int) -> np.ndarray:
    """``c`` with the bright colour round the eyes (2, 3): black on the lids, melting slowly into the colour itself, widest and with
    yellow in it below the eye, and its edge toward the temple, all running out unevenly into what is there."""
    apart = np.linalg.norm(eyes[0] - eyes[1])
    size = apart * m["eye_size"]
    mid = eyes.mean(0)
    near = np.nonzero((np.abs(p - mid) < [1.6 * size, 1.1 * size, 0.9 * size]).all(1))[0]
    if not len(near):
        return c
    p, c = p[near], c.copy()
    q = np.asarray(p / apart, np.float32)
    wave = cloud(q * 5.0, seed + 90, 3)
    streak = cloud(q * [4.0, 4.0, 11.0], seed + 95, 3)
    full, light, edge, dark = (_to_linear(np.array(m[k], float)) for k in ("eye_colour", "eye_light", "eye_edge", "eye_dark"))
    for eye in eyes:
        side = np.sign(eye[0] - mid[0])
        x, y, z = (side * (p[:, 0] - eye[0]) / size, (p[:, 1] - eye[1]) / size, (p[:, 2] - eye[2]) / size)
        wide = np.where(x > 0, 0.66, 0.42)  # out to the temple, but not over the bridge of the nose
        high = np.where(z > 0, 0.30, 0.40)
        d = np.sqrt((x / wide) ** 2 + ((z + 0.03) / high) ** 2 + (np.maximum(np.abs(y) - 0.5, 0) / 0.4) ** 2) + 0.13 * wave
        much = _step(1.25, 0.85, d)
        out = np.clip(_step(0.5, 0.95, d) * (0.45 + 1.0 * np.clip(x / 0.45, 0, 1)) + 0.8 * streak * _step(0.35, 0.8, d), 0, 1)
        lid = 1 - _step(0.32, 1.02, d - 0.12 * np.clip(z / 0.3, 0, 1))  # black on the lids, slowly melting out; further up to the brow
        t = full * (1 - out[:, None]) + edge * out[:, None]
        # yellow in the orange toward the cheek, in licks
        low = _step(0.02, 0.24, -z) * _step(0.45, 0.85, d + 0.22 * streak) * _step(0.62, 0.25, x)
        low = np.clip(low * (0.85 + 0.6 * wave), 0, 1)[:, None]
        t = t * (1 - low) + light * low
        t = t * (1 + 0.25 * streak)[:, None]
        t = t * (1 - lid[:, None]) + dark * lid[:, None]
        k = (much * m["eyes"])[:, None]
        c[near] = c[near] * (1 - k) + np.clip(t, 0, 1) * k
    return c


LUMA = np.array([0.2126, 0.7152, 0.0722])


class Own:
    """The colours of a sculpted body's own skin, from places on it (n, 3) and what they show there (n, 3), linear."""

    def __init__(self, at: np.ndarray, colour: np.ndarray, reach: float = 0.025):
        from scipy.spatial import KDTree

        self.tree, self.colour, self.reach = KDTree(at), np.asarray(colour, float), reach
        self.key = hashlib.sha256(np.ascontiguousarray(at, float).tobytes() + self.colour.tobytes()).hexdigest()[:16]

    def over(self, p: np.ndarray, c: np.ndarray, much: float) -> np.ndarray:
        """``c`` with them on it, running out over ``reach`` where none are near."""
        far, i = self.tree.query(p, 8, distance_upper_bound=self.reach)
        near = np.nonzero(np.isfinite(far[:, 0]))[0]
        if not len(near):
            return c
        far, i, c = far[near], i[near], np.array(c, float)
        w = np.where(np.isfinite(far), np.exp(-0.5 * (far / np.maximum(0.7 * far[:, :1], 0.0005)) ** 2), 0)
        got = np.einsum("nk,nkc->nc", w / w.sum(1, keepdims=True), self.colour[np.minimum(i, len(self.colour) - 1)])
        k = (much * _step(self.reach, 0.4 * self.reach, far[:, 0]))[:, None]
        c[near] = c[near] * (1 - k) + got * k
        return c


def _step(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """0 at a, 1 at b, smoothly."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def paint(p: np.ndarray, below: np.ndarray, m: dict, seed: int = 0, eyes: np.ndarray | None = None, stones=None, own: Own | None = None) -> np.ndarray:
    """The colours (n, 3), linear, of skin that shows ``below`` at the resting places ``p`` (n, 3), metres. ``m``: ``hide.MARBLE``'s
    settings; ``eyes``: where its eyes are, (2, 3); ``stones``: those on it (``stone_field.Distance``); ``own``: the colours of
    the sculpted body it was made after."""
    q = np.asarray(p, np.float32) / np.float32(m["scale"])
    stone, vein = (_to_linear(np.array(m[k], float)) for k in ("colour", "vein_colour"))
    c = np.broadcast_to(stone, (len(q), 3))
    if m["veins"] > 0 and m["vein_places"] > 0:
        # a few places have veins, the rest is clean; there a vein runs where a noise passes nought and thins out with the next one
        much = noise(q * 0.33, seed + 85)
        edge = 0.62 - 1.24 * m["vein_places"]
        here = _step(edge, edge + 0.22, much)
        some = np.nonzero(here > 0)[0]
        line = np.zeros(len(q), np.float32)
        x = q[some]
        warp = np.stack([cloud(x * 1.4 + 31.0 * k, seed + 40 + k, 3) for k in range(3)], 1)
        for k, (size, wide) in enumerate(((0.8, 0.016), (1.9, 0.022))):
            n = cloud((x + 0.35 * warp) * size, seed + 80 + 10 * k, 2)
            runs = np.clip(0.5 + 1.4 * noise(x * 1.3, seed + 86 + 10 * k), 0, 1)
            line[some] = np.maximum(line[some], np.exp(-((n / wide) ** 2)) * runs * (1 - 0.45 * k))
        v = (m["veins"] * line * here)[:, None]
        c = c * (1 - v) + vein * v
    # the lips and folds of the skin beneath still show a little, its spots hardly
    below = np.asarray(below, float)
    c = c * np.clip(below.mean(1, keepdims=True) / USUAL, 0.4, 1.4) ** 0.12
    c = below + (np.clip(c, 0, 1) - below) * m["amount"]
    plain = c
    if own is not None and m["own"] > 0:
        c = own.over(np.asarray(p, float), c, m["own"])
    if eyes is not None and m["eyes"] > 0:
        c = round_eyes(np.asarray(p, float), c, m, eyes, seed)
    if stones is not None and m["grooves"] > 0:
        k = m["grooves"] * _step(GROOVE, 0.4 * GROOVE, stones.between(np.asarray(p, float), GROOVE))
        groove = _to_linear(np.array(m["groove_colour"], float))
        lit = c @ LUMA
        # what was painted darker than the groove already, such as the lids, stays so
        k = (k * (1 - _step(float(groove @ LUMA), 0.5 * float(groove @ LUMA), lit) * _step(0.95, 0.8, lit / np.maximum(plain @ LUMA, 1e-6))))[:, None]
        c = c * (1 - k) + groove * k
    return c


def key(m: dict, seed: int) -> str:
    import json

    return hashlib.sha256(json.dumps([VERSION, m, seed], sort_keys=True).encode()).hexdigest()[:20]


def vertex_colours(rest: np.ndarray, rgb: np.ndarray, m: dict, seed: int = 0, eyes: np.ndarray | None = None, stones=None, own: Own | None = None) -> np.ndarray:
    """(V, 3) uint8 sRGB for the live views, from what they showed."""
    return np.round(255 * _to_srgb(paint(rest, _to_linear(np.asarray(rgb, float) / 255.0), m, seed, eyes, stones, own))).astype(np.uint8)


def painted(st: Any, m: dict, seed: int = 0, exact: bool = False, eyes: np.ndarray | None = None, stones=None, own: Own | None = None):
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
        if shown is None or (exact and "colour" in chs):
            below = _to_linear(read("colour", t) / 255.0)
        else:
            e, d = read("skin_epi", t), read("skin_derm", t)
            below = shown(np.stack([np.log(np.clip(e[:, 0], lo[0], hi[0])), np.log(np.clip(d[:, 0], lo[1], hi[1]))], 1))
            if "colour" in chs and chs["colour"].default[0] >= 254:  # pigment painted over a creator's skin
                below = below * _to_linear(read("colour", t) / 255.0)
        return out.encode_texels(ch, (255 * _to_srgb(paint(p, below, m, seed, eyes, stones, own))).reshape(-1, n, 3))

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
