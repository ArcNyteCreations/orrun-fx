# SPDX-License-Identifier: GPL-3.0-or-later
"""The picture of a feather that its sheet wears: colours, and an alpha channel with soft edges (docs/FEATHERS.md "The picture").

Drawn from a :class:`~orrunfx.hair.feather.FeatherType` in sheet places: up the picture along the shaft, across it from the left edge
to the right. A vane is mostly closed. Its barbs show as fine lines, some let go of each other in a few narrow splits, the rim ends
barb by barb, and the base dissolves into down. Each type gets a few pictures beside each other, so that a coat doesn't repeat."""

from __future__ import annotations

import hashlib
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from .feather import EPS, FeatherType, smooth01

VERSION = 3  # part of a picture's name: a change to the drawing makes new ones
OUT = 1.12  # barbs are followed this far past their ends, so that the rim has room


@dataclass(frozen=True)
class Card:
    """How a type's pictures are drawn."""

    rows: int = 1536  # pixels along the shaft
    kinds: int = 3  # different pictures of one type
    splits: float = 2.0  # splits in each side of the vane, on average
    split_size: float = 1.0
    split_depth: float = 0.55
    gaps: float = 0.35  # how far barbs have let go of each other
    seed: int = 0


@dataclass(frozen=True)
class Sheet:
    """Where a picture lies: along ``low``..``high`` and across -``half``..``half`` (shares of the length)."""

    low: float
    high: float
    half: float
    path: str
    kinds: int
    reach: np.ndarray  # (kinds, 2, n) how far there is anything at n even places from low to high


def cache_dir() -> Path:
    from ..core.import_nodes import cache_dir as base

    return base().parent / "feathers"


def frame(t: FeatherType) -> tuple[float, float, float]:
    b = t.barbs
    low = float(b[..., 0].min()) - 0.01
    high = float(max(b[..., 0].max(), 1.0)) + 0.015
    return max(low, 0.0), high, float(np.abs(b[..., 1]).max()) * 1.1 + 0.004


# -- noise ----------------------------------------------------------------------------------------------------------------------
def _smooth_noise(rng: np.random.Generator, x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """-1..1, smooth, with ``nx`` x ``ny`` bumps over the unit square of (x, y)."""
    from scipy import ndimage as ND

    a = rng.uniform(-1.0, 1.0, (ny + 3, nx + 3))
    return ND.map_coordinates(a, [np.clip(y, 0, 1) * ny + 1, np.clip(x, 0, 1) * nx + 1], order=3, mode="nearest").astype(np.float32)


# -- the vane ---------------------------------------------------------------------------------------------------------------------
def _places(t: FeatherType, side: int, u: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which barb (0..1 from the vane's base to its tip) and how far out on it (0 shaft, 1 end) each place (u, x >= 0) of one side is;
    nan where no barb passes."""
    from scipy.interpolate import LinearNDInterpolator

    b = t.barbs[side].copy()
    b[..., 1] = np.abs(b[..., 1])
    B, M = b.shape[:2]
    out = b[:, -1:] + (b[:, -1:] - b[:, -2:-1]) * (OUT - 1.0) * (M - 1)
    b = np.concatenate([b, out], 1)
    # a barb before the first and one after the last, so that both ends of the vane are drawn as others are
    b = np.concatenate([2 * b[:1] - b[1:2], b, 2 * b[-1:] - b[-2:-1]], 0)
    k = np.arange(-1, B + 1) / (B - 1)
    s = np.append(np.linspace(0.0, 1.0, M), OUT)
    K, T = np.meshgrid(k, s, indexing="ij")
    f = LinearNDInterpolator(b.reshape(-1, 2), np.column_stack([K.ravel(), T.ravel()]))
    got = f(np.column_stack([u.ravel(), x.ravel()])).reshape(*u.shape, 2)
    return got[..., 0], got[..., 1]


def _split(rng, k: np.ndarray, t: np.ndarray, how: Card) -> tuple[np.ndarray, np.ndarray]:
    """(the barb that was there before the vane split, how open it is there: 0 no split .. 1 inside one)."""
    n = rng.poisson(how.splits) if how.splits > 0 else 0
    hole = np.zeros_like(k)
    moved = k.copy()
    for at in np.sort(rng.uniform(0.12, 0.97, n)):
        depth = np.clip(how.split_depth * rng.uniform(0.3, 1.5), 0.05, 0.97)
        width = 0.028 * how.split_size * rng.lognormal(-0.35, 0.6)
        open_ = 0.5 * width * np.clip((t - (1.0 - depth)) / depth, 0.0, 1.5) ** rng.uniform(1.0, 1.8)
        d = k - at - 0.15 * width * np.sin(5.0 * t + 6.0 * rng.random())
        side = np.where(d < 0, -1.0, 1.0)
        room = 5.0 * width  # barbs beside it are pushed together over this far
        a = np.abs(d)
        back = np.where(a < room, np.maximum(a - open_, 0.0) * room / np.maximum(room - open_, EPS), a)
        moved = moved + side * (back - a)
        edge = 0.0025
        hole = np.maximum(hole, smooth01((open_ - a) / edge * 0.5 + 0.5) * (open_ > 1e-4))
    return moved, hole


def _vane(t: FeatherType, u: np.ndarray, x: np.ndarray, side: int, rng, how: Card, near) -> tuple[np.ndarray, np.ndarray]:
    """(colour, alpha) of one side of the vane at a grid of places."""
    from scipy import ndimage as ND

    k, s = near
    there = np.isfinite(k)
    k, s = np.where(there, k, 0.0).astype(np.float32), np.where(there, s, 2.0).astype(np.float32)
    k0, hole = _split(rng, k, s, how)
    B, M = t.cd.shape[1:3]
    n = max(int(B * 2.4), 60)  # drawn barbs: finer than the ones that carry the shape
    line = k0 * n + 0.35 * _smooth_noise(rng, s, k0, 3, max(n // 9, 4))
    i = np.floor(line).astype(int)
    f = line - i
    own = rng.random((4, n * 3))
    pick = np.clip(i + n, 0, n * 3 - 1)
    # colours: a barb carries its own a little further out or in, so bands have a ragged, feathery edge
    slide = (own[0][pick] - 0.5) * 0.05 + 0.02 * _smooth_noise(rng, s, k0, 2, 14)
    ck = np.clip(k0 + slide * 0.5, 0, 1) * (B - 1)
    cs = np.clip(s + slide, 0, 1) * (M - 1)
    rgb = np.stack([ND.map_coordinates(t.cd[side, ..., c], [ck, cs], order=1, mode="nearest") for c in range(3)], -1)
    # pigment: soft clouds, long streaks that follow the barbs, each barb a touch lighter or darker, paler towards the rim
    cloud = _smooth_noise(rng, s, k0, 3, 9)
    streak = _smooth_noise(rng, s, k0, 3, 70)
    tone = 1.0 + 0.07 * cloud + 0.07 * streak + 0.11 * (own[1][pick] - 0.5) + 0.05 * (s - 0.4)
    # the relief of a barb: a lit side, a soft shade where the next one tucks in
    relief = 0.08 * np.cos(2 * np.pi * (f - 0.35)) - 0.12 * np.exp(-(((f - 0.97) / 0.12) ** 2))
    dense = np.hypot(*np.gradient(np.where(there, line, 0.0)))  # barbs a pixel: too fine to draw one by one, they blend
    seen = np.clip((0.45 - dense) / 0.2, 0.0, 1.0)
    near_shaft = np.exp(-((s / 0.05) ** 2))
    rgb = rgb * (tone * (1.0 + relief * seen) * (1.0 - 0.12 * near_shaft))[..., None]
    # alpha: closed; at the rim barbs end one by one, each in a point
    loose = np.interp(np.clip(k0, 0, 1), np.linspace(0, 1, B), t.loose[side])
    ends = 1.0 - 0.055 * own[2][pick] ** 2 - 0.035 * (0.5 + 0.5 * _smooth_noise(rng, s * 0, k0, 1, 22)) - 0.25 * how.gaps * (own[3][pick] > 0.985)
    tip = smooth01((ends - s) / 0.05 + 0.5)
    free = np.clip((s - (ends - 0.07 - 0.22 * how.gaps * own[0][pick])) / 0.12, 0.0, 1.0)  # near its end a barb stands by itself
    worn = np.clip(0.55 * _smooth_noise(rng, s, k0, 3, 40) + how.gaps - 0.6, 0.0, 0.6) * np.clip(2.0 * s - 0.4, 0, 1)
    body = 1.0 - np.clip(0.95 * free**1.3 + worn, 0.0, 0.96)
    a = np.abs(f - 0.5) * 2.0
    barb = smooth01((body - a) / 0.35 + 0.5 + 0.9 * np.maximum(body - 0.75, 0.0))
    alpha = (barb * seen + np.minimum(body * 1.1, 1.0) * (1.0 - seen)) * tip * (1.0 - hole)
    alpha = np.where(there & (k0 > -0.02) & (k0 < 1.03), alpha, 0.0) * (1.0 - smooth01((loose - 0.25) / 0.5))
    return np.clip(rgb, 0.0, 1.0), alpha


def _put_down(drops, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """(weight, weight times colour) in each pixel; a drop falls on the four pixels around it."""
    cover, colour = np.zeros(H * W), np.zeros((3, H * W))
    if drops:
        at, v = np.concatenate([d[0] for d in drops]), np.concatenate([d[1] for d in drops])
        cd = np.repeat([d[2] for d in drops], [len(d[1]) for d in drops], axis=0)
        whole = np.floor(at).astype(np.int64)
        part = at - whole
        for dy in (0, 1):
            for dx in (0, 1):
                y, x = whole[:, 0] + dy, whole[:, 1] + dx
                m = v * np.where(dy, part[:, 0], 1 - part[:, 0]) * np.where(dx, part[:, 1], 1 - part[:, 1])
                ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
                i = y[ok] * W + x[ok]
                cover += np.bincount(i, m[ok], H * W)
                for c in range(3):
                    colour[c] += np.bincount(i, m[ok] * cd[ok, c], H * W)
    return cover.reshape(H, W), colour.reshape(3, H, W)


def _down(t: FeatherType, low, high, half, H, W, rng) -> tuple[np.ndarray, np.ndarray]:
    """(colour, cover) of the loose barbs at the base: long waving threads with a haze of finer ones."""
    from scipy import ndimage as ND

    drops: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (places, weights, colour) of every thread, put down together
    B, M = t.cd.shape[1:3]
    px = H / (high - low)
    for side in range(2):
        for k in np.flatnonzero(t.loose[side] > 0.02):
            for _again in range(3):
                b, l = np.asarray(t.barbs[side, k]), float(t.loose[side, k])
                j = int(min(k + 1, B - 1))
                b = b + rng.random() * (t.barbs[side, j] - b)
                long = rng.uniform(0.65, 1.08)
                size = np.abs(b[-1, 1]) * long
                q = max(24, int(size * px * 1.5))
                s = np.linspace(0.0, 1.0, q)
                at = np.stack([np.interp(s * min(long, 1.0), np.linspace(0, 1, M), b[:, c]) for c in range(2)], -1)
                at[:, 0] += size * l * (0.16 * s * np.sin(rng.uniform(4, 9) * s + rng.uniform(0, 6.3)) + rng.normal(0, 0.13) * s**1.5)
                sway = np.gradient(at, axis=0)
                sway /= np.maximum(np.linalg.norm(sway, axis=1, keepdims=True), EPS)
                across = np.stack([-sway[:, 1], sway[:, 0]], -1)
                pts, wt = [at], [np.full(q, 0.9) * (1 - 0.5 * s)]
                fine = max(8, int(size * px * 1.1))  # barbules
                r = rng.integers(0, q, fine)
                reach = (0.014 + 0.02 * l) * rng.uniform(0.3, 1.0, fine) * (1.15 - s[r])
                w = np.linspace(0.05, 1.0, 10)[None]
                lean = rng.uniform(0.5, 1.4, fine)[:, None, None]
                hand = rng.choice([-1.0, 1.0], fine)[:, None, None]
                hair = at[r][:, None] + (reach[:, None] * w)[..., None] * (hand * across[r][:, None] + lean * sway[r][:, None])
                hair += (rng.normal(0, 0.0015, (fine, 1, 2)) * w[..., None] ** 2)
                pts.append(hair.reshape(-1, 2))
                wt.append(np.broadcast_to(0.32 * (1 - 0.5 * w), (fine, 10)).ravel())
                p, v = np.concatenate(pts), np.concatenate(wt) * (0.4 + 0.6 * l)
                y, x = (p[:, 0] - low) * px - 0.5, (p[:, 1] + half) / (2 * half) * W - 0.5
                drops.append((np.stack([y, x], -1), v, t.cd[side, k].mean(0) * rng.uniform(0.85, 1.15)))
    cover, colour = _put_down(drops, H, W)
    cover, colour = ND.gaussian_filter(cover, 0.5), ND.gaussian_filter(colour, (0, 0.5, 0.5))
    a = 1.0 - np.exp(-1.5 * cover)
    rgb = np.moveaxis(colour, 0, -1) / np.maximum(cover, 1e-9)[..., None]
    return np.clip(rgb * (0.86 + 0.18 * a)[..., None], 0, 1), a


def draw(t: FeatherType, how: Card, kind: int = 0) -> np.ndarray:
    """(H, W, 4) screen values, row 0 at the base: one picture of a type."""
    from scipy import ndimage as ND

    low, high, half = frame(t)
    H = int(how.rows)
    W = max(32, 2 * round(H * half / (high - low)))
    rng = np.random.default_rng([how.seed, kind, int.from_bytes(hashlib.sha1(t.name.encode()).digest()[:4], "big")])
    u = low + (np.arange(H) + 0.5) / H * (high - low)
    x = (np.arange(W // 2) + 0.5) / (W // 2) * half
    # which barb is where, worked out coarsely (it is smooth) and read finely
    hu, hx = max(H // 5, 40), max(W // 10, 24)
    cu, cx = np.linspace(u[0], u[-1], hu), np.linspace(0.0, x[-1], hx)
    rgb, alpha = np.zeros((H, W, 3)), np.zeros((H, W))
    U, X = np.meshgrid(u, x, indexing="ij")
    at = [(U - cu[0]) / (cu[-1] - cu[0]) * (hu - 1), X / cx[-1] * (hx - 1)]
    for side in range(2):
        got = _places(t, side, *np.meshgrid(cu, cx, indexing="ij"))
        near = []
        for v in got:
            bad = ~np.isfinite(v)
            i = ND.distance_transform_edt(bad, return_distances=False, return_indices=True)
            fine = ND.map_coordinates(v[i[0], i[1]], at, order=1)
            near.append(np.where(ND.map_coordinates(bad.astype(float), at, order=1) > 0.5, np.nan, fine))
        c, a = _vane(t, U, X, side, rng, how, near)
        put = np.s_[:, W // 2 - 1 :: -1] if side == 0 else np.s_[:, W // 2 :]
        rgb[put], alpha[put] = c, a
    if t.loose.max() > 0.05:
        c, a = _down(t, low, high, half, H, W, rng)
        over = alpha[..., None]
        total = alpha + a * (1 - alpha)
        rgb = np.where(total[..., None] > 1e-4, (rgb * over + c * (a * (1 - alpha))[..., None]) / np.maximum(total, 1e-4)[..., None], rgb)
        alpha = total
    # colours are carried out past the rim, so none of the empty background shows between pixels
    solid = alpha > 0.08
    if solid.any():
        i = ND.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        rgb = np.where(solid[..., None], rgb, rgb[i[0], i[1]])
    return np.concatenate([np.clip(rgb, 0, 1), np.clip(alpha, 0, 1)[..., None]], -1)


# -- kept on disk -------------------------------------------------------------------------------------------------------------------
def save(px: np.ndarray, path: Path) -> None:
    """(H, W, 4) screen values, row 0 at the bottom, as a PNG. Written beside its place first, so nobody reads half a picture."""
    from PySide6.QtGui import QImage, QImageWriter

    a = np.ascontiguousarray(np.rint(np.clip(px[::-1], 0, 1) * 255).astype(np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{uuid.uuid4().hex}.part")
    if not QImageWriter(str(tmp), b"PNG").write(QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format.Format_RGBA8888)):
        raise OSError(f"can't write {str(path)!r}")
    os.replace(tmp, path)


def keep(px: np.ndarray) -> str:
    """Put one picture among the kept ones; its path."""
    path = cache_dir() / f"own-{hashlib.sha1(np.rint(px * 255).astype(np.uint8).tobytes()).hexdigest()[:24]}.png"
    if not path.is_file():
        save(px, path)
    return str(path)


def sheet(t: FeatherType, how: Card) -> Sheet:
    """A type's pictures side by side in one file, drawn when they are not there yet. A traced feather has its photo."""
    from ..core import pictures

    low, high, half = frame(t)
    if t.picture and Path(t.picture).is_file():
        path, kinds = Path(t.picture), 1
    else:
        h = hashlib.sha1(repr((VERSION, t.name, astuple(how))).encode())
        for a in (t.barbs, t.cd, t.loose):
            h.update(np.round(np.asarray(a, float), 7).tobytes())
        path, kinds = cache_dir() / f"drawn-{h.hexdigest()[:24]}.png", how.kinds
        if not path.is_file():
            with ThreadPoolExecutor(kinds) as pool:
                save(np.concatenate(list(pool.map(lambda k: draw(t, how, k), range(kinds))), 1), path)
    cover = pictures.texels(pictures.source("image", str(path), "colour"))[..., 3]
    return Sheet(low, high, half, str(path), kinds, _reach(cover, kinds, half))


def _reach(cover: np.ndarray, kinds: int, half: float, n: int = 65) -> np.ndarray:
    from scipy import ndimage as ND

    H, W = cover.shape[0], cover.shape[1] // kinds
    out = np.zeros((kinds, 2, n))
    row = np.linspace(0, H - 1, n).round().astype(int)
    for k in range(kinds):
        a = cover[:, k * W : (k + 1) * W] > 0.02
        for side, m in enumerate((a[:, W // 2 - 1 :: -1] if W > 1 else a, a[:, W // 2 :])):
            far = np.where(m.any(1), m.shape[1] - m[:, ::-1].argmax(1), 0) / m.shape[1] * half
            out[k, side] = ND.maximum_filter1d(far, 2 * (H // n) + 1, mode="nearest")[row]
    return np.minimum(out * 1.02 + 0.002, half)
