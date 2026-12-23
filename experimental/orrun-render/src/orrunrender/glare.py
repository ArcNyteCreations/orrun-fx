# SPDX-License-Identifier: GPL-3.0-or-later
"""Glare: what a lens does to very bright things, on the finished linear picture. A small share of the light of every
pixel (``strength``) is spread over a halo and, with ``streaks``, along the points of a star. Nothing is added and
there is no threshold: a grey wall stays as it is, and only things much brighter than their surroundings show it.

The halo falls off as (r^2 + s^2)^-3/2, the inverse cube that Spencer, Shirley, Zimmerman and Greenberg measured for
scattering in the eye and lenses ("Physically-based glare effects for digital images", SIGGRAPH 1995), as the mean of a
tight and a wide one. Streaks are what the edges of an iris diffract: their length grows with the wavelength, so their
tips turn red."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REACH = 0.5  # how far a pixel's light goes, as a share of the picture's longer side
WAVES = (1.13, 1.0, 0.85)  # wavelength of R, G and B over green's: a streak's length a channel


@dataclass(frozen=True)
class Glare:
    """``strength``: the share of the light that is spread (0 = off, 0.05 a clean lens, 0.3 a misty one). ``size``:
    the radius that holds about half of the halo, as a share of the picture's longer side. ``streaks``: points of the
    star (0 = none; rounded to an even number, as opposite points come in pairs), ``angle``: its turn (degrees),
    ``streak_share``: how much of the spread light goes into the star."""

    strength: float = 0.0
    size: float = 0.03
    streaks: int = 0
    angle: float = 0.0
    streak_share: float = 0.3

    @property
    def on(self) -> bool:
        return self.strength > 0.0


def kernel(g: Glare, reach: int, long_side: int, channel: int = 1) -> np.ndarray:
    """(2 reach + 1, 2 reach + 1) float32 with sum 1: where one pixel's spread light lands in colour ``channel``."""
    c = np.arange(-reach, reach + 1, dtype=np.float32)
    r2 = c[None, :] ** 2 + c[:, None] ** 2
    halo = np.zeros_like(r2)
    for k in (0.3, 1.7):  # the tight and the wide one: half their light lies within ``size`` / 3 and 1.7 ``size``
        s = max(k * float(g.size) * long_side / np.sqrt(3.0), 0.35)
        p = (r2 + s * s) ** -1.5
        halo += 0.5 * p / p.sum(dtype=np.float64)
    halo[r2 > reach * reach] = 0.0
    halo /= halo.sum(dtype=np.float64)
    n = int(round(g.streaks / 2))
    share = min(max(float(g.streak_share), 0.0), 1.0)
    if n < 1 or share <= 0.0:
        return halo
    length = max(4.0 * float(g.size) * long_side * WAVES[channel], 1.0)
    fall = np.exp(-np.sqrt(r2) / length) / (1.0 + np.sqrt(r2) / (0.15 * length))
    star = np.zeros_like(r2)
    for i in range(n):
        a = np.deg2rad(g.angle) + np.pi * i / n
        off = -np.sin(a, dtype=np.float32) * c[None, :] - np.cos(a, dtype=np.float32) * c[:, None]  # (rows go down)
        star += np.exp(-0.5 * (off / 0.7) ** 2) * fall
    star[r2 > reach * reach] = 0.0
    star /= star.sum(dtype=np.float64)
    return ((1.0 - share) * halo + share * star).astype(np.float32)


def apply(img: np.ndarray, g: Glare) -> np.ndarray:
    """``img`` (h, w, 3), linear, with glare ``g``. Light that would leave the picture stays in its pixel, so an even
    picture stays even up to its edge."""
    img = np.asarray(img)
    if not g.on:
        return img
    import os

    from scipy import fft

    h, w = img.shape[:2]
    long_side = max(h, w)
    reach = max(int(REACH * long_side), 2)
    shape = (fft.next_fast_len(h + reach, real=True), fft.next_fast_len(w + reach, real=True))
    workers = os.cpu_count() or 1
    s = min(float(g.strength), 1.0)
    out = np.empty(img.shape, np.float32)
    spec = stay = None
    for c in range(3):
        if spec is None or g.streaks >= 2:  # (only the star differs between the colours)
            k = kernel(g, reach, long_side, c)
            pad = np.zeros(shape, np.float32)
            # centred on (0, 0), wrapping round; what lies beyond the padded picture never reaches it
            for sy, dy in ((slice(reach, None), slice(0, reach + 1)), (slice(0, reach), slice(-reach, None))):
                for sx, dx in ((slice(reach, None), slice(0, reach + 1)), (slice(0, reach), slice(-reach, None))):
                    pad[dy, dx] += k[sy, sx]
            spec = fft.rfft2(pad, workers=workers)
            one = np.zeros(shape, np.float32)
            one[:h, :w] = 1.0
            stay = 1.0 - fft.irfft2(fft.rfft2(one, workers=workers) * spec, shape, workers=workers)[:h, :w]
        x = np.nan_to_num(img[..., c].astype(np.float32), posinf=0.0, neginf=0.0)
        spread = fft.irfft2(fft.rfft2(x, shape, workers=workers) * spec, shape, workers=workers)[:h, :w]
        out[..., c] = (1.0 - s) * x + s * (spread + stay * x)
    return out
