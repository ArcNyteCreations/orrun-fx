# SPDX-License-Identifier: GPL-3.0-or-later
"""Phasor-noise ravines: close-up amplification of a coarse terrain (docs/plans/terrain.md, decision 4).

Reimplemented from the papers (Tricard et al. 2019 "Procedural phasor noise", Grenier et al. 2024 "Real-time
terrain enhancement with controlled procedural patterns"); the public reference code is AGPL and was not used.

A phasor field is a sum of Gabor-like kernels ``w(|x - x_k|) exp(i (2 pi f w . (x - x_k) + phi_k))``; its phase
``atan2(Im, Re)`` sweeps evenly from -pi to pi across each stripe whatever the kernel density, so a profile on the
phase draws clean ravines. The wave direction ``w`` is perpendicular to the (smoothed) downslope direction, so
the ravines run downhill. Kernels sit on a hashed jittered grid; the window is a compact polynomial instead of a
Gaussian, so only the 3 x 3 neighbouring cells count. Frequencies step up by about 3x per octave (Horton's
ratio). Every operation is IEEE exact (``fmath``), so the result is a pure function of world position.
"""

from __future__ import annotations

import numpy as np

from ..core import native
from .fmath import TAU, fatan2, fcos, fexp, flog, fsin, hash2, rehash, smoothstep, unit

KERNELS_PER_CELL = 2


def phasor(x, y, wx, wy, wavelength: float, seed: int, salt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Phase in (-pi, pi] and magnitude of the phasor field of ``wavelength`` metres with unit wave direction
    (wx, wy) at each point."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    radius = 2.0 * wavelength  # kernel window radius: two stripes either side; also the kernels' grid
    f = TAU / wavelength
    re, im = _sums(x, y, wx, wy, f, radius, seed, salt)
    return fatan2(im, re), np.sqrt(re * re + im * im)


def _sums(x, y, wx, wy, f: float, cell: float, seed: int, salt: int, use_native: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The kernels' real and imaginary sums at each point."""
    radius = cell
    if native.wants("phasor_sums", use_native):
        a = np.broadcast_arrays(x, y, wx, wy)
        core = native._core
        assert core is not None
        re, im = core.phasor_sums(*(np.ascontiguousarray(v, np.float64).ravel() for v in a), float(f), float(cell),
                                  (seed * 0xC2B2AE3D + salt * 0x27D4EB2F) & 0xFFFFFFFF)
        return re.reshape(a[0].shape), im.reshape(a[0].shape)
    cx, cy = np.floor(x / cell), np.floor(y / cell)
    ix, iy = cx.astype(np.int64), cy.astype(np.int64)
    re = np.zeros(np.broadcast(x, y).shape)
    im = np.zeros_like(re)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            h = hash2(ix + dx, iy + dy, seed, salt)
            for k in range(KERNELS_PER_CELL):
                h1 = rehash(h, 3 * k + 1)
                h2 = rehash(h1, 3 * k + 2)
                h3 = rehash(h2, 3 * k + 3)
                kx = (cx + dx + unit(h1)) * cell
                ky = (cy + dy + unit(h2)) * cell
                ox, oy = x - kx, y - ky
                d2 = (ox * ox + oy * oy) / (radius * radius)
                w = np.clip(1.0 - d2, 0.0, 1.0)
                w = w * w
                ph = f * (wx * ox + wy * oy) + TAU * unit(h3)
                re = re + w * fcos(ph)
                im = im + w * fsin(ph)
    return re, im


def profile(phase: np.ndarray, sharpness: float) -> np.ndarray:
    """Ravine profile on the phase: V-shaped valleys at phase 0, rounded crests at +-pi, zero mean."""
    t = np.abs(phase) * (1.0 / np.pi)
    p = float(sharpness)
    q = 1.0 - t
    qp = q * q if p == 2.0 else fexp(p * flog(q))
    return 1.0 - qp - p / (p + 1.0)


def amplify(x, y, gx, gy, p: dict, seed: int, amp_mask=None, step: float = 0.0) -> np.ndarray:
    """Height added by ravine octaves at (x, y). (gx, gy) is the smoothed coarse slope (dz/dx, dz/dy). Octaves
    shorter than two ``step`` (the sample spacing; 0 = keep all) are left out."""
    g = np.sqrt(gx * gx + gy * gy)
    # wave direction across the slope; flat ground falls back to a fixed direction
    ang = np.radians(float(p.get("angle", 0.0)))
    fx, fy = -np.sin(ang), np.cos(ang)
    have = g > 1e-6
    wx = np.where(have, -gy / np.where(have, g, 1.0), fx)
    wy = np.where(have, gx / np.where(have, g, 1.0), fy)
    if p.get("orientation", "flow") == "fixed":
        wx = np.full_like(g, fx)
        wy = np.full_like(g, fy)
    slope_gain = smoothstep(0.02, 0.2, g)  # ravines on slopes, little on flats
    lam = float(p["wavelength"])
    amp = float(p["amplitude"])
    sharp = float(p.get("sharpness", 2.0))
    out = np.zeros(np.broadcast(x, y).shape)
    for o in range(int(p.get("octaves", 3))):
        if lam < 2.0 * step:
            break
        ph, _mag = phasor(x, y, wx, wy, lam, seed, 7000 + o)
        out = out + amp * profile(ph, sharp)
        lam /= float(p.get("ratio", 3.0))
        amp /= float(p.get("ratio", 3.0)) ** float(p.get("roughness", 0.8))
    out = out * slope_gain
    if amp_mask is not None:
        out = out * amp_mask
    return out
