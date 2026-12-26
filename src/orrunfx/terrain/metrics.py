# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain statistics: the same numbers for surveyed land and for ours (``scripts/terrain/preset_sheet.py`` puts them side by side),
so "looks eroded" becomes "falls where real landscapes do": slope distribution, hypsometric integral, drainage density and the concavity index of
the slope-area relation (Flint's law, S ~ A^-theta).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ..core import native

CHANNEL_AREA = 1.0e5  # m^2 drained before a cell counts as a channel (0.1 km^2)


def slope_deg(h: np.ndarray, dx: float) -> np.ndarray:
    gy, gx = np.gradient(h, dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def stats(h: np.ndarray, dx: float, channel_area: float = CHANNEL_AREA) -> dict:
    """Median and 90th percentile slope (deg), relief (m), hypsometric integral, drainage density (1/km) and
    concavity index theta for heights ``h`` on a grid of ``dx`` metres."""
    h = np.asarray(h, np.float64)
    s = slope_deg(h, dx)[1:-1, 1:-1]
    lo, hi = float(h.min()), float(h.max())
    one, none = np.ones_like(h), np.zeros_like(h)
    e = native.core("Erosion").Erosion(np.ascontiguousarray(h), dx, none, one, one, np.zeros(h.shape, bool), none, 1)
    lake = e.result()[2]
    every = e.channels(channel_area)  # each point: x, y, m^2 drained, the row it runs to
    net = every[every[:, 3] >= 0]
    to = every[net[:, 3].astype(int)]
    gone = np.hypot(to[:, 0] - net[:, 0], to[:, 1] - net[:, 1]) * dx
    i, j = (np.clip(np.rint(net[:, k]).astype(int), 0, n - 1) for k, n in ((0, h.shape[1]), (1, h.shape[0])))
    dry = ~np.isfinite(lake[j, i])
    dd = float(gone[dry].sum() / 1000.0 / (h.size * dx * dx / 1e6))
    # how steep the channels are, binned by log area, then a straight-line fit in log-log
    sl = (map_coordinates(h, [net[:, 1], net[:, 0]], order=1, mode="nearest") - map_coordinates(h, [to[:, 1], to[:, 0]], order=1, mode="nearest")) / np.maximum(gone, 1e-9)
    c = dry & (sl > 1e-4)
    theta = float("nan")
    if c.sum() > 50:
        la, ls = np.log10(net[c, 2]), np.log10(sl[c])
        bins = np.linspace(la.min(), la.max(), 12)
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
            m = (la >= b0) & (la < b1)
            if m.sum() >= 10:
                xs.append(np.median(la[m]))
                ys.append(np.median(ls[m]))
        if len(xs) >= 3:
            theta = float(-np.polyfit(xs, ys, 1)[0])
    return {"slope_median": float(np.median(s)), "slope_p90": float(np.percentile(s, 90)), "relief": hi - lo,
            "hypsometric": float((h.mean() - lo) / max(hi - lo, 1e-9)), "drainage_density": dd, "concavity": theta}


def shape_of(h: np.ndarray, side: float, n: int = 257) -> dict:
    """What a square of land ``side`` metres across is like on ``n`` samples a side, whatever its own grid, so two of one size compare:
    relief (m, from a plane laid through it: a survey square on a mountain's side falls by more than its landforms are high), the slopes that a tenth, half and nine tenths of it lie under (deg), and the share that is all but level. Where much of it is
    dead level (a sea, a lake), the slopes are those of the rest."""
    h = np.asarray(h, np.float64)
    k = np.linspace(0.0, 1.0, n)
    h = map_coordinates(h, np.meshgrid(k * (h.shape[0] - 1), k * (h.shape[1] - 1), indexing="ij"), order=1)
    s = slope_deg(h, side / (n - 1))
    land = s > 0.02
    if land.mean() < 0.93:
        s = s[land]
    p10, p50, p90 = np.quantile(s, (0.1, 0.5, 0.9))
    fall = np.linalg.lstsq(plane := np.stack([np.ones(h.size), *(q.ravel() for q in np.meshgrid(k, k))], -1), h.ravel(), rcond=None)[0]
    return {"relief": round(float(np.ptp(h.ravel() - plane @ fall)), 1), "p10": round(float(p10), 2), "median": round(float(p50), 2), "p90": round(float(p90), 2),
            "level": round(float((s < 3.0).mean()), 3)}


def spectrum_band_power(h: np.ndarray, dx: float, lo_wavelength: float, hi_wavelength: float) -> float:
    """Power of ``h`` (mean removed, Hann window) between two wavelengths in metres."""
    h = np.asarray(h, np.float64)
    h = h - h.mean()
    w = np.outer(np.hanning(h.shape[0]), np.hanning(h.shape[1]))
    F = np.abs(np.fft.fft2(h * w)) ** 2
    ky = np.fft.fftfreq(h.shape[0], dx)
    kx = np.fft.fftfreq(h.shape[1], dx)
    k = np.hypot(*np.meshgrid(kx, ky))
    m = (k >= 1.0 / hi_wavelength) & (k <= 1.0 / lo_wavelength)
    return float(F[m].sum())


def direction_lean(h: np.ndarray, dx: float) -> np.ndarray:
    """Which way slopes face more than the ways between, as two complex numbers: four ways and eight ways of the compass."""
    gy, gx = np.gradient(np.asarray(h, np.float64), dx)
    g = np.hypot(gx, gy)[2:-2, 2:-2]
    t = np.arctan2(gy, gx)[2:-2, 2:-2][g > 0.03]
    return np.array([np.exp(4j * t).mean(), np.exp(8j * t).mean()])


def direction_bias(h: np.ndarray, dx: float) -> tuple[float, float]:
    """How much more slopes face four and eight ways of the compass than the ways between: a grid shows here. Surveyed land has 0.01
    to 0.07 and 0.003 to 0.04 (tests/terrain/test_erosion.py)."""
    four, eight = np.abs(direction_lean(h, dx))
    return float(four), float(eight)
