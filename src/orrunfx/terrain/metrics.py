# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain statistics: the same numbers for surveyed land and for ours (``scripts/terrain/preset_sheet.py`` puts them side by side),
so "looks eroded" becomes "falls where real landscapes do": slope distribution, hypsometric integral, drainage density and the concavity index of
the slope-area relation (Flint's law, S ~ A^-theta).
"""

from __future__ import annotations

import numpy as np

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
    _h, la, lake, _wear, _soil = e.result()
    a = np.exp(la)
    inner = np.zeros(h.shape, bool)
    inner[2:-2, 2:-2] = True
    chan = (a >= channel_area) & inner & ~np.isfinite(lake)
    area_km2 = inner.sum() * dx * dx / 1e6
    dd = float(chan.sum() * dx / 1000.0 / max(area_km2, 1e-9))
    # the steepest way down along channels, binned by log area, then a straight-line fit in log-log
    q = np.pad(h, 1, mode="edge")
    sl = np.max([(h - q[1 + j : 1 + j + h.shape[0], 1 + i : 1 + i + h.shape[1]]) / (dx * np.hypot(i, j)) for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j], axis=0).ravel()
    c = chan.ravel() & (sl > 1e-4)
    theta = float("nan")
    if c.sum() > 50:
        la, ls = np.log10(a.ravel()[c]), np.log10(sl[c])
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
