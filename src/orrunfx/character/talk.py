# SPDX-License-Identifier: GPL-3.0-or-later
"""How the head moves with a voice. People's heads are never still while they talk: they dip on the stressed syllables, wander a
few degrees between them, and lift with the breath before the first word.

``head_turns`` reads the stresses from the loudness of the recording, so the same line always gives the same motion."""

from __future__ import annotations

import numpy as np

NOD = 3.2  # degrees the head dips on the strongest syllable
WANDER = (2.0, 0.9)  # degrees the head drifts: sideways, up and down
BREATH = 1.6  # degrees it lifts with the breath before the line
BREATH_SECONDS = 0.45
SYLLABLE = 0.22  # seconds: stresses closer than this are one
RATE = 100.0  # loudness readings a second


def loudness(x: np.ndarray, rate: float, smooth: float = 0.05) -> np.ndarray:
    """RATE readings a second, 0 silent to 1 the loudest, evened out over ``smooth`` seconds."""
    from scipy.ndimage import gaussian_filter1d

    x = np.asarray(x, float)
    n = max(1, int(np.ceil(len(x) / rate * RATE)))
    at = np.minimum((np.arange(len(x)) / rate * RATE).astype(int), n - 1)
    power = np.bincount(at, x**2, n) / np.maximum(np.bincount(at, minlength=n), 1)
    e = gaussian_filter1d(np.sqrt(power), smooth * RATE)
    return e / max(float(e.max()), 1e-9)


def stresses(e: np.ndarray) -> list[tuple[float, float]]:
    """(seconds, strength 0 to 1) of the syllables that stand out."""
    from scipy.signal import find_peaks

    at, _ = find_peaks(np.r_[0.0, e, 0.0], height=0.25, prominence=0.12, distance=max(1, int(SYLLABLE * RATE)))
    return [(float(i - 1) / RATE, float(e[i - 1])) for i in at]


def head_turns(x: np.ndarray, rate: float, times: np.ndarray, seed: int = 0) -> np.ndarray:
    """(T, 2) degrees (towards the person's left, up) the head turns at ``times`` seconds after the line's start (negative:
    before it). Zero well before and after the line."""
    times = np.asarray(times, float)
    long = len(x) / float(rate)
    e = loudness(x, rate)
    r = np.random.default_rng(seed)
    out = np.zeros((len(times), 2))
    for t, strong in stresses(e):  # down quickly, back slowly
        d = times - t
        out[:, 1] -= NOD * strong * r.uniform(0.7, 1.0) * np.where(d < 0, np.exp(-((d / 0.10) ** 2)), np.exp(-((d / 0.20) ** 2)))
    inside = np.clip(np.minimum(times / 0.4, (long + 0.5 - times) / 0.5), 0.0, 1.0)
    inside = inside * inside * (3 - 2 * inside)
    for k, most in enumerate(WANDER):  # two slow waves that never line up
        a, b = r.uniform(0, 2 * np.pi, 2)
        out[:, k] += inside * most * (0.65 * np.sin(2 * np.pi * 0.31 * times + a) + 0.35 * np.sin(2 * np.pi * 0.73 * times + b))
    d = times + 0.12  # the breath is in just before the first word
    out[:, 1] += BREATH * np.exp(-((d / np.where(d < 0, BREATH_SECONDS / 2, 0.18)) ** 2))
    return out


__all__ = ["BREATH_SECONDS", "head_turns", "loudness", "stresses"]
