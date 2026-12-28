# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled sample loops of the sounds against the same sums written out in numpy."""

import numpy as np
import pytest

from orrunfx.core import native

RNG = np.random.default_rng(5)


def test_modes_ring_as_their_recurrence_says():
    k, n = 21, 900  # more modes than the sum has parts
    r, w = RNG.uniform(0.98, 0.999, k), RNG.normal(size=k)
    c = r * np.cos(RNG.uniform(0.05, 2.5, k))
    hits = np.array([0, 40, 40, 700, 5000])  # two at once, and one after the end
    now, before = RNG.normal(size=(5, k)), RNG.normal(size=(5, k))
    damp, drive, gain = RNG.uniform(0.9, 1.0, n), RNG.normal(size=n), RNG.normal(size=k)
    y0, y1, want = np.zeros(k), np.zeros(k), np.zeros(n)
    for s in range(n):
        y0, y1 = y0 + now[hits == s].sum(0), y1 + before[hits == s].sum(0)
        want[s] = w @ y0
        y0, y1 = damp[s] * (2 * c * y0 - damp[s] * r * r * y1) + gain * drive[s], y0
    ring = native.core("ring_modes").ring_modes
    assert ring(r, c, w, hits, now, before, damp, drive, gain) == pytest.approx(want, abs=1e-11)
    assert not ring(r, c, w, hits[:0], now[:0], before[:0], damp).any()
    for wrong in ((r, c[1:], w, hits, now, before, damp), (r, c, w, hits, now[1:], before, damp),
                  (r, c, w, hits, now, before, damp, drive), (r, c, w, hits, now, before, damp, drive[1:], gain)):  # fmt: skip
        with pytest.raises(ValueError):
            ring(*wrong)


def test_bubbles_sing_as_their_formula_says():
    rate, n = 48_000.0, 9_000  # the sum is made in runs of 4,096 samples
    rows = np.stack([RNG.uniform(-0.01, 0.2, 60), RNG.uniform(300, 9000, 60), RNG.uniform(40, 900, 60),
                     RNG.uniform(0, 60, 60), RNG.normal(size=60)], 1)  # fmt: skip
    t = np.arange(n) / rate - rows[:, :1]
    want = rows[:, 4:] * np.exp(-rows[:, 2:3] * t) * np.sin(2 * np.pi * rows[:, 1:2] * (t + 0.5 * rows[:, 3:4] * t * t))
    want = np.where(t >= 0, want, 0).sum(0)
    ring = native.core("ring_bubbles").ring_bubbles
    # each stops 60 dB down; those born before the first sample are heard from there
    assert np.abs(ring(rows, rate, n) - want).max() < 1.5e-3 * np.abs(rows[:, 4]).sum()
    assert len(ring(rows, rate, 0)) == 0
    for wrong in (rows[:, :4], np.where(rows == rows[3, 2], 0.0, rows), np.where(rows == rows[3, 1], np.nan, rows)):
        with pytest.raises(ValueError):
            ring(wrong, rate, n)


def test_folding_water_is_what_every_pair_adds_up_to():
    x, v, reach = RNG.uniform(-1, 1, (700, 3)), RNG.normal(size=(700, 3)), 0.31
    d, e = x[:, None] - x[None], v[:, None] - v[None]
    r, s = np.linalg.norm(d, axis=2), np.linalg.norm(e, axis=2)
    near = (r < reach) & (r > 0)
    pair = (s - (d * e).sum(2) / np.where(near, r, 1)) * (1 - r / reach)
    fold = native.core("water_folding").water_folding
    folding, count = fold(x, v, reach)
    assert folding == pytest.approx((pair * near).sum(1), rel=1e-12)
    assert np.array_equal(count, near.sum(1))
    for wrong in ((x, v[1:], reach), (x, v, 0.0), (np.where(x == x[0, 0], np.nan, x), v, reach)):
        with pytest.raises(ValueError):
            fold(*wrong)
