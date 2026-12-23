# SPDX-License-Identifier: GPL-3.0-or-later
"""Glare: spreads light without adding any, leaves an even picture alone, and puts it where the formula says."""

import numpy as np
import pytest

from orrunrender.glare import Glare, apply, kernel


def test_an_even_picture_and_zero_strength_change_nothing():
    img = np.full((60, 100, 3), 0.4, np.float32)
    assert np.allclose(apply(img, Glare(0.3, streaks=6)), img, atol=1e-5)
    noise = np.random.default_rng(1).random((20, 30, 3)).astype(np.float32)
    assert apply(noise, Glare()) is noise


@pytest.mark.parametrize("streaks", [0, 6])
def test_light_is_moved_not_added(streaks):
    img = np.zeros((201, 201, 3), np.float32)
    img[100, 100] = 1000.0
    out = apply(img, Glare(0.2, streaks=streaks))
    assert out.sum((0, 1)) == pytest.approx([1000.0] * 3, rel=1e-3)
    assert out[100, 100, 0] == pytest.approx(800.0, rel=0.08)
    assert out.min() > -1e-3


def test_it_is_the_plain_convolution():
    """The FFT against the sum over every pixel, on an uneven picture whose sides differ."""
    rng = np.random.default_rng(2)
    img = (rng.random((13, 22, 3)) ** 6 * 50.0).astype(np.float32)
    g = Glare(0.4, size=0.1, streaks=4, angle=20.0)
    out = apply(img, g)
    h, w = img.shape[:2]
    for c in range(3):
        k = kernel(g, 11, 22, c)
        want = np.zeros((h, w))
        for y in range(h):
            for x in range(w):
                got = 0.0
                kept = 1.0
                for v in range(h):
                    for u in range(w):
                        if abs(y - v) <= 11 and abs(x - u) <= 11:
                            got += img[v, u, c] * k[y - v + 11, x - u + 11]
                            kept -= k[y - v + 11, x - u + 11]
                want[y, x] = 0.6 * img[y, x, c] + 0.4 * (got + kept * img[y, x, c])
        assert np.allclose(out[..., c], want, atol=2e-4 * img.max())


def test_the_star_points_where_it_should():
    img = np.zeros((301, 301, 3), np.float32)
    img[150, 150] = 1000.0
    out = apply(img, Glare(0.3, streaks=4, angle=30.0, streak_share=0.8))[..., 1]

    def at(deg, r=60):
        a = np.deg2rad(deg)
        return out[int(round(150 - r * np.sin(a))), int(round(150 + r * np.cos(a)))]

    for on, off in ((30, 0), (120, 75), (210, 165), (300, 345)):
        assert at(on) > 5.0 * at(off)
