# SPDX-License-Identifier: GPL-3.0-or-later
"""The snow surfaces' numbers (look/ground.py): how white each kind is, and what of its grain is shaded."""

import numpy as np
import pytest

from orrunfx.look import ground as GD


@pytest.mark.parametrize(("name", "low", "high"), [("fresh snow", 0.85, 0.95), ("packed snow", 0.75, 0.88), ("old snow", 0.4, 0.75)])
def test_each_kind_is_as_white_as_measured(name, low, high):
    col = GD._made_snow(name, 512)[0].reshape(-1, 3).mean(0)
    assert low <= col @ [0.2126, 0.7152, 0.0722] <= high


def test_fine_grain_is_not_shaded_by_its_own_slope_but_lumps_are():
    res = 1024
    _c, s, _r, h = GD._made_snow("old snow", res)
    m = GD.MATERIALS["old snow"]
    bare = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * m.height * res / m.metres / 2
    a, b = (np.abs(np.fft.rfft2(v)) ** 2 for v in (s[..., 0], bare))
    f = np.hypot(np.fft.fftfreq(res, 1 / res)[:, None], np.fft.rfftfreq(res, 1 / res)[None])
    kept = [float(np.sqrt(a[on].sum() / b[on].sum())) for on in ((f > 2) & (f < 6), (f > 150) & (f < 400))]
    assert kept[0] > 0.6 and kept[1] < 0.2
