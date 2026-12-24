# SPDX-License-Identifier: GPL-3.0-or-later
"""The night sky in the live view's path tracer (pt.slang), against the numpy sky, as test_night.py checks the film."""

import numpy as np
import pytest
from test_night import SKY, _blocks, _reference, _scene

pytest.importorskip("slangpy")


def test_the_live_view_draws_the_numpy_sky(view_dev):
    from orrunrender.slang import SlangRenderer

    sc = _scene(SKY)
    got, want = np.asarray(SlangRenderer(sc, "vulkan", device=view_dev).render(16, seed=3), np.float64)[..., :3], _reference(sc)
    assert got.mean() == pytest.approx(want.mean(), rel=0.03)
    a, b = _blocks(got), _blocks(want)
    assert np.abs(a - b).mean() / b.mean() < 0.06
