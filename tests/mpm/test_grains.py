# SPDX-License-Identifier: GPL-3.0-or-later
"""Render grains of MPM sand (orrunfx.mpm.grains): seeded round their particles, they follow them as the material
moves and never leave their particle's ball."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


def test_grains_follow_their_particles():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_surface import _ball, _device

    from orrunfx.mpm.grains import RenderGrains

    core, sp, rad, n = _ball(_device())
    k, r = 4, 0.6 * sp
    g = RenderGrains(core, 0, n, k, r)
    pos, shade = g.read()
    x = core.read("x")
    d = np.linalg.norm(pos - np.repeat(x, k, 0), axis=1)
    assert pos.shape == (n * k, 3) and d.max() <= r * 1.0001 and 0.65 * r < d.mean() < 0.85 * r  # uniform in the ball
    assert 0.0 <= shade.min() and shade.max() <= 1.0 and abs(float(shade.mean()) - 0.5) < 0.02
    for _ in range(3):
        core.run(1 / 24)
        g.update(1 / 24)
    pos, _ = g.read()
    x = core.read("x")
    d = np.linalg.norm(pos - np.repeat(x, k, 0), axis=1)
    assert x[:, 2].mean() < 0.1 + rad - 0.05  # it fell
    assert d.max() <= 1.05 * r and abs(float(pos[:, 2].mean() - x[:, 2].mean())) < 0.05 * sp
    core.close()
