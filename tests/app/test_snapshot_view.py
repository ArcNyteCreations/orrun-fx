# SPDX-License-Identifier: GPL-3.0-or-later
"""B19: a frame carries at most VIEW_POINTS fluid particles to the viewport, gathered on the solver's device, so a
big fluid never copies every position and velocity to the host each frame."""

import numpy as np
import pytest

warp = pytest.importorskip("warp")
pytest.importorskip("PySide6")

from orrunfx.app import snapshot as S  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


def _arrays(n):
    r = np.random.default_rng(1)
    x, v = r.random((n, 3), np.float32), r.random((n, 3), np.float32)
    return x, v, warp.array(x, dtype=warp.vec3, device="cpu"), warp.array(v, dtype=warp.vec3, device="cpu")


def test_under_the_cap_every_particle_is_drawn():
    x, v, X, V = _arrays(1001)
    p, s = S.fluid_view(X, V, cap=5000)
    assert np.array_equal(p, x)
    np.testing.assert_allclose(s, np.linalg.norm(v, axis=1), rtol=1e-6)


def test_over_the_cap_every_kth_particle_is_drawn_the_same_ones_each_frame():
    x, v, X, V = _arrays(1001)
    p, s = S.fluid_view(X, V, cap=100)
    assert len(p) <= 100 and np.array_equal(p, x[::11])  # ceil(1001 / 100) = 11
    np.testing.assert_allclose(s, np.linalg.norm(v[::11], axis=1), rtol=1e-6)
    assert S.fluid_view(X[:0], V[:0], cap=100)[0].shape == (0, 3)


@pytest.mark.usefixtures("vulkan")
def test_a_snapshot_says_how_many_particles_there_are(monkeypatch):
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    e.step(1)
    n = len(e.sim.solvers["fluid"].x)
    full = S.snapshot(e)
    assert full.points_total == n == len(full.points)
    monkeypatch.setattr(S, "VIEW_POINTS", max(1, n // 4))
    thin = S.snapshot(e)
    assert thin.points_total == n and len(thin.points) <= n // 4 + 1
    assert np.array_equal(thin.points, full.points[:: -(-n // max(1, n // 4))])
