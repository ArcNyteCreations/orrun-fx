# SPDX-License-Identifier: GPL-3.0-or-later
"""B19: a frame carries at most VIEW_POINTS particles of a hot liquid to the viewport (the Heatmap's temperature); water
is drawn by its surface."""

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("PySide6")

from orrunfx.app import snapshot as S  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.mark.usefixtures("vulkan")
def test_a_hot_liquid_brings_its_particles_and_their_heat(monkeypatch):
    e = Engine()
    e.set_tank([0, 0, 0], [0.3, 0.3, 0.3])
    e.create_object("liquid_body", "metal", lo=[0, 0, 0], hi=[0.3, 0.3, 0.1], cell=0.03, density=2400.0, material="aluminium", temperature=1000.0)
    e.step(1)
    n = len(e.sim.solvers["liquid"].positions())
    full = S.snapshot(e)
    assert len(full.points) == len(full.temps) == n and full.points_size > 0 and 900 < full.temps.mean() <= 1000.5
    monkeypatch.setattr(S, "VIEW_POINTS", max(1, n // 4))
    thin = S.snapshot(e)
    assert len(thin.points) <= n // 4 + 1 and np.array_equal(thin.points, full.points[:: -(-n // max(1, n // 4))])
    e.set_param("metal", "temperature", 0.0)
    e.step(1)
    assert S.snapshot(e).points is None and S.snapshot(e).liquid_surfaces
