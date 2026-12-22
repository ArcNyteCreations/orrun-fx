# SPDX-License-Identifier: GPL-3.0-or-later
"""The saved scene for sims without a box (tests/data/scenes/format19-open-smoke-and-sand.orrun,
docs/plans/sims-cache-boxless.md): a warm puff and a sand pile whose domains' corners are no walls. The smoke rises
past the gas domain's top, the sand runs out past the MPM domain's sides, and nothing stops either."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import Engine

SCENE = Path(__file__).parent.parent / "data" / "scenes" / "format19-open-smoke-and-sand.orrun"


@pytest.fixture
def vulkan():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def test_smoke_and_sand_leave_their_domains_corners(vulkan):
    e = Engine()
    e.load_scene(str(SCENE))
    air, box = e.scene.gas_domains[0], e.scene.mpm_domains[0]
    e.step(frames=36)
    gas = e.sim.solvers["gas"].gas
    g = gas.grid
    top = (g.active_tiles()[:, 2].max() + 1) * 8 * g.dx + g.origin[2]
    assert top > air.hi[2] + 0.1  # the puff rose out through the domain's top
    x = e.sim.solvers["mpm"].c.read("x")
    assert (x[:, 0] > box.hi[0]).any() and (x[:, 0] < box.lo[0]).any()  # the pile ran out past both sides
    assert np.isfinite(x).all() and (x[:, 2] > -0.02).all()  # the ground held it
