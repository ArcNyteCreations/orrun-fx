# SPDX-License-Identifier: GPL-3.0-or-later
"""Quick plume gate on lavapipe (gas/plume_gate.py): a 6 kW heat source in still air on a coarse grid. The heat flux
through every plane above it stays the source's power, and the subgrid model widens the plume over the
no-model run. The published-number gate (Shabbir & George at D*/dx >= 10) runs on a 4090:
``python -m orrunfx.gas.plume_gate --full``."""

from __future__ import annotations

import pytest

pytest.importorskip("orrunfx.gas.vk")
from orrunfx.gas.plume_gate import run_plume  # noqa: E402


@pytest.fixture(autouse=True)
def _device_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


# max_tiles: the sides are open, so without a budget the smoke outside the measured box takes most of the time
QUICK = dict(q=6.0, dx=0.05, spin=1.5, t=3.0, half=0.5, top=1.2, near=3.0, far=12.0, max_tiles=48)


@pytest.mark.slow
def test_quick_plume_keeps_its_heat_and_the_subgrid_model_widens_it():
    les = run_plume(subgrid="deardorff", **QUICK)
    bare = run_plume(subgrid="none", turbulence=0.0, **QUICK)
    assert len(les.z) >= 4
    for z, h in zip(les.z, les.heat_kw):
        assert h == pytest.approx(6.0, rel=0.1), f"heat flux {h:.2f} kW at z {z} m"
    assert les.spread > 0.0
    assert les.spread > 1.3 * bare.spread, (les.spread, bare.spread)
