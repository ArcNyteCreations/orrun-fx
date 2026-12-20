# SPDX-License-Identifier: GPL-3.0-or-later
"""Quick vortex ring gate on lavapipe (gas/ring_gate.py): a Gaussian-core ring at R/dx 8 moves at Saffman's speed
(measured Gamma, R and a) within 10% with flow maps, and flow maps keep far more of its energy than MacCormack.
The full gate (R/dx 24, leapfrogging at 16) runs on a 4090: ``python -m orrunfx.gas.ring_gate --full``."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("orrunfx.gas.vk")
from orrunfx.gas.ring_gate import cores, ring_velocity, run_ring  # noqa: E402


@pytest.fixture(autouse=True)
def _device_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def test_the_core_measure_reads_back_the_ring_it_was_given():
    """Measured on the starting field itself (no solver): circulation, radius, height and core size."""
    dx, origin = 0.25 / 16, (-0.5, -0.5, 0.0)
    shape = (64, 64, 48)
    u, v, w = ring_velocity(shape, dx, origin, [(0.35, 0.25, 0.05, 1.0)])
    (c,) = cores(u, v, w, dx, origin)
    assert c.gamma == pytest.approx(1.0, rel=0.05)
    assert c.r == pytest.approx(0.25, rel=0.02)
    assert c.z == pytest.approx(0.35, abs=dx)
    assert c.a == pytest.approx(0.05, rel=0.1)
    assert np.isfinite(u).all()


@pytest.mark.slow
def test_quick_ring_moves_at_saffmans_speed_and_flow_maps_keep_it():
    fm = run_ring("flow_map", r_dx=8.0, radii=1.0)
    mc = run_ring("maccormack", r_dx=8.0, radii=1.0)
    assert fm.ratio == pytest.approx(1.0, abs=0.1), fm
    assert fm.energy_kept_per_radius > mc.energy_kept_per_radius + 0.2, (fm, mc)
