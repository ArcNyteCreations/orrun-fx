# SPDX-License-Identifier: GPL-3.0-or-later
"""Flow-map air motion on the simkit gas engine (Leapfrog Flow Maps; gas/vk.py _step_flow_map, gas.slang
gas_fm_pull): a uniform stream behaves as MacCormack's does, forces carried along the map add up to what
stepping them adds, the projected result stays divergence free, and a change of step size closes the cycle."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.gas.settings import Channel, GasSettings

vk = pytest.importorskip("orrunfx.gas.vk")


@pytest.fixture(autouse=True)
def _device_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _solver(advection="flow_map", buoyancy=0.0):
    st = GasSettings(lo=(0.0, 0.0, 0.0), hi=(0.64, 0.64, 0.64), dx=0.04, closed=0, buoyancy=buoyancy, vorticity=0.0,
                     scalar_advection="conservative", velocity_advection=advection, pad=0)
    s = vk.VkGasSolver(st, [Channel("temperature", threshold=-1.0)])  # every tile stays awake
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
    return s


INNER = (slice(4, -4),) * 3  # away from the open sides, where the air outside the box is still


def test_a_uniform_stream_matches_maccormack_and_stays_divergence_free():
    """A uniform stream through an open box (the still air outside slows it at the sides, the same for both): after
    two cycles the flow-map velocity matches MacCormack's within 8% (the most near the sides: the B-spline reads
    reach a voxel further into the still air) and stays divergence free."""
    out = {}
    for adv in ("flow_map", "maccormack"):
        s = _solver(adv)
        try:
            g = s.grid
            g.set_dense("u", np.full(g.shape, 0.3, np.float32))
            for _ in range(2 * 5):
                s.step(1 / 48)
            assert s._fm_k == 0
            out[adv] = [g.dense(c)[INNER] for c in "uvw"]
            assert np.abs(s.divergence()).max() < 1e-3
        finally:
            s.close()
    for a, b in zip(out["flow_map"], out["maccormack"], strict=True):
        assert np.abs(a - b).max() < 0.08 * 0.3


def test_forces_along_the_map_add_up_like_stepped_forces():
    """Uniform warm air in an open box accelerates uniformly: after two cycles the flow-map velocity (forces carried
    along the map) matches MacCormack's (forces added each step) to 0.5%."""
    w = {}
    for adv in ("flow_map", "maccormack"):
        s = _solver(adv, buoyancy=1.0)
        try:
            s.grid.set_dense("temperature", np.full(s.grid.shape, 30.0, np.float32))
            for _ in range(2 * 5):
                s.step(1 / 48)
            w[adv] = float(s.grid.dense("w")[INNER].mean())
        finally:
            s.close()
    assert w["maccormack"] > 0.1
    assert w["flow_map"] == pytest.approx(w["maccormack"], rel=0.005)


def test_a_new_step_size_closes_the_cycle():
    s = _solver()
    try:
        g = s.grid
        rng = np.random.default_rng(3)
        for c in "uvw":
            g.set_dense(c, rng.normal(0.0, 0.2, g.shape).astype(np.float32))
        for _ in range(3):
            s.step(1 / 48)
        assert s._fm_k == 3
        s.step(1 / 96)
        assert s._fm_k == 1 and s._fm_dt == pytest.approx(1 / 96)
        assert s.nonfinite() == 0
        assert np.abs(s.divergence()).max() < 1e-2 * np.abs(g.dense("u")).max() / g.dx
    finally:
        s.close()
