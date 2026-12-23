# SPDX-License-Identifier: GPL-3.0-or-later
"""Flow-map air motion on the simkit gas engine (Leapfrog Flow Maps; gas/vk.py _step_flow_map, gas.slang
gas_fm_pull): a wind carries air at its speed, forces carried along the map add up to what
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


def _solver(advection="flow_map", buoyancy=0.0, wind=(0.0, 0.0, 0.0)):
    st = GasSettings(lo=(0.0, 0.0, 0.0), hi=(0.64, 0.64, 0.64), dx=0.04, closed=0, buoyancy=buoyancy, vorticity=0.0,
                     wind=wind, scalar_advection="conservative", velocity_advection=advection, pad=0)
    s = vk.VkGasSolver(st, [Channel("temperature", threshold=-1.0)])  # every tile stays awake
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
    return s


INNER = (slice(4, -4),) * 3  # away from the edge of the tiles, where the air outside them is still


def test_a_wind_carries_a_warm_puff_at_its_speed_and_stays_divergence_free():
    """The domain has no box, so a uniform stream is the wind (still air outside the tiles would slow a stream set
    only inside them): a warm puff moves with the wind to 1%, the air's own motion stays zero, and the projected
    result stays divergence free."""
    s = _solver(wind=(0.3, 0.0, 0.0))
    try:
        g = s.grid
        x = (np.arange(g.shape[0]) + 0.5) * g.dx
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        warm = 30.0 * np.exp(-((X - 0.24) ** 2 + (Y - 0.32) ** 2 + (Z - 0.32) ** 2) / (2 * 0.05**2))
        g.set_dense("temperature", warm.astype(np.float32))
        for _ in range(2 * 5):
            s.step(1 / 48)
        assert s._fm_k == 0
        t = g.dense("temperature")
        moved = (t * X).sum() / t.sum() - (warm * X).sum() / warm.sum()
        assert moved == pytest.approx(0.3 * 10 / 48, rel=0.01)
        for c in "uvw":
            assert np.abs(g.dense(c)[INNER]).max() < 1e-3
        assert np.abs(s.divergence()).max() < 1e-3
    finally:
        s.close()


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
        s.s.flow_map_strain = 0.0  # (white noise strains so hard that the stretch limit would end the cycle first)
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


def test_swirls_gain_no_energy():
    """Gate M1 of docs/plans/sims-together.md, small: air swirling in a closed box can only slow down. Maps of a fixed
    length gave it 10 % more energy here; the full gate (64 and 128 voxels a side, 200 steps, and a plume) is
    gas/flow_map_stability_gpu.py."""
    from orrunfx.gas.flow_map_stability_gpu import LIMIT, box

    assert box(24, steps=40)["rise"] <= LIMIT
