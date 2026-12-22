# SPDX-License-Identifier: GPL-3.0-or-later
"""Hot gas weighs less (GasSettings.light_gas): a hot ball takes off as fast as one of its weight does in still air."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.gas.settings import Channel, GasSettings


@pytest.fixture(autouse=True)
def _device():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _take_off(light: bool, hot: float = 1200.0, radius: float = 0.2) -> float:
    """Mean acceleration of a hot ball let go in still air, in g."""
    from orrunfx.gas.vk import VkGasSolver

    s = VkGasSolver(GasSettings(lo=(-0.8,) * 3, hi=(0.8,) * 3, dx=0.05, ambient=300.0, light_gas=light, scalar_advection="conservative",
                                vorticity=0.0, pressure_tolerance=1e-5), [Channel("temperature", threshold=0.5)])
    g = s.grid
    g.set_tiles(g.tiles_in_box((-0.8,) * 3, (0.79,) * 3))
    x = (g.voxel_coords() + 0.5) * g.dx - 0.8
    ball = np.linalg.norm(x, axis=-1) < radius
    field = np.zeros(g.capacity * 512, np.float32)
    field[g.voxel_index(g.voxel_coords()[ball])] = hot
    g.set_field("temperature", field)
    if light:
        g.set_field("mass", -field / (300.0 + field))
    dt, n = 0.002, 10
    for _ in range(n):
        s.step(dt)
    x = (g.voxel_coords() + 0.5) * g.dx - 0.8
    ball = np.linalg.norm(x, axis=-1) < 0.7 * radius
    a = float(g.values("w").reshape(ball.shape)[ball].mean()) / (n * dt * 9.81)
    s.close()
    return a


def test_a_fire_gives_off_the_power_asked_for():
    """Heat and unburnt fuel in the air grow by exactly what the bed gives off (radiation off), swirls or not."""
    from orrunfx.gas import fire_gate as fg

    s = fg.fire(60.0, (0.15, 0.15, 0.04), 0.05, (0.6, 2.0), split=True, radiation=0.0, noise=0.0)
    held = []
    for _ in range(48):
        s.step(1 / 96)
        c = s.cg
        gas = (1.0 + c.values("mass")).astype(np.float64)
        held.append(float((gas * (c.values("temperature") + 1600.0 * c.values("fuel"))).sum()) * c.dx**3 * 1.177 * 1.005)
    s.close()
    assert held[-1] == pytest.approx(60.0 * 48 / 96, rel=0.03)
    assert held[-1] - held[23] == pytest.approx(60.0 * 24 / 96, rel=0.03)


def test_a_hot_ball_takes_off_as_its_weight_says():
    """Ball of density ratio r in still air: (1 - r) / (r + 1/2) g, the 1/2 being the air it has to move."""
    r = 300.0 / 1500.0
    assert _take_off(True) == pytest.approx((1 - r) / (r + 0.5), rel=0.15)
    assert _take_off(False) == pytest.approx((1 - r) / 1.5, rel=0.15)  # weighs as much as air: half as fast
