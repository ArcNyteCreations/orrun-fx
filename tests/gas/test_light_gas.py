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


def test_a_heater_gives_off_the_power_asked_for_in_gas_it_has_made_thin():
    from orrunfx.gas.settings import Source
    from orrunfx.gas.vk import VkGasSolver

    s = VkGasSolver(GasSettings(lo=(-0.6, -0.6, 0), hi=(0.6, 0.6, 2), dx=0.05, ambient=300.0, light_gas=True,
                                scalar_advection="conservative", vorticity=0.0), [Channel("temperature", threshold=0.5)])
    s.sources = [Source(shape=1, transform=(0, 0, 0.2, 0, 0, 0, 1), size=(0.1, 0.1, 0.1), values={}, heat_release=50.0)]
    for _ in range(48):
        s.step(1 / 96)
    c = s.cg
    kelvin = c.values("temperature").astype(np.float64)
    held = float(((1.0 + c.values("mass")) * kelvin).sum()) * c.dx**3 * 101325 / (287.05 * 300) * 1.005
    s.close()
    assert kelvin.max() > 600.0  # thin enough to tell
    assert held == pytest.approx(50.0 * 48 / 96, rel=0.03)


def test_oxygen_burning_takes_flow_map_air_and_catches_up_in_fire_steps():
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import GasDomain, GasSource, Scene

    def sim(**kw):
        sc = Scene()
        sc.add(GasDomain("air", lo=(-0.4, -0.4, 0), hi=(0.4, 0.4, 0.8), voxel_size=0.05, combustion="oxygen", **kw))
        sc.add(GasSource("bed", center=(0, 0, 0.1), size=(0.1, 0.1, 0.05), shape="box", fuel=1.0, temperature=700.0))
        return Simulation(sc)

    a = sim(velocity_advection="flow_map")
    a.step()
    assert a.solvers["gas"].oxygen and not a.solvers["gas"].gas.s.light_gas
    a.close()
    b = sim()
    b.step()
    gas = b.solvers["gas"]
    gas.missed, before = 0.25, gas.catch_up_steps
    gas.catch_up(0.25)
    assert gas.catch_up_steps - before >= 24  # 96 a second
    b.close()


def test_a_hot_ball_takes_off_as_its_weight_says():
    """Ball of density ratio r in still air: (1 - r) / (r + 1/2) g, the 1/2 being the air it has to move."""
    r = 300.0 / 1500.0
    assert _take_off(True) == pytest.approx((1 - r) / (r + 0.5), rel=0.15)
    assert _take_off(False) == pytest.approx((1 - r) / 1.5, rel=0.15)  # weighs as much as air: half as fast


def test_a_patchy_bed_gives_off_the_power_asked_for():
    """A patchy box bed dies away towards its rim; what it pours in is still its power."""
    from orrunfx.gas import fire_gate as fg
    from orrunfx.gas import vk

    s = fg.fire(65.0, (0.22, 0.22, 0.0125), 0.05, (0.6, 1.0), split=True, radiation=0.0, noise=1.0, noise_size=0.05)
    for _ in range(12):
        s.step(1 / 192)
    g = s.cg
    mass = 1.0 + g.values("mass").astype(np.float64)
    held = (mass * (g.values("temperature") + s.fuel_heat * g.values("fuel").astype(np.float64))).sum() * g.dx**3
    assert held * vk.air_density(s.s.ambient) * vk.CP_AIR / 1000.0 / s.time == pytest.approx(65.0, rel=0.05)
    s.close()
