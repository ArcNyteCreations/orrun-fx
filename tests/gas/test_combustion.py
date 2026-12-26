# SPDX-License-Identifier: GPL-3.0-or-later
"""Combustion and turbulence: fuel burns only when hot, energy and soot add up, fire pushes air."""

import numpy as np
import pytest

from orrunfx.gas.settings import Channel, GasSettings, Source
from orrunfx.gas.vk import VkCombustion, VkGasSolver, VkTurbulence

pytestmark = pytest.mark.usefixtures("vulkan")
CH = [Channel("density"), Channel("temperature", threshold=0.5), Channel("fuel"), Channel("flame", decay=1 / 0.1)]


def solver(**kw):
    st = dict(lo=(0, 0, 0), hi=(0.8, 0.8, 1.2), dx=0.05, vorticity=0.0)
    st.update(kw)
    return VkGasSolver(GasSettings(**st), CH)


def once(s, what, dt):
    """One reaction or force alone, for a step of ``dt``."""
    pl = s.r.plan()
    what(s, pl, dt)
    pl.run()


def fill(s, **values):
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
    for name, v in values.items():
        s.grid.set_dense(name, np.full(s.grid.shape, v, np.float32))


def test_cold_fuel_does_not_burn():
    s = solver()
    fill(s, fuel=1.0, temperature=100.0)
    once(s, VkCombustion(ignition=350.0), 0.05)
    assert s.grid.values("fuel").min() == 1.0
    assert s.grid.values("flame").max() == 0.0


def test_burning_adds_up():
    s = solver()
    fill(s, fuel=1.0, temperature=600.0)
    c = VkCombustion(ignition=350.0, ignition_range=100.0, burn_rate=10.0, heat=1000.0, soot=0.5, flame=2.0,
                   expansion=1.5, max_temperature=1e9)
    once(s, c, 0.02)
    burned = 1.0 - s.grid.values("fuel")
    assert burned.mean() == pytest.approx(1.0 - np.exp(-10.0 * 0.02), rel=1e-5)  # exact first-order burn
    np.testing.assert_allclose(s.grid.values("temperature") - 600.0, 1000.0 * burned, rtol=1e-4)
    np.testing.assert_allclose(s.grid.values("density"), 0.5 * burned, rtol=1e-5)
    np.testing.assert_allclose(s.grid.values("flame"), 2.0 * burned, rtol=1e-5)
    np.testing.assert_allclose(s.grid.values("expansion"), 1.5 * burned / 0.02, rtol=1e-4)
    # a huge step burns everything, never more
    once(s, c, 100.0)
    assert s.grid.values("fuel").min() >= 0.0 and s.grid.values("fuel").max() < 1e-6


def test_temperature_cap():
    s = solver()
    fill(s, fuel=10.0, temperature=600.0)
    once(s, VkCombustion(heat=5000.0, max_temperature=2000.0, burn_rate=50.0), 0.1)
    assert s.grid.values("temperature").max() <= 2000.0 + 1e-3


def burning_ball(expansion):
    s = solver()
    s.reactions.append(VkCombustion(expansion=expansion))
    s.sources.append(Source(transform=(0.4, 0.4, 0.3, 0, 0, 0, 1), size=(0.12,) * 3,
                            values={"fuel": 1.0, "temperature": 600.0}))
    for _ in range(4):
        s.step(1 / 48)
    return s


def test_expansion_pushes_the_air_out():
    calm, blast = burning_ball(0.0), burning_ball(4.0)
    assert blast.max_speed() > 1.5 * calm.max_speed()
    assert blast.grid.values("flame").max() > 0.0 and blast.grid.values("density").max() > 0.0


def test_flame_fades_without_fuel():
    s = solver(buoyancy=0.0)
    fill(s, flame=1.0)
    for _ in range(5):
        s.step(0.02)
    assert s.grid.values("flame").max() == pytest.approx(np.exp(-0.1 / 0.1), rel=0.05)


def test_turbulence_only_where_hot_and_repeatable():
    def run():
        s = solver(buoyancy=0.0)
        s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
        t = np.zeros(s.grid.shape, np.float32)
        t[:, :, :12] = 600.0  # hot below z = 0.6 m
        s.grid.set_dense("temperature", t)
        once(s, VkTurbulence(strength=20.0, size=0.2), 0.05)
        return np.abs(s.grid.dense("u")) + np.abs(s.grid.dense("v")) + np.abs(s.grid.dense("w"))

    a, b = run(), run()
    np.testing.assert_array_equal(a, b)
    assert a[:, :, 2:10].mean() > 0.05
    assert a[:, :, 14:].max() == 0.0
