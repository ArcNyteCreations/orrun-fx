# SPDX-License-Identifier: GPL-3.0-or-later
"""Burning with oxygen (gas.slang gas_burn_air): a flame is never given more heat than its air allows, stops when the air
is gone, and has a fuel-rich core with soot in its sheet."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.gas.settings import GasSettings, burning_channels


@pytest.fixture(autouse=True)
def _device():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _still(fuel, temperature=900.0, burnt=0.0, steps=60, **burning):
    """One tile of gas that only burns (nothing moves): fields after ``steps`` steps of 1/100 s."""
    from orrunfx.gas.vk import VkGasSolver, VkOxygenCombustion

    s = VkGasSolver(GasSettings(lo=(0, 0, 0), hi=(0.4, 0.4, 0.4), dx=0.05, closed=63, molecular=True),
                    burning_channels())
    s.grid.set_tiles(np.zeros((1, 3), np.int32))
    n = s.grid.capacity * 512
    for name, v in (("fuel", fuel), ("temperature", temperature), ("burnt", burnt)):
        s.grid.set_field(name, np.broadcast_to(np.asarray(v, np.float32), n).copy())
    burn = VkOxygenCombustion(**burning)
    pl = s.r.plan()
    for _ in range(steps):
        burn(s, pl, 0.01)
    pl.run()
    out = {k: s.grid.values(k).copy() for k in ("fuel", "temperature", "burnt", "flame", "density")}
    s.close()
    return out


def test_heat_is_what_the_air_allows():
    """Without radiation a rich mixture ends at the full rise of its air's share, with the spare fuel left over."""
    fuel = np.linspace(0.0, 6.0, 512)
    out = _still(np.resize(fuel, 64 * 512), radiation=0.0, soot_rate=0.0, steps=300)
    cap, heat = 2250.0 / 1600.0, 1600.0
    air = 1.0 - fuel / 19.0
    burned = np.minimum(fuel, air * cap)
    assert np.abs(out["temperature"] - (900.0 + heat * burned)).max() < 5.0
    assert np.abs(out["fuel"] - (fuel - burned)).max() < 5e-3
    assert out["burnt"].max() <= 1.0


def test_fuel_stays_when_the_air_is_gone():
    out = _still(2.0, burnt=0.95, steps=200)
    assert out["fuel"].min() > 1.8


def test_thin_air_puts_a_cool_flame_out():
    """13.5 % oxygen or less in air a few hundred degrees warm does not carry a flame, but does when it is hot."""
    assert _still(0.3, temperature=500.0, burnt=0.7)["fuel"].min() == pytest.approx(0.3)
    assert _still(0.3, temperature=1500.0, burnt=0.7)["fuel"].max() < 0.1


def test_soot_glows_in_the_flame_and_turns_to_smoke_when_cold():
    rich = _still(4.0, temperature=1500.0, burnt=0.3, steps=20)  # 0.2 s: about how long gas stays in a fire's core
    assert 0.5 < rich["flame"].max() < 12.0
    bed = _still(8.7, temperature=900.0, burnt=0.54, steps=50)
    assert bed["flame"].max() < 0.01  # fuel that has not caught yet holds no soot


def test_a_small_fire_has_a_core_of_fuel_and_no_air():
    from orrunfx.gas import fire_gate as fg

    s = fg.fire(20.0, (0.1, 0.1, 0.05), 0.05, (0.4, 1.0), split=True, detail=0.0)
    fg.run(s, 0.35)
    d, _ = fg.dense(s, ("fuel", "temperature", "burnt", "flame"))
    c = tuple(np.array(d["fuel"].shape[:2]) // 2)
    assert d["fuel"][c].max() > 0.8 and d["burnt"][c].max() > 0.7  # the middle: fuel left over, little air
    assert d["temperature"].max() > 950.0 and d["temperature"].max() < 2250.0
    lit = d["temperature"] > 1000.0
    assert lit.any() and d["burnt"][lit].min() > 0.2
    assert s.nonfinite() == 0
    s.close()
