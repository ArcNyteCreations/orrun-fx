# SPDX-License-Identifier: GPL-3.0-or-later
"""The erosion against what is known without it: the slopes rivers reach at steady state, the balance of rock and rubble, the level a
lake spills at, and slopes that face no way of the grid more than another (docs/TERRAIN.md)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.terrain.core import Terrain
from orrunfx.terrain.metrics import direction_lean
from orrunfx.terrain.presets import preset

pytestmark = pytest.mark.skipif(not native.has("Erosion"), reason="needs the compiled core")


def _erosion(h, cell, uplift=0.0, softness=None, rain=None, soil=None, beds=None, seed=1):
    one = np.ones_like(h)
    return native.core("Erosion").Erosion(h, cell, one * uplift, one if softness is None else softness, one if rain is None else rain,
                                          np.zeros(h.shape, bool), one * 0 if soil is None else soil, seed, beds)  # fmt: skip


def _run(e, steps, dt, k=2e-6, m=0.5, lay=0.0, creep=0.0, talus=89.0, fill=0.0, rest=0.0):
    e.run(steps, dt, k, m, lay, creep, talus, talus, fill, -1e30, 0.8, rest)
    return e.result()


def test_steady_land_follows_the_stream_power_law():
    """Where land rises as fast as it wears, slope = uplift / (k area^m) (Whipple and Tucker 1999). So its relief goes with uplift / k, and
    with the size of the land to the power 1 - 2m; and it wears by just what it rises."""
    h = np.random.default_rng(1).random((128, 128))

    def relief(scale=1.0, up=1e-4, k=2e-6, m=0.5):
        s = scale ** (1 - 2 * m) * up / 1e-4 * 2e-6 / k  # the same land to begin with, on the new scale
        e = _erosion(h * s, 50.0 * scale, up)
        dt = 2e4 * (2e-6 / k) * scale ** (1 - 2 * m)  # and the same steps
        after, area, *_ = _run(e, 350, dt, k, m)
        assert np.exp(area).max() < h.size * (50.0 * scale) ** 2  # no water is made
        return after

    one = relief()
    assert 0.4 < np.median(np.hypot(*np.gradient(one, 50.0))[8:-8, 8:-8]) / (1e-4 / (2e-6 * 50.0)) < 1.2  # most points drain only themselves
    np.testing.assert_allclose(relief(up=3e-4), 3 * one, atol=3e-3 * one.max())
    np.testing.assert_allclose(relief(k=5e-7), 4 * one, atol=3e-3 * one.max())
    np.testing.assert_allclose(relief(scale=3.0), one, atol=3e-3 * one.max())
    np.testing.assert_allclose(relief(scale=3.0, m=0.35), 3**0.3 * relief(m=0.35), atol=3e-3 * one.max())


def test_height_is_what_was_there_less_the_wear_and_with_the_rubble():
    x, y = np.meshgrid(np.linspace(-1, 1, 128), np.linspace(-1, 1, 128))
    h = 400.0 * np.exp(-3 * (x * x + y * y)) + 5.0 * np.random.default_rng(2).random(x.shape)
    H, _a, _lake, wear, soil = _run(_erosion(h, 20.0), 40, 5e3, 6e-6, lay=0.7, talus=32.0, rest=0.05)
    assert soil.max() > 1.0 and wear.max() > 20.0 and min(wear.min(), soil.min()) > -0.5  # the rasters round off sharp steps
    np.testing.assert_allclose(np.mean(H - h), np.mean(soil - wear), atol=0.03 * np.mean(wear))
    assert soil.sum() < wear.sum()  # the rest left with the rivers
    none = _run(_erosion(h, 20.0), 40, 5e3, 6e-6, lay=0.0)[4]
    assert none.max() < 1e-9


def test_a_lake_stands_at_the_height_it_spills_over():
    x, y = np.meshgrid(np.arange(96) * 10.0, np.arange(96) * 10.0)
    r = np.hypot(x - 475, y - 475)
    h = np.where(r < 300, 50.0 + 100.0 * (r / 300) ** 2, 150.0 - 0.3 * (r - 300))  # a bowl whose rim stands at 150 m
    notch = (np.abs(y - 475) < 45) & (x > 475)
    h = np.where(notch, np.minimum(h, 120.0 - 0.02 * np.maximum(x - 700, 0)), h)
    lake = _run(_erosion(h, 10.0), 1, 1e-6)[2]
    assert abs(lake[47, 47] - 120.0) < 1.5
    wet = np.isfinite(lake) & (lake > h + 1.0)
    want = (h < 119.0) & (r < 300)
    assert (wet & want).sum() > 0.95 * want.sum()


def test_soft_rock_and_rain_wear_more():
    h = 100.0 + 300.0 * np.tile(np.hanning(128), (128, 1))
    half = np.ones_like(h)
    half[:64] = 4.0
    for how in ("softness", "rain"):
        wear = _run(_erosion(h, 30.0, **{how: half}), 20, 5e3)[3]
        assert wear[8:56].mean() > 1.3 * wear[72:120].mean(), how


def test_the_same_land_every_time():
    t = Terrain({"seed": 3, "size": 129, "cell": 30.0}, {"steps": 10})
    from orrunfx.terrain import core

    a = t.solve()
    core._SOLVED.clear()
    b = t.solve()
    assert a is not b and a.height.tobytes() == b.height.tobytes() and a.soil.tobytes() == b.soil.tobytes()


@pytest.mark.parametrize("name", ["alpine", "badlands", "hills", "mesas"])
def test_slopes_face_no_way_of_the_grid_more_than_another(name):
    """Surveyed land measured the same way has 0.01 to 0.07 four ways and 0.003 to 0.04 eight. One land leans by chance, as its few
    big valleys happen to lie (up to 0.13); a grid would lean every land the same way, so the leaning is averaged over several lands.
    The margin is left out: it falls to the square's sides, whose four ways are no grid's."""
    b, lean = preset(name), []
    for seed in range(20, 28):
        shapes = [{**f, "seed": seed} for f in b.features]  # (what is drawn on the land lies otherwise each time too)
        t = Terrain({**b.world, "seed": seed}, b.macro_params, shapes, b.stages).draft()
        s = t.solve()
        pad = int(round((t.extent()[0] - s.x0) / s.cell))
        lean.append(direction_lean(s.height[pad:-pad, pad:-pad], s.cell))
    four, eight = np.abs(np.mean(lean, 0))
    assert four < 0.06 and eight < 0.03
