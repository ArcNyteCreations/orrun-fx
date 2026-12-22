# SPDX-License-Identifier: GPL-3.0-or-later
"""Wet ground and lying snow (weather/ground.py, docs/plans/sims-weather.md gates C1 and C2)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.weather import ground as G


def _bumpy(n=64, cell=0.1, seed=3):
    from scipy.ndimage import gaussian_filter

    h = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), 5)
    return 0.15 * h / h.std() + 0.02 * np.arange(n)[None] * cell


def _total(b):
    return b["film"] + b["puddles"] + b["snow"] + b["dried"] + b["ran_off"] + b["kept_out"]


def test_puddles_stand_level_and_only_in_hollows():
    g = G.Ground(_bumpy(), G.GroundSettings())
    for _ in range(60):
        g.step(10.0, 30.0 / 3600.0, 0.0, 15.0, (0.0, 0.0), 9.0, 1.5)
    d = g.puddles()
    assert d.max() > 0.005 and (d > 0).mean() < 0.6
    assert not (d[g.hollows.label == 0] > 0).any()
    for k in np.unique(g.hollows.label[d > 1e-6]):
        top = (g.height + d)[(g.hollows.label == k) & (d > 1e-6)]
        assert np.ptp(top) < 1e-3
    b = g.budget()
    assert abs(_total(b) / b["fell"] - 1.0) < 1e-6


def test_a_tilted_plane_holds_no_puddle_and_dries():
    h = np.repeat(0.05 * np.arange(32)[None] * 0.1, 32, axis=0)
    g = G.Ground(h, G.GroundSettings(drying=1.0))
    g.step(600.0, 10.0 / 3600.0, 0.0, 15.0, (0.0, 0.0), 9.0, 1.5)
    assert g.puddles().max() == 0.0 and g.wetness().min() == 1.0
    for _ in range(4):
        g.step(900.0, 0.0, 0.0, 15.0, (0.0, 0.0), 9.0, 1.5)
    assert g.wetness().max() == 0.0


def test_snow_keeps_its_mass_and_sheds_steep_slopes():
    n, cell = 80, 0.1
    x = np.arange(n) * cell
    h = np.repeat(np.maximum(0.0, 2.0 - 2.0 * np.abs(x - 4.0))[None], n, axis=0)  # a ridge of 63 degree slopes
    g = G.Ground(h, G.GroundSettings())
    for _ in range(20):
        g.step(600.0, 0.0, 5.0 / 3600.0, -5.0, (0.0, 0.0), 9.0, 1.5)
    b = g.budget()
    assert b["fell"] == pytest.approx(5.0 * 20 * 600 / 3600 * n * n)
    assert abs(b["snow"] / b["fell"] - 1.0) < 0.01
    d = g.depth()
    steep = d[:, 34:37].mean()  # half way up the slope
    flat = d[:, 5:15].mean()
    assert flat > 0.1 and steep < 0.35 * flat
    foot = d[:, 28:31].max()
    assert foot > 1.2 * flat  # what slid off lies at the foot


def test_snow_does_not_reach_behind_a_wall_in_the_wind():
    h = np.zeros((40, 80))
    h[:, 30:33] = 2.0
    r = G.reach(h, 0.1, (1.0, 0.0))  # blown towards +x, 45 degrees
    assert r[20, 10] > 0.95 and r[20, 70] > 0.95
    assert r[20, 36] < 0.05  # just behind it
    still = G.reach(h, 0.1, (0.0, 0.0))
    assert still[20, 60] > 0.95


def test_snow_melts_into_water():
    g = G.Ground(_bumpy(), G.GroundSettings())
    g.start(snow=0.05)
    before = g.budget()["snow"]
    for _ in range(24):
        g.step(3600.0, 0.0, 0.0, 6.0, (0.0, 0.0), 9.0, 1.5)
    b = g.budget()
    assert b["snow"] < before and b["puddles"] + b["ran_off"] + b["film"] > 0.0
    assert abs(_total(b) / b["fell"] - 1.0) < 1e-6


def test_layers_are_field_surfaces():
    g = G.Ground(_bumpy(), G.GroundSettings())
    g.start(wet=8.0)
    st = G.puddle_store(g, (0.0, 0.0))
    d = g.puddles()
    j, i = np.unravel_index(np.argmax(d), d.shape)
    z = (g.height + d)[j, i]
    p = np.array([[(i + 0.5) * 0.1, (j + 0.5) * 0.1, z + e] for e in (-0.02, 0.0, 0.05)])
    v = st.distance(p)
    assert v[0] < 0 < v[2] and abs(v[1]) < 0.006
    g.start(snow=0.2)
    s = G.snow_store(g, (0.0, 0.0))
    p = np.array([[3.05, 3.05, g.height[30, 30] + g.depth()[30, 30]]])
    assert abs(s.distance(p)[0]) < 0.03
    assert G.snow_store(G.Ground(_bumpy(), G.GroundSettings()), (0.0, 0.0)) is None


def test_snow_does_not_slide_off_the_map():
    """On a slope steeper than snow stands, down to the edge: nothing goes missing."""
    y = np.arange(40) * 0.1
    h = np.repeat((y * 2.0)[:, None], 40, axis=1)
    g = G.Ground(h, G.GroundSettings(cell=0.1))
    g.start(snow=0.2)
    b = g.budget()
    assert b["snow"] == pytest.approx(b["fell"], rel=1e-9)


def test_water_in_a_real_hollow_stands_level_beside_a_flat_floor():
    """A basin 0.2 m deep in a floor with small added hollows: the basin's water is flat, the floor's a thin sheet."""
    c = 0.05
    x = (np.arange(80) + 0.5) * c - 2.0
    X, Y = np.meshgrid(x, x)
    h = -np.maximum(0.2 - 0.3 * np.hypot(X, Y), 0.0)
    g = G.Ground(h, G.GroundSettings(cell=c, hollows=0.02))
    g.start(wet=30.0)
    d = g.puddles()
    deep = h < -0.12
    assert np.ptp((h + d)[deep & (d > 0)]) < 1e-9
    st = G.puddle_store(g, (-2.0, -2.0))
    level = float((h + d)[deep & (d > 0)].max())
    p = np.array([[0.0, 0.0, level - 0.004], [0.0, 0.0, level + 0.004]])
    s = st.sample_sdf(p)
    assert s[0] < 0.0 < s[1]


def test_snow_round_a_box_adds_up_and_drifts_into_its_lee():
    """Still air: a box takes no snow out of the sky. Wind: what hits its side is counted, the rest lies deeper behind it."""
    n, cell = 80, 0.1
    h = np.zeros((n, n))
    h[30:50, 30:50] = 1.0
    calm, windy = (G.Ground(h, G.GroundSettings(cell=cell)) for _ in range(2))
    for _ in range(10):
        calm.step(600.0, 0.0, 5.0 / 3600.0, -5.0, (0.0, 0.0), 9.0, 1.2)
        windy.step(600.0, 0.0, 5.0 / 3600.0, -5.0, (8.0, 0.0), 9.0, 1.2)
    b = calm.budget()
    assert abs(b["snow"] / b["fell"] - 1.0) < 0.01
    b = windy.budget()
    assert b["kept_out"] > 0.0 and b["snow"] + b["kept_out"] == pytest.approx(b["fell"])


def test_wind_drops_more_snow_behind_a_low_ridge_than_before_it():
    x = np.arange(120) * 0.1
    h = np.repeat((0.4 * np.exp(-(((x - 6.0) / 0.8) ** 2)))[None], 40, axis=0)
    g = G.Ground(h, G.GroundSettings(cell=0.1))
    for _ in range(5):
        g.step(600.0, 0.0, 5.0 / 3600.0, -5.0, (6.0, 0.0), 9.0, 4.0)  # (falls steeply enough to reach all of it)
    d = g.depth().mean(0)
    assert d[66:72].mean() > 1.2 * d[48:54].mean()


def test_snow_covers_a_landscape_whose_shape_is_finer_than_the_columns():
    """Mountains: between two wide columns the rock stands metres above the straight line; no stripes of it may show."""
    def rock(x, y):
        return 80.0 * np.sin(x / 300.0) * np.cos(y / 360.0) + 14.0 * np.sin(x / 31.0 + y / 40.0)

    n, cell, k = 48, 32.0, 2
    at = lambda m, c: rock(*np.meshgrid((np.arange(m) + 0.5) * c, (np.arange(m) + 0.5) * c))  # noqa: E731
    g = G.Ground(at(n, cell), G.GroundSettings(cell=cell, hollows=0.0))
    g.start(0.0, 2.5)
    p = np.random.default_rng(0).uniform(3 * cell, (n - 3) * cell, (4000, 2))
    p = np.column_stack([p, rock(p[:, 0], p[:, 1])])

    def bare(store):
        return float((store.distance(p) > 0.0).mean())

    assert bare(G.snow_store(g, (0.0, 0.0))) > 0.2  # what it was
    assert bare(G.snow_store(g, (0.0, 0.0), fine=at(k * n, cell / k))) < 0.05


def test_puddles_on_a_flat_floor_are_part_of_the_wet_floor():
    g = G.Ground(np.zeros((80, 80)), G.GroundSettings(cell=0.1, hollows=0.01, seed=1))
    g.start(wet=8.0)
    w, d = g.sheen(), g.puddles()
    assert w.max() == pytest.approx(2.0, abs=1e-6) and w.min() > 0.5
    assert (w[d == 0.0] <= 1.0 + 1e-9).all() and (w[d > G.SHORE] > 1.99).all()
    assert np.abs(np.diff(w[d == 0.0])).max() < 0.5  # damp, no hard edge
    assert G.puddle_store(g, (0.0, 0.0)) is None  # no plate of water on top of it
    assert G.wet_rough(0.8, 2.0) == pytest.approx(G.WATER_ROUGH) and G.wet_albedo(0.3, 2.0, 0.8) == G.wet_albedo(0.3, 1.0, 0.8)
