# SPDX-License-Identifier: GPL-3.0-or-later
"""The drops and flakes near the camera (weather/falling.py, docs/plans/sims-weather.md gate B2)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.weather import falling as F


@pytest.mark.parametrize("kind,rate", [("rain", 2.0), ("rain", 25.0), ("snow", 2.0), ("snow", 8.0)])
def test_the_drops_drawn_carry_the_asked_rate(kind, rate):
    near = 1.0 if kind == "rain" else 0.5 if rate < 5.0 else 0.3
    d = F.falling(kind, rate, (0.0, 0.0), 3.0, (5.0, -2.0, 1.7), cap=3_000_000, seed=2, reach=near)
    m = F.drop_mass(d.size * 1e3) if kind == "rain" else F.flake_mass(d.size * 1e3)
    # each size is drawn in its own ball round the camera: its share of the rate is mass x speed over that ball
    ball = 4.0 / 3.0 * np.pi * (near * F.REACH[kind] * d.size) ** 3
    got = float((m * -d.vel[:, 2] / ball).sum() * 3600.0)
    D, n, mass, v = F.spectrum(kind, rate)
    seen = (D >= F.SIZES[kind][0]) & (D <= F.SIZES[kind][-1])
    share = np.trapezoid(np.where(seen, n * mass * v, 0.0), D) / np.trapezoid(n * mass * v, D)
    assert share > 0.98  # sizes too small to draw are haze
    assert abs(got / rate - 1.0) < 0.05
    count = np.trapezoid(np.where(seen, n * 4.0 / 3.0 * np.pi * (near * F.REACH[kind] * D * 1e-3) ** 3, 0.0), D)
    assert abs(len(d.pos) / count - 1.0) < 0.05


def test_a_frame_always_has_the_same_drops_and_they_move_at_their_speed():
    a = F.falling("rain", 10.0, (2.0, 0.0), 1.0, (0, 0, 1.7), (0, 1, 0), 0.5)
    b = F.falling("rain", 10.0, (2.0, 0.0), 1.0, (0, 0, 1.7), (0, 1, 0), 0.5)
    np.testing.assert_array_equal(a.pos, b.pos)
    c = F.falling("rain", 10.0, (2.0, 0.0), 1.002, (0, 0, 1.7), (0, 1, 0), 0.5)
    _, i, j = np.intersect1d(a.index, c.index, return_indices=True)
    assert len(i) > 0.9 * len(a.pos)
    step = c.pos[j] - a.pos[i]
    same = np.linalg.norm(step, axis=1) < 0.1  # (not wrapped to the other side of the box)
    np.testing.assert_allclose(step[same], a.vel[i][same] * 0.002, atol=1e-9)
    assert np.all((a.pos[:, 1]) > -0.5)


def test_no_rain_under_a_roof():
    h = np.zeros((40, 40))
    h[10:30, 10:30] = 3.0  # a roof 2 m square
    d = F.falling("rain", 50.0, (0.0, 0.0), 0.0, (0.0, 0.0, 1.0), reach=1.0)
    hid = F.under_cover(d, h, (-2.0, -2.0), 0.1)
    under = (np.abs(d.pos[:, :2]) < 0.95).all(1) & (d.pos[:, 2] < 2.9)
    out = (np.abs(d.pos[:, :2]) > 1.05).any(1) & (np.abs(d.pos[:, :2]) < 1.9).all(1) & (d.pos[:, 2] > 0.01)
    assert under.any() and hid[under].all()
    assert out.any() and not hid[out].any()


def test_haze_matches_measured_visibility():
    """Visibility 3.9 / extinction: steady rain of 10 mm/h leaves a few kilometres, 2 mm/h of snow about one."""
    assert 1500.0 < 3.912 / F.extinction("rain", 10.0) < 6000.0
    assert 300.0 < 3.912 / F.extinction("snow", 2.0) < 1500.0


def test_shapes():
    for kind in ("rain", "snow"):
        d = F.falling(kind, 5.0, (0.0, 0.0), 0.5, (0, 0, 2.0), (0, 1, 0), 0.4, cap=500)
        p, t, v = F.mesh(d)
        assert len(p) == len(v) and t.max() == len(p) - 1
        n = len(p) // len(d.pos)
        assert (np.linalg.norm(p - np.repeat(d.pos, n, 0), axis=1) <= 0.5 * np.repeat(d.size, n) * 1.001).all()


@pytest.mark.parametrize("kind,rates", [("rain", (8.0, 8.4)), ("snow", (0.5, 0.52)), ("rain", (100.0, 104.0))])
def test_drops_stay_on_their_way_when_the_rate_changes(kind, rates):
    """The second frame's rate is higher: what was there is still there, but for the farthest (past the cap)."""
    a, b = (F.falling(kind, r, (3.0, 1.0), 40.0, (0, 0, 1.7), (0, 1, 0), 0.5) for r in rates)
    shared, i, j = np.intersect1d(a.index, b.index, return_indices=True)
    assert len(shared) > 0.94 * len(a.pos)
    np.testing.assert_allclose(a.pos[i], b.pos[j], atol=1e-9)
    assert len(np.unique(b.index)) == len(b.index)


@pytest.mark.parametrize("kind", ["rain", "snow"])
def test_no_rate_breaks_it(kind):
    for rate in (0.0, 1e-12, 1e-6, 1e-3, 300.0):
        d = F.falling(kind, rate, (0.0, 0.0), 1.0, (0, 0, 1.7), (0, 1, 0), 0.5)
        assert len(d.pos) < 1.5 * F.MAX_DROPS and np.isfinite(d.pos).all() and np.isfinite(F.extinction(kind, rate))


def _yard(t=0.0, rate=25.0):
    h = np.zeros((90, 90), np.float32)
    h[40:60, 40:60] = 2.0  # a roof
    return {"rain": rate, "snow": 0.0, "wind": (0.0, 0.0), "time": t, "seed": 3, "height": h, "cell": 0.1,
            "lo_xy": (-4.5, -4.5), "flat": True}


def test_splashes_jump_where_rain_lands_and_only_there():
    eye, fwd = np.array([4.0, -4.0, 1.5]), np.array([-1.0, 1.0, -0.3])
    d = F.splashes(_yard(), eye, fwd, 0.6)
    assert len(d.pos) > 100
    on_roof = (np.abs(d.pos[:, :2] - 0.5).max(1) < 0.9)
    assert (d.pos[on_roof, 2] > 1.99).all() and on_roof.any()
    off = np.abs(d.pos[:, :2] - 0.5).max(1) > 1.2
    assert (d.pos[off, 2] < 0.1).all() and (d.pos[:, 2] > 0.0).all()  # a few centimetres up
    again = F.splashes(_yard(), eye, fwd, 0.6)
    np.testing.assert_array_equal(d.pos, again.pos)
    more = [len(F.splashes(_yard(t, r), eye, fwd, 0.6).pos) for r in (5.0, 40.0) for t in (1.0,)]
    assert more[1] > 4 * more[0]
    assert not len(F.splashes(_yard(rate=0.0), eye, fwd, 0.6).pos)


def test_a_streak_is_as_long_as_the_drop_falls():
    d = F.Drops("rain", np.zeros((1, 3)), np.array([[1.0, 0.0, -7.0]]), np.array([2e-3]), np.zeros(1, np.int64))
    p, _, vel = F.mesh(d, streak=0.01)
    along = p @ (d.vel[0] / np.linalg.norm(d.vel[0]))
    assert np.ptp(along) == pytest.approx(0.01 * np.linalg.norm(d.vel[0]), abs=2.5e-3)
    assert not vel.any()  # its blur is its shape


def test_a_streak_keeps_its_faces_outward():
    """Turned inside out, a drop's glass bends light the wrong way round."""
    d = F.falling("rain", 20.0, (3.0, 0.0), 1.0, (0.0, 0.0, 2.0), (1.0, 0.0, 0.0), 0.5)
    p, t, _ = F.mesh(d, streak=0.01)
    a, b, c = (p[t[:, k]] - np.repeat(d.pos, 20, axis=0) for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).reshape(len(d.pos), 20).sum(1)
    assert len(volume) > 100 and (volume > 0.0).all()


def test_no_drops_are_drawn_far_from_the_worlds_middle():
    w = {"rain": 20.0, "snow": 0.0, "wind": (0.0, 0.0), "time": 1.0, "seed": 0}
    assert F.in_sight(w, (0.0, 0.0, 2.0), (1.0, 0.0, 0.0), 0.5)
    assert not F.in_sight(w, (2.0 * F.FAR, 0.0, 2.0), (1.0, 0.0, 0.0), 0.5)
