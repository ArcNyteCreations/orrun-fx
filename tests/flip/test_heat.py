# SPDX-License-Identifier: GPL-3.0-or-later
"""Liquid that cools and hardens (flip/heat.py) against known solutions."""

import math

import numpy as np
import pytest

pytest.importorskip("slangpy")
pytestmark = pytest.mark.usefixtures("vulkan")

RHO, MELT, LATENT = 2375.0, 933.0, 397000.0


def _hot(lo, hi, dx, kelvin, tank=None, gravity=(0, 0, 0), **heat):
    from orrunfx.destruction.materials import structural
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box, tank_boxes
    from orrunfx.flip.heat import Heat

    x = seed_box(lo, hi, dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), density=RHO, viscosity=0.0013, gravity=gravity)
    if tank is not None:
        c.set_boxes(tank_boxes(*tank))
    return c, Heat(c, structural("aluminium"), kelvin, **{"convection": 0, "emissivity": 0, "contact": 0, **heat})


def test_heat_spreads_as_fourier_says_and_none_is_lost():
    from scipy.special import erf

    c, h = _hot((-0.08, 0, 0), (0.08, 0.03, 0.03), 0.005, 1200.0)
    x, s = c.read("x"), h.state()
    s[:, 0] = np.where(x[:, 0] < 0, h.enthalpy(1300.0), h.enthalpy(1100.0))
    h._put(s)
    for _ in range(60):
        c.run(1 / 60)
    x, T = c.read("x")[:, 0], h.temperatures()
    want = 1200.0 - 100.0 * erf(x / math.sqrt(4.0 * h.k_liquid / RHO / h.c_liquid))
    mid = np.abs(x) < 0.05
    assert np.sqrt(((T - want)[mid] ** 2).mean()) < 3.0  # of the 200 K between the halves
    assert h.state()[:, 0].astype(float).mean() == pytest.approx(s[:, 0].astype(float).mean(), rel=1e-6)


def test_a_poured_pool_sets_when_the_floor_has_taken_its_heat():
    """A thin pool on a cold floor (Biot number 0.04): half has set when half the latent heat has left through floor and walls,
    and what has set stays put to the bit."""
    size, depth, contact, start, air, dx = 0.048, 0.012, 600.0, 1000.0, 293.15, 0.012
    c, h = _hot((0, 0, 0), (size, size, depth), dx, start, ((0, 0, 0), (size, size, 0.1)), (0, 0, -9.81), contact=contact)
    area, mass = size * size + 4 * size * depth, c.n * c.rho_dx3 / 8
    t1 = mass * h.c_liquid / (contact * area) * math.log((start - air) / (MELT - air))
    t2 = mass * LATENT / (contact * area * (MELT - air))
    for _ in range(int((t1 + t2) * 60) + 1):
        c.run(1 / 60)
    t = h.set_times()
    assert np.median(t) == pytest.approx(t1 + 0.5 * t2, rel=0.1)
    assert abs(float(h.state()[:, 0].mean())) < 0.2 * LATENT  # (a pool one cell deep packs a little, and touches more)
    was = c.read("x")
    for _ in range(6):
        c.run(1 / 60)
    assert np.array_equal(c.read("x")[np.isfinite(t)], was[np.isfinite(t)])


def test_the_air_cools_the_surface():
    c, h = _hot((0, 0, 0), (0.05, 0.05, 0.05), 0.005, 1200.0, convection=100.0)
    e0 = h.state()[:, 0].astype(float).mean()
    for _ in range(12):
        c.run(1 / 60)
    lost = (e0 - h.state()[:, 0].astype(float).mean()) * c.n * c.rho_dx3 / 8
    assert lost == pytest.approx(100.0 * 6 * 0.05**2 * (1200.0 - 293.15) * 0.2, rel=0.2)  # (its edges are round on the grid)


def test_set_metal_holds_the_liquid_back_and_nearly_set_metal_is_thick():
    def reach(share_left, wall=False):
        c, h = _hot((0, 0, 0), (0.06, 0.04, 0.08), 0.01, MELT, ((0, 0, 0), (0.3, 0.04, 0.2)), (0, 0, -9.81))
        x, s = c.read("x"), h.state()
        s[:, 0] = LATENT * share_left
        dam = x[:, 0] > 0.04
        if wall:
            s[dam] = [0.2 * LATENT, 0.0]
        h._put(s)
        for _ in range(24):
            c.run(1 / 60)
        now = c.read("x")
        if wall:
            assert np.array_equal(now[dam], x[dam])
        return float(np.percentile(now[~dam, 0], 98))

    free, thick, held = reach(1.0), reach(0.55), reach(1.0, wall=True)
    assert free > 0.2 and thick < 0.5 * free and held < 0.06


def test_it_goes_on_from_a_checkpoint_bit_for_bit():
    def make():
        return _hot((0, 0, 0), (0.04, 0.04, 0.04), 0.01, 945.0, ((0, 0, 0), (0.1, 0.04, 0.2)), (0, 0, -9.81), contact=5000.0)

    c, h = make()
    for _ in range(6):
        c.run(1 / 60)
    c.before_checkpoint()
    kept, heat, time, speed = c.ckpt, h.ckpt, h.time, c.max_speed
    for _ in range(6):
        c.run(1 / 60)
    d, g = make()
    d.ckpt, g.ckpt, g.time, d.max_speed = kept, heat, time, speed
    d.after_restore()
    for _ in range(6):
        d.run(1 / 60)
    assert np.array_equal(c.read("x"), d.read("x")) and np.array_equal(h.state(), g.state())


def test_a_metal_without_heat_values_is_refused():
    from orrunfx.destruction.materials import structural

    with pytest.raises(ValueError, match="no melting point"):
        from orrunfx.flip.core import FlipCore
        from orrunfx.flip.heat import Heat

        Heat(FlipCore(0.01, np.zeros((8, 3)), np.zeros((8, 3))), structural("concrete"), 1000.0)
