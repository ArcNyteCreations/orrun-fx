# SPDX-License-Identifier: GPL-3.0-or-later
"""Thick liquids and surface tension against known solutions (docs/LIQUID.md "Thick liquids and surface tension",
gates L3 and L4 of docs/plans/sims-together.md)."""

import math

import numpy as np
import pytest

pytest.importorskip("slangpy")

G = 9.81


@pytest.fixture(scope="module", autouse=True)
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def _core(dx, x, v=None, **kw):
    from orrunfx.flip.core import FlipCore

    return FlipCore(dx, x, np.zeros_like(x) if v is None else v, **kw)


def _ball(R, dx, half=False):
    """Particles through a box round a ball of radius ``R`` (the test cuts its own shape out of it)."""
    from orrunfx.flip.gates import seed_box

    return seed_box((-1.4 * R, -1.4 * R, 0.0 if half else -1.4 * R), (1.4 * R,) * 3, dx / 2)


def test_honey_spreads_as_huppert_says():
    """L3: a round heap of nu = 0.005 m^2/s spreading on the ground follows Huppert's (1982) viscous gravity current,
    r = 0.894 (g V^3 / 3 nu)^(1/8) t^(1/8), within 15 % (1 to 2 % now). The radius is read from the mean square
    distance, 3/7 of r^2 for his profile (1 - s^2)^(1/3)."""
    from orrunfx.flip.gates import seed_box

    nu, rho, R0, H0, dx = 0.005, 1400.0, 0.06, 0.05, 0.005
    x = seed_box((-R0, -R0, 0), (R0, R0, H0), dx / 2)
    x = x[(x[:, :2] ** 2).sum(1) < R0 * R0]
    V = len(x) * (dx / 2) ** 3
    c = _core(dx, x, viscosity=nu * rho, density=rho, ground=0.0)
    for k in range(1, 31):
        c.run(1 / 60)
        assert c.unconverged == 0
        if k in (15, 30):
            r = math.sqrt((c.read("x")[:, :2] ** 2).sum(1).mean() / (3 / 7))
            want = 0.894 * (G * V ** 3 / (3 * nu) * k / 60) ** 0.125
            assert r == pytest.approx(want, rel=0.15), (k, r, want)
            assert r == pytest.approx(want, rel=0.04), "it was within 2 %"


@pytest.mark.parametrize("shift, tol", [(0.0, 0.03), (0.5, 0.15)])
def test_flow_between_walls_is_poiseuilles(shift, tol):
    """A thick liquid falling between two walls 10 cells apart reaches the mean speed g w^2 / 12 nu: it grips walls
    that lie on the grid (3 %) and ones that cut its cells (15 %)."""
    from orrunfx.flip.gates import box_record, seed_box

    W, nu, rho, n = 0.04, 0.02, 1000.0, 10
    dx = W / n
    x = seed_box((0, 0, 0), (W, 4 * dx, 0.12), dx / 2)
    c = _core(dx, x, viscosity=nu * rho, density=rho, origin=(shift * dx, 0, 0))
    c.set_boxes(np.stack([box_record((-0.1, 0, 0), (0.1, 1, 2)), box_record((W + 0.1, 0, 0), (0.1, 1, 2))]))
    for _ in range(10):  # five of the flow's time constants w^2 / pi^2 nu
        c.run(1 / 240)
    z = c.read("x")[:, 2]
    v = c.read("v")[np.abs(z - z.mean()) < 0.03, 2]
    assert -v.mean() == pytest.approx(G * W * W / (12 * nu), rel=tol)


def test_a_drop_swings_at_rayleighs_period():
    """L4: a drop stretched by 12 % swings about round with Rayleigh's period 2 pi sqrt(rho R^3 / 8 sigma), within
    10 % (8.6 % at 6 cells a radius, 6.9 % at 8), and keeps its place."""
    R, sigma, rho, e = 0.05, 0.5, 1000.0, 0.12
    dx = R / 6
    s = np.array([1 / math.sqrt(1 + e)] * 2 + [1 + e])
    x = _ball(R, dx)
    x = x[((x / s) ** 2).sum(1) < R * R]
    c = _core(dx, x, density=rho, tension=sigma, gravity=(0, 0, 0))
    T = 2 * math.pi * math.sqrt(rho * R ** 3 / (8 * sigma))
    x0, y = x.mean(0), []
    for _ in range(88):
        c.run(T / 60)
        p = c.read("x")
        m = ((p - p.mean(0)) ** 2).mean(0)
        y.append((m[2] - 0.5 * (m[0] + m[1])) / m.sum())
    # one whole swing: from the first time it passes through round to the third
    cross = [k + y[k] / (y[k] - y[k + 1]) for k in range(len(y) - 1) if y[k] * y[k + 1] < 0]
    assert (cross[2] - cross[0]) / 60 == pytest.approx(1.0, abs=0.10)
    assert np.abs(c.read("x").mean(0) - x0).max() < 0.05 * dx


def test_a_drop_wets_or_beads_by_its_contact_angle():
    """Half a ball on the ground with no gravity settles to a flat cap when it wets (60 degrees) and stands up when it
    beads (120). Coarse drops (6 cells) read the angle to about 20 degrees."""
    R = 0.05
    dx = R / 6
    x = _ball(R, dx, half=True)
    x = x[(x ** 2).sum(1) < R * R]
    V = len(x) * (dx / 2) ** 3

    def mean_height(deg):
        a = math.radians(deg)
        r = (3 * V / (math.pi * (2 + math.cos(a)) * (1 - math.cos(a)) ** 2)) ** (1 / 3)
        z = np.linspace(0, r * (1 - math.cos(a)), 1001)
        A = r * r - (z + r * math.cos(a)) ** 2
        return float((A * z).sum() / A.sum())

    angles = np.arange(20.0, 160.0)
    heights = [mean_height(a) for a in angles]
    for want in (60.0, 120.0):
        c = _core(dx, x, gravity=(0, 0, 0), viscosity=2.0, tension=0.5, contact_angle=want, ground=0.0)
        for _ in range(60):
            c.run(1 / 60)
        got = float(np.interp(c.read("x")[:, 2].mean(), heights, angles))
        assert got == pytest.approx(want, abs=20.0)


def test_thin_water_takes_no_new_work():
    """Without thickness or tension the solver allocates nothing for them (and runs as it always did)."""
    x = _ball(0.05, 0.01)
    c = _core(0.01, x)
    c.run(1 / 60)
    assert "vis" not in c.bufs and "ten" not in c.bufs and c.last_vis_iters == 0
