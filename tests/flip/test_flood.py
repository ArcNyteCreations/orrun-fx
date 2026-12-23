# SPDX-License-Identifier: GPL-3.0-or-later
"""Rivers and floods on a height map (docs/LIQUID.md "Rivers and floods"), gates R1-R4 of docs/plans/large-water.md."""

import math

import numpy as np
import pytest

G = 9.81


def flood(cell, ground, **kw):
    from orrunfx.flip.flood import Flood
    from orrunfx.simkit import device
    from orrunfx.simkit.vkreplay import Replay

    dev = device.make_device()
    f = Flood(dev, Replay(dev), cell, lambda x, y: np.broadcast_to(ground(x, y), np.shape(x)).astype(float), **kw)
    f.open()
    return f


def rough_ground(x, y):
    return (0.004 * (x * x + y * y) + 0.9 * np.sin(0.9 * x) * np.cos(0.7 * y) + 0.2 * np.sin(3.1 * x + 1.0) * np.sin(2.7 * y)
            + 50.0)


def test_a_lake_with_dry_shores_and_islands_stays_still(vulkan):
    """R1."""
    f = flood(0.5, rough_ground, rough=0.0)
    f.set_level(0.0, 2.0, 50.4)
    d = f.depths()[..., 0]
    assert ((d > 0).mean() > 0.05) and np.nanmax(f.bed[4:-4, 4:-4][d[4:-4, 4:-4] == 0]) > 50.4
    v0 = f.volume()
    for _ in range(12):
        f.run(5.0)
    m = f.read_map()
    assert np.abs(m[..., 1:3][m[..., 3] > 0.01]).max() < 1e-4
    assert f.volume() == pytest.approx(v0, rel=1e-5)


def test_a_dam_breaks_as_ritter_says(vulkan):
    """R2: on a dry bed, against the exact solution."""
    f = flood(0.5, lambda x, y: np.where((np.abs(y) < 1.0) & (np.abs(x) < 50.0), 0.0, 5.0), rough=0.0)
    f.cover((-50, -1), (50, 1))
    x, _ = f.centres()
    u = f.depths()
    u[..., 0] = np.where((f.bed < 1.0) & (x[:, None] < 0.0), 1.0, 0.0)
    f._put("u", u)
    f.run(5.0)
    j = int(-f.first[1])  # the row by y = 0
    got, c, xi = f.depths()[:, j, 0], math.sqrt(G), x / 5.0
    want = np.where(xi < -c, 1.0, np.where(xi < 2 * c, (2 * c - xi) ** 2 / (9 * G), 0.0))
    on = np.abs(x) < 50.0
    assert np.abs(got - want)[on].mean() < 0.02


def test_water_sloshes_in_a_bowl_as_thacker_says(vulkan):
    """R3: a flat surface swinging in a parabolic bowl, three swings, against the exact solution."""
    a, h0, r0 = 4.0, 0.5, 1.2  # bowl's radius at still water, its depth, how far the middle swings
    w = math.sqrt(2 * G * h0) / a

    def surface(x, y, t):
        return r0 * h0 / a**2 * (2 * x * math.cos(w * t) + 2 * y * math.sin(w * t) - r0)

    def bed(x, y):
        return h0 * ((x * x + y * y) / a**2 - 1.0)

    f = flood(0.1, bed, rough=0.0)
    f.cover((-6, -6), (6, 6))
    x, y = np.meshgrid(*f.centres(), indexing="ij")
    u = f.depths()
    u[..., 0] = np.maximum(surface(x, y, 0.0) - bed(x, y), 0.0)
    u[..., 1], u[..., 2] = 0.0, u[..., 0] * r0 * w  # the whole body moves together
    f._put("u", u)
    v0 = f.volume()
    f.run(3 * 2 * math.pi / w)
    want = np.maximum(surface(x, y, 0.0) - bed(x, y), 0.0)
    got = f.depths()[..., 0]
    wet = (want > 0) | (got > 1e-4)
    assert np.abs(got - want)[wet].mean() < 0.05 * h0
    assert f.volume() == pytest.approx(v0, rel=1e-4)


def test_what_goes_in_is_there_or_went_out(vulkan):
    """R4: a spring and rain on a slope with a drain and an edge to fall off; the map grows after the water."""
    from orrunfx.flip.flood import Inlet

    def ground(x, y):
        return np.where(x > 9.0, np.nan, -0.05 * x + 0.02 * y * y)

    f = flood(0.25, ground, inlets=[Inlet(0, 0, 0.6, 0.5), Inlet(6, 0, 0.4, -0.1)], rain=1e-5)
    small = f.shape
    out = []
    for _ in range(16):
        f.run(0.5)
        out.append(float(f.lost().astype(np.float64).sum()) * f.dx**2)
    assert f.shape[0] > small[0] and out[-1] > out[len(out) // 2] > 0
    x, _ = f.centres()
    assert f.lost()[x > 9.0].sum() > 0 and f.lost()[(x > 5) & (x < 7)].sum() > 0
    assert f.volume() + out[-1] == pytest.approx(f.put_in, rel=1e-4)
    assert (f.depths()[..., 0] >= 0).all()


def test_a_river_runs_as_deep_as_manning_says(vulkan):
    """A wide channel on an even slope: depth (q n / sqrt(S))^(3/5)."""
    from orrunfx.flip.flood import Inlet

    f = flood(0.5, lambda x, y: np.where((np.abs(y) < 4.0) & (x > -4), np.where(x > 40, np.nan, -0.01 * x), 3.0), rough=0.03,
              inlets=[Inlet(0, 0, 3.0, 8.0)])
    f.run(60.0)
    x, y = f.centres()
    d = f.depths()[(x > 15) & (x < 25)][:, np.abs(y) < 3.0, 0]
    assert d.mean() == pytest.approx((1.0 * 0.03 / math.sqrt(0.01)) ** 0.6, rel=0.05)
