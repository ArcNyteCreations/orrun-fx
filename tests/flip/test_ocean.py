# SPDX-License-Identifier: GPL-3.0-or-later
"""Wind waves and a water tank cut out of them (docs/LIQUID.md "Ocean"), gate L5 of docs/plans/sims-together.md."""

import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def vulkan():
    pytest.importorskip("slangpy")
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


@pytest.mark.parametrize("wind, fetch, depth", [(10.0, 50_000.0, 0.0), (15.0, 100_000.0, 10.0)])
def test_the_sea_has_its_winds_spectrum(wind, fetch, depth):
    """L5: buoys' records (heights over time, their spectrum taken by Fourier transform, averaged over a thousand
    buoys) have the energy JONSWAP / TMA gives each band of frequencies, within 5 %."""
    from orrunfx.flip.ocean import Ocean, frequency, jonswap

    o = Ocean(wind=wind, fetch=fetch, depth=depth, shortest=2.0, seed=3)
    top = float(frequency(o.k_max, o.depth))
    dt = 0.8 * math.pi / top
    n = 2048
    f = 2 * math.pi * np.fft.rfftfreq(n, dt)
    power = np.zeros(len(f))
    window = np.hanning(n)
    for p in o.patches:  # (the patches' phases are independent, so their energies add)
        a = np.stack([p.field(p.modes(i * dt))[::8, ::8].ravel() for i in range(n)])
        power += 2 * (np.abs(np.fft.rfft(a * window[:, None], axis=0)) ** 2).mean(1) / (window**2).sum() / n
    w = np.linspace(1e-3, top, 200_001)
    s = jonswap(w, wind, fetch, depth)
    total = np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(w))])
    edges = np.interp(np.linspace(0, 1, 5) * total[-1], total, w)  # four bands of equal energy
    edges[0], edges[-1] = 0.0, 1e9
    got = np.array([power[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:], strict=True)])
    assert np.allclose(got, total[-1] / 4, rtol=0.05), got / (total[-1] / 4)
    assert abs(o.wave_height() / (4 * math.sqrt(total[-1])) - 1) < 0.01


def test_the_waves_settings_do_what_they_say():
    """Chop leaves the sea's level and height alone and leans it to sharp crests by Stokes' second order (skewness 3 times
    the mean wavenumber over the height's spread); alignment, waves against the wind and the peak move the energy round."""
    from orrunfx.flip.ocean import Ocean

    kw = dict(wind=10.0, fetch=50_000.0, shortest=4.0, seed=1)
    round_, sharp = Ocean(**kw), Ocean(**kw, chop=1.0)
    skew, want = [], []
    for t in range(0, 200, 10):
        p = sharp.patches[0]
        even = p.parts(float(t))[0]
        a, b = p.height(even, 0.0), p.height(even, 1.0)
        assert abs(b.mean()) < 2e-3 * a.std() and b.std() == pytest.approx(a.std(), rel=0.02)
        skew.append((b**3).mean() / b.std() ** 3 - (a**3).mean() / a.std() ** 3)
        want.append(3 * (np.abs(p.h0) ** 2 * p.k).sum() / 2 / a.std())
    assert np.mean(skew) == pytest.approx(np.mean(want), rel=0.25)
    xy = np.random.default_rng(0).uniform(-50, 50, (300, 2))
    np.testing.assert_allclose(sharp.height_at(xy, 3.0), sharp.smooth(3.0)(xy), atol=0.002 * round_.wave_height())

    def share(o, way):  # of the energy that runs within 90 degrees of ``way``
        e = [(np.abs(p.h0) ** 2, np.cos(np.arctan2(p.ky, p.kx) - way) > 1e-9) for p in o.patches]
        return sum(a[on].sum() for a, on in e) / sum(a.sum() for a, _ in e)

    def peaked(o):
        return max((np.abs(p.h0) ** 2).max() for p in o.patches) / o.wave_height() ** 2

    assert share(Ocean(**kw, align=0.0), 0.0) == pytest.approx(0.5, abs=0.02)
    assert share(Ocean(**kw, align=8.0), 0.0) > share(round_, 0.0) > 0.8
    assert share(Ocean(**kw, against=0.0), math.pi) < 1e-3 < share(round_, math.pi)
    assert peaked(Ocean(**kw, peak=7.0)) > peaked(round_) > peaked(Ocean(**kw, peak=1.0))


def test_the_water_under_the_waves_moves_with_them():
    """The velocity at the surface is how fast the surface rises; under it, the flow keeps its volume and dies out."""
    from orrunfx.flip.ocean import OceanTank, Ocean

    o = Ocean(wind=10, fetch=20_000, depth=12, seed=1)
    p = np.array([[3.0, 4.0], [17.0, -8.0], [-31.0, 2.0]])
    h = 1e-3
    rise = (o.height_at(p, 2 + h) - o.height_at(p, 2 - h)) / (2 * h)
    top = np.column_stack([p, o.height_at(p, 2.0)])
    assert np.allclose(o.velocity_at(top, 2.0)[:, 2], rise, atol=1e-4)
    bed = np.column_stack([p, np.full(3, -12.0)])
    assert np.abs(o.velocity_at(bed, 2.0)[:, 2]).max() < 1e-6  # nothing goes through the sea bed
    # what the shader reads (tables, linear between their cells) against every wave summed
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-20, 20, (200, 2)), rng.uniform(-6, 0.5, 200)])
    got, want = OceanTank.sampler(o, 2.0, 8.0)(x), o.velocity_at(x, 2.0)
    assert np.sqrt(((got - want) ** 2).mean()) < 0.1 * np.sqrt((want**2).mean())


def test_a_tank_moves_as_the_sea_round_it(vulkan):
    """A 10 m tank in 23 m waves half as high as its water: its middle, which only the water carries, follows the
    sea's surface; and water flowing in and out keeps its level (nothing is lost for want of particles)."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.ocean import Ocean, OceanTank, seed_tank

    dx, side, deep = 0.3125, 10.0, 2.5
    o = Ocean(wind=12, fetch=20_000, shortest=16 * dx, seed=2)
    lo, hi = (0, 0, -deep), (side, side, 0)
    x, v, wet = seed_tank(o, lo, hi, dx)
    c = FlipCore(dx, x, v)
    tank = OceanTank(c, o, lo, hi, wet)
    n = round(side / dx)
    g = (np.arange(n) + 0.5) * dx
    xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)

    def surface():
        cells, phi = c.read_phi()
        ctr = c.cell_centre(cells)
        i = np.floor(ctr / dx + 1e-6).astype(int)
        m = (i[:, 0] >= 0) & (i[:, 0] < n) & (i[:, 1] >= 0) & (i[:, 1] < n) & (ctr[:, 2] > -deep)
        h = np.zeros((n, n))
        np.add.at(h, (i[m, 0], i[m, 1]), np.minimum(phi[m], 1.0) * dx)
        return h - deep

    off, err, sea = [], [], []
    mid = slice(n // 4, 3 * n // 4)
    for _ in range(72):
        c.run(1 / 24)
        a, b = surface()[mid, mid], o.height_at(xy, tank.time).reshape(n, n)[mid, mid]
        off.append(a.mean() - b.mean())
        err.append(((a - a.mean() - b + b.mean()) ** 2).mean())
        sea.append(b.ravel())
    off = np.array(off)
    assert tank.missing == 0
    # the phase field reads a random packing's level a little low, always the same: what counts is that it stays
    assert np.abs(off - off[:12].mean()).max() < 0.08 * o.wave_height(), off
    assert math.sqrt(np.mean(err)) < 0.05 * o.wave_height(), math.sqrt(np.mean(err)) / o.wave_height()


def test_an_ocean_in_a_scene(vulkan):
    """Water with Ocean wind in the app's scene: the sea is drawn with its simulated patch left out, it does not
    sleep, and it refuses a tank."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot
    from orrunfx.core.validate import validate_scene
    from orrunfx.scene.scene import Tank

    e = Engine()
    e.create_object("liquid_body", "bay", lo=[-2, -2, -1], hi=[2, 2, 0], cell=0.25, ocean_wind=8.0, ocean_fetch=1.0,
                    ocean_extent=5.0)
    e.step(1)
    pts, tris = snapshot(e).seas["bay::sea"]  # nothing in it: all of it is the drawn sea
    assert pts[:, 0].min() == pytest.approx(-7) and pts[:, 1].max() == pytest.approx(7)
    e.create_object("rigid_box", "crate", position=[0, 0, 0.3], half_extents=[0.4, 0.4, 0.4], density=400.0)
    e.step(3)
    s = snapshot(e)
    pts, tris = s.seas["bay::sea"]
    mid = pts[tris].mean(1)
    assert not ((np.abs(mid[:, 0]) < 1.2) & (np.abs(mid[:, 1]) < 1.2)).any()
    assert e.sim.solvers["liquid"].stats()["asleep"] is False
    assert set(s.liquid_surfaces) >= {"bay"}
    sc = e.scene
    sc.tank = Tank()
    with pytest.raises(ValueError, match="tank"):
        validate_scene(sc)


def test_the_drawn_sea_follows_the_water_in_it():
    """The sheet round a square patch: at the water's own height there whatever that is, as the open sea 10 cells out."""
    from orrunfx.flip import sheet

    dx, mask = 0.25, np.ones((32, 32), bool)

    def flat(xy):
        return np.zeros(len(xy))

    free = sheet.build(flat, dx, (-20, -20), (28, 28), (0, 0), mask)
    out = np.maximum(-free.points[:, :2], free.points[:, :2] - 8.0).max(1)  # metres outside the patch
    n = len(free.x) * len(free.y)
    for up in (-0.2, 0.2):
        got = sheet.build(flat, dx, (-20, -20), (28, 28), (0, 0), mask, top=lambda xy, z, up=up: np.full(len(xy), up))
        lift = (got.points - free.points)[:n, 2]
        assert lift[np.abs(out[:n]) < 0.1] == pytest.approx(up, abs=0.02 * dx)
        assert np.abs(lift[out[:n] > 10.5 * dx]).max() < 1e-6
    gone = np.setdiff1d(np.arange(n), free.triangles)
    assert out[gone].max() < -5 * dx + 1e-6  # nothing is left out but the middle


def test_a_sea_from_before_keeps_its_box(vulkan):
    """Format 24 (saved by the version before this one): the box is the piece simulated, on the old solve."""
    from pathlib import Path

    from orrunfx.core.commands import Engine
    from orrunfx.flip.ocean import OceanTank

    e = Engine()
    e.load_scene(str(Path(__file__).parents[1] / "data" / "scenes" / "format24-open-sea.orrun"))
    assert e.scene.settings.open_water is False and e.scene.ground_height() == 0.0
    b = e.scene.liquid_bodies[0]
    assert (b.ocean_chop, b.most_steps) == (0.0, 0)  # its waves as round as they were, its steps not held back
    e.step(2)
    tank = e.sim.solvers["liquid"].c.ocean
    assert tank.ocean.as_saved  # (its sums in the old order)
    assert type(tank) is OceanTank and tuple(tank.hi) == (1, 1, 0)


def test_an_ocean_resumes_bit_for_bit(vulkan):
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, Scene, Settings

    def sim():
        return Simulation(Scene(settings=Settings(open_water=False), liquid_bodies=[LiquidBody("bay", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.125, foam=1.0,
                                                          ocean_wind=6.0, ocean_fetch=1.0)]))

    a = sim()
    for _ in range(4):
        a.step()
    saved = checkpoint.snapshot(a)
    for _ in range(4):
        a.step()
    b = sim()
    checkpoint.resume(b, *saved)
    for _ in range(4):
        b.step()
    for name in ("x", "v", "flag"):
        assert np.array_equal(a.solvers["liquid"].c.read(name), b.solvers["liquid"].c.read(name)), name
