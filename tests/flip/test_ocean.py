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


def _rim(tris) -> int:
    """How many points the sheet's hanging rim has (it comes last: its top row, then its low one)."""
    return int(tris[-1, 2] - tris[-1, 0])


def test_an_ocean_in_a_scene(vulkan):
    """Water with Ocean wind in the app's scene: it does not sleep, the sea is drawn round it, and it refuses a tank."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot
    from orrunfx.core.validate import validate_scene
    from orrunfx.scene.scene import Tank

    e = Engine()
    e.create_object("liquid_body", "bay", lo=[-2, -2, -1], hi=[2, 2, 0], cell=0.25, ocean_wind=8.0, ocean_fetch=1.0,
                    ocean_extent=5.0)
    e.create_object("rigid_box", "crate", position=[0, 0, 0.6], half_extents=[0.4, 0.4, 0.4], density=400.0)
    e.step(8)
    s = snapshot(e)
    pts, tris = s.seas["bay::sea"]
    assert pts[:, 0].min() == pytest.approx(-7) and pts[:, 1].max() == pytest.approx(7)
    mid = pts[tris].mean(1)
    # the simulated piece is left out, but for the cells at its edge that the sea is drawn over
    assert not ((np.abs(mid[:, 0]) < 1.2) & (np.abs(mid[:, 1]) < 1.2)).any()
    # the drawn sea crosses the tank's drawn surface within the overlap: over it at the tank's edge, under it further in
    ocean, extent = e.sim.solvers["liquid"].c.ocean, 5.0

    def rims(pts, tris):
        p = pts[np.unique(tris[(tris < len(pts) - 2 * _rim(tris)).all(1)])]  # (without the rim that hangs down)
        return p, 2.0 - np.abs(p[:, :2]).max(1)

    p, d = rims(pts, tris)
    gap = s.liquid_surfaces["bay"].sample_sdf(p)
    assert d.max() == pytest.approx(0.75) and gap[np.abs(d) < 0.07].min() > 0
    assert (gap[d > 0.74] < 0).mean() > 0.95
    assert np.abs(gap[(d > 0.3) & (d < 0.6)]).max() < 0.12  # half a cell: no lip there
    # and follows it up and down (at other cell sizes the drawn water stands over the sea instead of under it)
    free, _ = ocean.sheet(extent)
    for up in (-0.2, 0.2):
        q, _ = ocean.sheet(extent, top=lambda xy, z, up=up: z + up)
        lift = (q - free)[:, 2]
        off = np.abs(q[:, :2]).max(1) - 2.0
        assert lift[np.abs(off) < 0.1] == pytest.approx(up, abs=1e-3)
        assert np.abs(lift[off > 2.6]).max() < 1e-6
    assert e.sim.solvers["liquid"].stats()["asleep"] is False
    assert set(s.liquid_surfaces) >= {"bay"}
    sc = e.scene
    sc.tank = Tank()
    with pytest.raises(ValueError, match="tank"):
        validate_scene(sc)


def test_an_ocean_resumes_bit_for_bit(vulkan):
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, Scene

    def sim():
        return Simulation(Scene(liquid_bodies=[LiquidBody("bay", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.125, foam=1.0,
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
