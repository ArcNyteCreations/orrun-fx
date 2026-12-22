# SPDX-License-Identifier: GPL-3.0-or-later
"""Water and MPM material with smoke and air, both ways (docs/plans/sims-together.md gates A1 to A3)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.gas.settings import Channel, GasSettings  # noqa: E402


@pytest.fixture(autouse=True)
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def sand(x, v, dx, gravity=(0.0, 0.0, 0.0)):
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore

    m = M.resolve("sand")
    n = len(x)
    c = MpmCore((0, 0, 0), dx, np.stack([M.record(m, (dx / 2) ** 3)]), np.asarray(x, np.float32), np.asarray(v, np.float32),
                np.zeros(n, np.uint32), np.zeros((n, 2), np.float32), [M.wave_speed(m)], [False], gravity=gravity)
    return SimpleNamespace(c=c, materials=[m])


def air(dx, tiles, wind=(0.0, 0.0, 0.0)):
    from orrunfx.gas.mixture import Mixture
    from orrunfx.gas.vk import VkGasSolver

    g = VkGasSolver(GasSettings(lo=(0, 0, 0), hi=(1, 1, 1), dx=dx, gravity=(0, 0, 0), vorticity=0.0, wind=wind),
                    [Channel("density")])
    t = np.stack(np.meshgrid(*[np.arange(tiles)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.int32)
    g.grid.set_tiles(t)
    return g, Mixture()


def exchange(g, mix, dt):
    pl = g.r.plan()
    mix.force(g, pl, dt)
    mix.walls(g, pl)
    pl.run()
    mix.finish()


def test_drag_keeps_the_momentum_of_grains_and_air():
    """A1: thrown grains slow down, the air speeds up by as much."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.35, 0.65, (40, 3))
    s = sand(x, np.tile([5.0, 0, 0], (40, 1)), 0.02)
    g, mix = air(0.04, 4)
    mix.add_material("mpm", s)

    def momentum():
        a = np.array([g.grid.values(n).astype(np.float64).sum() for n in "uvw"]) * mix.density * g.grid.dx**3
        return s.c.read("v").astype(np.float64).sum(0) * s.c.pmass, a

    start = momentum()[0]
    for _ in range(5):
        exchange(g, mix, 1 / 48)
    grains, wind = momentum()
    given = np.linalg.norm(start - grains)
    assert given > 0.05 * np.linalg.norm(start) and mix.impulse > 0
    assert np.linalg.norm(grains + wind - start) < 1e-3 * given
    assert s.c.read("v")[:, 0].max() < 5.0


def test_drag_keeps_the_momentum_of_spray_and_air():
    """A1 for water: its flying droplets feel the air and push it, its body does not."""
    from orrunfx.flip.core import FlipCore

    dx = 0.04
    x = np.stack(np.meshgrid(*[np.arange(3) * 0.09 + 0.4] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    c = FlipCore(dx, x, np.tile(np.float32([6.0, 0, 0]), (len(x), 1)), gravity=(0, 0, 0))
    c.bufs["flag"].copy_from_numpy(np.ones(len(x), np.uint32).view(np.uint8).copy())  # SPRAY
    g, mix = air(0.04, 4)
    mix.add_water("liquid", SimpleNamespace(c=c))

    def momentum():
        wind = np.array([g.grid.values(n).astype(np.float64).sum() for n in "uvw"]) * mix.density * g.grid.dx**3
        return c.read("v").astype(np.float64).sum(0) * c.density * dx**3 / 8, wind

    start = momentum()[0]
    for _ in range(5):
        exchange(g, mix, 1 / 48)
    drops, wind = momentum()
    given = np.linalg.norm(start - drops)
    assert given > 0.005 * np.linalg.norm(start)
    assert mix.shares()["liquid"] > 0
    assert np.linalg.norm(drops + wind - start) < 1e-2 * given


def test_a_grain_falls_at_its_terminal_speed():
    """Half-millimetre quartz falls through still air at about 4 m/s (a cloud thin enough not to pull the air along:
    here, where the gas is not simulated at all)."""
    s = sand([[0.9, 0.9, 0.9]], [[0, 0, 0]], 0.02)
    g, mix = air(0.04, 1)
    mix.add_material("mpm", s)
    x = np.array([[0.36, 0.1, 0.1]], np.float32)  # just past the only tile, near enough that it has sums
    s.c.bufs["x"].copy_from_numpy(x.view(np.uint8).ravel())
    dt = 1 / 96
    for _ in range(150):
        s.c.add_velocity(np.array([[0, 0, -9.81 * dt]], np.float32))
        exchange(g, mix, dt)
    assert abs(-s.c.read("v")[0, 2] - 4.0) < 0.4


def test_wind_moves_loose_sand_but_not_the_inside_of_a_bed():
    """A2, and packed sand is a wall for the air."""
    h = 0.01
    bed = np.stack(np.meshgrid(np.arange(0.3, 0.7, h), np.arange(0.3, 0.7, h), np.arange(0.1, 0.3, h), indexing="ij"),
                   -1).reshape(-1, 3) + h / 2
    loose = np.random.default_rng(1).uniform([0.4, 0.4, 0.45], [0.6, 0.6, 0.6], (50, 3))
    x = np.concatenate([bed, loose])
    s = sand(x, np.zeros_like(x), 2 * h)
    g, mix = air(0.04, 4)
    mix.add_material("mpm", s)
    g.grid.set_field("u", np.full(g.grid.capacity * 512, 10.0, np.float32))
    exchange(g, mix, 1 / 48)
    v = s.c.read("v")
    inside = np.all((x > [0.36, 0.36, 0.16]) & (x < [0.64, 0.64, 0.24]), 1)
    assert inside.sum() > 1000 and np.all(v[inside] == 0.0)
    assert v[len(bed):, 0].min() > 0.2
    assert mix.packed >= 9 * 9 * 4
    wall = g.grid.values("solid").sum()
    assert wall * g.grid.dx**3 == pytest.approx(len(bed) * h**3, rel=0.3)


def scene(together=True):
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import GasDomain, GasSource, LiquidBody, MpmBody, Scene, Tank

    s = Scene()
    s.settings.sims_together = together
    s.tank = Tank((0, 0, 0), (0.8, 0.4, 0.8))
    s.liquid_bodies.append(LiquidBody("water", lo=(0, 0, 0), hi=(0.8, 0.4, 0.24), cell=0.05))
    s.mpm_bodies.append(MpmBody("sand", "sand", "box", (0.55, 0.1, 0.5), (0.7, 0.25, 0.6)))
    s.gas_domains.append(GasDomain("air", (0, 0, 0), (0.8, 0.4, 0.8), voxel_size=0.04))
    s.gas_sources.append(GasSource("jet", (0.25, 0.2, 0.36), size=(0.06, 0.06, 0.06), temperature=0.0,
                                   velocity=(0.0, 0.0, -4.0)))
    return Simulation(s)


def smoke_under(g, height):
    """The share of a gas grid's smoke in voxels wholly below ``height``."""
    rho = g.values("density").astype(np.float64)
    z = np.repeat(g.active_tiles()[:, 2], 512) * 8 + np.tile(np.arange(8), 64 * g.n_active)
    assert rho.sum() > 0
    return rho[(z + 1) * g.dx < height].sum() / rho.sum()


def test_smoke_blown_at_water_stays_out_of_it():
    """A3: a jet of smoke straight down onto a pool spreads over it; sand falling past gets its drag. A run resumed
    from a checkpoint is the same run."""
    from orrunfx.core import checkpoint

    sim = scene()
    pairs = {(r.source, r.target) for r in sim.coupler.rules}
    assert {("liquid", "gas"), ("mpm", "gas"), ("mpm", "liquid")} <= pairs
    sim.step(6)
    saved = checkpoint.snapshot(sim)
    sim.step(4)
    gas = sim.solvers["gas"]
    st = gas.stats()["material"]
    assert st["walls"] > 500 and st["impulse"] > 0
    g = gas.gas.grid
    assert smoke_under(g, 0.2) < 0.01

    again = scene()
    again.step(1)
    checkpoint.restore(again, *saved)
    again.step(4)
    assert np.array_equal(again.solvers["gas"].gas.grid.values("density"), g.values("density"))
    assert np.array_equal(again.solvers["mpm"].c.read("v"), sim.solvers["mpm"].c.read("v"))
    sim.close()
    again.close()

    apart = scene(together=False)
    assert not any(r.target == "gas" and r.source in ("mpm", "liquid") for r in apart.coupler.rules)
    apart.step(10)
    assert smoke_under(apart.solvers["gas"].gas.grid, 0.2) > 0.3  # the same jet without the coupling: into the pool
    apart.close()
