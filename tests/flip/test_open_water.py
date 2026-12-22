# SPDX-License-Identifier: GPL-3.0-or-later
"""Open water whose simulated patches place themselves (docs/LIQUID.md "Open water"), gates P1-P5 and J1 of
docs/plans/large-water.md."""

import math

import numpy as np
import pytest

from orrunfx.scene.scene import LiquidBody, RigidBox, Scene


def _sea(crates=(), wind=1.0, fetch=0.05, cell=0.25, **kw):
    from orrunfx.core.simulation import Simulation

    body = LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=cell, ground=False, ocean_wind=wind,
                      ocean_fetch=fetch, **kw)
    s = Simulation(Scene(liquid_bodies=[body], rigid_boxes=list(crates)))
    return s, s.solvers["liquid"]


def _pose(s, i=0):
    return np.asarray(s.solvers["rigid"]._poses()[0][i], np.float64)


def _core(ocean, dx):
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.patches import Patches, Sea

    none = np.zeros((0, 3), np.float32)
    c = FlipCore(dx, none, none, origin=(0.0, 0.0, 0.0))
    return c, Patches(c, Sea(ocean, 0.0))


def test_water_comes_before_a_crate_touches_it(vulkan):
    """P1: an empty sea costs nothing; a falling crate has water under it before it lands, and it is held up."""
    s, liq = _sea([RigidBox("crate", position=(0, 0, 2.0), half_extents=(0.4,) * 3, density=500.0)])
    s.step()
    assert liq.c.ocean.active is False and liq.stats()["particles"] == 0
    first = None
    for _ in range(19):
        s.step()
        if liq.c.ocean.active and first is None:
            first = _pose(s)[2] - 0.4
    assert first is not None and first > 0.0
    assert liq.c.ocean.missing == 0
    z = [_pose(s)[2]]
    s.step()
    assert z[0] < 0.4 and _pose(s)[2] - z[0] > -5.0 / 24  # (it falls at 6 m/s: the water slows it)


def test_two_things_far_apart_are_two_patches(vulkan):
    """P1: the sea between them is not simulated; and what nothing asks for any more goes."""
    from orrunfx.flip.ocean import Ocean

    dx, h = 0.5, 1 / 8
    c, p = _core(Ocean(wind=2.0, fetch=100.0, shortest=2.0), dx)
    one = p.need((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), (0, 0, 0))
    two = p.need((199.5, -0.5, -0.5), (200.5, 0.5, 0.5), (0, 0, 0))
    p.aim([one], h)
    c.run(h)
    alone = p.have.sum()
    p.aim([one, two], h)
    c.run(h)
    assert len(p.have) == 2 and p.have.sum() == pytest.approx(2 * alone, rel=0.05)
    assert p.missing == 0
    for _ in range(26):  # 3.3 s
        p.aim([], h)
        c.run(h)
    assert not p.active and (c.read("flag") == 2).all()


def test_the_patch_follows_a_towed_box(vulkan):
    """P2: 30 m at 5 m/s, always inside simulated water, with no particle missing and the patch not growing."""
    from orrunfx.flip.ocean import Ocean

    dx, h, v = 0.5, 1 / 12, 5.0
    c, p = _core(Ocean(wind=2.0, fetch=100.0, shortest=2.0), dx)
    sizes = []
    for f in range(72):
        x = v * f * h
        p.aim([p.need((x - 0.5, -0.5, -0.4), (x + 0.5, 0.5, 0.6), (v, 0, 0))], h)
        c.run(h)
        a, m = p.cell_mask()
        i = np.floor((np.array([[x - 0.5, -0.5], [x + 0.5 + v * h, 0.5]])) / dx).astype(int) - a
        assert m[i[0, 0] - 4 : i[1, 0] + 5, i[0, 1] - 4 : i[1, 1] + 5].all(), f
        sizes.append(len(p.tiles()))
    assert p.missing == 0
    assert max(sizes) == pytest.approx(np.mean(sizes[36:]), rel=0.25)  # (what it left behind goes)


def test_a_patch_moves_as_the_sea_round_it(vulkan):
    """P3: the level and shape of a patch in waves against the wave sum, over 3 s."""
    from orrunfx.flip.ocean import Ocean

    dx = 0.3125
    o = Ocean(wind=12, fetch=20_000, shortest=16 * dx, seed=2)
    c, p = _core(o, dx)
    need = p.need((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), (0, 0, 0))
    off, err = [], []
    for _ in range(72):
        p.aim([need], 1 / 24)
        c.run(1 / 24)
        a, m = p.cell_mask()
        cells, phi = c.read_phi()
        i = np.floor(c.cell_centre(cells) / dx + 1e-6).astype(int)
        z = c.cell_centre(cells)[:, 2]
        floor = float(p.floor[p.on].min())
        j = i[:, :2] - a
        ok = ((j >= 0) & (j < m.shape)).all(1) & (z > floor)
        h = np.zeros(m.shape)
        np.add.at(h, (j[ok, 0], j[ok, 1]), np.minimum(phi[ok], 1.0) * dx)
        x, y = np.argwhere(m.any(1)).ravel(), np.argwhere(m.any(0)).ravel()
        n = len(x) // 4
        pick = np.stack(np.meshgrid(x[n:-n], y[n:-n], indexing="ij"), -1).reshape(-1, 2)
        got = h[pick[:, 0], pick[:, 1]] + floor
        want = o.height_at((pick + a + 0.5) * dx, p.time)
        off.append((got - want).mean())
        err.append(np.var(got - want))
    off = np.array(off)
    assert p.missing == 0
    assert np.abs(off - off[:12].mean()).max() < 0.08 * o.wave_height(), off
    assert math.sqrt(np.mean(err)) < 0.05 * o.wave_height(), math.sqrt(np.mean(err)) / o.wave_height()


def test_a_crate_half_as_heavy_as_water_floats_half_under(vulkan):
    """P4: at rest in a calm sea, its middle is at the water's level within 5 % of its height."""
    s, liq = _sea([RigidBox("crate", position=(0, 0, 0.04), half_extents=(0.5,) * 3, density=500.0)])
    z = []
    for _ in range(42):  # (one swing: 1.7 s)
        s.step()
        z.append(_pose(s)[2])
    assert np.mean(z) == pytest.approx(0.0, abs=0.05), z[::4]


def test_resume_over_a_change_of_tiles(vulkan):
    """P5: saved while the patch follows a crate, loaded into a new solver and run on: the same bits."""
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation

    def sim():
        body = LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=6.0,
                          ocean_fetch=0.5, foam=1.0)
        crate = RigidBox("crate", position=(0, 0, 0.6), half_extents=(0.4,) * 3, density=400.0, velocity=(6.0, 0, 0))
        return Simulation(Scene(liquid_bodies=[body], rigid_boxes=[crate]))

    a = sim()
    for _ in range(4):
        a.step()
    for _ in range(12):  # saved every frame, so the last is just before a change
        saved, tiles = checkpoint.snapshot(a), a.solvers["liquid"].c.ocean.tiles()
        a.step()
        now = a.solvers["liquid"].c.ocean.tiles()
        if len(now) != len(tiles) or (now != tiles).any():
            break
    else:
        pytest.fail("the patch did not change")
    a.step()
    a.step()
    b = sim()
    checkpoint.resume(b, *saved)
    for _ in range(a.frame - b.frame):
        b.step()
    for name in ("x", "v", "flag"):
        assert np.array_equal(a.solvers["liquid"].c.read(name), b.solvers["liquid"].c.read(name)), name
