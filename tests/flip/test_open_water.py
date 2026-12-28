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


def test_a_big_island_has_full_water_along_its_shore_only(vulkan):
    """A field part wider than six tiles asks for water where its side meets the sea, not under all of it, and none is
    made inside it. (One side is inside a tile, the others are at a tile's edge.)"""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "island", {"size": [15.4, 16.0, 6.0], "center": [0.3, 0.0, 0.0]})
    e.field_collider("island", cell=0.1)
    e.scene.add(LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=1.0,
                           ocean_fetch=0.05))
    e._invalidate()
    e.step(2)
    c = e.sim.solvers["liquid"].c
    x = c.read("x")[c.read("flag") < 2]
    off = np.maximum(np.abs(x[:, 0] - 0.3) - 7.7, np.abs(x[:, 1]) - 8.0)  # how far out from the shore
    assert len(x) and off.max() < 3 * c.ocean.size
    assert off[x[:, 2] > -2.9].min() > -0.1
    round_it = np.histogram(np.arctan2(x[:, 1], x[:, 0]), 16, (-math.pi, math.pi))[0]
    assert (round_it > 0).all()
    assert c.ocean.missing == 0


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
    assert np.abs(off).max() < 0.08 * o.wave_height(), off
    assert math.sqrt(np.mean(err)) < 0.05 * o.wave_height(), math.sqrt(np.mean(err)) / o.wave_height()


def test_a_crate_half_as_heavy_as_water_floats_half_under(vulkan):
    """P4: at rest in a calm sea, its middle is at the water's level within 5 % of its height."""
    s, liq = _sea([RigidBox("crate", position=(0, 0, 0.15), half_extents=(0.5,) * 3, density=500.0)])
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
    assert np.array_equal(a.solvers["liquid"].foam.read(), b.solvers["liquid"].foam.read())


def test_a_stone_sinks_out_of_the_full_water(vulkan):
    """It takes no simulated water along to the deep, and falls at the speed its drag allows, not freely."""
    s, liq = _sea([RigidBox("stone", position=(0, 0, -9.0), half_extents=(0.25,) * 3, density=2000.0)])
    z = [_pose(s)[2]]
    for _ in range(48):
        s.step()
        z.append(_pose(s)[2])
    assert not liq.c.ocean.active
    assert liq.c.block_bounds() is None and not liq.c.box_impulses().any()  # (nothing left of the water it met)
    # terminal: (2000 - 1000) g V = 1/2 1000 Cd A v^2
    v = math.sqrt(2 * 9.81 * 0.5 / 1.05)
    assert (z[-7] - z[-1]) * 4 == pytest.approx(v, rel=0.05)


def test_water_at_the_patch_side_is_not_spray(vulkan):
    """J1: still water in the outermost cells, half empty as nothing lies beyond, was drawn as a row of droplets."""
    from scipy.ndimage import binary_erosion

    s, liq = _sea([RigidBox("crate", position=(0, 0, 0.5), half_extents=(0.4,) * 3, density=500.0)], wind=6.0, fetch=5.0)
    edge = 0
    for _ in range(12):
        s.step()
        o, f, x = liq.c.ocean, liq.c.read("flag"), liq.c.read("x")
        if not o.active:
            continue
        p = x[f == 1]
        first, mask = o.cell_mask()
        inner = binary_erosion(mask)
        i = np.floor(p[:, :2] / liq.c.dx).astype(int) - first
        ok = ((i >= 0) & (i < mask.shape)).all(1)
        deep = np.zeros(len(p), bool)
        deep[ok] = inner[i[ok, 0], i[ok, 1]]
        edge += int((~deep & (p[:, 2] < o.source.height(p[:, :2], o.time) + 0.25 * liq.c.dx)).sum())
    assert o.active and (f == 0).sum() > 1000 and edge == 0


def test_the_sea_meets_the_patch(vulkan):
    """J1: across the join the drawn sea and the drawn water have the same height and slope where one goes under the
    other, and the sea lies over the water's own edge."""
    from orrunfx.flip import sheet as S
    from orrunfx.solvers.liquid import SEA

    s, liq = _sea([RigidBox("crate", position=(0, 0, 0.0), half_extents=(0.4,) * 3, density=500.0)], wind=9.0,
                  fetch=2.0, ocean_extent=20.0)
    for _ in range(8):
        s.step()
    dx = liq.c.dx
    water = liq.surface_stores()["sea"]
    pts, tris = liq.sea_meshes()["sea" + SEA]
    first, mask = liq.c.ocean.cell_mask()
    from scipy.ndimage import distance_transform_edt, map_coordinates

    d = np.where(mask, distance_transform_edt(mask) - 0.5, 0.0)
    at = map_coordinates(d, (pts[:, :2] / dx - first - 0.5).T, order=1, cval=0.0)

    def gap(p):  # metres the sheet is over the water there
        return np.asarray(water.sample_sdf(p.astype(np.float64)), np.float64)

    over = gap(pts[(at > 0.6) & (at < 2.4)])
    assert len(over) > 200 and 0.0 < np.quantile(over, 0.02) and np.quantile(over, 0.98) < 0.05 * dx
    cross = pts[(at > 2.6) & (at < 3.4)]
    assert np.quantile(np.abs(gap(cross)), 0.98) < 0.05 * dx
    # slopes: along every edge of the drawn sea there, up to the crossing, the gap changes by less than tan(3 degrees)
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    e = e[((at[e] > 1.0) & (at[e] < 3.1)).all(1)]
    turn = np.abs(gap(pts[e[:, 0]]) - gap(pts[e[:, 1]])) / np.linalg.norm(pts[e[:, 0], :2] - pts[e[:, 1], :2], axis=1)
    assert len(e) > 200 and np.quantile(turn, 0.98) < math.tan(math.radians(3))
    assert S.CROSS == 3.0


def test_hair_and_sand_meet_only_real_water(vulkan):
    """Hair does not get wet from the patches' spare particles, and sand lies on a shallow sea's bed."""
    from types import SimpleNamespace

    from orrunfx.core.simulation import Simulation
    from orrunfx.flip.ocean import Ocean
    from orrunfx.hair.solver_slang import SlangFibreSolver
    from orrunfx.scene.scene import MpmBody, MpmDomain

    c, _ = _core(Ocean(wind=1.0, fetch=50.0, shortest=2.0, seed=1), 0.25)
    c.grow(1000)
    flag = np.full(1000, 2, np.uint32)
    flag[:10] = 0
    c.write("flag", flag)
    hair = SimpleNamespace(liquid=SimpleNamespace(core=c), sim=SimpleNamespace(liquid=None, dev=c.dev, rp=c.rp))
    SlangFibreSolver._take_liquid(hair)
    x = hair.sim.liquid.x.to_numpy().view(np.float32).reshape(-1, 3)
    assert not x[:10].any() and x[10:, 0].min() > 1e5

    sea = LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=1.0, ocean_fetch=0.05,
                     ocean_depth=3.0)
    s = Simulation(Scene(liquid_bodies=[sea], mpm_domains=[MpmDomain("dom", lo=(-1, -1, -4), hi=(1, 1, 1), cell=0.1)],
                         mpm_bodies=[MpmBody("sand", lo=(-0.2, -0.2, -2.9), hi=(0.2, 0.2, -2.6))]))
    assert s.solvers["mpm"].core.ground == pytest.approx(-3.0)


def test_a_drop_at_the_edge_of_a_ledge_stays_slow(vulkan):
    """A lone drop on a floor has no pressure to hold it. Beside the floor's edge its affine part fed its own speed (up to
    1.7 times a substep), and the river it came from took ever more substeps until a frame never ended."""
    from orrunfx.flip.gates import box_record
    from orrunfx.flip.ocean import Ocean

    dx = 0.25
    c, p = _core(Ocean(wind=1.0, fetch=50.0, shortest=2.0, seed=1), dx)
    # a ledge out of the water whose top is just over the middle of a cell and whose edge lies between cells
    top = 4.55 * dx
    c.set_boxes(np.stack([box_record((0, -0.75, top - 1.0), (1.5, 0.75, 1.0))]))
    need = [p.need((-1.5, -1.5, -1.0), (1.5, 0.0, 1.5), (0, 0, 0))]
    p.aim(need, 1 / 24)
    c.run(1 / 24)
    x, v, f = c.read("x"), c.read("v"), c.read("flag")
    drops = np.array([[-1.0 + 1.02 * k, -dx * (0.4 + 0.06 * k), top + 0.07 * dx] for k in range(3)], np.float32)
    k = np.flatnonzero(f == 2)[: len(drops)]
    x[k], v[k], f[k] = drops, (0.02, 0.0, 0.0), 0
    turn = c.read("C")
    turn[k] = 0.1  # 1/s: as water just come from the stream has
    for name, a in (("x", x), ("v", v), ("flag", f), ("C", turn)):
        c.write(name, a)
    fast = []
    for _ in range(16):
        p.aim(need, 1 / 24)
        c.run(1 / 24)
        fast.append(float(np.linalg.norm(c.read("v")[k], axis=1).max()))
        if fast[-1] > 5.0:
            break
    assert max(fast) < 0.1 and (c.read("flag")[k] == 0).all(), fast


def test_no_frame_takes_more_steps_than_asked():
    from types import SimpleNamespace

    from orrunfx.flip.core import FlipCore

    c = SimpleNamespace(gravity=(0, 0, -9.81), max_speed=1e6, box_speed=0.0, n_tris=0, ocean=None, taps=None, cfl=1.0, dx=0.1,
                        least_rate=0.0, most_rate=500 * 24.0, tension_dt=lambda: math.inf)
    assert FlipCore.substeps_for(c, 1 / 24) == 500
    c.max_speed = 10.0
    assert FlipCore.substeps_for(c, 1 / 24) == 5
    c.most_rate, c.max_speed = 0.0, 1e6
    assert FlipCore.substeps_for(c, 1 / 24) > 400_000


def test_the_settings_reach_the_water(vulkan):
    """Every setting of the sea, foam, steps and surface gets to what it steers."""
    s, liq = _sea([RigidBox("crate", position=(0, 0, 0.0), half_extents=(0.4,) * 3, density=500.0)], wind=6.0, fetch=5.0,
                  foam=1.0, ocean_height=0.5, ocean_chop=1.5, ocean_shortest=4.0, ocean_alignment=2.0, ocean_against=0.25,
                  ocean_peak=2.0, foam_speed=0.3, foam_rise=0.1, foam_most=5000, step_cells=0.5, most_steps=100,
                  surface_radius=1.0, surface_smooth=0.5, surface_detail=0.5)
    o, f = liq.c.ocean.source.ocean, liq.foam
    assert (o.height, o.chop, o.shortest, o.align, o.against, o.peak) == (0.5, 1.5, 4.0, 2.0, 0.25, 2.0)
    assert (f.speed, f.rise, f.cap, liq.c.cfl, liq.c.most_rate) == (0.3, 0.1, 5000, 0.5, 2400.0)
    for _ in range(2):
        s.step()
    assert "sea" in liq.surface_stores()
    m = liq._t.surface_maker
    assert (m.cell, m.smooth) == (0.5 * liq.c.dx, 0.5) and m.r == pytest.approx(0.5 * liq.c.dx)


def test_force_objects_act_on_open_water(vulkan):
    """Force objects (docs/FORCES.md) in open sea: a whirlpool turns the water it names; wind blows on a crate in the air and
    not on the same crate under water, also after the patch has grown and left empty places behind."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import ForceObject

    def sim(z, *forces, more=()):
        body = LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=1.0, ocean_fetch=0.05)
        s = Simulation(Scene(liquid_bodies=[body], forces=list(forces), rigid_boxes=[
            RigidBox("crate", position=(0, 0, z), half_extents=(0.4,) * 3, density=1000.0), *more]))
        return s

    pool = ForceObject("pool", type="vortex", position=(1.0, 0, -1), speed=1.0, radius=0.5, reach=2.0, height=0.0, inflow=0.0,
                       lift=0.0, stir=8.0, weights="sea 1, * 0")
    s = sim(-0.6, pool)
    for _ in range(4):
        s.step()
    c = s.solvers["liquid"].c
    x, v = c.read("x") - (1.0, 0, 0), c.read("v")
    ring = (c.read("flag") == 0) & (np.abs(np.hypot(x[:, 0], x[:, 1]) - 0.5) < 0.2) & (x[:, 0] > 0)
    assert v[ring, 1].mean() > 0.15  # (0.002 without it)

    wind = ForceObject("gale", type="wind", speed=30.0, rotation=(0, 90, 0))
    late = RigidBox("late", position=(6, 0, 2), half_extents=(0.4,) * 3, density=1000.0)  # falls in: more patches
    s = sim(-1.2, wind, more=[late])
    s.step()
    before = s.solvers["liquid"].c.n
    for _ in range(16):
        s.step()
    assert s.solvers["liquid"].c.n > before
    water = s.solvers["force"].field._in.water
    c = s.solvers["liquid"].c
    x, k = c.read("x"), c.read("flag")
    wet = x[k == 0]
    deep = wet[np.argsort(wet[:, 2])[len(wet) // 2]]
    share = water.share(np.array([deep, [0.0, 0.0, 1.5]]))
    assert share[0] > 0.9 and share[1] == 0.0
    c.bufs["x"].copy_from_numpy(np.where((k == 2)[:, None], (0.0, 0.0, 1.5), x).astype(np.float32).view(np.uint8).ravel())
    water.forget()
    assert (k == 2).sum() > 100 and water.share(np.array([[0.0, 0.0, 1.5]]))[0] == 0.0  # (empty places are not water)


def test_sand_dropped_on_the_open_sea_brings_its_water(vulkan):
    """The sea asked the sand for a box it could not give, and the scene stopped (issue 792)."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import MpmBody, MpmDomain

    sea = LiquidBody("sea", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=1.0, ocean_fetch=0.05)
    s = Simulation(Scene(liquid_bodies=[sea], mpm_domains=[MpmDomain("box", lo=(-1, -1, -1), hi=(1, 1, 1.5), cell=0.1)],
                         mpm_bodies=[MpmBody("heap", material="sand", lo=(-0.3, -0.3, 0.5), hi=(0.3, 0.3, 0.9))],
                         coupling=[{"source": "mpm", "target": "liquid", "mode": "mixture"}]))
    lo, hi = s.solvers["mpm"].c.block_bounds()
    assert np.allclose(lo, (-0.3, -0.3, 0.5), atol=0.1) and np.allclose(hi, (0.3, 0.3, 0.9), atol=0.1)
    s.step(6)
    assert s.solvers["liquid"].c.ocean.active
