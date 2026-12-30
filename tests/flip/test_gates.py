# SPDX-License-Identifier: GPL-3.0-or-later
"""Liquid (FLIP) acceptance gates that lavapipe runs in CI (docs/plans/sims-liquid.md). The impact-pressure gates
(Lobovsky, Kleefsman) need a finer grid and run on the 4090 (src/orrunfx/flip/gate_gpu.py)."""

import time

import numpy as np
import pytest

pytest.importorskip("slangpy")


def _tank(L, W, H, dx, top=None, **kw):
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box, tank_boxes

    x = seed_box((0, 0, 0), (L, W, H), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), **kw)
    c.set_boxes(tank_boxes((0, 0, 0), (L, W, top or 2 * H)))
    return c


def test_still_water_stays_still_and_keeps_its_volume(vulkan):
    """Gates 1 and 2: a tank 0.3 m deep. After 2 s the water is at rest (RMS speed under 1 % of sqrt(g h)), the
    pressure is hydrostatic (rho g depth, within 2 % at mid depth) and the volume within 1 %."""
    L, H, dx = 0.36, 0.3, 0.03
    c = _tank(L, L, H, dx)
    v0 = L * L * H
    for _ in range(48):
        c.run(1 / 24)
    v = c.read("v")
    rms = float(np.sqrt((v ** 2).sum(1).mean()))
    assert rms < 0.01 * np.sqrt(9.81 * H), rms
    assert abs(c.liquid_volume() / v0 - 1) < 0.01, c.liquid_volume() / v0
    cells, P = c.read_pressure()
    z = c.cell_centre(cells)[:, 2]
    mid = np.abs(z - H / 2) < dx / 2
    want = 1000 * 9.81 * (H - z[mid])
    assert np.abs(P[mid] / want - 1).max() < 0.02, (P[mid][:4], want[:4])
    assert (c.read("flag") == 0).all()  # no spray, nothing lost


def test_dam_break_front_follows_martin_and_moyce(vulkan):
    """Gate 3: a column a wide and 2a high collapses; the surge front against Martin & Moyce (1952, n^2 = 2)
    within 10 % (after the gate's start delay, at most T 0.3). The front stays slower than Ritter's 2 sqrt(g h)."""
    from orrunfx.flip.gates import front_error, martin_moyce

    TZ, c = martin_moyce(0.02, frames=24)
    err, delay = front_error(TZ)
    v0 = 0.2 * (4 * 0.02) * 0.4  # the column a x w x 2a (gate 2: volume through a splash, 0.4 s)
    assert abs(c.liquid_volume() / v0 - 1) < 0.01, c.liquid_volume() / v0
    assert err < 0.10, (err, delay, TZ)
    v = np.linalg.norm(c.read("v"), axis=1)
    assert v.max() < 2 * np.sqrt(9.81 * 0.4), v.max()  # Ritter: no energy from nowhere
    assert c.unconverged == 0


def test_a_light_crate_floats_at_its_draft(vulkan):
    """Gate 6: a crate of density 500 floats with half its height under the water line (within 5 %), through
    the coupler (rigid -> liquid lagged); the water steps at its own rate, not the rigid bodies' 24 a frame."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, RigidBox, Scene, Tank

    s = Scene()
    s.tank = Tank((-0.3, -0.3, 0), (0.3, 0.3, 0.6))
    s.liquid_bodies.append(LiquidBody("pool", lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.3), cell=0.03))
    s.rigid_boxes.append(RigidBox("crate", (0, 0, 0.33), (0.06, 0.06, 0.06), 500.0))
    sim = Simulation(s)
    liq = sim.solvers["liquid"]
    zs, wl = [], []
    for f in range(96):
        sim.step(1)
        if f >= 48:
            zs.append(float(sim.solvers["rigid"].body_transforms()[0][2]))
            wl.append(_level(liq.c, lambda a: ((a[:, 0] > 0.15) | (a[:, 1] > 0.15)) & (a[:, 0] < 0.27)
                             & (a[:, 1] < 0.27)))
    draft = np.mean(wl) - (np.mean(zs) - 0.06)
    assert abs(draft / 0.06 - 1) < 0.05, (draft, np.mean(zs), np.mean(wl))
    assert liq.steps < liq.frame_calls / 4, (liq.steps, liq.frame_calls)
    sim.close()


def test_foam_dropped_in_a_pool_floats_on_it(vulkan):
    """A foam block (30 kg/m^3), far lighter than the water it lands on, is slowed by it and floats: the water once
    threw it out at 40 m/s, as it pushed on it like on a wall."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, RigidBox, Scene, Tank

    s = Scene()
    s.tank = Tank((-0.3, -0.3, 0), (0.3, 0.3, 0.9))
    s.liquid_bodies.append(LiquidBody("pool", lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.3), cell=0.03))
    s.rigid_boxes.append(RigidBox("foam", (0, 0, 0.6), (0.06, 0.06, 0.06), 30.0))
    sim = Simulation(s)
    zs = []
    for _ in range(96):
        sim.step(1)
        zs.append(float(sim.solvers["rigid"].body_transforms()[0][2]))
    assert max(zs[12:]) < 0.5, max(zs[12:])  # and bobs down to rest, nearly all of it above the water (0.3 m)
    assert np.mean(zs[-24:]) == pytest.approx(0.365, abs=0.015) and np.ptp(zs[-24:]) < 0.09, (np.mean(zs[-24:]), np.ptp(zs[-24:]))
    sim.close()


def _level(c, where) -> float:
    """Height where the phase field, averaged over the cells ``where`` picks (by |centre|), crosses 0.5."""
    cells, phi = c.read_phi()
    ctr = c.cell_centre(cells)
    m = where(np.abs(ctr))
    zs = np.unique(ctr[m, 2].round(5))
    prof = np.array([phi[m & (np.abs(ctr[:, 2] - z) < 1e-4)].mean() for z in zs])
    st = np.flatnonzero(prof > 0.5)[0]
    k = np.flatnonzero(prof < 0.5)
    k = k[k > st][0]
    return float(zs[k - 1] + (prof[k - 1] - 0.5) / (prof[k - 1] - prof[k]) * (zs[k] - zs[k - 1]))


def test_water_needs_no_box(vulkan):
    """Gate 7: water thrown off a 2 m ledge lands and runs on past 10 m on open ground with no domain set; the
    grid follows it (active blocks stay near what the water covers, none left behind), nothing is lost."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import box_record, seed_box

    dx = 0.05
    x = seed_box((-0.4, -0.2, 2.0), (0.0, 0.2, 2.2), dx / 2)
    c = FlipCore(dx, x, np.tile([6.0, 0.0, 0.0], (len(x), 1)), ground=0.0, kill_z=-1.0)
    c.set_boxes(box_record((-1.0, 0.0, 1.0), (1.0, 1.0, 1.0))[None])  # the ledge: top at 2 m, edge at x = 0
    most, reach = 0, -1.0
    for _ in range(60):
        c.run(1 / 24)
        most = max(most, c.active_blocks())
        b = c.block_bounds()
        if b is not None:
            reach = max(reach, float(b[1][0]))
            assert b[0][0] > -1.0, b  # never a block back over the ledge's far side
    xx, fl = c.read("x"), c.read("flag")
    assert (fl != 2).all() and np.isfinite(xx).all()
    assert np.percentile(xx[:, 0], 50) > 10.0, np.percentile(xx[:, 0], [5, 50, 95])
    assert (xx[:, 2] > -1e-3).all()
    assert reach > 4.0, reach  # the grid went with it, past where it landed
    b = c.block_bounds()  # a sheet thinner than a cell is spray and needs no blocks
    assert b is None or b[0][0] > 2.0, b  # nothing left at the ledge: blocks free where the water left
    # the claimed blocks stay a small multiple of the water's own: a thin sheet claims its neighbours' blocks
    assert most < 40 * len(x) / (8 * 64), (most, len(x))


def test_far_apart_puddles_cost_what_near_ones_cost(vulkan):
    """Gate 7b: two puddles 1 km apart take the same blocks and within 10 % of the time of two side by side
    (the hash table finds blocks wherever they are; a box round both would be a kilometre wide)."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box

    def run(gap):
        from orrunfx.flip.gates import tank_boxes

        a = seed_box((0, 0, 0), (0.3, 0.3, 0.1), 0.0125)
        x = np.concatenate([a, a + [gap, 0, 0]])
        c = FlipCore(0.025, x, np.tile([0.3, 0.0, 0.0], (len(x), 1)))  # sloshing in two small tanks
        c.set_boxes(np.concatenate([tank_boxes((0, 0, 0), (0.3, 0.3, 0.3)),
                                    tank_boxes((gap, 0, 0), (gap + 0.3, 0.3, 0.3))]))
        c.run(1 / 24)
        t = time.perf_counter()
        for _ in range(12):
            c.run(1 / 24)
        return time.perf_counter() - t, c.active_blocks(), c.read("x")

    tn, bn, xn = run(0.6)
    tf, bf, xf = run(1000.0)
    assert abs(bf - bn) <= 0.05 * bn, (bf, bn)  # (rounding at 1 km parts the two runs a little)
    assert abs(np.mean(xf[:, 2]) - np.mean(xn[:, 2])) < 1e-3
    from orrunfx_testing import check_speed

    check_speed(tf < 1.1 * tn + 0.2, f"far puddles {tf:.2f} s vs near {tn:.2f} s")


def test_still_water_sleeps_and_wakes_when_stirred(vulkan):
    """Still water stops stepping after a second at rest, keeps holding up what floats in it, and wakes when a
    collider moves in it."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, Scene, Tank

    s = Scene()
    s.tank = Tank((-0.2, -0.2, 0), (0.2, 0.2, 0.4))
    s.liquid_bodies.append(LiquidBody("pool", lo=(-0.2, -0.2, 0), hi=(0.2, 0.2, 0.15), cell=0.04))
    sim = Simulation(s)
    liq = sim.solvers["liquid"]
    for _ in range(96):
        sim.step(1)
        if liq.asleep:
            break
    assert liq.asleep, liq.stats()
    steps = liq.steps
    sim.step(12)
    assert liq.steps == steps  # asleep: no work
    liq.set_colliders("probe", _moving_box())
    sim.step(1)
    assert not liq.asleep and liq.steps > steps
    sim.close()


def _moving_box():
    """A one-box BoxColliders moving at 0.5 m/s in x through the pool."""
    from orrunfx.coupling.interfaces import BoxColliders

    q = np.float32([[0.0, 0.0, 0.1, 0, 0, 0, 1]])
    return BoxColliders(count=1, transform=q, half_extents=np.float32([[0.03, 0.03, 0.03]]),
                        velocity=np.float32([[0.5, 0, 0, 0, 0, 0]]),
                        body=np.zeros(1, np.int32))


def test_liquid_resumes_bit_identical_from_a_checkpoint(vulkan):
    """Gate 8: a checkpoint mid-splash, restored, carries on bit for bit (particles, affine matrices, flags)."""
    from orrunfx.core import checkpoint as K
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, RigidBox, Scene, Tank

    def make():
        s = Scene()
        s.tank = Tank((-0.2, -0.2, 0), (0.2, 0.2, 0.5))
        s.liquid_bodies.append(LiquidBody("pool", lo=(-0.2, -0.2, 0), hi=(0.0, 0.2, 0.25), cell=0.04))
        s.rigid_boxes.append(RigidBox("crate", (0.1, 0.0, 0.3), (0.04, 0.04, 0.04), 600.0))
        return Simulation(s)

    a = make()
    a.step(6)
    arrays, scalars = K.snapshot(a)
    a.step(6)
    want = a.solvers["liquid"].positions().copy()
    b = make()
    b.step(1)  # built and running before the restore, as the app has it
    K.restore(b, arrays, scalars)
    b.step(6)
    np.testing.assert_array_equal(b.solvers["liquid"].positions(), want)
    a.close()
    b.close()


def test_a_thrown_blob_flies_as_water_and_spray_lands_back(vulkan):
    """Spray: a coherent blob thrown fast stays water in flight (its phase is read where it was), droplets flung
    off fly with drag and turn back to water where they land in it; nothing is lost."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box, tank_boxes

    dx = 0.04
    pool = seed_box((0, 0, 0), (1.2, 0.4, 0.16), dx / 2)
    blob = seed_box((0.1, 0.1, 0.5), (0.3, 0.3, 0.7), dx / 2)
    x = np.concatenate([pool, blob])
    v = np.zeros_like(x)
    v[len(pool):] = (3.0, 0.0, 0.0)
    c = FlipCore(dx, x, v)
    c.set_boxes(tank_boxes((0, 0, 0), (1.2, 0.4, 0.8)))
    c.run(1 / 24)
    assert (c.read("flag")[len(pool):] == 0).mean() > 0.9  # in flight: still water
    seen = 0
    for _ in range(36):
        c.run(1 / 24)
        seen = max(seen, c.spray)
    fl = c.read("flag")
    assert seen > 0, "the landing threw no spray"
    assert (fl == 1).mean() < 0.02 and not (fl == 2).any(), np.bincount(fl, minlength=3)


@pytest.mark.parametrize("much", [2e4, 1e30, np.inf])
def test_water_that_broke_down_ends_the_step_with_a_reason(vulkan, much):
    """A wreck thrown through a tank gave the water an infinite speed, and the step ended with an OverflowError
    (ui-stress seed 49221 on Windows, 2026-12-30)."""
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.new_scene()
    e.create_object("liquid_body", "water", lo=[0.2, 0.2, 0.0], hi=[0.5, 0.5, 0.3], cell=0.05)
    e.build()
    c = e.sim.solvers["liquid"].c
    v = c.read("v")
    v[len(v) // 2] = (much, 0.0, 0.0)
    c.write("v", v)
    c.max_speed = float(much)
    with pytest.raises(CommandError, match="liquid simulation became unstable"):
        e.step(2)
    e.step(1)  # and it plays again from the start
    e._invalidate()


def test_new_water_does_not_hide_water_that_broke_down(vulkan):
    """A tap fills the places of water that is gone, so where the particles are doesn't tell."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.create_object("liquid_body", "water", lo=[0.2, 0.2, 0.0], hi=[0.5, 0.5, 0.3], cell=0.05)
    e.build()
    s = e.sim.solvers["liquid"]
    x, v = s.c.read("x"), s.c.read("v")
    v[3] = (1e30, 0.0, 0.0)
    s.c.write("v", v)
    s.c.run(1 / 240)
    s.c.write("x", x)
    assert s.nonfinite() > 0
    assert s.nonfinite() == 0  # said once: the next frame starts anew
    e._invalidate()
