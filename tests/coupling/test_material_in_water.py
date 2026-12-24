# SPDX-License-Identifier: GPL-3.0-or-later
"""Sand and jelly in water, both ways (docs/plans/sims-together.md, W1 to W6): the exchange between the MPM and the
liquid cores against numbers worked out by hand. Lavapipe is enough."""

from types import SimpleNamespace

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.coupling.sediment import QUARTZ, Sediment  # noqa: E402
from orrunfx.flip.core import FlipCore  # noqa: E402
from orrunfx.flip.gates import seed_box, tank_boxes  # noqa: E402
from orrunfx.mpm import materials as M  # noqa: E402
from orrunfx.mpm.core import MpmCore  # noqa: E402
from orrunfx.solvers.mpm import tank_boxes as mpm_tank  # noqa: E402

pytestmark = pytest.mark.usefixtures("vulkan")

G = 9.81
H = 1.0 / 60.0


def water(x, dx, hi=None, **kw):
    w = FlipCore(dx, x, np.zeros_like(x), **kw)
    if hi is not None:
        w.set_boxes(tank_boxes((0, 0, 0), hi))
    return w


def material(kind, x, dx, v=(0, 0, 0), hi=None, gravity=(0, 0, -G), **over):
    m = M.resolve(kind, **over)
    c = MpmCore((-3.0 * dx,) * 3, dx, M.record(m, (dx / 2) ** 3)[None], x, np.broadcast_to(v, x.shape),
                np.zeros(len(x), np.uint32), M.plastic_starts(m, x), [M.wave_speed(m)], [m.kind in M.SNOW_KINDS],
                gravity=gravity)
    if hi is not None:
        # as the app builds it: the grid's nodes lie on the walls. (Halfway between nodes, sand crept into the floor and
        # fell out of the tank grain by grain after 5 s.)
        b = mpm_tank(SimpleNamespace(tank=SimpleNamespace(lo=(0, 0, 0), hi=hi)), 0.5, dx)
        b[:, 19] = 1.0  # floor and walls feel what leans on them
        c.set_boxes(b)
    return c, Sediment([m], dx / 2)


def run(s, w, ex, seconds, each=None, h=H):
    for f in range(round(seconds / h)):
        s.run(h)
        ex.material_ran(h)
        ex.step(s, w, h)
        if each is not None:
            each((f + 1) * h)


def thin(x, lo, hi, share, seed=0):
    """Water with ``share`` of its volume taken out of the box lo..hi (where a porous solid stands)."""
    inside = ((x > lo) & (x < hi)).all(1)
    return x[~inside | (np.random.default_rng(seed).random(len(x)) >= share)]


def momentum(s, w):
    return (s.read("v").astype(np.float64).sum(0) * s.mats[0, 3]
            + w.read("v").astype(np.float64).sum(0) * w.density * w.dx**3 / 8)


def wet_bed():
    dx, hi = 0.04, (0.48, 0.32, 1.0)
    xs = seed_box((0, 0, 0), (0.48, 0.32, 0.16), dx / 2, 1)
    s, ex = material("sand", xs, dx, hi=hi)
    w = water(thin(seed_box((0, 0, 0), (0.48, 0.32, 0.32), dx / 2), (0, 0, 0), (1, 1, 0.16), ex.smats[0, 0]), dx, hi)
    return s, w, ex


def test_drag_keeps_momentum_and_joins_the_speeds():  # W1
    dx = 0.05
    xs = seed_box((0.2,) * 3, (0.4,) * 3, dx / 2, 1)
    # the drag alone; with pressure, whose free surface leaks a little (sheared water alone loses 0.16 % in two steps)
    for max_iter, tol in ((0, 1e-5), (300, 1e-2)):
        s, ex = material("sand", xs, dx, v=(1.0, 0, 0), gravity=(0, 0, 0))
        xw = thin(seed_box((0,) * 3, (0.6,) * 3, dx / 2), 0.2, 0.4, ex.smats[0, 0])
        w = water(xw, dx, gravity=(0, 0, 0), max_iter=max_iter, flip=1.0 if max_iter == 0 else 0.9)
        p0 = momentum(s, w)
        ex.step(s, w, 0.01)
        ex.step(s, w, 0.01)
        vs = float(s.read("v")[:, 0].mean())
        given = (1.0 - vs) * len(xs) * s.mats[0, 3]
        assert 0.2 < vs < 0.7
        assert np.abs(momentum(s, w) - p0).max() < tol * given
        if max_iter:  # and the water between the grains comes to move with them
            for _ in range(10):
                ex.step(s, w, 0.01)
            vs, v0 = float(s.read("v")[:, 0].mean()), vs
            inside = ((w.read("x") > 0.2) & (w.read("x") < 0.4)).all(1)
            assert abs(vs - w.read("v")[inside, 0].mean()) < 0.06 and vs < v0
            assert np.abs(momentum(s, w) - p0).max() < tol * (1.0 - vs) * len(xs) * s.mats[0, 3]


def test_grains_settle_at_their_terminal_speed():  # W2
    dx, hi = 0.04, (0.32, 0.32, 1.0)
    # a thin cloud through the whole tank (0.75 % grains), so the water as a whole has nowhere to go; no stiffness, so
    # the grains do not hold each other up
    s, ex = material("sand", seed_box((0, 0, 0), (0.32, 0.32, 0.8), dx / 2, 1), dx, hi=hi, density=20.0, stiffness=1.0)
    w = water(seed_box((0, 0, 0), (0.32, 0.32, 0.8), dx / 2), dx, hi)
    run(s, w, ex, 0.8)
    x = s.read("x")
    mid = (x[:, 2] > 0.2) & (x[:, 2] < 0.55)
    xw = w.read("x")
    slip = w.read("v")[(xw[:, 2] > 0.2) & (xw[:, 2] < 0.55), 2].mean() - s.read("v")[mid, 2].mean()
    d, rho, mu = 5e-4, 1000.0, 1e-3
    u = np.linspace(1e-4, 0.5, 20000)
    re = rho * u * d / mu
    cd = 24 / re * (1 + 0.15 * re**0.687)
    terminal = u[np.argmin(np.abs(0.75 * cd * rho * u * u / d - (QUARTZ - rho) * G))]
    assert slip == pytest.approx(terminal, rel=0.15)


def test_a_bed_weighs_less_by_the_water_it_displaces_and_lies_still():  # W5, W6
    s, w, ex = wet_bed()
    dry, _ = material("sand", s.read("x"), s.dx, hi=(0.48, 0.32, 1.0))
    load = []
    # 4 s: the water first has to run out from between the grains. Floor and walls together carry the bed: the walls' share
    # depends on how it got there (they hold a dry bed up by 26 N, and press this one down by 42 N at first)
    run(s, w, ex, 4.0, lambda t: load.append(-s.box_impulses()[:, 2].sum() / H))
    for _ in range(60):
        dry.run(H)
    weight = s.n * s.mats[0, 3] * G
    displaced = s.n * s.mats[0, 4] * ex.smats[0, 0] * 1000.0 * G
    assert -dry.box_impulses()[:, 2].sum() / H == pytest.approx(weight, rel=0.005)
    assert np.mean(load[-30:]) == pytest.approx(weight - displaced, abs=0.1 * float(displaced))
    assert np.sqrt((s.read("v") ** 2).sum(1).mean()) < 0.02
    # a cell in the bed that runs out of water particles is not a hole to the sky: that halved the pressure round it for
    # a step, and the load jumped by a fifth from one step to the next
    assert np.abs(np.diff(load[-60:])).max() < 0.03 * weight


def pressure_level(w, z=0.1):
    """The height the water stands at by its own pressure at depth, near the tank's wall (its particles' tops jitter
    by a third of a cell, which is a tenth of the block below)."""
    cells, p = w.read_pressure()
    c = w.cell_centre(cells)
    m = (c[:, 0] < 0.08) & (np.abs(c[:, 2] - z) < 0.5 * w.dx)
    return float((c[m][:, 2] + p[m] / (w.density * G)).mean())


def test_a_light_block_floats_half_under_and_a_heavy_one_sinks():  # W4
    dx, hi = 0.04, (0.64, 0.64, 1.0)
    for rho in (500.0, 2000.0):
        xs = seed_box((0.12, 0.12, 0.34), (0.52, 0.52, 0.46), dx / 2, 1)
        s, ex = material("jelly", xs, dx, hi=hi, density=rho)
        xw = seed_box((0, 0, 0), (0.64, 0.64, 0.4), dx / 2)
        xw = xw[~((xw > (0.12, 0.12, 0.34)) & (xw < (0.52, 0.52, 0.46))).all(1)]
        w = water(xw, dx, hi)
        under, lift = [], []

        def each(t):
            under.append(float((s.read("x")[:, 2] < pressure_level(w)).mean()))  # noqa: B023
            lift.append(float(ex.acc[:, 2].mean()))  # noqa: B023

        run(s, w, ex, 1.5, each)
        if rho < 1000:
            assert np.mean(under[-45:]) == pytest.approx(0.5, abs=0.07)
            assert np.mean(lift[-45:]) == pytest.approx(G, rel=0.02)  # the water carries it
        else:
            assert s.read("x")[:, 2].mean() < 0.1


def test_sand_raises_the_water_by_its_grain_volume():  # W3
    dx, hi = 0.04, (0.48, 0.32, 1.0)
    s, ex = material("sand", seed_box((0.08, 0.04, 0.34), (0.4, 0.28, 0.5), dx / 2, 1), dx, hi=hi)
    w = water(seed_box((0, 0, 0), (0.48, 0.32, 0.32), dx / 2), dx, hi)
    top = lambda: float(np.percentile(w.read("x")[w.read("flag") == 0][:, 2], 99))  # noqa: E731
    before = top()
    got = []
    run(s, w, ex, 4.0, lambda t: got.append(top()) if t > 3.0 else None)
    want = s.n * s.mats[0, 4] * ex.smats[0, 0] / (0.48 * 0.32)
    assert np.mean(got) - before == pytest.approx(want, rel=0.1)


def test_runs_repeat_bit_for_bit():  # W6
    got = []
    for _ in range(2):
        s, w, ex = wet_bed()
        run(s, w, ex, 5 * H)
        got.append((s.read("x"), s.read("v"), w.read("x"), w.read("v")))
    for a, b in zip(*got, strict=True):
        assert np.array_equal(a, b)


def test_sand_stays_in_the_tanks_corners_and_an_old_file_keeps_its_sand():
    """A grid node just outside a tank's corner lies in the ends of two walls, and each has to push it back in: a wall
    that stops at the corner pushed it out past its end, and 1 % of the sand crept out in 10 s. Files from before format
    34 keep that wall and their sand."""
    from orrunfx.core.commands import Engine

    old = str(Path(__file__).parents[1] / "data" / "scenes" / "format32-sand-under-water.orrun")

    def holds(boxes, hi):
        """Do the two walls along x push nodes 1 to 40 mm outside them, beside a corner, straight back in?"""
        for past in (1e-3, 0.01, 0.04):
            for x in (1e-4, hi[0] - 1e-4):
                for y, b in ((-past, boxes[3]), (hi[1] + past, boxes[4])):
                    q = np.abs(np.array([x, y, 0.1]) - b[:3]) - b[7:10]  # (inside: the way out is the side nearest to 0)
                    assert (q < 0).all()
                    if q.argmax() != 1:
                        return False
        return True

    for tight in (False, True):
        e = Engine()
        e.load_scene(old)
        assert e.scene.settings.tight_beds is False
        if tight:
            e.set_settings(tight_beds=True)
        e.step(1)
        assert e.sim.solvers["liquid"].core.fill_pores is tight
        assert holds(e.sim.solvers["mpm"].static_boxes, np.array(e.scene.tank.hi)) is tight
