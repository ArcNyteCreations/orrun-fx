# SPDX-License-Identifier: GPL-3.0-or-later
"""Rivers in a scene (docs/LIQUID.md "Rivers and floods"): gate R6 of docs/plans/large-water.md, lakes, drawing and
resuming."""

import numpy as np
import pytest

from orrunfx.scene.scene import AnimatedBox, Keyframe, LiquidBody, RigidBox, Scene

DX = 0.2
FRAME = 1 / 24


def _wall(name, lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return AnimatedBox(name, half_extents=tuple((hi - lo) / 2), keys=[Keyframe(0.0, tuple((lo + hi) / 2))])


def _spring(rate=1.5, **kw):
    return LiquidBody("brook", flow="spring", lo=(-4.5, -0.5, 1), hi=(-3.5, 0.5, 1.2), flow_rate=rate, cell=DX,
                      map_cell=2 * DX, **kw)


def _channel():
    """A 2.4 m wide channel: a ledge 1 m high, a fall at x = 0, a pool behind a weir at x = 5.2."""
    return [_wall("ledge", (-4.8, -1.2, -1), (0, 1.2, 1)), _wall("back", (-6, -2.4, -1), (-4.8, 2.4, 2.2)),
            _wall("left", (-4.8, 1.2, -1), (9, 2.4, 2.2)), _wall("right", (-4.8, -2.4, -1), (9, -1.2, 2.2)),
            _wall("weir", (5.2, -1.2, -1), (6, 1.2, 0.6))]


def _pond():
    return LiquidBody("pond", flow="lake", lo=(1, -0.5, 0), hi=(4, 0.5, 0.6), cell=DX, map_cell=2 * DX)


def _sim(**kw):
    from orrunfx.core.simulation import Simulation

    s = Simulation(Scene(**kw))
    return s, s.solvers["liquid"]


def test_a_river_falls_and_carries_a_crate(vulkan):
    """R6: full water comes by itself where the river falls and round the crate, which floats and drifts downstream,
    and as much water runs through it as the river brings."""
    crate = RigidBox("crate", position=(2, 0, 0.7), half_extents=(0.2,) * 3, density=400.0)
    full = LiquidBody("start", flow="lake", lo=(-4.7, -1.1, 1), hi=(-0.1, 1.1, 1.45), cell=DX, map_cell=2 * DX)
    s, liq = _sim(liquid_bodies=[_spring(), _pond(), full], animated_boxes=_channel(), rigid_boxes=[crate])
    river, flows, over = liq.river, [], []
    for f in range(120):
        s.step()
        c = liq.c
        at = np.asarray(s.solvers["rigid"]._poses()[0])[0, :3]
        if f >= 48 and 2.3 < at[0] < 4.9:  # in the pool, before the weir: its middle over the water round it
            x, d = c.read("x"), np.abs(c.read("x")[:, :2] - at[:2]).max(1)
            near = (c.read("flag") == 0) & (d > 0.25) & (d < 0.7)
            over.append(at[2] - np.percentile(x[near, 2], 95) - DX / 4)
        if f >= 84:
            x, v, k = c.read("x"), c.read("v"), c.read("flag") < 2
            on = k & (np.abs(x[:, 0] + 0.6) < 0.4)
            mine = v[on, 0].sum() * DX**3 / 8 / 0.8
            xc, _ = river.flood.centres()
            m = river.now[np.abs(xc + 0.6) < 0.4]
            flows.append((mine, (m[..., 3] * m[..., 1]).sum(1).mean() * river.flood.dx))
    full, wide = np.mean(flows, 0)
    assert full == pytest.approx(wide, rel=0.15)
    o = liq.c.ocean
    held = river.volume(o.tiles(), o.floor[o.on], o.size).sum()
    assert liq.stats()["particles"] * DX**3 / 8 == pytest.approx(held, rel=0.2)  # (no more than the river has there)
    assert at[0] > 2.3 and abs(at[1]) < 0.9
    assert len(over) > 24 and np.mean(over) == pytest.approx(0.04, abs=0.06)  # (it sinks 0.16 m of its 0.4)
    drawn = liq.sea_meshes()
    assert drawn and all(np.isfinite(p).all() and len(t) for p, t in drawn.values())


def test_a_fall_is_simulated_with_nothing_in_it(vulkan):
    """R6: the river itself asks for full water where it falls, and nowhere in the still pool."""
    full = LiquidBody("start", flow="lake", lo=(-4.7, -1.1, 1), hi=(-0.1, 1.1, 1.45), cell=DX, map_cell=2 * DX)
    s, liq = _sim(liquid_bodies=[_spring(), _pond(), full], animated_boxes=_channel())
    for _ in range(8):
        s.step()
    o = liq.c.ocean
    x = o.tiles()[:, 0] * o.size
    assert ((x <= 0.0) & (x + o.size >= 0.0)).any() and liq.stats()["particles"] > 100
    assert not liq.stats()["left_out"]


def test_foam_rides_on_past_the_full_water(vulkan):
    """Foam that leaves the patches of full water goes on with the river, on its surface (it used to stop at their edge
    and pile up there); and the river is drawn level into its banks, not up them."""
    full = LiquidBody("start", flow="lake", lo=(-9.9, -1.1, 1), hi=(-0.1, 1.1, 1.3), cell=DX, map_cell=2 * DX, foam=1.0)
    spring = LiquidBody("brook", flow="spring", lo=(-9, -0.5, 1), hi=(-8, 0.5, 1.2), flow_rate=1.5, cell=DX,
                        map_cell=2 * DX, foam=1.0)
    walls = [_wall("ledge", (-10, -1.2, -1), (0, 1.2, 1)), _wall("back", (-11, -2.4, -1), (-10, 2.4, 2.2)),
             _wall("left", (-10, 1.2, -1), (4, 2.4, 2.2)), _wall("right", (-10, -2.4, -1), (4, -1.2, 2.2))]
    s, liq = _sim(liquid_bodies=[spring, full], animated_boxes=walls)
    for _ in range(48):
        s.step()
    x = np.column_stack([np.full(9, -7.8), np.linspace(-0.6, 0.6, 9), np.zeros(9)])
    x[:, 2] = liq.river.height(x[:, :2])
    wet = liq.c.read("x")[liq.c.read("flag") < 2, 0]
    assert len(wet) and np.abs(wet + 7.8).min() > 0.6  # (full water at the spring and the fall, none here)
    speed = liq.river.current(x[:, :2])[:, 0]
    assert speed.min() > 0.2
    rows = np.zeros((9, 8), np.float32)
    rows[:, :3], rows[:, 6] = x, 5.0
    liq.foam._set(rows)
    for _ in range(4):
        s.step()
    a = liq.foam.read()
    mine = a[(a[:, 0] < -7.0) & (a[:, 6] > 4.0)]
    assert len(mine) == 9 and (mine[:, 7] == 2).all()
    moved = mine[:, 0] + 7.8
    assert moved.min() > 0.5 * speed.min() * 4 * FRAME
    assert np.abs(mine[:, 2] - liq.river.look()(mine[:, :2])).max() < 0.1
    (pts, tris), = liq.sea_meshes().values()
    assert pts[np.unique(tris), 2].max() < liq.river.highest() + 0.1


def test_a_lake_stays_in_its_hollow_or_box(vulkan):
    """A lake fills its hollow and rests; on open ground, which holds no lake, only its box is filled."""
    s, liq = _sim(liquid_bodies=[_pond()], animated_boxes=_channel())
    s.step()
    d = liq.river.flood.depths()
    assert liq.river.flood.volume() == pytest.approx(5.2 * 2.4 * 0.6, rel=0.05)
    assert np.abs(d[..., 1:]).max() < 1e-3
    s, liq = _sim(liquid_bodies=[_pond()])
    s.step()
    assert liq.river.flood.volume() == pytest.approx(3 * 1 * 0.6, rel=0.35)  # (whole map cells)


def test_a_river_resumes_the_same(vulkan):
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation

    scene = Scene(liquid_bodies=[_spring()], animated_boxes=_channel(),
                  rigid_boxes=[RigidBox("crate", position=(-0.6, 0, 1.4), half_extents=(0.2,) * 3, density=400.0)])
    a = Simulation(scene)
    for _ in range(20):
        a.step()
    kept = checkpoint.snapshot(a)
    for _ in range(3):
        a.step()
    b = Simulation(scene)
    checkpoint.resume(b, *kept)
    for _ in range(3):
        b.step()
    la, lb = a.solvers["liquid"], b.solvers["liquid"]
    assert la.stats()["particles"] > 0
    assert np.array_equal(la.river.now, lb.river.now)
    for name in ("x", "v", "flag"):
        assert np.array_equal(la.c.read(name), lb.c.read(name))


def test_rain_wets_its_box_and_no_more(vulkan):
    """Rain on open ground: what fell is there, and the map only spreads as far as the water runs."""
    rain = LiquidBody("rain", flow="rain", lo=(-2, -2, 3), hi=(2, 2, 4), flow_rate=3600.0, cell=DX, map_cell=2 * DX)
    s, liq = _sim(liquid_bodies=[rain])
    for _ in range(12):
        s.step()
    flood = liq.river.flood
    assert flood.volume() == pytest.approx(0.5 * 4 * 4 * 1e-3, rel=0.02)
    assert max(flood.shape) < 200 and not liq.stats()["river_full"]


def test_springs_too_far_apart_say_so(vulkan):
    far = LiquidBody("far", flow="spring", lo=(3000, 3000, 0), hi=(3001, 3001, 0.2), cell=DX, map_cell=2 * DX)
    with pytest.raises(ValueError, match="too far apart"):
        _sim(liquid_bodies=[_spring(), far])[0].step()


def test_a_wedge_is_ground_by_its_slope(vulkan):
    """A river runs over the shape of a still convex solid, not over the box round it."""
    from orrunfx.solvers.liquid import _box_sdf

    slope = np.array([[0.6, 0.0, 0.8, 0.0]])  # a 1 m box cut from its upper side at -x down to +x
    d = _box_sdf((0.5, 0.5, 0.5), slope)(np.array([[0.4, 0.0, 0.4], [-0.3, 0.0, 0.0], [0.0, 0.0, 0.1]]))
    assert d[0] > 0.0 > d[1] and d[2] == pytest.approx(0.08)


def test_a_river_from_the_app_saves_and_draws(vulkan, tmp_path):
    """The app's Add > River, twice (one river), saved and loaded; drawn under its own name, not as open sea."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot
    from orrunfx.solvers.liquid import RIVER, body_of

    e = Engine()
    for k in range(2):
        e.create_object("liquid_body", f"river{k}", lo=[3.0 * k - 0.5, -0.5, 0.0], hi=[3.0 * k + 0.5, 0.5, 0.2], cell=0.1,
                        flow="spring", flow_rate=1.0, foam=1.0)
    path = tmp_path / "river.orrun"
    e.scene.save(path)
    assert Scene.load(path).liquid_bodies == e.scene.liquid_bodies
    e.step(12)
    seas = snapshot(e).seas
    assert set(seas) == {"river0" + RIVER} and body_of("river0" + RIVER) == "river0"
    pts, tris = seas["river0" + RIVER]
    assert len(tris) and np.isfinite(pts).all() and pts[:, 0].max() > 3.0
    assert e.sim.solvers["liquid"].river.flood.volume() == pytest.approx(1.0, rel=0.05)  # two springs, half a second
