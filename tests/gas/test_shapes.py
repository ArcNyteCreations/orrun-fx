# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke out of any shape, aimed blasts and trails (gas/shape.py): the two engines agree, and what comes out is where it should be."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.flip.shapes import Shape
from orrunfx.gas import shape as S
from orrunfx.gas.presets import aimed, turned_to
from orrunfx.gas.settings import CAPSULES, GRID, Channel, GasSettings, Source
from orrunfx.scene.scene import GasSource, Scene


def _cylinder(**k):
    s = GasSource("s", shape="cylinder", size=(0.2, 0.2, 0.1), **k)
    return s, S.of_source(Scene(), s)


def test_a_sampled_shape_is_the_shape():
    s, f = _cylinder()
    q = np.random.default_rng(1).uniform(-0.205, 0.205, (2000, 3)) * [1, 1, 0.5]
    assert np.abs(f.sample(q) - Shape("cylinder", s.size).sdf(q)).max() < 0.006
    s, f = _cylinder(skin=0.03, grow=0.02)
    assert S.extent(s) == pytest.approx((0.22, 0.22, 0.12))
    d = f.sample(np.array([[0.0, 0, 0], [0.205, 0, 0], [0.15, 0, 0], [0.24, 0, 0]]))
    assert d[0] > 0 and d[1] < 0 and d[2] > 0 and d[3] > 0  # only the layer under the grown surface
    assert S.of_source(Scene(), GasSource("b")) is None  # a plain ball stays the kernels' own


def _solver(sources, dx=0.04):
    from orrunfx.gas.vk import VkGasSolver

    st = GasSettings(lo=(-0.6, -0.6, 0), hi=(0.6, 0.6, 1.2), dx=dx, scalar_advection="conservative", buoyancy=0.0, vorticity=0.0)
    b = VkGasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)])
    b.sources = sources
    return st, b


def test_both_engines_read_the_shapes_alike(vulkan):
    from orrunfx.gas.solver import GasSolver

    s, f = _cylinder(skin=0.05)
    turn = tuple(np.array([0.0, np.sin(0.4), 0.0, np.cos(0.4)]))
    paths = S.capsules(np.array([[-0.3, 0, 0.5], [0.2, 0.2, 0.9]]), np.array([[-0.1, 0.1, 0.7], [0.4, 0.2, 0.8]]), np.array([0.05, 0.08]))
    src = [Source(shape=GRID, field=f, size=S.extent(s), transform=(0.02, 0.0, 0.3, *turn), values={"density": 1.0, "temperature": 80.0},
                  speed=1.5, spread=30.0, noise=0.4, seed=2),
           Source(shape=CAPSULES, field=paths, values={"density": 0.7})]
    st, b = _solver(src)
    a = GasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)], device="cpu")
    a.sources = src
    try:
        for _ in range(4):
            assert a.step(1 / 48)["active_tiles"] == b.step(1 / 48)["active_tiles"]
        for name in ("density", "temperature", "u", "v", "w"):
            x, y = a.grid.dense(name), b.grid.dense(name)
            assert np.abs(x).max() > 0.01 and np.abs(x - y).max() <= 1e-4 * np.abs(x).max() + 1e-6, name
    finally:
        b.close()


def test_a_blast_goes_its_way(vulkan):
    """Most of the momentum a source gives lies inside its cone."""
    turn = turned_to((1, 0, 0))
    assert turn == pytest.approx((0.0, 90.0, 0.0))
    from scipy.spatial.transform import Rotation

    from orrunfx.coupling.forces import _rotate

    q = tuple(Rotation.from_matrix(_rotate(turn)).as_quat())
    _st, b = _solver([Source(transform=(0, 0, 0.6, *q), size=(0.12,) * 3, values={"density": 1.0}, speed=4.0, spread=25.0)])
    try:
        b.step(1 / 200)
        u, v, w, d = (b.grid.dense(n) for n in ("u", "v", "w", "density"))
        on = d > 0.5
        V = np.stack([u[on], v[on], w[on]], 1)
        size = np.linalg.norm(V, axis=1)
        inside = V[:, 0] >= np.cos(np.radians(25 + 12)) * size
        assert size.mean() > 1.0 and (size * inside).sum() > 0.7 * size.sum()
    finally:
        b.close()


def test_trails_fly_out_fall_and_go_out():
    s = GasSource("s", trails=12, trail_speed=10.0, trail_spread=40.0, trail_size=0.1, trail_time=1.0)
    pose = (0, 0, 2.0, 0, 0, 0, 1)
    v, r = S.thrown(s, 3)
    assert (v[:, 2] >= np.cos(np.radians(40)) * np.linalg.norm(v, axis=1) - 1e-9).all()
    assert 5.0 <= np.linalg.norm(v, axis=1).min() and np.linalg.norm(v, axis=1).max() <= 10.0
    a, _ = S.trail(s, pose, 0.1, 0.0, 9.81, 0.0, 3)
    b, left = S.trail(s, pose, 0.2, 0.1, 9.81, 0.0, 3)
    A, B = (f.data[S.HEAD:].reshape(12, 8) for f in (a, b))
    assert np.allclose(A[:, 3:6], B[:, :3])  # no gap between one step's trails and the next's
    assert left == pytest.approx(0.8) and (B[:, 6] < A[:, 6]).all()
    assert S.trail(s, pose, 1.2, 1.1, 9.81, 0.0, 3) is None and S.trail(s, pose, 0.0, -0.1, 9.81, 0.0, 3) is None
    late, _ = S.trail(GasSource("s", trails=5, trail_time=9.0), pose, 8.0, 7.9, 9.81, 0.0, 3)
    assert late.data[S.HEAD:].reshape(5, 8)[:, 5].min() >= 0.0  # they stop on the floor


def test_a_preset_is_only_aimed_when_asked():
    s = (GasSource("a", size=(0.6,) * 3), GasSource("b", shape="box"))
    assert aimed(s, (1, 0, 0), 0.0, 25.0, 0, 1.0) == s
    ball, bed = aimed(s, (0, 1, 0), 9.0, 25.0, 8, 1.0)
    assert ball.speed == 9.0 and ball.trails == 8 and ball.rotation == pytest.approx((0, 90, 90))
    assert bed.velocity == pytest.approx((0, 9, 0)) and not any(bed.rotation) and not bed.trails


def _map(e, name="shore"):
    e.create_node("own_map", name, {"marks": json.dumps([{"kind": "area", "rings": [[[0, 0], [40, 0], [40, 30], [0, 30]]]}])})


def test_mist_keeps_to_the_shore():
    e = Engine()
    _map(e)
    o = e.smoke_from_model("shore", "mist", skin=3.0, height=1.0)
    assert o["shape"] == "map" and e.scene.gas_domains
    s = e.scene.gas_sources[0]
    f = S.of_source(e.scene, s)
    at = lambda x, y, z=s.center[2]: f.sample(np.array([[x, y, z]]) - s.center)[0]  # noqa: E731
    assert at(1.5, 15) < 0 and at(20, 1.5) < 0 and at(38.5, 15) < 0  # along the rim
    assert at(20, 15) > 5 and at(-2, 15) > 1 and at(1.5, 15, s.center[2] + s.size[2] + 0.5) > 0
    with pytest.raises(CommandError, match="nothing is painted"):
        e.create_node("own_map", "bare", {})
        e.smoke_from_model("bare", "mist")
    with pytest.raises(CommandError, match="no node"):
        e.smoke_from_model("nothing")
    e.create_node("own_map", "faint", {})
    e.land_draw("faint", {"kind": "spot", "at": [5, 5], "size": 4.0, "strength": 0.4})
    with pytest.raises(CommandError, match="half strength"):  # now, not when the shot is played
        e.smoke_from_model("faint", "mist")


def test_smoke_comes_out_of_a_model_and_a_stop_carries_on_the_same(vulkan):
    from orrunfx.core import checkpoint as K
    from orrunfx.core.simulation import Simulation

    e = Engine()
    e.create_node("field_torus", "ring")
    e.smoke_from_model("ring", "smoke")
    for k, v in {"trails": 5, "trail_spread": 0.0, "trail_size": 0.07}.items():
        e.set_param("ring_smoke", k, v)
    e.set_param("ring_smoke", "substeps", 3)
    s = e.scene
    f = S.of_source(s, s.gas_sources[0])
    a = Simulation(s)
    a.step(1)
    arrays, scalars = K.snapshot(a)
    g = a.solvers["gas"].gas
    d = g.cg.dense("density")
    i = np.argwhere(d > 0.6 * d.max())
    p = np.asarray(g.cg.origin) + (i + 0.5) * g.cg.dx - s.gas_sources[0].center
    trails = np.hypot(p[:, 0], p[:, 1]) < 0.16  # they fly straight up from the middle
    assert trails.any()
    assert (f.sample(p[~trails]) < 2.5 * g.cg.dx).mean() > 0.9  # it is where the ring is, not in its hole
    a.step(1)
    b = Simulation(s)
    K.resume(b, arrays, scalars)
    b.step(1)
    assert np.array_equal(b.solvers["gas"].gas.cg.dense("density"), a.solvers["gas"].gas.cg.dense("density"))
    a.close()
    b.close()


def test_flying_pieces_leave_smoke_and_still_ones_none(vulkan):
    def run(speed, channel="density", **more):
        e = Engine()
        e.create_object("breakable", "wall", position=[0, 0, 1.2], half_extents=[0.3, 0.1, 0.3], material="concrete", pieces=4, velocity=[speed, 0, 0])
        e.create_object("gas_domain", "air", lo=[-1, -1, 0], hi=[2, 1, 2], voxel_size=0.08)
        e.create_object("gas_source", "smoke", attach_to="wall", trail_size=0.1, trail_least=2.0, **({"density": 1.0, "temperature": 0.0} | more))
        e.step(2)
        d = e.sim.solvers["gas"].gas.cg.dense(channel) if e.sim.solvers["gas"].gas.cg.n_active else np.zeros(1)
        e.sim.close()
        return float(d.sum())

    assert run(5.0) > 1.0 and run(0.0) == 0.0
    assert run(5.0, "temperature", density=0.0, temperature=900.0, fire_power=50.0) > 0.0


def test_trails_go_on_where_they_were_when_time_is_caught_up(vulkan):
    from orrunfx.gas.settings import CAPSULES

    """Steps caught up on lie in the past, one after the other, not all at the present."""
    e = Engine()
    e.create_object("gas_domain", "air", lo=[-2, -2, 0], hi=[2, 2, 4], voxel_size=0.2)
    e.create_object("gas_source", "bang", center=[0, 0, 0.5], size=[0.2, 0.2, 0.2], end=2, trails=4, trail_speed=6.0, trail_time=1.0)
    e.step(1)
    g, seen = e.sim.solvers["gas"], []
    g.frame, g.missed, feed = 13, 12 / 24, g._feed

    def noted(dt, behind=0.0):
        feed(dt, behind)
        seen.append(np.concatenate([np.ravel(s.field.data)[-24:] for s in g.gas.sources if s.shape == CAPSULES]))

    g._feed = noted
    for _ in range(3):
        g.catch_up(0.1)
    assert len(seen) >= 2 and not any(np.allclose(a, b) for a, b in zip(seen, seen[1:], strict=False))
    e.sim.close()
