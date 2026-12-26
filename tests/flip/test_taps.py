# SPDX-License-Identifier: GPL-3.0-or-later
"""Taps, hoses and drains in full water (docs/LIQUID.md "Taps, hoses and drains"), gates T1-T7 of
docs/plans/taps-and-hoses.md."""

import math

import numpy as np
import pytest

from orrunfx.scene.scene import AnimatedBox, Keyframe, LiquidBody, Scene, Settings, Tank

FPS = 24


def _sim(*water, tank=None, gravity=(0.0, 0.0, -9.81), **kw):
    from orrunfx.core.simulation import Simulation

    s = Simulation(Scene(settings=Settings(gravity=gravity), liquid_bodies=list(water), tank=tank, **kw))
    return s, s.solvers["liquid"]


def _run(s, frames):
    for _ in range(frames):
        s.step()


def _litres(liq):
    return 1e3 * float((liq.c.read("flag") < 2).sum()) * liq.c.dx**3 / 8


def _tap(name="tap", at=(0.0, 0.0, 1.0), half=(0.05, 0.05, 0.05), **kw):
    kw = {"shape": "cylinder", "rotation": (180.0, 0.0, 0.0), "cell": 0.02, "flow": "inflow", "ground": False, **kw}
    return LiquidBody(name, lo=tuple(a - h for a, h in zip(at, half, strict=True)),
                      hi=tuple(a + h for a, h in zip(at, half, strict=True)), **kw)


def test_a_metered_tap_gives_its_litres_at_its_speed(vulkan):
    """T1: 5 L/s out of a 10 cm pipe pointing up at 1.5 m/s, in no gravity: the volume, the speed, and a stream as thick as
    that much water needs."""
    s, liq = _sim(_tap(litres=5.0, speed=1.5, rotation=(0.0, 0.0, 0.0)), gravity=(0.0, 0.0, 0.0))
    _run(s, FPS)
    assert abs(_litres(liq) - 5.0) < 0.01 * 5.0, _litres(liq)
    ok = liq.c.read("flag") < 2
    x, v = liq.c.read("x")[ok], liq.c.read("v")[ok]
    assert abs(v[:, 2].mean() - 1.5) < 0.05 * 1.5, v.mean(0)
    mid = (x[:, 2] > 1.2) & (x[:, 2] < 2.2)
    area = 5e-3 / 1.5
    assert mid.sum() * 0.02**3 / 8 == pytest.approx(area * 1.0, rel=0.05)
    r = np.hypot(x[mid, 0], x[mid, 1])
    assert np.percentile(r, 95) == pytest.approx(math.sqrt(0.95 * area / math.pi), rel=0.15)


def test_a_speed_alone_gives_area_times_speed(vulkan):
    """T2."""
    s, liq = _sim(_tap(speed=2.0))
    _run(s, 12)
    assert _litres(liq) == pytest.approx(1e3 * math.pi * 0.05**2 * 2.0 * 0.5, rel=0.05)


def test_an_inflow_at_rest_is_kept_full(vulkan):
    """T2: the shape holds its volume while its water falls out of it."""
    s, liq = _sim(_tap(half=(0.1, 0.1, 0.1), shape="box"))
    _run(s, 12)
    ok = liq.c.read("flag") < 2
    x = liq.c.read("x")[ok]
    held = (np.abs(x - (0, 0, 1.0)) <= 0.1).all(1).sum() * 0.02**3 / 8
    assert held == pytest.approx(0.008, rel=0.1)
    assert _litres(liq) > 20.0  # and it goes on giving


def _pool(top=0.4, name="pool", **kw):
    return LiquidBody(name, lo=(-0.3, -0.3, 0.0), hi=(0.3, 0.3, top), cell=0.04, **kw)


TANK = Tank((-0.3, -0.3, 0.0), (0.3, 0.3, 1.0))


def test_drains(vulkan):
    """T4: a pump takes its litres to a particle; a drain without a rate leaves nothing in it."""
    at = dict(at=(0.0, 0.0, 0.1), half=(0.1, 0.1, 0.1), cell=0.04, flow="outflow")
    s, liq = _sim(_pool(), _tap("pump", litres=40.0, **at), tank=TANK)
    was = _litres(liq)
    _run(s, FPS)
    assert was - _litres(liq) == pytest.approx(40.0, rel=0.01)
    s, liq = _sim(_pool(), _tap("hole", **at), tank=TANK)
    _run(s, 6)
    x = liq.c.read("x")[liq.c.read("flag") < 2]
    inside = (np.hypot(x[:, 0], x[:, 1]) < 0.06) & (np.abs(x[:, 2] - 0.1) < 0.06)
    assert inside.sum() == 0 and _litres(liq) < 0.8 * was


def _level(liq):
    """The volume under water's surface, by the phase field."""
    return liq.c.liquid_volume()


def test_a_tap_and_a_pump_hold_the_level_and_a_jet_raises_it(vulkan):
    """T5."""
    low = dict(half=(0.08, 0.08, 0.08), cell=0.04)
    s, liq = _sim(_pool(), _tap("in", at=(-0.15, 0.0, 0.2), litres=20.0, rotation=(0.0, 0.0, 0.0), **low),
                  _tap("out", at=(0.15, 0.0, 0.1), litres=20.0, flow="outflow", **low), tank=TANK)
    was = _litres(liq)
    _run(s, FPS)
    assert _litres(liq) == pytest.approx(was, rel=0.02)
    s, liq = _sim(_pool(), _tap("in", at=(0.0, 0.0, 0.15), litres=40.0, rotation=(0.0, 0.0, 0.0), **low), tank=TANK)
    s.step()
    full = _level(liq)
    _run(s, FPS)
    assert _level(liq) - full == pytest.approx(0.040, rel=0.05), _level(liq) - full


def test_any_shape_of_starting_water():
    """T3: a model holds its volume, and a shape holds the same water turned as straight."""
    from orrunfx.flip.shapes import Shape
    from orrunfx.solvers.liquid import seed_shape

    ball = lambda p: np.linalg.norm(p, axis=1) - 1.0  # noqa: E731
    s = Shape("model", (0.3, 0.3, 0.3), ball, (np.full(3, -1.0), np.full(3, 1.0)))
    assert len(s.lattice(0.02, 10**7)) * 0.02**3 == pytest.approx(4 / 3 * math.pi * 0.3**3, rel=0.02)
    v, n, step = s.grid()
    assert len(v) == np.prod(n) and v[len(v) // 2] < 0 < v[0]
    for shape, volume in (("cylinder", math.pi * 0.2 * 0.3 * 0.5), ("box", 0.4 * 0.6 * 0.5)):
        lay = [seed_shape(LiquidBody("w", shape=shape, lo=(1.0, 1.0, 1.0), hi=(1.4, 1.6, 1.5), rotation=r), 0.04)
               for r in ((0, 0, 0), (20, 50, 70))]
        assert len(lay[0]) == len(lay[1]) and len(lay[0]) * 0.02**3 == pytest.approx(volume, rel=0.02)
        assert np.allclose([x.mean(0) for x in lay], (1.2, 1.3, 1.25), atol=0.01)
    from orrunfx.core.commands import Engine
    from orrunfx.solvers.liquid import model_field

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.3, "center": [0.0, 0.0, 0.5]})
    e.water_from_model("ball", name="blob", cell=0.04)
    b = next(b for b in e.scene.liquid_bodies if b.name == "blob")
    got = seed_shape(b, 0.04, model_field(e.scene, b))
    assert len(got) * 0.02**3 == pytest.approx(4 / 3 * math.pi * 0.3**3, rel=0.05)
    assert np.allclose(got.mean(0), (0.0, 0.0, 0.5), atol=0.01)


def test_the_surface_of_every_shape():
    """The area and volume its points stand for (the divergence theorem), so a stream carries what it should."""
    from orrunfx.flip.shapes import Shape

    ball = lambda p: np.linalg.norm(p, axis=1) - 1.0  # noqa: E731
    h = (0.5, 1.0, 1.5)
    for s, volume in ((Shape("box", h), 6.0), (Shape("sphere", h), math.pi), (Shape("cylinder", h), 1.5 * math.pi),
                      (Shape("model", h, ball, (np.full(3, -1.0), np.full(3, 1.0))), math.pi)):
        p, n, a = s.surface()
        assert (a * (p * n).sum(1)).sum() / 3 == pytest.approx(volume, rel=0.01), s.kind
        assert np.abs(s.sdf(p)).max() < 0.02 and np.abs((a[:, None] * n).sum(0)).max() < 0.01


def test_a_tap_is_keyed_and_rides(vulkan):
    """T6: shut until frame 4 nothing comes in; riding a box at 2 m/s it pours where the box is, and its water has the box's
    speed too."""
    tap = _tap(at=(0.0, 0.0, -0.1), litres=2.0, speed=1.0, attach_to="cart",
               anim={"on": [[0, 0.0, "constant"], [4, 1.0, "constant"]]})
    cart = AnimatedBox("cart", half_extents=(0.05, 0.05, 0.02), keys=[Keyframe(0.0, (0.0, 0.0, 2.0)), Keyframe(1.0, (2.0, 0.0, 2.0))])
    s, liq = _sim(tap, animated_boxes=[cart], gravity=(0.0, 0.0, 0.0))
    _run(s, 4)
    assert liq.stats()["particles"] == 0
    _run(s, 6)
    ok = liq.c.read("flag") < 2
    x, v = liq.c.read("x")[ok], liq.c.read("v")[ok]
    assert _litres(liq) == pytest.approx(2.0 * 6 / 24, rel=0.05)
    assert np.allclose(np.median(v, 0), (2.0, 0.0, -1.0), atol=0.1)
    assert abs(np.median(x[:, 0]) - 10 / 24 * 2.0) < 0.02  # (it keeps up with the cart)


def test_resume_in_mid_pour(vulkan):
    """T7: every kind at once, saved and carried on in a fresh solver: the same to the bit."""
    from orrunfx.core import checkpoint

    water = [_pool(0.2), _tap("a", at=(-0.1, 0.0, 0.5), litres=20.0, spread=10.0, cell=0.04),
             _tap("b", at=(0.1, 0.1, 0.4), half=(0.06,) * 3, shape="sphere", cell=0.04),
             _tap("c", at=(0.1, 0.0, 0.1), litres=5.0, flow="outflow", cell=0.04)]
    one, liq = _sim(*water, tank=TANK)
    _run(one, 3)
    saved = checkpoint.snapshot(one)
    _run(one, 3)
    two, again = _sim(*water, tank=TANK)
    checkpoint.restore(two, *saved)
    _run(two, 3)
    for name in ("x", "v", "flag"):
        assert np.array_equal(liq.c.read(name), again.c.read(name)), name


def test_a_tap_over_a_dry_floor_makes_a_puddle(vulkan):
    """A stream thinner than the grid can press on lands as water, not as a heap of drops: it runs to the walls and lies level."""
    s, liq = _sim(_tap(at=(0.0, 0.0, 0.3), half=(0.03, 0.03, 0.02), litres=4.0, speed=0.5,
                       anim={"on": [[0, 1.0, "constant"], [18, 0.0, "constant"]]}), tank=Tank((-0.15, -0.15, 0.0), (0.15, 0.15, 1.0)))
    _run(s, 60)
    x = liq.c.read("x")[liq.c.read("flag") < 2]
    assert _litres(liq) == pytest.approx(3.0, rel=0.02)
    assert (np.abs(x[:, :2]).max(0) > 0.13).all()
    level = 3e-3 / 0.09
    assert np.percentile(x[:, 2], 90) < 2.0 * level
    share = np.histogram2d(x[:, 0], x[:, 1], 3, [[-0.15, 0.15]] * 2)[0] / len(x)
    assert np.abs(share * 9 - 1).max() < 0.35, share * 9  # each ninth of the floor holds its part


def test_a_tap_over_the_open_sea(vulkan):
    """A tap needs no box and nothing afloat: the sea has full water under it, and what it pours lands there."""
    sea = LiquidBody("sea", lo=(-4.0, -4.0, -2.0), hi=(4.0, 4.0, 0.0), cell=0.25, ground=False, ocean_wind=4.0, ocean_fetch=2.0)
    s, liq = _sim(sea, _tap(at=(0.0, 0.0, 2.0), half=(0.4, 0.4, 0.2), cell=0.25, litres=800.0, speed=1.0))
    _run(s, 16)
    assert liq.c.ocean.active
    # (what a substep gives is born in the next one, so the count is at most a substep behind)
    frames = 16 - 1 / liq.c.last_substeps
    assert liq.stats()["came_in"] == pytest.approx(0.8 * frames / 24 / 0.25**3 * 8, abs=1.5)
    x = liq.c.read("x")[liq.c.read("flag") < 2]
    under = (np.abs(x[:, :2]) < 0.4).all(1)
    assert x[under, 2].min() < -0.5 and x[under, 2].max() > 1.0


def test_order_and_resets(vulkan):
    """A tap written before the sea leaves it a sea; a reset gives back the room it had made."""
    sea = LiquidBody("sea", lo=(-4.0, -4.0, -2.0), hi=(4.0, 4.0, 0.0), cell=0.25, ground=False, ocean_wind=4.0, ocean_fetch=2.0)
    _s, liq = _sim(_tap(at=(0.0, 0.0, 2.0), half=(0.4, 0.4, 0.2), cell=0.25, speed=1.0), sea)
    assert liq.open and liq.bodies[0].name == "sea"
    s, liq = _sim(_tap(litres=20.0, speed=2.0))
    sizes = []
    for _ in range(3):
        _run(s, 6)
        sizes.append(liq.c.n)
        s.reset()
    assert sizes[0] == sizes[1] == sizes[2]


def test_what_wakes_sleeping_water(vulkan):
    """A pump keyed to start, a hole that opens; and a tap that moved while nothing ran does not fling its water."""
    at = dict(at=(0.0, 0.0, 0.1), half=(0.1, 0.1, 0.1), cell=0.04, flow="outflow")
    _s, liq = _sim(_pool(), _tap("pump", **at, anim={"litres": [[0, 0.0, "constant"], [50, 5.0, "constant"]]}),
                   _tap("hole", **{**at, "at": (0.0, 0.0, 3.0)}, anim={"hi.z": [[50, 3.1, "linear"], [60, 4.0, "linear"]],
                                                                    "lo.z": [[50, 2.9, "linear"], [60, 2.0, "linear"]]}), tank=TANK)
    taps = liq.c.taps
    liq.c.run(1 / 24)
    assert not taps.stirs(40 / 24)
    assert taps.stirs(50 / 24)
    only = type(taps).stirs
    flows, state, was = taps.flows, taps.state, taps.was_on
    taps.flows, taps.state, taps.was_on = flows[1:], state[1:], was[1:]
    assert not only(taps, 50 / 24) and only(taps, 55 / 24)
    hose = _tap("hose", litres=1.0, speed=1.0, rotation=(0.0, 0.0, 0.0), anim={"lo.x": [[0, -0.05, "linear"], [24, 1.95, "linear"]],
                                                                         "hi.x": [[0, 0.05, "linear"], [24, 2.05, "linear"]]})
    _s, liq = _sim(hose, gravity=(0.0, 0.0, 0.0))
    liq.c.run(1 / 24)
    liq.c.taps.pause(0.75)
    liq.c.run(1 / 24)
    v = liq.c.read("v")[liq.c.read("flag") < 2]
    assert v[:, 0].max() < 2.2  # the hose's own 2 m/s, not all its way in one step


def test_metal_poured_where_a_drain_took_set_metal_is_hot_again(vulkan):
    """A particle a drain took comes in again as new: at the pour's heat, not cold or set."""
    hot = {"material": "aluminium", "temperature": 1000.0, "density": 2375.0}
    s, liq = _sim(LiquidBody("pool", lo=(-0.1, -0.1, 0.0), hi=(0.1, 0.1, 0.1), cell=0.02, ground=False, **hot),
                  LiquidBody("sink", lo=(-0.2, -0.2, -0.1), hi=(0.2, 0.2, 0.2), cell=0.02, flow="outflow", ground=False),
                  _tap(at=(0.0, 0.0, 1.0), speed=1.0, **hot), gravity=(0.0, 0.0, 0.0))
    heat = liq.c.heat
    cold = np.zeros_like(heat.state())  # all of the pool has cooled and set
    heat._put(cold)
    _run(s, 6)
    live = liq.c.read("flag") < 2
    assert live.any() and (heat.state()[live, 1] < 0).all() and heat.state()[live, 0].min() > 0.9 * heat.start


def test_drops_wait_while_the_water_stands_still_out_of_view(vulkan):
    """Water frozen off screen goes on from where it stopped: its drops come one after another then, not all at once."""
    drops = tuple((k / FPS, 0.0, 0.0, 1.0, 1000 * 0.02**3) for k in range(24))  # a cell of water each
    s, liq = _sim(LiquidBody("melt", lo=(0, 0, 0), hi=(0.1, 0.1, 0.1), cell=0.02, flow="drops", drops=drops, ground=False))
    _run(s, 6)
    before = _litres(liq)
    liq.set_relevance(np.array([0], np.int8))
    _run(s, 12)
    assert _litres(liq) == before
    liq.set_relevance(np.array([2], np.int8))
    _run(s, 1)
    assert _litres(liq) <= before + 2.1 * 0.02**3 * 1e3
    _run(s, 17)
    assert _litres(liq) == pytest.approx(24 * 0.02**3 * 1e3, rel=0.05)
