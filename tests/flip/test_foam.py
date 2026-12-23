# SPDX-License-Identifier: GPL-3.0-or-later
"""Foam, bubbles and fine spray (docs/LIQUID.md), gate L2 of docs/plans/sims-together.md: how much there is follows the
air the water traps, and it fades."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture(scope="module", autouse=True)
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def _dam(height, seconds, dx=0.04, **kw):
    """A dam break in a 1.2 m tank. Per step: the foam there is, all made so far, and the energy lost so far [J]."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.foam import Foam
    from orrunfx.flip.gates import seed_box, tank_boxes

    x = seed_box((0, 0, 0), (0.4, 4 * dx, height), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x))
    c.set_boxes(tank_boxes((0, 0, 0), (1.2, 4 * dx, 2)))
    f = Foam(c, **kw)
    n, made, energy = [], [], []
    for _ in range(int(seconds * 48)):
        c.run(1 / 48)
        f.step(1 / 48)
        n.append(f.n)
        made.append(f.made + (made[-1] if made else 0))
        energy.append(1000 * (dx / 2) ** 3 * float(0.5 * (c.read("v") ** 2).sum() + 9.81 * c.read("x")[:, 2].sum()))
    start = 1000 * (dx / 2) ** 3 * 9.81 * float(x[:, 2].sum())
    return f, np.array(n), np.array(made), start - np.array(energy)


def test_still_water_makes_no_foam():
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.foam import Foam
    from orrunfx.flip.gates import seed_box, tank_boxes

    x = seed_box((0, 0, 0), (0.4, 0.4, 0.2), 0.02)
    c = FlipCore(0.04, x, np.zeros_like(x))
    c.set_boxes(tank_boxes((0, 0, 0), (0.4, 0.4, 1)))
    f = Foam(c)
    for _ in range(24):
        c.run(1 / 24)
        f.step(1 / 24)
    assert f.n == 0


def test_foam_fades_when_the_water_calms():
    _, n, _, _ = _dam(0.4, 6.0, life=1.0)
    assert n.max() > 200 and n[-1] < 0.1 * n.max(), (n[-1], n.max())


def test_foam_follows_the_air_the_water_traps():
    """Breaking water traps air in proportion to the energy it loses (Lamarre and Melville 1991). Through a dam break the
    foam made follows the energy lost (correlation 0.96 to 0.996), and dams that lose 1.0 and 2.0 J a litre make the same
    foam per joule within 40 % (0.72 to 1.0 per joule and particle's share)."""
    per_joule = []
    for height in (0.3, 0.8):
        _, _, made, lost = _dam(height, 3.0, life=1.0)
        assert np.corrcoef(made, lost)[0, 1] > 0.93
        per_joule.append(made[-1] / lost[-1])
    assert max(per_joule) < 1.4 * min(per_joule), per_joule


def test_each_kind_does_what_it_should():
    """In still water: a bubble rises at 0.25 m/s, foam at the surface stays there, a droplet falls back in; a full
    layer turns the rest away; the water does not feel any of it."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.foam import RISE, Foam
    from orrunfx.flip.gates import seed_box, tank_boxes

    def water():
        x = seed_box((0, 0, 0), (0.4, 0.4, 0.4), 0.02)
        c = FlipCore(0.04, x, np.zeros_like(x))
        c.set_boxes(tank_boxes((0, 0, 0), (0.4, 0.4, 1)))
        return c

    c, bare = water(), water()
    f = Foam(c, cap=64)
    rows = np.zeros((3, 8), np.float32)
    rows[:, :3], rows[:, 6] = [(0.2, 0.2, 0.08), (0.2, 0.2, 0.4), (0.2, 0.2, 0.7)], 5.0
    f._set(rows)
    for k in range(30):
        c.run(1 / 60)
        bare.run(1 / 60)
        f.step(1 / 60)
        if k == 0:
            assert f.kinds == {"spray": 1, "foam": 1, "bubbles": 1}
    assert (len(f.positions(spray=False)), len(f.positions(bubbles=False))) == (3 - f.kinds["spray"], 3 - f.kinds["bubbles"])
    z = f.positions()[:, 2]
    assert z[0] == pytest.approx(0.08 + 0.5 * RISE, abs=0.03)
    assert z[1] == pytest.approx(0.4, abs=0.04)
    assert z[2] < 0.45
    np.testing.assert_array_equal(c.read("x"), bare.read("x"))


def test_a_full_layer_turns_the_rest_away():
    f, n, made, _ = _dam(0.8, 0.6, life=5.0, amount=50.0, cap=500)
    assert n.max() == 500 and f.n == 500 and made[-1] > 500


def test_foam_in_a_scene_resumes_bit_for_bit_and_is_drawn():
    from orrunfx.core import checkpoint as K
    from orrunfx.core.commands import Engine
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers.liquid import FOAM, body_of

    e = Engine()
    e.new_scene()
    e.create_object("liquid_body", "sea", lo=[-0.2, -0.1, 0.0], hi=[0.2, 0.1, 0.7], cell=0.05, foam=3.0)
    a = Simulation(e.scene)
    a.step(8)
    arrays, scalars = K.snapshot(a)
    assert a.solvers["liquid"].foam.n > 0
    stores = a.solvers["liquid"].surface_stores()
    assert stores["sea" + FOAM] is not None and body_of("sea" + FOAM) == "sea"
    a.step(4)
    b = Simulation(e.scene)
    K.resume(b, arrays, scalars)
    b.step(4)
    np.testing.assert_array_equal(a.solvers["liquid"].foam.read(), b.solvers["liquid"].foam.read())
    assert sum(a.stats()["liquid"]["foam"].values()) > 0


def test_crowded_foam_is_drawn_smooth():
    """Specks far closer than water ever packs, in a slab at a slope: its drawn side is flat (it came out in steps a cell
    high, as the surface's distance jumped where the crowd weighed as much as solid water)."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import LiquidBody, Scene

    dx = 0.05
    liq = Simulation(Scene(liquid_bodies=[LiquidBody("w", lo=(0, 0, 0), hi=(0.2, 0.2, 0.1), cell=dx, foam=1.0)])).solvers["liquid"]
    up = np.array([-0.6, 0.0, 0.8])  # out of the slab's upper side
    p = np.random.default_rng(1).uniform((-0.4, -0.2, -0.3), (0.4, 0.2, 0.0), (60_000, 3))
    pts = p @ np.array([[0.8, 0, 0.6], [0, 1, 0], up]) + (0, 0, 1)
    store = liq._surface("foam_maker", pts.astype(np.float32), "w::foam", spray=True)
    a, b = np.meshgrid(np.linspace(-0.2, 0.2, 80), np.linspace(-0.1, 0.1, 40))
    base = np.stack([a.ravel(), b.ravel(), 0 * a.ravel()], 1) @ np.array([[0.8, 0, 0.6], [0, 1, 0], up]) + (0, 0, 1)
    h = np.linspace(2.0 * dx, -1.0 * dx, 151)
    d = np.stack([np.asarray(store.sample_sdf(base + q * up)) for q in h])
    k = np.argmax(d < 0, 0)
    assert (k > 0).all()
    falls = -np.diff(d, axis=0) / (h[0] - h[1])  # metres of distance per metre: 1 for a true one, and no jump
    i = np.arange(len(k))
    assert np.median(falls[k - 1, i]) < 1.5 and np.percentile(falls[k - 1, i], 99) < 2.5
    assert h[k].std() < 0.06 * dx
