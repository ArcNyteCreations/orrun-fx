# SPDX-License-Identifier: GPL-3.0-or-later
"""The Slang rigid solver against hand numbers (docs/plans/sims-together.md, gate R1): sliding, stacks, big mass ratios,
energy, joint loads, breaking, checkpoints."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.destruction.bonds import KIND_GLUE, Bond, solver_stiffness  # noqa: E402
from orrunfx.rigid.bonds import BondTable  # noqa: E402
from orrunfx.rigid.core import Part, Plane, RigidCore  # noqa: E402
from orrunfx.rigid.hull import box, convex_hull  # noqa: E402

H, G = 1.0 / 576.0, 9.81


@pytest.fixture(scope="module", autouse=True)
def _device():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))


def part(p, half=(0.1, 0.1, 0.1), **kw):
    return Part(box(half), np.array(p, float), **kw)


def run(core, t, h=H):
    for _ in range(round(t / h)):
        core.step(h)
    return core


def state(core):
    n = core.nb
    return core.read("x")[: 3 * n].reshape(n, 3), core.read("q")[: 4 * n].reshape(n, 4), core.read("v")[: 6 * n].reshape(n, 6)


def energy(core):
    x, _, v = state(core)
    # boxes with three equal moments: the spin's energy needs no rotation
    inertia = core.inertia[:, 0, 0]
    return float((core.mass * (0.5 * (v[:, :3] ** 2).sum(1) + G * x[:, 2]) + 0.5 * inertia * (v[:, 3:] ** 2).sum(1)).sum())


def test_hull_mass_and_faces():
    v = np.random.default_rng(3).normal(size=(40, 3))
    h = convex_hull(v)
    assert (h.verts @ h.planes[:, :3].T <= h.planes[:, 3] + 1e-6).all()  # every corner behind every face
    b = box((0.1, 0.2, 0.3))
    assert abs(b.volume - 0.048) < 1e-9
    assert np.allclose(np.diag(b.inertia), 0.048 / 3 * np.array([0.13, 0.10, 0.05]))


@pytest.mark.parametrize("mu, slides", [(0.3, True), (0.7, False)])
def test_a_box_on_a_slope_slides_as_coulomb_says(mu, slides):
    a = np.radians(26.0)
    n = np.array([-np.sin(a), 0.0, np.cos(a)])
    q = np.array([0.0, -np.sin(a / 2), 0.0, np.cos(a / 2)])
    c = RigidCore([Part(box((0.1, 0.1, 0.05)), 0.05 * n, rotation=q, friction=mu)], [Plane(normal=tuple(n), friction=mu)])
    run(c, 0.5)
    down = -(state(c)[0][0] - 0.05 * n) @ np.array([np.cos(a), 0.0, np.sin(a)])
    want = 0.5 * G * (np.sin(a) - mu * np.cos(a)) * 0.25 if slides else 0.0
    assert abs(down - want) < 0.04 * want + 1e-3


def test_a_stack_stands_and_a_heavy_box_rests_on_a_light_one():
    c = run(RigidCore([part((0, 0, 0.1 + 0.2 * k)) for k in range(8)], [Plane()]), 2.0)
    x = state(c)[0]
    assert np.abs(x[:, :2]).max() < 2e-3 and np.abs(x[:, 2] - (0.1 + 0.2 * np.arange(8))).max() < 5e-3
    c = run(RigidCore([part((0, 0, 0.1), density=100.0), part((0, 0, 0.4), (0.2, 0.2, 0.2), density=5000.0)], [Plane()]), 1.0)
    assert np.abs(state(c)[0][:, 2] - [0.1, 0.4]).max() < 3e-3  # 400 times its weight


@pytest.mark.parametrize("h", [H, 2.0 * H])
def test_like_masses_need_half_the_iterations_and_steps(h):
    """What solvers/rigid_slang.py relies on for loose bodies whose masses are within LIKE_MASSES of each other."""
    from orrunfx.solvers.rigid_slang import LIKE_MASSES

    c = run(RigidCore([part((0, 0, 0.1 + 0.2 * k)) for k in range(8)], [Plane()], iterations=4), 2.0, h)
    x = state(c)[0]
    assert np.abs(x[:, :2]).max() < 1e-3 and np.abs(x[:, 2] - (0.1 + 0.2 * np.arange(8))).max() < 2e-3
    bodies = [part((0, 0, 0.1), density=100.0), part((0, 0, 0.4), (0.2, 0.2, 0.2), density=100.0 * LIKE_MASSES / 8)]
    c = run(RigidCore(bodies, [Plane()], iterations=4), 1.0, h)
    assert np.abs(state(c)[0][:, 2] - [0.1, 0.4]).max() < 1e-3


def test_no_drop_gains_energy():
    rng = np.random.default_rng(1)
    for _ in range(4):
        q = rng.normal(size=4)
        c = RigidCore([part((0, 0, 0.7), rotation=q / np.linalg.norm(q), velocity=tuple(rng.uniform(-3, 3, 3)), density=500.0)],
                      [Plane(), Plane((0.6, 0, 0), (-1, 0, 0)), Plane((-0.6, 0, 0), (1, 0, 0))])
        e0, top = energy(c), 0.0
        for _ in range(400):
            c.step(H)
            top = max(top, energy(c))
        assert top < 1.005 * e0


def test_overlapping_bodies_ease_apart_when_told_to():
    speed = {}
    for limit in (0.0, 0.1):
        core = RigidCore([part((0, 0, 0)), part((0.16, 0, 0))], [], gravity=(0, 0, 0))  # 4 cm into each other
        core.part = limit
        core.touch()
        run(core, 0.1)
        speed[limit] = np.linalg.norm(core.read("v")[: 6 * 2].reshape(-1, 6)[:, :3], axis=1).max()
        x = state(core)[0].reshape(-1, 3)
        assert x[1, 0] - x[0, 0] > 0.165  # apart they go
    assert speed[0.1] < 0.12 and speed[0.0] > 5 * speed[0.1]


def hung(strength=1e9, offset=0.0):
    """Two 8 kg cubes hanging one under the other from the world by glue."""
    parts = [part((0, 0, 2.0)), part((0, 0, 1.8))]
    z = np.array([0.0, 0.0, 1.0])
    kw = dict(kind=KIND_GLUE, tension=strength, compression=1e9, shear=1e9, torque=1e9)
    bonds = [Bond(0, -1, np.array([offset, 0, 2.1]), z, **kw), Bond(1, 0, np.array([0, 0, 1.9]), z, **kw)]
    k = solver_stiffness(bonds, 1.0 / np.array([p.density * p.hull.volume for p in parts]), H)
    table = BondTable(bonds, np.array([p.position for p in parts]), np.array([p.rotation for p in parts]), k)
    return RigidCore(parts, [], table, skip=[(0, 1, 1)])  # glued faces do not also push each other apart


def test_glue_carries_the_weight_under_it():
    f = run(hung(), 1.0).read("bforce")[:6].reshape(2, 3)[:, 0]
    assert np.allclose(np.abs(f), [16 * G, 8 * G], rtol=0.02)


def test_glue_off_centre_carries_the_lever_arms_torque():
    f = run(hung(offset=0.03), 1.0).read("bforce")[:3]  # tension, shear, torque
    assert np.allclose([f[0], f[2]], [16 * G, 16 * G * 0.03], rtol=0.02)


def test_glue_too_weak_lets_go_and_the_pieces_fall_free():
    c = run(hung(strength=12 * G), 0.5)
    assert list(c.read("broken", np.int32)[:2]) == [1, 0]  # the upper one holds two cubes, the lower one
    x, _, v = state(c)
    assert v[0, 2] < -0.9 * G * 0.45 and abs(x[0, 2] - x[1, 2] - 0.2) < 2e-3


def test_a_restored_run_goes_on_bit_for_bit():
    def make():
        q = np.array([0.2, 0.1, 0.3, 0.9])
        return RigidCore([part((0.02 * k, 0, 0.3 + 0.25 * k), rotation=q / np.linalg.norm(q)) for k in range(4)], [Plane()])

    a = run(make(), 151 * H)  # an odd count: the pair lists have swapped
    a.before_checkpoint()
    saved, sizes, parity = a.ckpt.copy(), list(a.ckpt_sizes), a.parity
    run(a, 100 * H)
    b = make()
    b.ckpt, b.ckpt_sizes, b.parity = saved, sizes, parity
    b.after_restore()
    run(b, 100 * H)
    for k in ("x", "q", "v"):
        assert np.array_equal(a.read(k), b.read(k)), k


def test_the_solvers_import_neither_newton_nor_warp_kernels():
    """R2: a machine with Vulkan needs no Newton for rigid bodies and compiles no Warp kernel for rigid or hair."""
    code = ("import sys, orrunfx.rigid.core, orrunfx.rigid.debris, orrunfx.rigid.sleep, orrunfx.solvers.rigid_slang\n"
            "import orrunfx.hair.solver_slang\n"
            "bad = [m for m in sys.modules if m == 'newton' or m.startswith('newton.') or m in ('orrunfx.solvers.rigid_newton',"
            " 'orrunfx.hair.solver_warp')]\n"
            "print(bad)\nsys.exit(bool(bad))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr[-800:]


def test_the_tree_finds_the_same_pairs():
    """S1 of docs/plans/destruction-film.md: a falling heap ends bit for bit the same with either broad phase."""
    rng = np.random.default_rng(5)
    bodies = [part(p, half=rng.uniform(0.04, 0.12, 3), velocity=tuple(rng.normal(size=3))) for p in rng.uniform(-0.8, 0.8, (90, 3)) + (0, 0, 1)]
    slab = [Plane(), part((0, 0, 0.1), half=(0.5, 0.5, 0.1))]
    a, b = (RigidCore(bodies, slab, tree=t) for t in (False, True))
    for _ in range(10):
        a.step(H, 24)
        b.step(H, 24)
        n = int(a.read("pair_at", np.uint32).reshape(2, -1)[1 - a.parity, -1])
        pa, pb = (c.read("pair").reshape(2, c.cap, -1)[1 - c.parity, :n, :2].view(np.int32) for c in (a, b))
        assert n and np.array_equal(pa, pb)
        assert np.array_equal(a.read("x"), b.read("x")) and np.array_equal(a.read("v"), b.read("v"))


def test_more_room_for_pairs_changes_nothing():
    """The pair list grows between two frames: the steps after it find the last step's forces, as with room to spare."""
    parts = [part((0.21 * (i % 4), 0.21 * (i // 4 % 2), 0.0995 + 0.199 * (i // 8))) for i in range(24)]
    roomy = run(RigidCore(list(parts), [Plane()], pairs=1000), 4 * H)
    need = int(roomy.read("counters", np.int32)[2])
    tight = run(RigidCore(list(parts), [Plane()], pairs=need + 2), 4 * H)
    assert not roomy.grow() and tight.grow()
    at = roomy.read("pair_at", np.uint32)
    assert (tight.read("pair_at", np.uint32) == at).all() and at.max() >= need
    for a, b in zip(state(run(roomy, 6 * H)), state(run(tight, 6 * H)), strict=True):
        assert np.array_equal(a, b)


def test_a_sleeper_touched_slowly_is_not_thrown():
    """While something comes near, a sleeper's contact with the ground is solved though neither can move: no load may pile
    up in it, to go off once the sleeper wakes."""
    turned = np.array([0.0, 0.0, np.sin(0.3), np.cos(0.3)])
    core = RigidCore([part((0, 0, 0.1), rotation=turned), part((0.262, 0, 0.1), friction=0.0)], [Plane(friction=0.0)])
    run(core, 0.3)
    core.write("held", np.array([1, 0]), np.int32)
    v = np.zeros(12)
    v[6] = -0.1
    core.write("v", v)
    top, load, stiff, woke = 0.0, 0.0, 0.0, False
    for _ in range(300):
        core.step(H)
        top = max(top, float(np.abs(state(core)[2][:, :3]).max()))
        pairs = core.read("pair").reshape(2, -1, 80)[core.parity]
        pairs = pairs[: core.read("pair_at", np.uint32).reshape(2, -1)[core.parity][core.nb]]
        load, stiff = max(load, float(pairs[:, [25, 41, 57, 73]].max(initial=0))), max(stiff, float(pairs[:, 28].max(initial=0)))
        woke |= core.read("held", np.int32)[0] == 0
    assert woke and top < 0.15
    assert load < 20 * core.mass[0] * G * H * H and stiff <= core.rho_max * core.mass[0] * 1.001
