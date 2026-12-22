# SPDX-License-Identifier: GPL-3.0-or-later
"""Shards of cracks (rigid/shards.py): out of the crack, off the pieces, into piles, at rest."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.core.commands import Engine  # noqa: E402

pytestmark = pytest.mark.usefixtures("vulkan")


def wall(**kw):
    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.6, 0.08, 0.5], material="concrete", pieces=20,
                    **{"shards": 400.0, **kw})
    e.create_object("rigid_box", "ram", position=[0, -0.6, 0.55], half_extents=[0.1, 0.1, 0.1], density=7800, velocity=[0, 12, 0])
    return e


def inside(solver, x):
    """How deep each point is in the nearest body's hull (negative: outside)."""
    core = solver.core
    n = core.nb
    pos, q = core.read("x")[: 3 * n].reshape(n, 3), core.read("q")[: 4 * n].reshape(n, 4)
    there = (core.read("held", np.int32)[:n] & 4) == 0  # not broken up into others, nor room for such
    deep = np.full(len(x), -np.inf)
    for i in np.flatnonzero(there):
        part = core.bodies[i]
        u, w = -q[i, :3], q[i, 3]
        d = x - pos[i]
        t = 2 * np.cross(u, d)
        d = d + w * t + np.cross(u, t)
        deep = np.maximum(deep, -(d @ part.hull.planes[:, :3].T - part.hull.planes[:, 3]).max(1))
    return deep


def test_shards_stay_out_of_pieces_and_settle():
    e = wall()
    seen = 0
    for _ in range(24):
        e.step(1)
        s = e.sim.solvers["rigid"]
        x, r, v = s.shards.chunks()
        seen = max(seen, len(x))
        if len(x):
            assert np.isfinite(x).all() and np.linalg.norm(v, axis=1).max() < 40.0
            assert inside(s, x).max() < 1.0e-3  # no centre inside a piece (D1)
            assert (x[:, 2] > 0.0).all()
    assert seen > 100
    counts = s.shards.counts()
    assert counts["resting"] > 0.2 * counts["chunks"]


def test_a_pile_does_not_sink_into_itself():
    """D1: balls dropped in a heap end up beside each other."""
    from orrunfx.rigid.core import Part, Plane, RigidCore
    from orrunfx.rigid.hull import box
    from orrunfx.rigid.shards import RigidShards

    far = Part(box((0.1, 0.1, 0.1)), np.array([5.0, 0, 0.1]))
    core = RigidCore([far], [Plane()])
    n = 200
    sh = RigidShards(core, [0], np.array([[0.1, 0.01, 0.02, 2400.0]]), [0], room=n)
    rng = np.random.default_rng(1)
    r = rng.uniform(0.01, 0.02, n)
    k = np.arange(n)
    x = np.c_[(k % 4) * 0.041, (k // 4 % 4) * 0.041, 0.05 + (k // 16) * 0.045] + rng.uniform(-1e-3, 1e-3, (n, 3))
    for name, a in (("x", x), ("r", r), ("rho", np.full(n, 2400.0)), ("q", np.tile([0, 0, 0, 1.0], (n, 1)))):
        sh._write(name, a.astype(np.float32))
    sh._write("state", np.ones(n, np.int32))
    sh._write("count", np.array([n, 0, 0, 0], np.int32))
    top, h = 9.81 * x[:, 2].max(), 1.0 / 1152.0
    core.step(h, 1800)
    p, rr, v = sh.chunks()
    assert len(p) == n and (0.5 * (v**2).sum(1)).max() < top
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + 9 * np.eye(n)
    sunk = (rr[:, None] + rr[None] - d) / np.minimum(rr[:, None], rr[None])
    assert sunk.max() < 0.25
    assert (p[:, 2] > 0.95 * rr).all()


def test_nothing_speeds_up_without_gravity():
    """D2: once out, shards only lose speed."""
    from dataclasses import replace

    e = wall()
    e.scene.settings = replace(e.scene.settings, gravity=(0.0, 0.0, 0.0))
    e.step(6)
    sh = e.sim.solvers["rigid"].shards
    got = {}
    for _ in range(3):
        e.step(1)
        x, r, v = sh.chunks()
        now = dict(zip(sh.ids().tolist(), (r**3 * np.linalg.norm(v, axis=1)).tolist(), strict=True))
        if got:
            both = got.keys() & now.keys()
            assert sum(now[k] for k in both) <= 1.02 * sum(got[k] for k in both)
        got = now


def test_a_resumed_run_goes_on_bit_for_bit():
    e = wall()
    e.step(5)
    sh = e.sim.solvers["rigid"].shards
    core = sh.core
    sh.before_checkpoint()
    core.before_checkpoint()
    core.step(1 / 1152, 24)
    a = sh.chunks()
    core.parity = 0
    core.after_restore()
    sh.after_restore()
    core.step(1 / 1152, 24)
    b = sh.chunks()
    assert all(np.array_equal(p, q) for p, q in zip(a, b, strict=True))
