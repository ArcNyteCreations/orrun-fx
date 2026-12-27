# SPDX-License-Identifier: GPL-3.0-or-later
"""Tet tissue and muscle fibres in the unified solver against known answers (docs/plans/flesh-arm-test.md)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.solid.model import SolidModel  # noqa: E402


@pytest.fixture(scope="module")
def core_cls():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.solid.core import SolidCore

    return SolidCore


def block(nx=1, ny=1, nz=4, d=0.01):
    g = np.stack(np.meshgrid(*[np.arange(k + 1) for k in (nx, ny, nz)], indexing="ij"), -1).reshape(-1, 3)
    ident = lambda c: (c[..., 0] * (ny + 1) + c[..., 1]) * (nz + 1) + c[..., 2]  # noqa: E731
    cells = np.stack(np.meshgrid(*[np.arange(k) for k in (nx, ny, nz)], indexing="ij"), -1).reshape(-1, 3)
    e, tets = np.eye(3, dtype=int), []
    for p in ([0, 1], [1, 2], [2, 0], [0, 2], [2, 1], [1, 0]):
        t = np.stack([ident(cells), ident(cells + e[p[0]]), ident(cells + e[p[0]] + e[p[1]]), ident(cells + 1)], 1)
        up = np.linalg.det(np.stack([e[p[0]], e[p[0]] + e[p[1]], np.ones(3)], 1)) > 0
        tets.append(t if up else t[:, [0, 2, 1, 3]])
    return g * d, np.concatenate(tets)


def model(mu=5e3, lam=2e4, **kw):
    x, t = block(**kw)
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    m.gravity = (0.0, 0.0, 0.0)
    m.add_tets(x, t, 1000.0, mu, lam)
    return m


def settle(core_cls, m, act=0.0, calls=60, dt=0.05, swell=0.0):
    c = core_cls(m)
    c.newton_steps, c.cg_iterations = 4, 40
    c.set_activation(act)
    c.set_swell(swell)
    for _ in range(calls):
        c.step(dt, 1)
        c.write_state(v=np.zeros((m.n, 3)))
    x = c.positions().astype(np.float64)
    c.close()
    return x


def test_plain_tissue_rests_at_its_rest_shape(core_cls):
    m = model()
    assert np.abs(settle(core_cls, m, calls=10) - m.x).max() < 1e-5


@pytest.mark.parametrize("share", [0.0, 0.08])
def test_free_muscle_shortens_to_the_worked_out_length(core_cls, share):
    """A free block with fibres along z, fully active: the stretch and width where the energy's derivatives vanish, also
    when it is told to win back a share of its volume."""
    from scipy.optimize import minimize

    mu, lam, k, l0 = 5e3, 2e4, 3e4, 0.6
    m = model(mu, lam)
    m.set_fibres(np.arange(len(m.tet)), np.tile([0, 0, 1.0], (len(m.tet), 1)), 0, k, l0)
    al = 1 + mu / (lam + mu) + share

    def energy(p):
        w, s = p
        return 0.5 * mu * (2 * w * w + s * s - 3) + 0.5 * (lam + mu) * (w * w * s - al) ** 2 + 0.5 * k * max(s - l0, 0) ** 2

    w, s = minimize(energy, [1.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10}).x
    x = settle(core_cls, m, act=1.0, swell=share)
    size, rest = np.ptp(x, axis=0), np.ptp(m.x, axis=0)
    assert s < 0.9 and w > 1.02  # it really shortens and thickens
    assert np.allclose(size / rest, [w, w, s], atol=2e-3)


def test_same_run_as_a_separate_double_precision_solver(core_cls):
    """A dynamic bend with muscle pull, step by step, against numpy + scipy Newton (docs/plans/flesh-arm-test.md)."""
    from flesh_reference import Reference

    m = model(8e3, 5e5, nx=2, ny=2, nz=6)
    m.set_fibres(np.arange(len(m.tet)), np.tile([0.1, 0, 1.0], (len(m.tet), 1)), 0, 1e5, 0.6, 3e4)
    ends = (m.x[:, 2] < 1e-6) | (m.x[:, 2] > 0.06 - 1e-6)
    m.mass[ends] = 0.0
    ref, c = Reference(m), core_cls(m)
    ref.act[:] = 0.8
    c.set_activation(0.8)
    c.newton_steps, c.cg_iterations = 6, 60
    prev, h = m.x.copy(), 1 / 200
    for k in range(12):
        pose = m.x.copy()
        pose[m.x[:, 2] > 0.03] += np.array([0.015, 0, -0.005]) * (k + 1) / 12
        c.set_kinematic(prev, pose)
        c.step(h, 1)
        ref.step(h, pose.astype(np.float64))
        prev = pose
    err = np.linalg.norm(c.positions() - ref.x, axis=1)
    c.close()
    assert np.linalg.norm(ref.x - m.x, axis=1).max() > 0.01
    assert err.max() < 1e-4, err.max()


def rub(core_cls, part, slide=1.0, press=0.012, frames=6, subs=6):
    """Two soft slabs 24 mm thick on two bones that rub them to and fro at up to ``slide`` m/s, 1 mm apart at first and pressed
    ``press`` into each other halfway. Returns the share of the skin that is crossed after each frame, in percent."""
    from orrunfx.flesh.model import _sheet
    from orrunfx.solid.checks import crossings

    d = 0.008
    x, t = block(12, 6, 3, d)
    n = len(x)
    lower = x - [0.5 * 12 * d, 0.5 * 6 * d, 3 * d + 0.0005]
    upper = lower * [1, -1, -1]  # half a turn about x: outside stays outside
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.gravity = (0.0, 0.0, 0.0)
    m.add_tets(np.concatenate([lower, upper]), np.concatenate([t, t + n]), 1050.0, 2e3, 5e4)
    f = np.concatenate([t[:, k] for k in ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])])
    _, i, c = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
    f = f[i[c == 1]]
    m.tri = np.concatenate([f, f + n]).astype(np.int32)
    m.tri_p = _sheet(m.x[m.tri], 100.0)
    m.self_contact, m.radius = True, 0.001
    m.mass[np.r_[np.flatnonzero(x[:, 2] < 1e-9), n + np.flatnonzero(x[:, 2] < 1e-9)]] = 0.0
    core = core_cls(m, lists=96)
    core.newton_steps, core.cg_iterations, core.carry, core.contact_k, core.part = 2, 40, True, 4000.0, part
    side = np.r_[np.full(n, -1.0), np.full(n, 1.0)][:, None]
    T, out = frames / 24, []

    def at(s):
        return m.x + side * [0.01 * np.sin(slide * T * s / 0.02), 0.0, -0.5 * press * np.sin(np.pi * s)]

    core.write_state(x=at(0.0))
    for k in range(4 * frames):
        core.set_kinematic(at(k / (4 * frames)), at((k + 1) / (4 * frames)))
        core.step(T / (4 * frames), subs)
        if k % 4 == 3:
            y = core.positions().astype(float)
            assert np.isfinite(y).all()
            out.append(100 * len(crossings(y, m.tri, which=True)) / len(m.tri))
    core.close()
    return out


def test_flesh_that_rubs_past_flesh_does_not_pass_through_it(core_cls):
    assert max(rub(core_cls, 0)) > 0.5  # bones alone carry it through (5 % on Linux, 1 % on Windows)
    assert max(rub(core_cls, 3)) < 0.2
