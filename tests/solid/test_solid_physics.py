# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver against hand numbers and a crossing check (docs/plans/unified-solid-solver.md A2, A5)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.solid.checks import crossings  # noqa: E402
from orrunfx.solid.model import S_PLANE, S_SPHERE, SolidModel, grid_cloth, shape_record  # noqa: E402


@pytest.fixture(scope="module")
def core_cls():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.solid.core import SolidCore

    return SolidCore


def test_spring_mass_period_is_within_2_percent(core_cls):
    """A2: a 0.1 kg mass on a spring tuned to 1 Hz, held by a hard pin, no gravity: the period between the
    upward zero crossings matches 2 pi sqrt(m / k)."""
    m_kg, f0 = 0.1, 1.0
    k = m_kg * (2 * np.pi * f0) ** 2
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    m.gravity = (0.0, 0.0, 0.0)
    m.add_vertices(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.2]]), np.array([0.05, m_kg]))
    m.add_pin(0)
    m.add_spring(0, 1, rest=0.2, k=k)
    m.x[1, 2] = -0.21  # 1 cm pulled down
    c = core_cls(m)
    fps, sub = 120, 8
    z = []
    for _ in range(fps * 3):
        c.step(1 / fps, sub)
        z.append(c.positions()[1, 2] + 0.2)
    c.close()
    z = np.asarray(z)
    up = np.nonzero((z[:-1] < 0) & (z[1:] >= 0))[0]
    t = (up + (-z[up]) / (z[up + 1] - z[up]) + 1) / fps  # linear interpolation inside the frame
    period = float(np.mean(np.diff(t)))
    assert len(up) >= 2
    assert period == pytest.approx(1 / f0, rel=0.02)


def test_hanging_strip_stretch_is_within_5_percent(core_cls):
    """A2: a strip hung from its top row stretches under its own weight by rho_A g L^2 / (2 E), E = 2 mu for a
    membrane with lam = 0 (no Poisson effect). Lumped masses with linear triangles make the discrete answer the
    continuum one, so the gap left is the neo-Hookean nonlinearity (about the 1 % strain) and convergence."""
    rho, mu, L, W = 0.2, 30.0, 0.3, 0.05
    nx, ny = 4, 13
    x, t = grid_cloth(nx, ny, W, L, origin=(0.0, 0.0, 1.0), axis="xz")
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    m.add_cloth(x, t, rho, mu, 0.0, 1e-7)
    for v in range(nx):  # the top row (w = 0)
        m.add_pin(v)
    c = core_cls(m)
    for _ in range(48):
        c.step(1 / 24, 8)
    p = c.positions()
    c.close()
    drop = float(np.mean(x[-nx:, 2] - p[-nx:, 2]))
    want = rho * 9.81 * L * L / (4 * mu)
    assert drop == pytest.approx(want, rel=0.05)


def test_drape_on_a_sphere_and_two_layers_leave_no_crossings(core_cls):
    """A5: a sheet draped over a sphere with a second sheet falling onto it (self contact on) ends with no
    edge through a triangle."""
    n, size = 12, 0.4
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = True
    tris = []
    for z in (0.16, 0.20):
        x, t = grid_cloth(n, n, size, size, origin=(-size / 2 + 0.013, -size / 2 + 0.007, z))
        base = m.n
        m.add_cloth(x, t, 0.2, 2000.0, 800.0, 1e-5)
        tris.append(t + base)
    m.shapes = np.stack([shape_record(S_PLANE), shape_record(S_SPHERE, pos=(0.0, 0.0, 0.08), size=(0.08, 0, 0))])
    c = core_cls(m)
    for _ in range(36):
        c.step(1 / 24, 8)
    p = c.positions()
    c.close()
    assert np.isfinite(p).all()
    # both sheets came down onto the sphere, whose top is at 0.16. (The tallest wrinkle stands at 0.166 to 0.175 when
    # the start moves by 1e-7 m, so no limit there holds; most of the cloth on top lies flat: 0.161 to 0.168)
    top = np.sort(p[:, 2])
    assert top[-1] < 0.185 and top[-14:].mean() < 0.17
    assert crossings(p, np.concatenate(tris)) == 0
