# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal on the unified solver: springs back below its yield stress, keeps its new shape above it (docs/plans/metal-on-the-solver.md)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.solid.model import SolidModel, grid_cloth  # noqa: E402

STEEL = {"density": 7850.0, "youngs": 200e9, "poisson": 0.29, "yield_stress": 250e6, "ultimate": 400e6, "tear_strain": 0.25}


@pytest.fixture(scope="module")
def core_cls():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.solid.core import SolidCore

    return SolidCore


def strip(core_cls, length=0.4, width=0.05, t=0.002, nx=17, ny=3, held=lambda x: x[:, 0] <= 0.026, gravity=(0.0, 0.0, 0.0)):
    x, tri = grid_cloth(nx, ny, length, width, origin=(0.0, 0.0, 0.0))
    m = SolidModel(np.zeros((0, 3)), np.zeros(0), gravity=gravity)
    m.self_contact = False
    m.add_metal(x, tri, t, **STEEL)
    m.mass[held(m.x)] = 0.0
    c = core_cls(m)
    c.newton_steps, c.cg_iterations, c.coarse = 4, 100, 64
    return m, c


def test_a_strip_pulled_past_its_yield_stays_long(core_cls):
    """Pulled 5 % longer, all but the elastic part of it (stress / E) stays."""
    m, c = strip(core_cls, held=lambda x: (x[:, 0] <= 1e-6) | (x[:, 0] >= 0.4 - 1e-6))
    x0 = m.x.copy()
    right = x0[:, 0] >= 0.4 - 1e-6
    pulls = np.linspace(0.0, 0.05, 11)
    for a, b in zip(pulls[:-1], pulls[1:], strict=True):
        c.set_kinematic(*(x0 + np.where(right[:, None], (0.4 * e, 0.0, 0.0), 0.0) for e in (a, b)))
        c.step(1 / 24, 4)
    x, middle = c.positions(), np.abs(m.x[m.tri].mean(1)[:, 0] - 0.2) < 0.08
    flow = float(c.b["tri_m"].to_numpy().view(np.float32).reshape(-1, 4)[: len(m.tri)][middle, 2].mean())
    c.close()
    a, b = (np.flatnonzero(np.isclose(x0[:, 0], at) & np.isclose(x0[:, 1], 0.025))[0] for at in (0.125, 0.275))
    longer = np.log((x[b, 0] - x[a, 0]) / 0.15)
    hard = (STEEL["ultimate"] - STEEL["yield_stress"]) / STEEL["tear_strain"]
    assert flow == pytest.approx(longer - (STEEL["yield_stress"] + hard * flow) / STEEL["youngs"], rel=0.01)
    across = x[np.isclose(x0[:, 0], 0.2), 1]
    assert np.ptp(across) / 0.05 == pytest.approx(np.exp(-longer / 2), rel=0.002)  # metal keeps its volume: narrower and thinner


@pytest.mark.parametrize(("share", "stays"), [(0.8, False), (1.2, True)])
def test_a_strip_folds_for_good_past_its_plastic_moment(core_cls, share, stays):
    """A load at the tip bends it back and forth below sigma t^2 / 4 a metre of width, and for good above."""
    t, w, arm = 0.002, 0.05, 0.4 - 0.025
    m, c = strip(core_cls)
    c.set_drag(np.where(m.mass > 0, 150.0 * m.mass, 0.0).astype(np.float32))
    tip = np.flatnonzero(m.x[:, 0] >= 0.4 - 1e-6)
    f = np.zeros((m.n, 3), np.float32)
    whole = STEEL["yield_stress"] * t * t / 4.0 * w / arm
    down = []
    for k in range(18):
        f[tip, 2] = -share * whole / len(tip) * (min(k + 1, 6) / 6 if k < 9 else 0.0)
        c.set_external_forces(f)
        c.step(1 / 24, 8)
        down.append(-float(c.positions()[tip, 2].mean()))
    c.close()
    print("tip", np.round(np.array(down) * 1e3, 2))
    left = np.mean(down[-4:])
    assert left > 0.03 if stays else abs(left) < 0.05 * max(down)
