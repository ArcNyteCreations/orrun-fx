# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid pieces on the unified cloth solver (solid/rigid.py): hardware riding on straps, held points, edge contact
(docs/plans/unified-solid-solver.md acceptance A4). The ZOZO versions of these scenes are in tests/cloth."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.solid.model import S_PLANE, shape_record
from orrunfx.solid.rigid import Body, RigidSet, box_samples

sys.path.insert(0, str(Path(__file__).parents[1] / "cloth"))
G = 9.81


def brick(x=(0, 0, 0.3), q=(0, 0, 0, 1.0), v=(0, 0, 0), w=(0, 0, 0), half=(0.02, 0.004, 0.004)):
    half = np.asarray(half, float)
    m = 7850.0 * 8 * half.prod()
    inertia = m / 3 * np.diag([half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2])
    q = np.asarray(q, float) / np.linalg.norm(q)
    return Body(0, np.array(x, float), q, np.array(v, float), np.array(w, float), m, inertia, np.zeros(3), False,
                box_samples((0, 0, 0), half))


def test_a_free_piece_falls_as_the_cloth_does():
    """Symplectic Euler, the cloth's own integrator: after N substeps it has fallen g h^2 N (N + 1) / 2."""
    b = brick()
    rs = RigidSet([b], (0, 0, -G), np.zeros((0, 24)))
    h, n = 1 / 576, 96
    for _ in range(n):
        rs.predict(h)
        rs.solve(h, [], {})
    assert b.x[2] == pytest.approx(0.3 - G * h * h * n * (n + 1) / 2, abs=1e-9)


def test_a_spinning_piece_lands_and_comes_to_rest_on_the_ground():
    b = brick(v=(0, -0.3, 0), w=(3.0, 1.0, 0.5))
    rs = RigidSet([b], (0, 0, -G), shape_record(S_PLANE)[None])
    h = 1 / 576
    for _ in range(2 * 576):
        rs.predict(h)
        rs.solve(h, [], {})
    assert np.abs(b.v).max() < 1e-3 and np.abs(b.w).max() < 1e-2
    assert 0.004 < b.x[2] < 0.0055  # on a face (half height 4 mm) plus the contact gap, not sunk
    assert abs(b.x[1] + 0.3 * 0.25) < 0.05  # it slid a little after landing, then friction held it


def test_a_pin_holds_a_piece_like_a_spring_of_the_pins_stiffness():
    """One held point pulling 1 N straight up through the piece's centre: no rotation, the centre moves by the
    implicit step's amount (force over mass / h^2 + rho)."""
    b = brick(x=(0, 0, 0))
    rs = RigidSet([b], (0, 0, 0), np.zeros((0, 24)))
    h, rho = 1 / 576, 1.0e4
    rs.predict(h)
    pin = (0, np.zeros(3), np.array([0, 0, 1.0 / rho]), rho, np.zeros(3))  # cloth point 1/rho above: pulls 1 N
    rs.solve(h, [pin], {})
    assert b.x[2] == pytest.approx(1.0 / (b.mass / h**2 + rho), rel=1e-9)
    assert np.abs(b.w).max() < 1e-12


# -- through the cloth solver (lavapipe) ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def sims():
    pytest.importorskip("slangpy")
    pytest.importorskip("newton")
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.core.simulation import Simulation

    return Simulation


def test_fixed_pieces_stay_and_free_ones_fall_in_the_unified_solver(sims):
    from test_buckles import frame

    from orrunfx.scene.scene import Hardware, Scene

    s = Scene()
    s.settings.cloth_backend = "unified"
    s.hardware += [frame(), Hardware("weight", (0.2, 0, 1.0), (0.01, 0.01, 0.01))]
    sim = sims(s)
    try:
        c = sim.solvers["cloth"]
        assert type(c).__name__ == "UnifiedClothSolver"
        sim.step(4)
        n = 4 * c.substeps
        h = 1 / 24 / c.substeps
        assert np.allclose(c.hardware_transform("buckle")[:3], (0, 0, 1.0), atol=1e-6)
        assert c.hardware_transform("weight")[2] == pytest.approx(1.0 - G * h * h * n * (n + 1) / 2, abs=1e-5)
    finally:
        sim.close()


def test_a_weight_hangs_still_on_a_strap(sims):
    from orrunfx.scene.scene import Attachment, Hardware, Scene, Strap

    s = Scene()
    s.settings.cloth_backend = "unified"
    s.straps.append(Strap("strap", (0, 0, 1.24), (0, 0, 0.815), width=0.025, across=(1, 0, 0), resolution=0.01))
    s.hardware.append(Hardware("weight", (0, 0, 0.79), (0.02, 0.02, 0.01)))
    s.attachments += [Attachment("strap", "start", "world"), Attachment("strap", "end", "weight")]
    sim = sims(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(12)
        z1 = c.hardware_transform("weight")[2]
        sim.step(12)
        z2 = c.hardware_transform("weight")[2]
        assert 0.785 < z2 < 0.79  # the webbing stretches a little under 250 g; it neither drops nor climbs
        assert abs(z2 - z1) < 3e-4  # and it has settled
        assert np.abs(c.hardware_transform("weight")[:2]).max() < 2e-3
    finally:
        sim.close()


@pytest.mark.slow
@pytest.mark.parametrize("side", [0.0, 0.12])
def test_a_strap_pulled_through_a_fixed_buckle_stays_threaded(sims, side):
    """The ZOZO gate (tests/cloth/test_buckles.py) on the unified solver: the hand pulls 10 cm up (and 12 cm
    sideways), the pull comes through the buckle to the weight, and the strap stays in the slot. Sideways, the
    4 mm bars sit between strap points a centimetre apart: only the edge contact keeps them from slipping through."""
    import test_buckles as T

    s = T.pulled_strap(side)
    s.settings.cloth_backend = "unified"
    hw, p = T.run(s, 2.0)
    assert np.allclose(hw["buckle"], (0, 0, 1.0), atol=1e-6)
    assert hw["weight"][2] > 0.79 + 0.08
    T.threaded(p, s.hardware[0])


@pytest.mark.slow
def test_a_modeled_ring_hangs_on_a_strap_through_its_hole(sims):
    """The ZOZO gate with the ring's own surface as the collider (no tetrahedra needed)."""
    from test_mesh_hardware import ring

    from orrunfx.scene.scene import Attachment, Hardware, Scene, Strap

    v, f = ring()
    s = Scene()
    s.settings.cloth_backend = "unified"
    s.straps.append(Strap("s", (-0.15, 0, 0.3), (0.15, 0, 0.3), width=0.02, material="nylon_webbing", resolution=0.01))
    s.hardware.append(Hardware("ring", (0.0, 0.0, 0.296), rotation=(0, 90, 0), shape="mesh", material="steel",
                               points=tuple(v), triangles=tuple(f)))  # fmt: skip
    s.attachments += [Attachment("s", "start", "world"), Attachment("s", "end", "world")]
    sim = sims(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(24)
        x, y, z = c.hardware_transform("ring")[:3]
        strap_mid = c.positions("s")[np.abs(c.positions("s")[:, 0]) < 0.012, 2].mean()
        assert strap_mid - z == pytest.approx(0.0145, abs=0.004)
        assert abs(x) < 0.01 and abs(y) < 0.005
    finally:
        sim.close()
