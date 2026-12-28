# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H2: the fibre solver (Warp, CPU here; the 20k-guide speed check runs in GPU CI)."""

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core.simulation import graphics_card
from orrunfx.core.commands import Engine
from orrunfx.hair import Strands, sim_gate
from orrunfx.hair.solver import FibreParams, FibreSolver, SdfGrid

pytestmark = pytest.mark.usefixtures("vulkan")


@pytest.fixture(scope="module")
def head():
    return sim_gate.head_setup(150)


def test_cantilever_matches_euler_bernoulli():
    fine = sim_gate.cantilever(49)
    assert fine["err"] <= sim_gate.LIMITS["cantilever_err"], fine
    coarse = sim_gate.cantilever(25)  # coarser fibres read a little soft (lumped mass), never stiff or wild
    assert 0.0 < coarse["tip_m"] / coarse["euler_bernoulli_m"] < 1.15


def test_stiffer_material_bends_less():
    st = sim_gate.straight_fibre(25, 0.03)
    tips = []
    for scale in (1.0, 4.0):
        s = FibreSolver(st, FibreParams(hold=0.0, damping=20.0, drag=0.0, youngs_scale=scale))
        for _ in range(48):
            s.step(1 / 24)
        tips.append(-s.points()[0, -1, 2])
    assert tips[1] == pytest.approx(tips[0] / 4, rel=0.1)  # deflection ~ 1 / E


def test_free_swing_gains_no_energy():
    e = sim_gate.free_swing_energy(seconds=3.0)
    assert e["gain"] <= sim_gate.LIMITS["energy_gain"], e
    assert e["end_J"] < e["start_J"]  # it swings down and loses a little, never gains


def test_groom_holds_still(head):
    st, body = head
    h = sim_gate.hold_test(st, body)
    assert h["drift_mm"] <= sim_gate.LIMITS["hold_drift_mm"], h
    assert h["p99_speed_mm_s"] <= sim_gate.LIMITS["hold_p99_speed_mm_s"], h


def test_head_shake_no_stretch_no_penetration(head):
    st, body = head
    sh = sim_gate.shake_test(st, body, seconds=1.0)
    assert sh["stretch"] <= sim_gate.LIMITS["stretch"], sh
    assert sh["p1_mm"] >= sim_gate.LIMITS["shake_p99_mm"], sh


def test_wind_blows_fibres_downwind(head):
    st, body = head
    s = FibreSolver(st, FibreParams(wind=(6.0, 0.0, 0.0), hold=0.2), body=body)
    x0 = s.points()[:, -1, 0].mean()
    for _ in range(24):
        s.step(1 / 24)
    assert s.points()[:, -1, 0].mean() > x0 + 0.005


def test_sdf_grid_samples_distance():
    from orrunfx.hair import SdfSurface

    g = SdfGrid.from_surface(SdfSurface(lambda p: np.linalg.norm(p, axis=1) - 0.1), [-0.15] * 3, [0.15] * 3, 0.005)
    pts = np.array([[0.12, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, -0.13, 0.0]])
    assert g.sample(pts) == pytest.approx([0.02, -0.05, 0.03], abs=1e-3)
    with pytest.raises(ValueError, match="too big"):
        SdfGrid.from_surface(SdfSurface(lambda p: p[:, 0]), [-10] * 3, [10] * 3, 0.001)


def test_solver_needs_uniform_fibres():
    from orrunfx.core.geometry import Geometry

    g = Geometry.from_polys(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [1, 0, 0], [1, 0, 1.0]]),
                            [[0, 1, 2], [3, 4]], closed=False)
    with pytest.raises(ValueError, match="same number of points"):
        FibreSolver(Strands.from_geometry(g))


def test_fibre_solver_node_simulates_scrubs_and_resets():
    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 300, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.12, "segments": 12})
    e.create_node("hair_sim", "sim", {"wind": [3.0, 0.0, 0.0]})
    e.connect("head", "geometry", "roots", "skin")
    e.connect("roots", "roots", "groom", "roots")
    e.connect("head", "geometry", "groom", "skin")
    e.connect("groom", "fibres", "sim", "fibres")
    e.connect("head", "geometry", "sim", "body")
    groom = Strands.from_geometry(e.geometry("groom")).grid()
    assert np.array_equal(Strands.from_geometry(e.geometry("sim", frame=0)).grid(), groom)
    for f in range(1, 9):
        g = e.geometry("sim", frame=f)
    P = Strands.from_geometry(g).grid().astype(float)
    assert np.linalg.norm(P - groom, axis=2).max() > 0.005  # it moved
    assert (np.linalg.norm(P[:, 2:] - [0, 0, 1.0], axis=2) - 0.1).min() > -0.5e-3  # and stayed outside
    back = Strands.from_geometry(e.geometry("sim", frame=4)).grid()
    assert not np.array_equal(back, P)  # scrubbing back shows the kept frame
    assert e.describe_graph() is not None
    e.set_node_param("sim", "wind", [-3.0, 0.0, 0.0])  # a change starts the simulation again
    P2 = Strands.from_geometry(e.geometry("sim", frame=8)).grid().astype(float)
    assert P2[:, -1, 0].mean() < P[:, -1, 0].mean()


@pytest.mark.gpu
@pytest.mark.serial  # a speed limit: timed alone, not beside 8 workers sharing the 4090
def test_twenty_thousand_guides_speed_on_gpu():
    if graphics_card() is None:
        pytest.skip("needs a graphics card")
    s = sim_gate.speed(20_000, frames=24)
    check_speed(s["ms_per_frame"] <= sim_gate.LIMITS["ms_per_frame_20k_gpu"],
                f"20k guides x {s['points']} points took {s['ms_per_frame']:.1f} ms per frame (limit 8)")
