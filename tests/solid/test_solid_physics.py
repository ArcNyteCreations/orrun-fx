# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver against hand numbers and a crossing check (docs/plans/unified-solid-solver.md A2, A5)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.solid.checks import crossings  # noqa: E402
from orrunfx.solid.model import S_BOX, S_PLANE, S_SPHERE, SolidModel, grid_cloth, shape_record  # noqa: E402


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
    assert top[-1] < 0.18 and top[-14:].mean() < 0.17
    assert crossings(p, np.concatenate(tris)) == 0


def test_cloth_that_locks_gives_freely_and_then_stops(core_cls):
    """Linked rings: a heavy strip (6 kg/m2) almost without stiffness of its own stretches by its load rho g z / (2 mu), z from the
    bottom, until 10 %, and no further above that; a light one never gets there."""
    for rho, mu in ((6.0, 30.0), (0.02, 30.0)):
        m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.self_contact = False
        x, t = grid_cloth(4, 13, 0.05, 0.3)
        x = np.stack([x[:, 0], np.zeros(len(x)), -x[:, 1]], 1) if np.ptp(x[:, 2]) < 1e-9 else x
        m.add_cloth(x, t, rho, mu, 0.0, 1e-6, damping=0.05)
        m.set_lock(np.arange(len(m.tri)), 1.1)
        top = np.flatnonzero(m.x[:, 2] > m.x[:, 2].max() - 1e-6)
        m.mass[top] = 0.0
        c = core_cls(m)
        c.newton_steps = 4
        for _ in range(60):
            c.step(1 / 60, 8)
            c.write_state(v=0.8 * c.velocities())
        z = c.positions()[:, 2]
        c.close()
        long = float(np.ptp(z)) / 0.3
        z = (np.arange(300) + 0.5) * 0.001
        assert long == pytest.approx(1 + np.minimum(rho * 9.81 * z / (2 * mu), 0.1).mean(), abs=0.003)


def test_a_strap_let_go_swings_as_the_settled_solve_does(core_cls):
    """The coarse level: 30 rounds with it end where 600 without do. 30 without leave the strap well behind."""

    def swing(rounds: int, nodes: int) -> float:
        m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.self_contact = False
        m.gravity = (9.81, 0.0, 0.0)  # it hangs straight and starts to fall sideways
        x, t = grid_cloth(3, 25, 0.02, 0.3, axis="xz")
        m.add_cloth(x[:, [1, 0, 2]], t, 0.4, 2.0e4, 8.0e3, 2e-3)
        m.mass[:3] = 0.0
        c = core_cls(m)
        c.cg_iterations, c.coarse = rounds, nodes
        for _ in range(4):
            c.step(1 / 24, 24)
        got = float(c.positions()[-3:, 0].mean())
        c.close()
        return got

    settled = swing(600, 0)
    assert settled > 0.05
    assert swing(30, 16) == pytest.approx(settled, rel=0.03)
    assert swing(30, 0) < 0.9 * settled


def test_a_sheet_goes_no_further_than_it_has_looked(core_cls):
    """A small patch held still under the middle of one large triangle, 8 mm away: further than the triangle's corners look while
    they rest. Stiff springs pull the sheet 3 cm down from the first step on: it catches on the patch, and does not land below it."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.gravity = (0.0, 0.0, 0.0)
    patch, t = grid_cloth(3, 3, 0.02, 0.02, origin=(0.04, 0.02, 0.0))
    sheet, big = grid_cloth(3, 3, 0.2, 0.2, origin=(0.0, 0.0, 0.008))
    m.add_cloth(patch, t, 0.2, 500.0, 500.0, 1e-5)
    top = m.add_cloth(sheet, big, 0.2, 5000.0, 5000.0, 1e-5)
    for v in range(top):
        m.add_pin(v)
    for v in range(len(sheet)):
        m.add_pin(top + v, target=m.x[top + v] - (0.0, 0.0, 0.03), k=2000.0)
    c = core_cls(m)
    c.mode, c.slide = "newton", True
    for _ in range(3):
        c.step(1 / 576, 1)
    p = c.positions()
    c.close()
    assert crossings(p, np.concatenate([t, big + top])) == 0
    over = []  # how high the sheet is where it passes over the patch's middle
    for a, b, d in p[top:][big]:
        w = np.linalg.solve(np.column_stack([a[:2] - d[:2], b[:2] - d[:2]]), p[:top, :2].mean(0) - d[:2])
        if w.min() >= 0.0 and w.sum() <= 1.0:
            over.append(w[0] * a[2] + w[1] * b[2] + (1.0 - w.sum()) * d[2])
    assert over and min(over) > 0.0


SIDES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
BLOCK = (  # a body 40 cm wide with its top at z = 0: points, triangles
    np.array([[a, b, d] for a in (-0.2, 0.2) for b in (-0.2, 0.2) for d in (-0.1, 0.0)]),
    np.array([[q[0], q[a], q[a + 1]] for q in SIDES for a in (1, 2)]),
)


def test_cloth_that_got_into_a_body_can_still_slide(core_cls):
    """A patch 3 mm inside a block is pulled along it, and deeper: it goes along, and no deeper."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.gravity = (0.0, 0.0, 0.0)
    x, t = grid_cloth(3, 3, 0.02, 0.02, origin=(-0.01, -0.01, -0.003))
    m.add_cloth(x, t, 0.2, 500.0, 500.0, 1e-5)
    for v in range(m.n):
        m.add_pin(v, target=m.x[v] + (0.03, 0.0, -0.02), k=2000.0)
    m.mu = 0.0
    c = core_cls(m)
    c.mode, c.slide = "newton", True
    c.set_collider_mesh(*BLOCK)
    for _ in range(4):
        c.step(1 / 48, 8)
    p = c.positions()
    c.close()
    assert np.abs(p[:, 0] - m.x[:, 0] - 0.03).max() < 0.005
    assert p[:, 2].min() > -0.0031


def test_a_body_pushes_out_what_is_a_centimetre_in(core_cls):
    """A thin patch 8 mm inside a block, further than its own contact looks, comes out through the nearest face."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.gravity = (0.0, 0.0, 0.0)
    m.radius = 0.001
    x, t = grid_cloth(3, 3, 0.02, 0.02, origin=(-0.01, -0.01, -0.008))
    m.add_cloth(x, t, 0.2, 500.0, 500.0, 1e-5)
    c = core_cls(m)
    c.mode, c.slide = "newton", True
    c.set_collider_mesh(*BLOCK)
    for _ in range(12):
        c.step(1 / 24, 8)
    z = c.positions()[:, 2]
    c.close()
    assert z.min() > 0.0


def test_each_cloth_rests_at_its_own_thickness(core_cls):
    """A thin sheet and a thick one side by side on the floor: neither takes the other's distance."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    for at in (0.0, 0.3):
        x, t = grid_cloth(6, 6, 0.1, 0.1, origin=(at, 0.0, 0.006))
        m.add_cloth(x, t, 0.3, 500.0, 0.0, 1e-5)
    thin = np.arange(m.n) < m.n // 2
    own = np.where(thin, 0.0005, 0.004)
    m.radii = np.stack([own, own, ~thin], 1).astype(np.float32)
    m.radius = 0.004
    m.shapes = np.stack([shape_record(S_PLANE)])
    c = core_cls(m)
    for _ in range(24):
        c.step(1 / 24, 8)
    z = c.positions()[:, 2]
    c.close()
    assert 0.0 < z[thin].min() and z[thin].max() < 0.0005
    assert 0.002 < z[~thin].min() and z[~thin].max() < 0.004


def test_contact_lists_grow_when_they_are_too_short(core_cls):
    """Two fine sheets pressed onto the floor, with room for one contact a vertex to start with: what a full list leaves out has no
    push, so it can creep through."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.radius = 0.004
    tris = []
    for z in (0.006, 0.016):
        x, t = grid_cloth(9, 9, 0.08, 0.08, origin=(z, 0.3 * z, z))
        tris.append(t + m.add_cloth(x, t, 0.3, 500.0, 0.0, 1e-5))
    m.shapes = np.stack([shape_record(S_PLANE)])
    c = core_cls(m, lists=1)
    c.mode, c.slide = "newton", True
    f = np.zeros((m.n, 3), np.float32)
    f[m.n // 2:, 2] = -0.05
    c.set_external_forces(f)
    for _ in range(12):
        c.step(1 / 24, 8)
    p, lists = c.positions(), c.lists
    c.close()
    assert lists > 1
    assert crossings(p, np.concatenate(tris)) == 0


@pytest.mark.parametrize(("ends", "mesh"), [(0.05, 0.03), (0.5, 0.03), (2.0, 0.05)])
def test_a_strip_snapped_tight_over_a_boxs_edges_comes_to_rest(core_cls, ends, mesh):
    """Weights (kg) on both ends of a strip fall and snap it tight round two sharp edges. The first guess of that substep used to go into
    the box, whose push is so stiff that the solve threw the strip off at hundreds of metres a second; and an edge pulled flat
    over the corner weighed nothing until it had cut in."""
    half = 0.1
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    x, t = grid_cloth(round(0.5 / mesh) + 1, 4, 0.5, 3 * mesh, origin=(-0.243, -1.5 * mesh + 0.003, half + 0.004))
    m.add_cloth(x, t, 0.15, 1.0e4, 2.0e3, 1e-5)
    tips = np.flatnonzero(np.abs(m.x[:, 0] - 0.007) > 0.25 - 1e-6)
    m.mass[tips] = ends / len(tips)
    m.shapes = shape_record(S_BOX, size=(half, half, half))[None]
    c = core_cls(m)
    c.mode, c.slide, c.rest_flat = "newton", True, True
    c.newton_steps, c.cg_iterations, c.coarse = 2, 30, 48
    along = np.linspace(0, 1, 33)[None, :, None]
    fastest, deepest = 0.0, 1.0
    for _ in range(200):
        c.step(1 / 384, 1)
        p = c.positions().astype(float)
        a, b = p[c.edges[:, 0]][:, None], p[c.edges[:, 1]][:, None]
        q = np.abs(a + (b - a) * along) - half
        deepest = min(deepest, float((np.linalg.norm(np.maximum(q, 0), axis=2) + np.minimum(q.max(2), 0)).min()))
        fastest = max(fastest, float(np.linalg.norm(c.velocities(), axis=1).max()))
    c.close()
    assert deepest > -2e-4 and fastest < 15.0
    assert np.ptp(p[tips, 0]) < 2 * half + 0.12  # both ends hang down the sides (0.5 at the start)


def test_a_piece_reads_a_meshs_grid_as_the_cloth_does():
    """Loose hardware meets a breakable's pieces by their distance grid: against the exact distance to a cube."""
    from orrunfx.solid.model import S_GRID, distance_grid
    from orrunfx.solid.rigid import static_distance

    v = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * 0.2 - 0.1
    f = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    grid = distance_grid(v, f, 24)
    turn = (0.0, 0.0, np.sin(0.3), np.cos(0.3))
    row, box = shape_record(S_GRID, (1.0, 2.0, 0.5), turn), shape_record(S_BOX, (1.0, 2.0, 0.5), turn, size=(0.1, 0.1, 0.1))
    row[20] = 1  # (the second on the pile)
    p = np.array([1.0, 2.0, 0.5]) + np.random.default_rng(1).uniform(-0.14, 0.14, (400, 3))
    (d, n), (want, wn) = static_distance(row, p, np.concatenate([np.zeros(16, np.float32), grid])), static_distance(box, p)
    near = (np.abs(want) < 0.03) & (np.sort(np.abs((p - row[1:4])), 1)[:, -1] > 0.0)
    assert np.abs(d - want)[near].max() < 0.006 and np.median(np.abs(d - want)[near]) < 5e-4
    assert np.median(np.sum(n * wn, 1)[near]) > 0.99
