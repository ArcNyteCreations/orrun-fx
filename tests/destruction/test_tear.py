# SPDX-License-Identifier: GPL-3.0-or-later
"""Sheets that tear (destruction/tear.py; docs/plans/destruction-film.md T1-T3)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.simulation import Simulation
from orrunfx.destruction.crumple import CrumpleSheets, plate_mesh, sheet_material
from orrunfx.destruction.tear import TearingSheets
from orrunfx.render.broken import solid_sheet
from orrunfx.scene.scene import MetalSheet, RigidBox, Scene
from orrunfx.solvers.metal_shell import check_sheet


def _sheets(tear=1.0) -> TearingSheets:
    v, f = plate_mesh(0.4, 0.2, 0.04)
    spec = {"faces": f, "thickness": 0.002, "material": sheet_material("sheet_steel"), "tear": tear, "tear_size": 0.01}
    return TearingSheets([{**spec, "name": "a", "vertices": v}, {**spec, "name": "b", "vertices": v + [0, 0, 1], "tear": 0.0}],
                         "cpu", -10.0, (0, 0, 0), iterations=4)  # fmt: skip


def _kept(s) -> np.ndarray:
    m = 1.0 / s.inv_m.numpy().astype(float)
    return np.array([m.sum(), *(m[:, None] * s.v.numpy()).sum(0), s._frames()[3].sum()])


def _colours_are_apart(s):
    for rows, col in ((s.edges, s.e_col), (s.quads, s.b_col)):
        assert (col >= 0).all()
        for c in range(col.max() + 1):
            used = rows[col == c].ravel()
            assert len(used) == len(np.unique(used))


def test_splitting_and_cutting_keep_mass_momentum_and_area():
    s, rng = _sheets(), np.random.default_rng(0)
    s.v.assign(rng.normal(size=(s.count, 3)).astype(np.float32))
    before = _kept(s)
    for _ in range(6):
        r = np.where((rng.random(len(s.faces)) < 0.3) & (s.f_sheet == 0), 0.5, 0.0)
        s._change(split=s._to_split(r))
        x = s.x.numpy()
        side = np.linalg.norm(x[s.edges[:, 0]] - x[s.edges[:, 1]], axis=1)
        assert side == pytest.approx(s.rest_len.numpy(), rel=1e-4)  # splitting puts no strain into it
        _colours_are_apart(s)
    assert s.ranges["a"][1] > 200 and s.ranges["b"][1:4:2] == (66, 100)
    for _ in range(12):
        mine = s.qe[s.v_sheet[s.edges[s.qe, 0]] == 0]
        s._change(cuts=rng.choice(mine, 4, replace=False))
        _colours_are_apart(s)
    assert _kept(s) == pytest.approx(before, rel=1e-3, abs=1e-6)
    assert s.torn("a")["torn"] > 0 and s.torn("b") == {"parts": 1, "torn": 0.0}
    s.reset()
    assert (s.count, len(s.faces), s.torn("a")["torn"]) == (132, 200, 0.0)


def test_a_cut_across_a_sheet_makes_two():
    s = _sheets()
    x = s.made
    mine = s.v_sheet[s.edges[:, 0]] == 0
    s._change(cuts=np.flatnonzero(mine & (np.abs(x[s.edges]).max(1)[:, 0] < 1e-9)))
    assert s.torn("a") == {"parts": 2, "torn": pytest.approx(0.2)}


def _shot(speed: float, tear: float) -> Simulation:
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 1), size=(0.6, 0.6), rotation=(90, 0, 0), resolution=0.05,
                                     thickness=0.0015, tear=tear))
    s.rigid_boxes.append(RigidBox("slug", position=(0, -0.12, 1), half_extents=(0.06,) * 3, density=7800, velocity=(0, speed, 0)))
    return Simulation(s)


@pytest.mark.usefixtures("vulkan")
def test_a_fast_slug_rips_through_and_a_slow_one_dents():
    fast, slow = _shot(40.0, 1.0), _shot(5.0, 1.0)
    for sim in (fast, slow):
        sim.step(2)
    hole, dent = (sim.solvers["metal"].stats()["sheets"]["plate"] for sim in (fast, slow))
    out = fast.solvers["rigid"].body_transforms()[0, 1]
    assert out > 0.5  # it is through
    fast.step(1)
    left = (fast.solvers["rigid"].body_transforms()[0, 1] - out) * 24
    assert 20.0 < left < 39.0  # and slower for it
    assert hole["torn"] > 0.4 and hole["parts"] > 1  # about round the slug
    assert dent["torn"] == 0 and dent["parts"] == 1 and dent["max_fold"] > 0.02
    assert slow.solvers["rigid"].body_transforms()[0, 1] < 0.0


def test_a_sheet_that_cannot_tear_runs_as_it_did():
    v, f = plate_mesh(0.4, 0.2, 0.04)
    spec = [{"name": "a", "vertices": v, "faces": f, "thickness": 0.002, "material": sheet_material("sheet_steel"), "welds": [0, 1]}]
    a, b = (kind(spec, "cpu", -10.0, (0, 0, -9.81), iterations=4) for kind in (CrumpleSheets, TearingSheets))
    for _ in range(50):
        a.step(1e-4)
        b.step(1e-4)
    assert np.array_equal(a.positions(), b.positions()) and b.topology == 0
    sim = Simulation(_scene_without_tear())
    assert type(sim.solvers["metal"].core) is CrumpleSheets and sim.solvers["metal"].substeps == 192


def _scene_without_tear() -> Scene:
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", size=(0.3, 0.3)))
    return s


@pytest.mark.usefixtures("vulkan")
def test_a_torn_sheet_resumes_from_a_checkpoint():
    one = _shot(40.0, 1.0)
    one.step(1)
    assert one.solvers["metal"].core.topology > 0
    saved = checkpoint.snapshot(one)
    two = _shot(40.0, 1.0)
    two.step(1)  # (as resuming does: some buffers are made on the first frame)
    checkpoint.restore(two, *saved)
    one.step(1)
    two.step(1)
    a, b = (sim.solvers["metal"] for sim in (one, two))
    assert np.array_equal(a.positions("plate"), b.positions("plate")) and np.array_equal(a.triangles("plate"), b.triangles("plate"))
    checkpoint.restore(one, *saved)  # put back in the same run, as motion blur's look ahead does
    one.step(1)
    assert np.array_equal(a.positions("plate"), b.positions("plate")) and np.array_equal(a.triangles("plate"), b.triangles("plate"))


def test_the_drawn_sheet_is_closed_and_as_thick_as_it_is():
    v, f = plate_mesh(0.4, 0.2, 0.1)
    p, t = solid_sheet(v, f, 0.01)
    vol = np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
    assert vol == pytest.approx(0.4 * 0.2 * 0.01)


def test_bad_values_are_refused():
    for bad in ({"tear": -1.0}, {"tear_size": -0.1}):
        with pytest.raises(ValueError, match="tear"):
            check_sheet(MetalSheet("p", **bad))
