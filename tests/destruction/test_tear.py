# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal sheets that tear (solid/tear.py on solvers/metal_shell.py). The cutting itself: tests/solid/test_cloth_tear.py."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.simulation import Simulation
from orrunfx.destruction.sheets import plate_mesh
from orrunfx.render.broken import rounded, solid_sheet
from orrunfx.scene.scene import MetalSheet, RigidBox, Scene
from orrunfx.solvers.metal_shell import check_sheet, rip_share


def test_wide_triangles_rip_sooner():
    """Germanischer Lloyd's rupture strain for shells, 0.056 + 0.54 thickness / side: 8.8 % at 25 mm triangles in 1.5 mm steel."""
    assert 0.25 * rip_share(0.0015, 0.025) == pytest.approx(0.0884)
    assert rip_share(0.0015, 0.0125) > rip_share(0.0015, 0.025)
    assert rip_share(0.01, 0.01) == 1.0


def _shot(speed: float, tear: float) -> Simulation:
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 1), size=(0.4, 0.4), rotation=(90, 0, 0), resolution=0.05,
                                     thickness=0.0015, tear=tear, tear_size=0.02))
    s.rigid_boxes.append(RigidBox("slug", position=(0, -0.12, 1), half_extents=(0.06,) * 3, density=7800, velocity=(0, speed, 0)))
    return Simulation(s)


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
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
    assert hole["torn"] > 0.4  # about round the slug
    assert dent["torn"] == 0 and dent["parts"] == 1 and dent["max_fold"] > 0.02
    assert slow.solvers["rigid"].body_transforms()[0, 1] < 0.0
    fast.step(5)
    metal = fast.solvers["metal"]
    tris, v = metal.triangles("plate"), metal.velocities("plate")
    part = metal._parts(tris)
    welded = np.unique(tris[part == part[0]])  # corner to corner with the plate's first triangle
    assert np.median(np.linalg.norm(v[welded], axis=1)) < 0.1  # the plate stands still, though its flaps still swing


@pytest.mark.usefixtures("vulkan")
def test_a_sheet_that_cannot_tear_stays_whole():
    sim = _shot(40.0, 0.0)
    sim.step(1)
    metal = sim.solvers["metal"]
    assert metal.tears is None and metal.topology == 0
    assert np.array_equal(metal.triangles("plate"), metal.made_triangles("plate"))


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_a_torn_sheet_resumes_from_a_checkpoint():
    one = _shot(40.0, 1.0)
    one.step(1)
    assert one.solvers["metal"].topology > 0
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


def test_a_bent_sheet_is_drawn_round_and_whole():
    v, f = plate_mesh(0.4, 0.2, 0.05)
    bent = np.stack([0.2 * np.sin(v[:, 0] / 0.2), v[:, 1], 0.2 * np.cos(v[:, 0] / 0.2)], 1)
    finer, t = rounded(f, len(v))
    assert np.asarray(finer.sum(1)).ravel() == pytest.approx(1.0) and len(t) == 16 * len(f)

    def fold(p, t):  # the sharpest angle between neighbours
        n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        side = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1) @ [len(p), 1]
        order = np.argsort(side, kind="stable")
        k = np.flatnonzero(np.diff(side[order]) == 0)
        return np.arccos(np.clip((n[order[k] % len(t)] * n[order[k + 1] % len(t)]).sum(1), -1, 1)).max(), len(np.unique(side)) - len(k)

    before, after = fold(bent, f), fold(finer @ bent, t)
    assert after[0] < 0.45 * before[0] and after[1] == 4 * before[1]  # rounder, and its rim is still its only rim
    flat = finer @ v
    assert np.abs(flat[:, 2]).max() == 0 and np.abs(flat).max(0) == pytest.approx(np.abs(v).max(0), rel=0.03)


def test_bad_values_are_refused():
    for bad in ({"tear": -1.0}, {"tear_size": -0.1}):
        with pytest.raises(ValueError, match="tear"):
            check_sheet(MetalSheet("p", **bad))
