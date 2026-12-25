# SPDX-License-Identifier: GPL-3.0-or-later
"""Sheets that tear (destruction/tear.py; docs/plans/destruction-film.md T1-T3)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.simulation import Simulation
from orrunfx.destruction.crumple import CrumpleSheets, plate_mesh, sheet_material
from orrunfx.destruction.tear import TearingSheets
from orrunfx.render.broken import rounded, solid_sheet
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


def test_shaking_goes_and_flight_stays():
    s, rng = _sheets(), np.random.default_rng(3)
    x = s.x.numpy().astype(float)
    fly = np.array([1.0, 2.0, 3.0]) + np.cross([4.0, 0.0, 5.0], x - x[s.v_sheet == 0].mean(0))
    shake = rng.normal(size=x.shape)
    s.v.assign(fly.astype(np.float32))
    s.settle(0.1)
    assert s.v.numpy()[s.v_sheet == 0] == pytest.approx(fly[s.v_sheet == 0], abs=1e-4)
    s.v.assign((fly + shake).astype(np.float32))
    before = _kept(s)
    s.settle(0.1)
    assert _kept(s) == pytest.approx(before, abs=1e-3)  # momentum
    a = s.v.numpy()[s.v_sheet == 0]
    left = a - a.mean(0)
    assert np.abs(left - np.cross(np.linalg.lstsq(_turn(x[s.v_sheet == 0]), left.ravel(), rcond=None)[0],
                                  x[s.v_sheet == 0] - x[s.v_sheet == 0].mean(0))).max() < 0.05  # fmt: skip
    assert np.array_equal(s.v.numpy()[s.v_sheet == 1], (fly + shake).astype(np.float32)[s.v_sheet == 1])  # it cannot tear


def _turn(x: np.ndarray) -> np.ndarray:
    """The matrix that turns a spin into every corner's speed."""
    r = x - x.mean(0)
    return np.stack([np.cross(e, r).ravel() for e in np.eye(3)], 1)


def test_a_crack_runs_from_its_tip_and_does_not_start_beside_another():
    s = _sheets()
    x = s.made
    mine = s.v_sheet[s.edges[:, 0]] == 0
    on = mine & (np.abs(x[s.edges][:, :, 0]) < 1e-9).all(1) & (x[s.edges][:, :, 1].max(1) < 0.05)
    s._change(cuts=np.flatnonzero(on))  # from the rim to about halfway
    tip = np.flatnonzero((s.crack == 1) & (s.v_sheet == 0))
    assert len(tip) == 1 and (s.crack == 2).sum() >= 2
    pull = np.tile([1.0, 0.0, 0.0], (len(s.faces), 1))
    near = (s.faces == tip[0]).any(1)
    cut = s._to_cut(np.where(near, 0.7, 0.0), pull)  # too little to start one
    assert len(cut) == 1 and tip[0] in s.edges[cut[0]]
    beside = (s.f_sheet == 0) & (np.abs(s.made[s.faces][:, :, 0]).max(1) < 0.13)
    far = s._to_cut(np.where(beside & ~near, 1.2, 0.0), pull)  # enough, but the crack there is close by
    assert not len(far)


def test_a_sheet_put_back_can_tear_again():
    s = _sheets()
    home = s.x.numpy().copy()
    seen = []
    for _ in range(2):
        s.x.assign(home * np.float32([1.3, 1, 1]))  # pulled far past what it stands
        assert s.tear() and s.topology
        seen.append((s.faces.copy(), s.crack.copy()))
        s.reset()
        assert not s.topology and np.array_equal(s.x.numpy(), home)
    assert all(np.array_equal(a, b) for a, b in zip(*seen, strict=True))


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
    assert hole["torn"] > 0.4  # about round the slug
    assert dent["torn"] == 0 and dent["parts"] == 1 and dent["max_fold"] > 0.02
    assert slow.solvers["rigid"].body_transforms()[0, 1] < 0.0
    fast.step(5)
    core = fast.solvers["metal"].core
    part, v = core._parts()[0], core.velocities("plate")
    assert len(part) == len(v)
    assert np.sqrt((v[part == part[0]] ** 2).sum(1).mean()) < 0.1  # the plate stands still (the plug flies on)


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
