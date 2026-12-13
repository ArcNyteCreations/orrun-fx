# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed LOD (core/stream.py): built out of core from spilled points, read without reading it whole."""

from __future__ import annotations

import json
import math
import os
from itertools import pairwise

import numpy as np
import pytest

from orrunfx.core import spill, stream
from orrunfx.core.lod import PointLOD

FOV = math.radians(50)


def cube(n, seed=0, size=100.0):
    return (np.random.default_rng(seed).random((n, 3)) * size).astype(np.float32)


def views():
    return [{"eye": (50, 50, 400), "fov_y": FOV, "height_px": 1080}, {"eye": (5, 5, 5), "fov_y": FOV, "height_px": 720},
            {"eye": (50, 50, 150), "fov_y": FOV, "height_px": 1080, "max_error_px": 4.0, "budget": 20_000}]


def test_one_bucket_is_the_same_as_pointlod_build(tmp_path):
    """Reference: a set that fits one bucket gives PointLOD.build's nodes, so every selection draws the same."""
    p = cube(200_000)
    r = np.random.default_rng(1).random(len(p)).astype(np.float32) * 0.01
    ref = PointLOD.build(p, r, chunk=16384)
    got = stream.build(p, r, chunk=16384, folder=tmp_path / "s")
    assert np.array_equal(np.asarray(got.order), ref.order)
    np.testing.assert_array_equal(got.lo, ref.lo)
    for v in views():
        a, b = ref.select(**v), got.select(**v)
        assert a.error_px == b.error_px and a.count == b.count
        for x, y in zip(a.gather(), b.gather(), strict=True):
            np.testing.assert_array_equal(x, y)


def test_many_buckets_cover_every_point_and_hold_their_spheres(tmp_path):
    p = cube(300_000, seed=3)
    r = np.full(len(p), 0.02, np.float32)
    L = stream.build(p, r, chunk=4096, folder=tmp_path / "s", per_bucket=40_000)
    order = np.asarray(L.order)
    assert np.array_equal(np.sort(order), np.arange(len(p)))  # a permutation
    P, R = p[order].astype(np.float64), r[order]
    assert len(L.levels) == stream.LEVELS
    for lv in L.levels:
        assert int(np.asarray(lv.count).sum()) == len(p)
        assert lv.chunk_start[-1] == len(lv)
        owner = np.repeat(np.arange(len(lv)), np.asarray(lv.count))
        reach = np.linalg.norm(P - np.asarray(lv.P)[owner], axis=1) + R
        assert (reach <= np.asarray(lv.R)[owner] * (1 + 1e-6)).all(), "a point sticks out of its node"
    assert (np.diff(L.levels[-1].chunk_start) == 1).all()  # the top is one node per chunk
    # buckets keep chunks as compact as one global Z-order sort does
    ref = PointLOD.build(p, r, chunk=4096)
    vol = [float(np.median(np.prod(x.hi - x.lo, axis=1))) for x in (L, ref)]
    assert vol[0] <= 1.5 * vol[1], vol
    # the budget holds, and a near view draws more of what is near
    sel = L.select(eye=(1, 1, 1), fov_y=FOV, height_px=1080, budget=30_000)
    assert sel.count <= 30_000
    pts, _ = sel.gather()
    assert len(pts) == sel.count


def test_spilled_source_and_scratch_folder_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_SPILL", "force")
    monkeypatch.setenv("ORRUNFX_SPILL_MIN_MB", "1")
    monkeypatch.setenv("ORRUNFX_SPILL_DIR", str(tmp_path / "spill"))
    src = cube(600_000, seed=5).astype(np.float64)
    p = spill.copy(src)
    assert spill.is_spilled(p)
    L = stream.build(p, chunk=8192, per_bucket=100_000)
    folder = L.folder
    assert folder.is_dir() and folder.parent == tmp_path / "spill" / "lod"
    ref = stream.build(src, chunk=8192, folder=tmp_path / "ref", per_bucket=100_000)
    a, b = L.select(**views()[0]).gather(), ref.select(**views()[0]).gather()
    np.testing.assert_array_equal(a[0], b[0])
    assert isinstance(L.levels[0].P, np.memmap)  # levels stay on disk
    del L, a
    import gc

    gc.collect()
    if os.name == "posix":
        assert not folder.exists()


def test_folder_reopens_and_is_numpy_only(tmp_path):
    p = cube(50_000, seed=7)
    L = stream.build(p, chunk=1024, folder=tmp_path / "s", per_bucket=10_000)
    meta = json.loads((tmp_path / "s" / "meta.json").read_text())
    assert meta["format"] == stream.FORMAT and meta["n"] == len(p) and meta["chunks"] == L.k
    M = stream.open_lod(tmp_path / "s")
    for v in views():
        np.testing.assert_array_equal(L.select(**v).gather()[0], M.select(**v).gather()[0])
    stream.save(M, tmp_path / "copy")
    assert stream.open_lod(tmp_path / "copy").k == L.k
    # a raw level file is plain little-endian float32 xyz
    raw = np.fromfile(tmp_path / "s" / "L0.P.f32", "<f4").reshape(-1, 3)
    np.testing.assert_array_equal(raw, p[np.asarray(L.order)])


def test_unfinished_folder_is_refused(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(FileNotFoundError):
        stream.open_lod(tmp_path / "s")


def test_nan_points_and_cancel(tmp_path):
    p = cube(20_000, seed=9)
    p[::97] = np.nan
    L = stream.build(p, chunk=1024, folder=tmp_path / "s", per_bucket=5_000)
    assert np.array_equal(np.sort(np.asarray(L.order)), np.arange(len(p)))
    import threading

    ev = threading.Event()
    ev.set()
    with pytest.raises(stream.Cancelled):
        stream.build(p, chunk=1024, per_bucket=5_000, cancel=ev)


def test_view_builds_once_per_array_in_the_background():
    stream.forget()
    p = cube(30_000, seed=11)
    v = stream.view(p)
    assert stream.view(p) is v and stream.view(p[:]) is v  # a view of the same buffer: same build
    assert v.wait(60) and v.ready and v.error is None and v.progress == 1.0
    assert stream.view(p.copy()) is not v
    stream.forget()


def test_sweep_removes_dead_process_folders(tmp_path):
    root = tmp_path / "lod"
    (root / "lod-999999999-x").mkdir(parents=True)
    (root / f"lod-{os.getpid()}-y").mkdir()
    gone = stream.sweep(root)
    if os.name == "posix":
        assert gone == 1 and not (root / "lod-999999999-x").exists()
    assert (root / f"lod-{os.getpid()}-y").exists()


def test_a_crowded_cell_is_split_so_buckets_stay_small(tmp_path):
    """Most points in a tiny region plus one stray far away: the bounds are huge, so they all share one top-level
    cell. The bucket is grouped again in its own bounds, keeping every bucket near per_bucket (peak RAM)."""
    p = cube(100_000, seed=13, size=1.0)
    p[0] = (1e6, 1e6, 1e6)
    idx, starts, _ = stream.group(p, 10_000)
    assert np.array_equal(np.sort(np.asarray(idx)), np.arange(len(p)))
    assert np.diff(starts).max() <= 20_000
    for a, b in pairwise(starts):  # rising inside each bucket: the source is read in order
        assert (np.diff(np.asarray(idx[a:b])) > 0).all()
    # compact: the regrouped buckets are small boxes, not slices of the whole cluster
    vols = [np.prod(np.ptp(p[np.asarray(idx[a:b])], axis=0)) for a, b in pairwise(starts)
            if b - a > 1 and 0 not in idx[a:b]]
    assert np.median(vols) < 0.5  # index slices of the cluster would be ~1.0
    # identical points can't split by space: cut by index instead
    same = np.zeros((50_000, 3), np.float32)
    idx, starts, _ = stream.group(same, 10_000)
    assert np.diff(starts).max() <= 10_000 and np.array_equal(np.asarray(idx), np.arange(len(same)))
    L = stream.build(p, chunk=4096, folder=tmp_path / "s", per_bucket=10_000)
    assert int(np.asarray(L.levels[1].count).sum()) == len(p)


def test_keep_only_cancels_builds_no_longer_shown(monkeypatch):
    stream.forget()
    gate = __import__("threading").Event()
    real = stream.build

    def slow(*a, **k):
        gate.wait(30)
        return real(*a, **k)

    monkeypatch.setattr(stream, "build", slow)
    a, b = cube(5_000, seed=1), cube(5_000, seed=2)
    va, vb = stream.view(a), stream.view(b)  # vb queues behind va (one build at a time)
    assert stream.keep_only([va]) == 1
    gate.set()
    assert vb.wait(30) and isinstance(vb.error, stream.Cancelled)
    assert va.wait(60) and va.ready
    assert stream.view(b) is not vb  # asked again: a fresh build
    stream.forget()
