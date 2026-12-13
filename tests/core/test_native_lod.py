# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled LOD kernels (native/orrunfx-core/src/lodsel.rs) give their numpy twins' bits: per-camera select
with its chunk tree, mesh vertex clustering, the viewport's edge dedupe; plus the 10B-sized select timing."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core import meshstream, native
from orrunfx.core.geometry import Geometry
from orrunfx.core.lod import PointLOD

needs_native = pytest.mark.skipif(not native.available(), reason="orrunfx_core (compiled core) not installed")
FOV = math.radians(50)


def table(k, levels=22, seed=0):
    """Chunk tables shaped like a real LOD: errors grow with the level, nodes shrink, boxes in a grid."""
    g = np.random.default_rng(seed)
    side = math.ceil(k ** (1 / 3))
    c = np.stack(np.unravel_index(np.arange(k), (side, side, side)), 1).astype(np.float64) * 10.0
    lo, hi = c, c + 10.0
    err = np.cumsum(g.random((levels, k)) * 0.05, axis=0)
    err[0] = 0.0
    nodes = np.maximum(65536 >> np.minimum(np.arange(levels) * 1, 16), 1)[:, None].repeat(k, 1).astype(np.int64)
    return err, nodes, lo, hi


def both(*args, **kw):
    a = native.lod_select(*args, use_native=True, **kw)
    b = native.lod_select(*args, use_native=False, **kw)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    return a


@needs_native
@pytest.mark.parametrize("k", [1, 5, 33, 2000, 40_000])
def test_select_same_as_twin_on_tables(k):
    err, nodes, lo, hi = table(k, seed=k)
    g = np.random.default_rng(k)
    ppu = 1080 / (2 * math.tan(FOV / 2))
    for _ in range(6):
        eye = g.random(3) * 10.0 * k ** (1 / 3)
        for budget in (None, 1, 50_000, 10_000_000):
            vis = g.random(k) < 0.7 if g.random() < 0.5 else None
            both(err, nodes, lo, hi, eye, ppu, float(g.choice([0.5, 1.0, 4.0])), budget, vis)


@needs_native
def test_select_same_as_twin_on_a_real_lod():
    p = (np.random.default_rng(2).random((300_000, 3)) * 100).astype(np.float32)
    lod = PointLOD.build(p, 0.01, chunk=4096)
    lo, hi = lod.lo.astype(np.float64), lod.hi.astype(np.float64)
    for eye in [(50, 50, 400), (5, 5, 5), (50, 50, 50), (-300, 20, 10)]:
        for budget in (None, 20_000, 200_000):
            both(lod.max_error, lod.nodes, lo, hi, eye, 1000.0, 1.0, budget)


@needs_native
def test_select_at_ten_billion_scale_is_fast():
    """10B points = 152,588 chunks of 65,536 (meshes: 610,352 of 16,384). numpy took 0.37 s / 1.8 s a camera."""
    for k in (152_588, 610_352):
        err, nodes, lo, hi = table(k, seed=1)
        side = 10.0 * k ** (1 / 3)
        args = (err, nodes, lo, hi)
        native.lod_select(*args, (side / 2, side / 2, side / 2), 1000.0, 1.0, 200_000, use_native=True)
        t = time.perf_counter()
        for i in range(5):
            native.lod_select(*args, (side / 2 + i, side / 2, side / 3), 1000.0, 1.0, 200_000, use_native=True)
        per = (time.perf_counter() - t) / 5
        check_speed(per < 0.05, f"select on {k} chunks took {per * 1000:.1f} ms a camera (want a few ms)")


def wavy(r=300, c=300, size=100.0):
    u, v = np.meshgrid(np.linspace(0, size, c), np.linspace(0, size, r))
    P = np.stack([u.ravel(), v.ravel(), 3 * np.sin(u.ravel() * 0.3) * np.cos(v.ravel() * 0.2)], 1)
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    quads = np.stack([i, i + 1, i + c + 1, i + c], axis=-1).reshape(-1, 4)
    return Geometry.from_polys(P, quads)


@needs_native
@pytest.mark.parametrize("chunk", [512, 16384])
def test_mesh_levels_same_bits_as_twin(chunk, monkeypatch):
    geo = wavy(260, 310)
    tris = meshstream.Tris(geo.prim_start, geo.vertex_point, geo.prim_closed)
    C = np.asarray(tris[0:len(tris)], np.int64).reshape(-1, 3)
    P = np.asarray(geo.P, np.float32)
    box = (P.min(0).astype(np.float64), P.max(0).astype(np.float64))
    a = meshstream.bucket_levels(C, P, box, chunk)
    monkeypatch.setattr(meshstream.native, "available", lambda: False)
    b = meshstream.bucket_levels(C, P, box, chunk)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2])
    assert len(a[1]) == len(b[1]) > 2
    for (va, ca), (vb, cb) in zip(a[1], b[1], strict=True):
        assert np.array_equal(va, vb) and np.array_equal(ca, cb)


@needs_native
def test_unique_pairs_same_as_numpy():
    g = np.random.default_rng(4)
    for n, hi in ((0, 5), (1, 5), (100_000, 300), (300_000, 1 << 40)):
        a, b = g.integers(0, hi, n), g.integers(0, hi, n)
        x = native.unique_pairs(a, b, use_native=True)
        y = native.unique_pairs(a, b, use_native=False)
        assert x.dtype == y.dtype and np.array_equal(x, y)
