# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed mesh LOD (core/meshstream.py): level 0 is the mesh's triangles, coarser levels keep to their error."""

from __future__ import annotations

import json
import math
from itertools import pairwise

import numpy as np
import pytest

from orrunfx.core import meshstream, spill, stream
from orrunfx.core.geometry import Geometry

FOV = math.radians(50)


def wavy(r=300, c=300, size=100.0):
    u, v = np.meshgrid(np.linspace(0, size, c), np.linspace(0, size, r))
    P = np.stack([u.ravel(), v.ravel(), 3 * np.sin(u.ravel() * 0.3) * np.cos(v.ravel() * 0.2)], 1)
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    quads = np.stack([i, i + 1, i + c + 1, i + c], axis=-1).reshape(-1, 4)
    return Geometry.from_polys(P, quads)


def tri_set(T):
    """Triangles as a sorted set of rounded corner rows (order-free comparison)."""
    T = np.round(np.asarray(T, np.float64).reshape(-1, 9), 4)
    return np.unique(T, axis=0)


def finest(lod):
    return lod.select((0, 0, 0), FOV, 1080, max_error_px=1e-12)


@pytest.mark.parametrize("per_bucket", [None, 20_000])
def test_level_zero_is_every_triangle_once(tmp_path, per_bucket):
    """Reference: Geometry.triangles. However the triangles are bucketed, the finest level is exactly them."""
    g = wavy()
    tris, _ = g.triangles()
    lod = meshstream.build(g, chunk=4096, per_bucket=per_bucket, folder=tmp_path / "m")
    sel = finest(lod)
    assert (sel.level == 0).all() and sel.count == len(tris)
    got = meshstream.MeshLOD.gather(sel)
    np.testing.assert_array_equal(tri_set(got), tri_set(np.asarray(g.P, np.float32)[tris]))
    assert sorted(np.asarray(lod.order)) == list(range(len(tris)))  # each source triangle once
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert meta["format"] == "orrunfx.meshstream/1" and meta["n"] == len(tris)


def test_coarse_levels_shrink_and_keep_their_error(tmp_path):
    """Each kept level at least halves the triangles; every coarse corner lies within its chunk's error of the
    surface's corners (vertex clustering moves a corner to its cell's mean)."""
    g = wavy()
    lod = meshstream.build(g, chunk=4096, folder=tmp_path / "m")
    counts = lod.nodes.sum(axis=1)
    distinct = [c for i, c in enumerate(counts) if i == 0 or c != counts[i - 1]]
    assert all(b * 2 <= a for a, b in pairwise(distinct))
    assert counts[-1] == 0  # far enough away a chunk is nothing
    assert (np.diff(lod.max_error, axis=0) >= 0).all()
    P = np.asarray(g.P, np.float64)
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    for lev in (1, 2, 3):
        lv = lod.levels[lev]
        for c in range(0, lod.k, max(1, lod.k // 5)):
            a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
            if b == a:
                continue
            d, _ = tree.query(np.asarray(lv.T[a:b]).reshape(-1, 3))
            assert d.max() <= lod.max_error[lev, c] * 1.0001 + 1e-6


def test_select_by_distance_and_budget(tmp_path):
    g = wavy()
    lod = meshstream.build(g, chunk=4096, folder=tmp_path / "m")
    near = lod.select((50, 50, 5), FOV, 1080)
    far = lod.select((50, 50, 3000), FOV, 1080)
    assert far.count < near.count
    tight = lod.select((50, 50, 5), FOV, 1080, budget=5_000)
    assert tight.count <= 5_000 and tight.error_px > 1.0
    assert len(meshstream.MeshLOD.gather(tight)) == 3 * tight.count


def test_spilled_mixed_polygons_and_open_ones(tmp_path, monkeypatch):
    """Triangles, quads and a pentagon (fans), an open polyline (no faces); the points spilled to disk."""
    monkeypatch.setenv("ORRUNFX_SPILL", "force")
    monkeypatch.setenv("ORRUNFX_SPILL_MIN_MB", "0")
    P = np.random.default_rng(0).random((50, 3))
    g = Geometry.from_polys(P, [[0, 1, 2], [3, 4, 5, 6], [7, 8, 9, 10, 11], [12, 13]], closed=[True, True, True, False])
    tris, _ = g.triangles()
    t = meshstream.Tris(g.prim_start, g.vertex_point, g.prim_closed)
    assert len(t) == len(tris) == 1 + 2 + 3
    np.testing.assert_array_equal(np.sort(t[0:len(t)], axis=0), np.sort(tris, axis=0))
    np.testing.assert_array_equal(t[np.array([5, 0])], t[0:6][[5, 0]])
    Ps = spill.copy(np.asarray(g.P))
    lod = meshstream.build((Ps, g.prim_start, g.vertex_point, g.prim_closed), chunk=8, folder=tmp_path / "m")
    np.testing.assert_array_equal(tri_set(meshstream.MeshLOD.gather(finest(lod))),
                                  tri_set(np.asarray(P, np.float32)[tris]))
    with pytest.raises(ValueError):
        meshstream.build(Geometry.from_polys(P, [[0, 1]], closed=False), folder=tmp_path / "e")


def test_view_keeps_the_build_in_the_lod_cache():
    """A mesh built once comes back from the LOD cache for the same content (a restart: a new array)."""
    stream.forget()
    g = wavy(120, 120)
    v = meshstream.view(g)
    assert v.wait(60) and v.error is None and not v.from_cache
    assert meshstream.view(g) is v  # the same arrays: the same view
    stream.forget()
    g2 = Geometry.from_polys(np.array(g.P), np.asarray(g.vertex_point).reshape(-1, 4))
    v2 = meshstream.view(g2)
    assert v2.wait(60) and v2.error is None and v2.from_cache
    assert v2.lod.folder == v.lod.folder and v2.lod.nodes.sum() == v.lod.nodes.sum()
    stream.forget()


def test_frustum_leaves_out_what_the_camera_cannot_see(tmp_path):
    """Close to a big mesh with a tight budget, culling the chunks out of view lets the ones in view be finer."""
    from orrunfx.core.lod import frustum_visible

    lo = np.array([[-1, -1, 9], [-1, -1, -11], [50, -1, 9], [-1, -1, 0.5]], float)
    hi = lo + 2.0
    vis = frustum_visible(lo, hi, (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), math.radians(60), 1.5)
    assert vis.tolist() == [True, False, False, True]  # ahead, behind, far off to the side, around the eye
    g = wavy()
    lod = meshstream.build(g, chunk=1024, folder=tmp_path / "m")
    eye, f = np.array([50.0, 50.0, 8.0]), np.array([0.0, 0.6, -0.8])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    vis = frustum_visible(lod.lo, lod.hi, eye, f, r, u, FOV, 1.5)
    assert 0 < vis.sum() < lod.k
    all_ = lod.select(eye, FOV, 1080, budget=20_000)
    seen = lod.select(eye, FOV, 1080, budget=20_000, visible=vis)
    assert seen.error_px < all_.error_px and (seen.level[~vis] == -1).all()
