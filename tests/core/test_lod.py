# SPDX-License-Identifier: GPL-3.0-or-later
"""Level of detail for huge point and splat sets (core/lod.py) and its kernels (morton_codes, lod_cluster)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.core.lod import HAIR_KIND, PointLOD, SplatLOD, dequantize, quantize
from orrunfx_testing import check_speed

FOV = math.radians(50)


def cube(n=300_000, seed=0, size=100.0):
    return (np.random.default_rng(seed).random((n, 3)) * size).astype(np.float32)


@pytest.fixture(scope="module")
def lod():
    p = cube()
    r = np.random.default_rng(1).random(len(p)).astype(np.float32) * 0.01
    return p, r, PointLOD.build(p, r, chunk=16384)


def test_every_level_covers_every_point_and_holds_its_spheres(lod):
    p, r, L = lod
    P, R = p[L.order], r[L.order]
    for lv in L.levels:
        assert lv.count.sum() == len(p)
        assert lv.chunk_start[0] == 0 and lv.chunk_start[-1] == len(lv) and len(lv.chunk_start) == L.k + 1
        owner = np.repeat(np.arange(len(lv)), lv.count)
        reach = np.linalg.norm(P.astype(np.float64) - lv.P[owner], axis=1) + R
        assert (reach <= lv.R[owner].astype(np.float64) * (1 + 1e-6)).all(), "a point sticks out of its node"
    assert (np.diff(L.levels[-1].chunk_start) == 1).all()  # the top level is one node per chunk
    sizes = [len(lv) for lv in L.levels]
    # each level at least halves the nodes, except the last, which closes every chunk to one node
    assert all(b * 2 <= a for a, b in zip(sizes[:-2], sizes[1:-1]))


def test_nodes_are_compact(lod):
    p, _, L = lod
    spacing = 100.0 / len(p) ** (1 / 3)
    # an octree cell, not a run of points across the curve: a level-1 node is about the points' spacing
    assert np.median(L.levels[1].R) < 2 * spacing and L.levels[1].R.max() < 4 * spacing


@pytest.mark.skipif(not native.available(), reason="compiled core not installed")
def test_kernels_give_the_same_bits_as_their_twins():
    p = cube(200_000)
    p[11, 2] = np.nan
    assert np.array_equal(native.morton_codes(p, use_native=True), native.morton_codes(p, use_native=False))
    P = p[native.morton_order(p)]
    R = np.random.default_rng(2).random(len(P)).astype(np.float32)
    codes = native.morton_codes(P)
    first = np.concatenate([[0], np.flatnonzero(np.diff(codes >> np.uint64(12)) != 0) + 1])
    for a, b in zip(native.lod_cluster(P, R, first, True), native.lod_cluster(P, R, first, False), strict=True):
        assert np.array_equal(a, b, equal_nan=True)


def test_bad_input_is_refused():
    p = cube(100)
    with pytest.raises(ValueError):
        native.lod_cluster(p, np.zeros(100, np.float32), [1, 5])  # must start at 0
    with pytest.raises(ValueError):
        native.lod_cluster(p, np.zeros(100, np.float32), [0, 5, 5])  # must rise
    with pytest.raises(ValueError):
        native.lod_cluster(p, np.zeros(99, np.float32), [0])
    with pytest.raises(ValueError):
        PointLOD.build(np.zeros((0, 3), np.float32))


def test_far_views_take_coarse_levels_and_near_views_the_points(lod):
    _, _, L = lod
    far = L.select((50, 50, 50_000), FOV, 1080, max_error_px=2.0)
    near = L.select((50, 50, 101), FOV, 1080, max_error_px=1.0)
    assert far.count < 2000 < near.count
    assert near.level.min() == 0


def test_selection_keeps_the_error_bound(lod):
    _, _, L = lod
    eye = (50.0, 50.0, 180.0)
    s = L.select(eye, FOV, 1080, max_error_px=3.0)
    px = 1080 / (2 * math.tan(FOV / 2))
    dist = np.maximum(L.chunk_distance(eye), 1e-6)
    err = L.max_error[s.level, np.arange(L.k)] * px / dist
    assert (err <= 3.0 + 1e-9).all()
    # and it is the coarsest level that does: one level up would break the bound
    up = np.minimum(s.level + 1, len(L.levels) - 1)
    coarser = (L.max_error[up, np.arange(L.k)] * px / dist)[up != s.level]
    assert (coarser > 3.0).all()


def test_budget_raises_the_error_until_it_fits(lod):
    _, _, L = lod
    s = L.select((50, 50, 150), FOV, 1080, max_error_px=1.0, budget=20_000)
    assert s.count <= 20_000 and s.error_px > 1.0
    looser = L.select((50, 50, 150), FOV, 1080, max_error_px=s.error_px / 1.05)
    assert looser.count > 20_000  # a tighter bound would not fit: the bound found is (about) the smallest
    P, R = s.gather()
    assert len(P) == len(R) == s.count


def test_views_share_one_budget_and_skip_what_they_cannot_see(lod):
    _, _, L = lod
    hidden = np.zeros(L.k, bool)
    hidden[: L.k // 2] = True
    a, b = L.select_views([{"eye": (50, 50, 120), "fov_y": FOV, "height_px": 1080, "weight": 7},
                           {"eye": (50, 50, 120), "fov_y": FOV, "height_px": 1080, "weight": 3,
                            "visible": hidden}], budget=50_000)
    assert a.count <= 35_000 and b.count <= 15_000
    assert (b.level[L.k // 2:] == -1).all() and (b.level[: L.k // 2] >= 0).all()


def test_phase3_gate_lod_kernels_beat_numpy():
    if not native.available():
        pytest.skip("compiled core not installed")
    p = cube(2_000_000)
    P = p[native.morton_order(p)]
    R = np.full(len(P), 0.01, np.float32)
    first = np.concatenate([[0], np.flatnonzero(np.diff(native.morton_codes(P) >> np.uint64(9)) != 0) + 1])
    for name, call in (("morton_codes", lambda u: native.morton_codes(P, use_native=u)),
                       ("lod_cluster", lambda u: native.lod_cluster(P, R, first, use_native=u))):
        best = {}
        for u in (True, False):
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                call(u)
                ts.append(time.perf_counter() - t)
            best[u] = min(ts)
        check_speed(best[False] / best[True] >= 1.5,
                    f"{name}: compiled {best[True] * 1e3:.1f} ms vs numpy {best[False] * 1e3:.1f} ms (gate 1.5x)")


# -- phase 3b: coarse splats + 16-bit gather -------------------------------------------------------------


def _splats(n, seed=3):
    rng = np.random.default_rng(seed)
    p = (rng.random((n, 3)) * 4).astype(np.float32)
    s = (rng.random((n, 3)) * 0.02 + 0.004).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return (
        p,
        s,
        q,
        rng.random((n, 3)).astype(np.float32),
        rng.random(n).astype(np.float32),
        rng,
    )


def test_coarse_splat_keeps_colour_shape_and_coverage():
    p, s, q, c, a, _rng = _splats(20000)
    lod = SplatLOD(p, s, q, c, a, chunk=4096).surface
    top = lod.attrs[-1]
    assert np.all((top["opacity"] >= 0) & (top["opacity"] <= 1))
    # colour = weighted mean, so it stays inside the children's range
    assert top["color"].min() >= c.min() - 1e-5 and top["color"].max() <= c.max() + 1e-5
    rot = top["rot"]
    assert np.allclose(np.linalg.norm(rot, axis=1), 1, atol=1e-5)
    # moment matching: the coarse Gaussian covers the spread of its leaves (a 4 m box -> sigma near 4/sqrt(12))
    assert top["scale"].max() > 0.5


def test_moment_matching_two_splats_exact():
    # two identical round splats 2 apart along x: covariance = s^2 I + diag(1, 0, 0)
    p = np.array([[0, 0, 0], [2, 0, 0]], np.float32)
    s = np.full((2, 3), 0.1, np.float32)
    q = np.tile(np.array([1, 0, 0, 0], np.float32), (2, 1))
    lod = SplatLOD(
        p,
        s,
        q,
        np.array([[1, 0, 0], [0, 0, 1]], np.float32),
        np.array([0.5, 0.5], np.float32),
        chunk=8,
    ).surface
    top = lod.attrs[-1]
    assert len(top["opacity"]) == 1
    assert np.allclose(top["center"][0], [1, 0, 0], atol=1e-6)
    assert np.allclose(np.sort(top["scale"][0]), [0.1, 0.1, np.sqrt(1.01)], atol=1e-5)
    assert np.allclose(top["color"][0], [0.5, 0, 0.5], atol=1e-6)
    A_node = np.pi * 0.1 * np.sqrt(1.01)
    cov = 0.5 * np.pi * 0.01 / A_node
    assert np.isclose(top["opacity"][0], 1 - (1 - cov) ** 2, atol=1e-6)


def test_majority_material_and_shell():
    p = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], np.float32)
    s = np.full((3, 3), 0.05, np.float32)
    q = np.tile(np.array([1, 0, 0, 0], np.float32), (3, 1))
    a = np.array(
        [0.9, 0.2, 0.2], np.float32
    )  # one strong splat outweighs two faint ones
    lod = SplatLOD(
        p, s, q, np.ones((3, 3)), a, material=[7, 3, 3], shell=[1, 0, 0], chunk=8
    ).surface
    assert lod.attrs[-1]["material"][0] == 7 and lod.attrs[-1]["shell"][0] == 1


def test_hair_never_merges_with_surface():
    p, s, q, c, a, _rng = _splats(6000)
    kind = np.where(np.arange(6000) % 5 == 0, HAIR_KIND, 0)
    mat = np.where(kind == HAIR_KIND, 99, 1)
    lod = SplatLOD(p, s, q, c, a, material=mat, kind=kind, chunk=1024)
    assert len(lod.hair.lod.order) == 1200 and len(lod.surface.lod.order) == 4800
    for attrs in lod.surface.attrs:
        assert not (attrs["material"] == 99).any()
    for attrs in lod.hair.attrs:
        assert (attrs["material"] == 99).all()


def test_splat_gather_matches_selection():
    p, s, q, c, a, _rng = _splats(30000)
    lod = SplatLOD(p, s, q, c, a, chunk=4096).surface
    sel = lod.lod.select((2, 2, 30), math.radians(50), 1080, 1.0, budget=3000)
    g = lod.gather(sel)
    P, _R = sel.gather()
    assert len(g["center"]) == sel.count == len(P)
    assert all(len(v) == sel.count for v in g.values())


def test_quantize_roundtrip_within_one_step():
    p = _splats(30000)[0]
    L = PointLOD.build(p, np.full(len(p), 0.01, np.float32), 4096)
    sel = L.select((2, 2, 30), math.radians(50), 1080, 1.0, budget=5000)
    pk = quantize(sel)
    assert (
        pk["q"].dtype == np.uint16
        and pk["qr"].dtype == np.uint16
        and pk["lo"].dtype == np.float32
    )
    P, R = dequantize(pk)
    P0, R0 = sel.gather()
    step = (pk["hi"] - pk["lo"]).max() / 65535
    assert np.abs(P - P0).max() <= step and np.abs(R - R0).max() <= step * 1.01
