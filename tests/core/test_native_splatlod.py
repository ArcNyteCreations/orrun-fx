# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled splat levels (native/orrunfx-core/src/splatlod.rs) against the numpy twin ``lod.splat_levels``:
same centres, albedo, opacity and Gaussians within rounding (axes up to sign), same majority material/shell,
including levels that are not unions of finer nodes (leaf fallback), ties, wide value ranges and degenerate
shapes; plus the speed against the twin."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core import native
from orrunfx.core.lod import (
    PointLOD,
    _matrix_from_quat,
    native_splat_levels,
    splat_levels,
    splat_radius,
)

needs_native = pytest.mark.skipif(not native.has("splat_levels"), reason="compiled core with splat_levels not installed")


def splats(n, seed=0, mat_range=5, flat=False):
    g = np.random.default_rng(seed)
    p = (g.random((n, 3)) * 10).astype(np.float32)
    s = (g.random((n, 3)) * 0.02 + 1e-4).astype(np.float32)
    if flat:
        s[:, 2] = 1e-6
    a = {
        "scale": s,
        "rot": g.normal(size=(n, 4)).astype(np.float32),
        "color": g.random((n, 3)).astype(np.float16),
        "opacity": g.random(n).astype(np.float32),
        "material": g.integers(0, mat_range, n).astype(np.int32),
        "shell": g.integers(0, 3, n).astype(np.uint8),
    }
    return p, a


def cov(d):
    R = _matrix_from_quat(d["rot"].astype(np.float64))
    s = d["scale"].astype(np.float64)
    return np.einsum("nij,nj,nkj->nik", R, s * s, R)


def same(A, B):
    """The documented tolerance (docs/NATIVE_CORE.md "Splat levels")."""
    assert len(A) == len(B)
    for a, b in zip(A, B):
        assert set(a) == set(b)
        for k in ("center", "color"):
            np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=1e-6, err_msg=k)
        np.testing.assert_allclose(a["opacity"], b["opacity"], rtol=0, atol=1e-6)
        big = np.maximum(b["scale"].astype(np.float64).max(axis=1), 1e-12)
        np.testing.assert_allclose(np.sort(a["scale"], 1) / big[:, None], np.sort(b["scale"], 1) / big[:, None],
                                   rtol=0, atol=1e-5)
        err = np.abs(cov(a) - cov(b)).max(axis=(1, 2)) / big**2
        assert err.max(initial=0) < 1e-5  # same Gaussian, whatever the axis signs
        assert np.array_equal(a["material"], b["material"]) and np.array_equal(a["shell"], b["shell"])
        assert a["material"].dtype == b["material"].dtype == np.int32


def both(lod, p, at):
    return splat_levels(lod, p, at, use_native=True), splat_levels(lod, p, at, use_native=False)


@needs_native
@pytest.mark.parametrize("n,chunk,flat", [(1, 4096, False), (40, 4096, False), (60_000, 4096, False),
                                          (60_000, 65536, True)])
def test_same_as_twin(n, chunk, flat):
    p, at = splats(n, seed=n, flat=flat)
    lod = PointLOD.build(p, splat_radius(at["scale"]), chunk)
    same(*both(lod, p, at))


@needs_native
def test_degenerate_shapes_ties_and_wide_values():
    p, at = splats(20_000, seed=3, mat_range=2)
    p[:5000] = p[0]  # many splats on one spot
    at["scale"][5000:9000] = 0.01  # round splats: repeated eigenvalues, any axes
    at["opacity"][9000:12000] = 0.0  # transparent ones still get a shape
    at["scale"][12000:14000] = 0.0  # zero-sized
    at["material"][14000:] = np.arange(6000) * 100_003 - 10**9  # a range too wide for a table: sorted path
    lod = PointLOD.build(p, splat_radius(at["scale"]), 1024)
    same(*both(lod, p, at))
    # an exact tie (two values, equal weight) goes to the smaller one, as in the twin
    q = np.zeros((4, 3), np.float32)
    t = {"scale": np.full((4, 3), 0.1, np.float32), "rot": np.tile(np.float32([1, 0, 0, 0]), (4, 1)),
         "color": np.ones((4, 3), np.float16), "opacity": np.full(4, 0.5, np.float32),
         "material": np.int32([7, 3, 7, 3]), "shell": np.uint8([1, 0, 0, 1])}
    lod = PointLOD.build(q, splat_radius(t["scale"]), 4096)
    a, b = both(lod, q, t)
    same(a, b)
    assert a[-1]["material"][0] == 3 and a[-1]["shell"][0] == 0


class _Lv:
    def __init__(self, first, m, n):
        self.first, self.R = first, np.zeros(m, np.float32)
        self.count = None if first is None else np.diff(np.append(first, n))

    def __len__(self):
        return len(self.R)


class _Lod:
    def __init__(self, order, firsts, n):
        self.order = order
        self.levels = [_Lv(None, n, n)] + [_Lv(np.asarray(f, np.int64), len(f), n) for f in firsts]


@needs_native
def test_levels_that_are_not_unions_read_the_leaves():
    p, at = splats(1000, seed=9)
    order = np.random.default_rng(1).permutation(1000)
    firsts = [np.arange(0, 1000, 10), np.arange(0, 1000, 15), [0, 333, 500], [0]]  # 15 cuts through 10s
    lod = _Lod(order, firsts, 1000)
    same(*both(lod, p, at))


@pytest.mark.parametrize("change", ["float64", "rgba", "grey"])
def test_other_inputs_take_the_twin(monkeypatch, change):
    p, at = splats(3000, seed=2)
    if change == "float64":
        at["scale"] = at["scale"].astype(np.float64)
    elif change == "rgba":
        at["color"] = np.concatenate([at["color"], at["color"][:, :1]], 1)
    else:
        at["color"] = at["color"][:, 0]
    lod = PointLOD.build(p, splat_radius(at["scale"]), 4096)
    called = []
    monkeypatch.setattr(native, "splat_levels", lambda *a, **k: called.append(1))
    assert not native_splat_levels(p, at)
    assert len(splat_levels(lod, p, at)) == len(lod.levels)
    assert not called


@needs_native
def test_nan_stays_nan_as_in_twin():
    p, at = splats(5000, seed=5)
    at["opacity"][17] = np.nan  # a part without opacity (SplatStore fills NaN)
    lod = PointLOD.build(p, splat_radius(at["scale"]), 4096)
    a, b = both(lod, p, at)
    for x, y in zip(a, b):
        assert np.array_equal(np.isnan(x["opacity"]), np.isnan(y["opacity"]))
        ok = ~np.isnan(y["opacity"])
        np.testing.assert_allclose(x["opacity"][ok], y["opacity"][ok], rtol=0, atol=1e-6)


@needs_native
def test_faster_than_twin():
    p, at = splats(400_000, seed=4)
    lod = PointLOD.build(p, splat_radius(at["scale"]))
    splat_levels(lod, p, at, use_native=True)
    t = time.perf_counter()
    splat_levels(lod, p, at, use_native=True)
    fast = time.perf_counter() - t
    t = time.perf_counter()
    splat_levels(lod, p, at, use_native=False)
    slow = time.perf_counter() - t
    check_speed(fast * 5 < slow, f"compiled splat levels {fast:.2f} s vs numpy {slow:.2f} s (want 5x)")
