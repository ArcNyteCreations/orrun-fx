# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core (native/orrunfx-core) against its numpy twins: same bits, and faster.

Without the orrunfx_core wheel only the numpy twins are checked. The native-core CI job builds the wheel and
sets ORRUNFX_REQUIRE_NATIVE=1, so there a missing or broken build fails instead of skipping.
"""

import os
import time

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx_testing import check_speed

needs_native = pytest.mark.skipif(not native.available(), reason="orrunfx_core (compiled core) not installed")


def test_required_build_is_loaded():
    if os.environ.get("ORRUNFX_REQUIRE_NATIVE") == "1":
        assert native.available(), "ORRUNFX_REQUIRE_NATIVE=1 but orrunfx_core did not import"
        assert native.version()


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q @ np.diag(rng.uniform(0.2, 3.0, 3))


@pytest.mark.parametrize("n", [0, 1, 7, 50_000])
@pytest.mark.parametrize("masked", [False, True])
def test_transform_twin_matches_plain_maths(n, masked):
    rng = np.random.default_rng(n)
    p, m = rng.normal(size=(n, 3)), _rot(rng)
    piv, t = rng.normal(size=3), rng.normal(size=3)
    mask = rng.random(n) < 0.5 if masked else None
    out = native.transform_points(p, m, piv, t, mask, use_native=False)
    want = (p - piv) @ m.T + piv + t
    if mask is not None:
        want = np.where(mask[:, None], want, p)
    np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12)
    assert out is not p and out.shape == (n, 3)


@needs_native
@pytest.mark.parametrize("n", [0, 1, 7, 50_000])
@pytest.mark.parametrize("masked", [False, True])
def test_transform_native_gives_the_same_bits(n, masked):
    rng = np.random.default_rng(100 + n)
    p, m = rng.normal(size=(n, 3)) * 50, _rot(rng)
    piv, t = rng.normal(size=3), rng.normal(size=3)
    mask = rng.random(n) < 0.3 if masked else None
    a = native.transform_points(p, m, piv, t, mask, use_native=True)
    b = native.transform_points(p, m, piv, t, mask, use_native=False)
    assert np.array_equal(a, b)


@needs_native
def test_transform_native_reads_strided_and_float32_input():
    rng = np.random.default_rng(3)
    big = rng.normal(size=(1000, 6))
    p = big[:, ::2]  # not contiguous
    a = native.transform_points(p.astype(np.float32), np.eye(3), translate=(1, 2, 3), use_native=True)
    b = native.transform_points(p.astype(np.float32), np.eye(3), translate=(1, 2, 3), use_native=False)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        native.transform_points(p, np.eye(3), mask=np.ones(5, bool))


@pytest.mark.parametrize("use", [False, pytest.param(True, marks=needs_native)])
def test_out_of_range(use):
    v = np.arange(100, dtype=np.int64)
    assert not native.any_out_of_range(v, 100, use_native=use)
    assert native.any_out_of_range(v, 99, use_native=use)
    assert native.any_out_of_range(np.array([3, -1]), 10, use_native=use)
    assert not native.any_out_of_range(np.zeros(0, np.int64), 0, use_native=use)


@pytest.mark.parametrize("op", ["sum", "min", "max"])
@pytest.mark.parametrize("k", [None, 1, 3])
def test_segment_reduce_twins(op, k):
    rng = np.random.default_rng(7)
    n_out, m = 1000, 5000
    owner = rng.integers(0, n_out - 10, m)  # the last 10 owners get nothing
    vals = rng.normal(size=(m,) if k is None else (m, k))
    ref = np.full((n_out,) + vals.shape[1:], {"sum": 0.0, "min": np.inf, "max": -np.inf}[op])
    {"sum": np.add, "min": np.minimum, "max": np.maximum}[op].at(ref, owner, vals)
    twin = native.segment_reduce(vals, owner, n_out, op, use_native=False)
    assert twin.shape == ref.shape and np.array_equal(twin, ref)
    if native.available():
        assert np.array_equal(native.segment_reduce(vals, owner, n_out, op, use_native=True), ref)


@pytest.mark.parametrize("use", [False, pytest.param(True, marks=needs_native)])
def test_segment_first(use):
    owner = np.array([2, 0, 2, 0, 1, 2], dtype=np.int64)
    assert native.segment_first(owner, 4, use_native=use).tolist() == [1, 4, 0, -1]
    with pytest.raises(ValueError):
        native.segment_first(np.array([5]), 4, use_native=use)
    with pytest.raises(ValueError):
        native.segment_reduce(np.ones(2), np.array([0, 9]), 4, "sum", use_native=use)


def test_bad_primitive_names_the_same_point_as_before():
    g = Geometry.from_points(np.zeros((4, 3)))
    with pytest.raises(GeometryError, match="point 7, but there are 4 points"):
        g.add_prims([[0, 1, 2], [1, 2, 7, 3]])
    with pytest.raises(GeometryError, match="point -1"):
        g.add_prims(np.array([[0, 1, 2], [0, -1, 2]]))
    g.add_prims(np.array([[0, 1, 2], [1, 2, 3]]))
    assert g.count("prim") == 2 and g.vertex_point.tolist() == [0, 1, 2, 1, 2, 3]


def _best(fn, k=5):
    ts = []
    for _ in range(k):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


@needs_native
@pytest.mark.serial
def test_phase1_gate_native_beats_numpy():
    """Phase 1 gate (docs/NATIVE_CORE.md): each kernel at least 1.5x the numpy twin on 1M elements."""
    rng = np.random.default_rng(0)
    n = 1_000_000
    p, m = rng.normal(size=(n, 3)), _rot(rng)
    owner = np.repeat(np.arange(n), 4)  # vertices -> points of a quad mesh: near-sorted owners
    vals = rng.normal(size=(4 * n, 3))
    verts = rng.integers(0, n, 4 * n)
    cases = {
        "transform": lambda use: native.transform_points(p, m, (1, 2, 3), (0, 0, 1), use_native=use),
        "out of range": lambda use: native.any_out_of_range(verts, n, use_native=use),
        "first": lambda use: native.segment_first(owner, n, use_native=use),
        "sum": lambda use: native.segment_reduce(vals, owner, n, "sum", use_native=use),
        "min": lambda use: native.segment_reduce(vals, rng.permutation(owner), n, "min", use_native=use),
    }
    for name, fn in cases.items():
        fast, slow = _best(lambda: fn(True)), _best(lambda: fn(False))
        check_speed(slow / fast >= 1.5, f"{name}: compiled {fast * 1e3:.1f} ms vs numpy {slow * 1e3:.1f} ms "
                                        f"({slow / fast:.2f}x, gate 1.5x)")


@pytest.mark.serial
def test_phase0_gate_big_node_chain():
    """Phase 0 gate (docs/NATIVE_CORE.md): 20 Transform / Randomize nodes on a 500 x 500 grid. On a 4-core
    machine it took 1.09 s before phase 0 (masked re-indexing in every Transform) and 0.41-0.46 s after."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.create_node("grid", "g0", {"rows": 500, "columns": 500})
    prev = "g0"
    for i in range(20):
        kind = ("transform_geometry", "attribute_randomize")[i % 2]
        e.create_node(kind, f"n{i}", {"translate": (0.001, 0, 0)} if i % 2 == 0 else {"seed": i})
        e.connect(prev, "geometry", f"n{i}", "geometry")
        prev = f"n{i}"
    t = time.perf_counter()
    g = e.geometry(prev, frame=1.0)
    seconds = time.perf_counter() - t
    assert g.count("point") == 250_000
    assert np.allclose(g.P[:, 0].mean(), 0.01)  # ten 1 mm moves
    check_speed(seconds < 0.7, f"20-node chain on 250k points took {seconds:.2f} s (gate 0.7 s)")


@needs_native
@pytest.mark.parametrize("masked", [False, True])
def test_unit_rows_same_bits(masked):
    rng = np.random.default_rng(5)
    a = rng.normal(size=(50_000, 3)) * rng.lognormal(0, 4, (50_000, 1))
    a[::9] = 0.0  # zero rows stay zero
    m = rng.random(len(a)) < 0.5 if masked else None
    fast, slow = native.unit_rows(a.copy(), m, use_native=True), native.unit_rows(a.copy(), m, use_native=False)
    assert np.array_equal(fast, slow)
    with pytest.raises(ValueError, match="writable contiguous"):
        native.unit_rows(a[:, :2].copy())


@pytest.mark.serial
def test_copy_on_write_gate_big_node_chain():
    """Phase 2 gate (docs/NATIVE_CORE.md): with copy-on-write geometry the 20-node chain copies only what a
    node changes. 1M points: 9.25 s before phase 0, 1.6 s after, 0.47 s with copy-on-write (4-core container)."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.create_node("grid", "g0", {"rows": 500, "columns": 500})
    prev = "g0"
    for i in range(20):
        kind = ("transform_geometry", "attribute_randomize")[i % 2]
        e.create_node(kind, f"n{i}", {"translate": (0.001, 0, 0)} if i % 2 == 0 else {"seed": i})
        e.connect(prev, "geometry", f"n{i}", "geometry")
        prev = f"n{i}"
    t = time.perf_counter()
    g = e.geometry(prev, frame=1.0)
    seconds = time.perf_counter() - t
    up = e.geometry("n17", frame=1.0)  # upstream results in the cook cache are untouched by later nodes
    assert np.allclose(up.P[:, 0].mean(), 0.009) and np.allclose(g.P[:, 0].mean(), 0.01)
    check_speed(seconds < 0.3, f"20-node chain on 250k points took {seconds:.2f} s (gate 0.3 s)")


# -- parallel concatenation (Geometry.merge) ----------------------------------------------------------
@pytest.mark.parametrize("use", [False, pytest.param(True, marks=needs_native)])
@pytest.mark.parametrize("dtype,cols", [(np.float64, 3), (np.int64, 1), (np.bool_, 1), (np.float64, 4)])
def test_concat_same_bytes_as_numpy(use, dtype, cols, monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)  # the compiled path at any size
    rng = np.random.default_rng(1)
    sizes = [300_000, 0, 7, 123_457]  # big enough for the compiled path; an empty part; odd block tails
    parts = [(rng.random((n, cols)) * 1e6).astype(dtype) for n in sizes]
    if cols == 1:
        parts = [p.ravel() for p in parts]
    parts[0] = parts[0][::-1]  # not contiguous: copied first
    got = native.concat(parts, use_native=use)
    want = np.concatenate(parts)
    assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("use", [False, pytest.param(True, marks=needs_native)])
def test_concat_offset_matches_numpy(use, monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)
    rng = np.random.default_rng(2)
    parts = [rng.integers(0, 1000, n) for n in (200_000, 0, 99_999)]
    offs = [0, 5, 2**40]
    got = native.concat_offset(parts, offs, use_native=use)
    assert np.array_equal(got, np.concatenate([p + o for p, o in zip(parts, offs)])) and got.dtype == np.int64


def test_merge_gives_the_same_geometry_both_ways(monkeypatch):
    rng = np.random.default_rng(3)
    geos = []
    for n in (60_000, 50_000):
        g = Geometry.from_polys(rng.random((n, 3)), [[i, i + 1, i + 2] for i in range(0, n - 2, 3)])
        g.set_attrib("point", "v", rng.random((n, 3)))
        g.set_group("prim", "some", rng.random(g.count("prim")) < 0.5)
        geos.append(g)
    geos[1].set_attrib("point", "id", np.arange(50_000), type="int")
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)
    a = Geometry.merge(geos)
    monkeypatch.setattr(native, "available", lambda: False)
    b = Geometry.merge(geos)
    for t in ("vertex_point", "prim_start", "prim_closed"):
        assert np.array_equal(getattr(a, t), getattr(b, t))
    for k in ("P", "v", "id"):
        assert np.array_equal(a.read("point", k), b.read("point", k))
    assert np.array_equal(a._read_group("prim", "some"), b._read_group("prim", "some"))
