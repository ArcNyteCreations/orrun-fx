# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core's basic kernels (native/orrunfx-core) against plain maths, and the node chain's speed.
Every kernel's saved answers: test_native_reference.py."""

import time

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx_testing import check_speed

def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q @ np.diag(rng.uniform(0.2, 3.0, 3))


@pytest.mark.parametrize("n", [0, 1, 7, 50_000])
@pytest.mark.parametrize("masked", [False, True])
def test_transform_matches_plain_maths(n, masked):
    rng = np.random.default_rng(n)
    p, m = rng.normal(size=(n, 3)), _rot(rng)
    piv, t = rng.normal(size=3), rng.normal(size=3)
    mask = rng.random(n) < 0.5 if masked else None
    out = native.transform_points(p, m, piv, t, mask)
    want = (p - piv) @ m.T + piv + t
    if mask is not None:
        want = np.where(mask[:, None], want, p)
    np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12)
    assert out is not p and out.shape == (n, 3)


def test_transform_reads_strided_and_float32_input():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(1000, 6))[:, ::2]  # not contiguous
    assert np.array_equal(native.transform_points(p, np.eye(3), translate=(1, 2, 3)), p + (1, 2, 3))
    f = p.astype(np.float32)
    assert np.array_equal(native.transform_points(f, np.eye(3), translate=(1, 2, 3)), f.astype(np.float64) + (1, 2, 3))
    with pytest.raises(ValueError):
        native.transform_points(p, np.eye(3), mask=np.ones(5, bool))


def test_out_of_range():
    v = np.arange(100, dtype=np.int64)
    assert not native.any_out_of_range(v, 100)
    assert native.any_out_of_range(v, 99)
    assert native.any_out_of_range(np.array([3, -1]), 10)
    assert not native.any_out_of_range(np.zeros(0, np.int64), 0)


@pytest.mark.parametrize("op", ["sum", "min", "max"])
@pytest.mark.parametrize("k", [None, 1, 3])
def test_segment_reduce_is_the_ufunc_at_each_owner(op, k):
    rng = np.random.default_rng(7)
    n_out, m = 1000, 5000
    owner = rng.integers(0, n_out - 10, m)  # the last 10 owners get nothing
    vals = rng.normal(size=(m,) if k is None else (m, k))
    ref = np.full((n_out,) + vals.shape[1:], {"sum": 0.0, "min": np.inf, "max": -np.inf}[op])
    {"sum": np.add, "min": np.minimum, "max": np.maximum}[op].at(ref, owner, vals)
    got = native.segment_reduce(vals, owner, n_out, op)
    assert got.shape == ref.shape and np.array_equal(got, ref)


def test_segment_first():
    owner = np.array([2, 0, 2, 0, 1, 2], dtype=np.int64)
    assert native.segment_first(owner, 4).tolist() == [1, 4, 0, -1]
    with pytest.raises(ValueError):
        native.segment_first(np.array([5]), 4)
    with pytest.raises(ValueError):
        native.segment_reduce(np.ones(2), np.array([0, 9]), 4, "sum")


def test_bad_primitive_names_the_same_point_as_before():
    g = Geometry.from_points(np.zeros((4, 3)))
    with pytest.raises(GeometryError, match="point 7, but there are 4 points"):
        g.add_prims([[0, 1, 2], [1, 2, 7, 3]])
    with pytest.raises(GeometryError, match="point -1"):
        g.add_prims(np.array([[0, 1, 2], [0, -1, 2]]))
    g.add_prims(np.array([[0, 1, 2], [1, 2, 3]]))
    assert g.count("prim") == 2 and g.vertex_point.tolist() == [0, 1, 2, 1, 2, 3]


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


@pytest.mark.parametrize("masked", [False, True])
def test_unit_rows_have_length_one(masked):
    rng = np.random.default_rng(5)
    a = rng.normal(size=(50_000, 3)) * rng.lognormal(0, 4, (50_000, 1))
    a[::9] = 0.0  # zero rows stay zero
    m = rng.random(len(a)) < 0.5 if masked else np.ones(len(a), bool)
    ln = np.linalg.norm(a, axis=1, keepdims=True)
    want = np.where(m[:, None], a / np.where(ln > 0, ln, 1.0), a)
    np.testing.assert_allclose(native.unit_rows(a.copy(), m if masked else None), want, rtol=1e-14, atol=0)
    with pytest.raises(ValueError, match="writable contiguous"):
        native.unit_rows(a[:, :2].copy())


def test_vertex_normals_weigh_the_faces_by_area():
    rng = np.random.default_rng(6)
    p = rng.normal(size=(3000, 3)).astype(np.float32)
    t = rng.integers(0, 2990, (9000, 3)).astype(np.uint32)
    face = np.cross(p[t[:, 1]].astype(float) - p[t[:, 0]], p[t[:, 2]].astype(float) - p[t[:, 0]])
    want = np.zeros((3000, 3))
    np.add.at(want, t.ravel(), np.repeat(face, 3, axis=0))
    want /= np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-12)
    got = native.vertex_normals(p, t)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert not got[2990:].any()  # no triangle there
    with pytest.raises(ValueError, match="isn't there"):
        native.vertex_normals(p, np.array([[0, 1, 3000]]))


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
@pytest.mark.parametrize("dtype,cols", [(np.float64, 3), (np.int64, 1), (np.bool_, 1), (np.float64, 4)])
def test_concat_same_bytes_as_numpy(dtype, cols, monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)  # the compiled path at any size
    rng = np.random.default_rng(1)
    sizes = [300_000, 0, 7, 123_457]  # big enough for the compiled path; an empty part; odd block tails
    parts = [(rng.random((n, cols)) * 1e6).astype(dtype) for n in sizes]
    if cols == 1:
        parts = [p.ravel() for p in parts]
    parts[0] = parts[0][::-1]  # not contiguous: copied first
    got = native.concat(parts)
    want = np.concatenate(parts)
    assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


def test_concat_offset_matches_numpy(monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)
    rng = np.random.default_rng(2)
    parts = [rng.integers(0, 1000, n) for n in (200_000, 0, 99_999)]
    offs = [0, 5, 2**40]
    got = native.concat_offset(parts, offs)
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
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 1 << 60)  # as small merges go: numpy
    b = Geometry.merge(geos)
    for t in ("vertex_point", "prim_start", "prim_closed"):
        assert np.array_equal(getattr(a, t), getattr(b, t))
    for k in ("P", "v", "id"):
        assert np.array_equal(a.read("point", k), b.read("point", k))
    assert np.array_equal(a._read_group("prim", "some"), b._read_group("prim", "some"))
