# SPDX-License-Identifier: GPL-3.0-or-later
"""Row spans (core/rows.py): huge geometry split across threads inside one node gives the same bits as one piece."""

from __future__ import annotations

import itertools
import threading

import numpy as np
import pytest

from orrunfx.core import (
    geo_nodes,  # noqa: F401 - registers the geometry nodes
    native,
    rows,
    spill,
)
from orrunfx.core import nodegraph as G
from orrunfx.core.geometry import Geometry


@pytest.fixture
def small_spans(monkeypatch):
    """Spans of 1000 rows and 4 workers, so a 10k-point geometry takes the threaded path."""
    monkeypatch.setattr(rows, "SPAN", 1000)
    monkeypatch.setattr(rows, "MIN_ROWS", 2000)
    monkeypatch.setenv("ORRUNFX_ROW_WORKERS", "4")
    return monkeypatch


def test_spans_cover_rows_in_order():
    assert rows.spans(0) == []
    assert rows.spans(5, 2) == [(0, 2), (2, 4), (4, 5)]
    parts = rows.spans(3 * rows.SPAN + 7)
    assert parts[0][0] == 0 and parts[-1][1] == 3 * rows.SPAN + 7
    assert all(a[1] == b[0] for a, b in itertools.pairwise(parts))
    assert rows.SPAN % rows.CHUNK == 0  # spans line up with ChunkTable chunks


def test_run_uses_threads_and_raises_first_error(small_spans):
    seen = set()
    rows.run(lambda s, e: seen.add(threading.current_thread().name), 10_000)
    assert any(n.startswith("orrunfx-rows") for n in seen)

    def boom(s, e):
        if s >= 3000:
            raise ValueError(f"span {s}")

    with pytest.raises(ValueError, match="span 3000"):
        rows.run(boom, 10_000)


def test_nested_run_is_inline(small_spans):
    out = np.zeros(10_000, dtype=np.int64)

    def outer(s, e):
        rows.run(lambda a, b: out.__setitem__(slice(s + a, s + b), 1), e - s)  # from a span worker: no deadlock

    rows.run(outer, 10_000)
    assert out.all()


def test_one_worker_still_goes_span_by_span(small_spans):
    small_spans.setenv("ORRUNFX_ROW_WORKERS", "1")
    parts = []
    rows.run(lambda s, e: parts.append((s, e, threading.current_thread().name)), 2500)
    assert [p[:2] for p in parts] == [(0, 1000), (1000, 2000), (2000, 2500)]
    assert {p[2] for p in parts} == {threading.current_thread().name}


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, bool, object])
def test_compress_matches_boolean_index(small_spans, dtype):
    rng = np.random.default_rng(3)
    n = 10_007
    a = rng.integers(0, 100, (n, 3)).astype(dtype)
    for keep in (rng.random(n) < 0.3, np.zeros(n, bool), np.ones(n, bool)):
        got = rows.compress(a, keep)
        assert got.dtype == a.dtype and np.array_equal(got, a[keep])
        assert np.array_equal(rows.compress(a[:, 0], keep, rows.keep_offsets(keep)), a[keep, 0])


def _big_geo(n: int = 10_007) -> Geometry:
    rng = np.random.default_rng(7)
    g = Geometry.from_points(rng.random((n, 3)) * 2 - 1)
    g.attribs["point"]["N"] = rng.standard_normal((n, 3))
    g.attribs["point"]["v"] = rng.standard_normal((n, 3))
    g.attribs["point"]["name"] = np.array([f"p{i % 13}" for i in range(n)], dtype=object)
    g.add_prims([[i, i + 1, i + 2] for i in range(0, n - 2, 3)])
    g.add_attrib("vertex", "uv", "float", 3)[:] = rng.random((len(g.vertex_point), 3))
    g.add_attrib("prim", "id", "int", 1)[:] = np.arange(g.count("prim"))
    g.set_group("point", "half", rng.random(n) < 0.5)
    g.set_group("prim", "some", rng.random(g.count("prim")) < 0.4)
    g.add_attrib("detail", "d", "float", 3)[:] = (1.5, -2.0, 3.25)
    g.attribs["point"]["k"] = rng.integers(-50, 50, n)
    g.attribs["point"]["N"][5] = np.nan  # min / max: a NaN wins, then becomes 0
    return g


_CASES = [
    ("transform_geometry", {"rotate": (10, 20, 30), "translate": (1, 0, 0), "scale": (1, 2, 3)}),
    ("transform_geometry", {"rotate": (5, 0, 0), "group": "half"}),
    ("attribute_randomize", {"type": "vector", "name": "c"}),
    ("attribute_randomize", {"name": "pscale", "group": "half", "seed": 9}),
    ("attribute_randomize", {"element": "prim", "name": "w"}),
    ("group_create", {"name": "box"}),
    ("group_create", {"element": "vertex", "name": "vbox", "lo": (-0.2, -1, -1), "hi": (0.4, 1, 1)}),
    ("group_create", {"element": "prim", "name": "pbox"}),
    ("group_create", {"mode": "random", "name": "r", "seed": 4, "fraction": 0.3}),
    ("group_create", {"mode": "random", "name": "half", "combine": "intersect"}),
    ("attribute_create", {"name": "Cd", "type": "vector", "group": "half", "value": (1, 2, 3)}),
    ("attribute_create", {"name": "label", "type": "string", "text": "x", "group": "!half"}),
    ("attribute_create", {"name": "pscale", "group": "half"}),
    ("blast", {"group": "half"}),
    ("blast", {"element": "prim", "group": "some", "keep": True}),
    *[("attribute_promote", {"name": nm, "from": a, "to": b, "method": m, "keep": True})
      for nm, a, b in (("N", "point", "prim"), ("k", "point", "prim"), ("id", "prim", "point"),
                       ("N", "point", "detail"), ("id", "prim", "detail"))
      for m in ("average", "sum", "min", "max", "first")],
    ("attribute_promote", {"name": "name", "from": "point", "to": "prim", "method": "first"}),
    ("attribute_promote", {"name": "name", "from": "point", "to": "detail", "method": "first"}),
    ("attribute_promote", {"name": "d", "from": "detail", "to": "point"}),
    ("attribute_promote", {"name": "d", "from": "detail", "to": "prim", "keep": True}),
]


def _cook(t: str, params: dict, g: Geometry) -> Geometry:
    nt = G.NODE_TYPES[t]
    p = dict(nt.defaults)
    p.update(params)
    return nt.cook(G.Ctx(t), {"geometry": g}, p)["geometry"]


def _same(a: Geometry, b: Geometry) -> None:
    assert np.array_equal(a.vertex_point, b.vertex_point) and np.array_equal(a.prim_start, b.prim_start)
    for c in ("point", "vertex", "prim", "detail"):
        assert sorted(a.attribs[c]) == sorted(b.attribs[c])
        for k in a.attribs[c]:
            x, y = a.read(c, k), b.read(c, k)
            assert x.dtype == y.dtype, k
            assert (x.tobytes() == y.tobytes()) if x.dtype != object else (list(x) == list(y)), k
    for c in ("point", "vertex", "prim"):
        assert sorted(a.groups[c]) == sorted(b.groups[c])
        for k in a.groups[c]:
            assert np.array_equal(a.groups[c][k], b.groups[c][k]), k


@pytest.mark.parametrize("use_native", [True, False])
@pytest.mark.parametrize("case", _CASES, ids=lambda c: f"{c[0]}-{'-'.join(c[1])}")
def test_nodes_same_bits_with_threads(small_spans, case, use_native):
    if use_native and not native.available():
        pytest.skip("compiled core not installed")
    if not use_native:
        small_spans.setattr(native, "available", lambda: False)
    g = _big_geo()
    small_spans.setenv("ORRUNFX_ROW_WORKERS", "1")
    small_spans.setattr(rows, "MIN_ROWS", 10**9)  # one piece: the code as it was before spans
    one = _cook(*case, g)
    small_spans.setattr(rows, "MIN_ROWS", 2000)
    serial_spans = _cook(*case, g)
    small_spans.setenv("ORRUNFX_ROW_WORKERS", "4")
    threaded = _cook(*case, g)
    _same(one, serial_spans)
    _same(one, threaded)


@pytest.mark.parametrize("case", _CASES[::3] + [c for c in _CASES if c[0] == "attribute_promote"][::4],
                         ids=lambda c: f"{c[0]}-{'-'.join(map(str, c[1].values()))}")
def test_nodes_same_bits_spilled_to_disk(small_spans, case):
    """Every big array on disk (core/spill.py) holds the same bits as the one-piece RAM cook."""
    g = _big_geo()
    small_spans.setattr(rows, "MIN_ROWS", 10**9)
    one = _cook(*case, g)
    small_spans.setattr(rows, "MIN_ROWS", 2000)
    small_spans.setenv("ORRUNFX_SPILL", "force")
    small_spans.setenv("ORRUNFX_SPILL_MIN_MB", "0.001")
    got = _cook(*case, g)
    _same(one, got)
    assert any(spill.is_spilled(got.read(c, k)) for c in ("point", "vertex", "prim") for k in got.attribs[c]) \
        or case[0] in ("group_create", "blast")  # masks and subsets of small arrays may stay in RAM


def test_prim_centres_same_bits(small_spans):
    g = _big_geo()
    g.add_prims([[0, 1, 2, 3, 4, 5, 6], [7], [8, 9]])  # mixed corner counts
    ref_short = geo_nodes.prim_centres(g)
    g.add_prims([list(range(100, 300))])  # one long curve: the span holding it takes the np.add.at path
    vp = g.vertex_prim()
    ref = np.zeros((g.count("prim"), 3))
    np.add.at(ref, vp, g.P[g.vertex_point])
    ref /= np.maximum(np.diff(g.prim_start), 1)[:, None]
    got = geo_nodes.prim_centres(g)
    assert got.tobytes() == ref.tobytes() and got[:-1].tobytes() == ref_short.tobytes()


@pytest.mark.parametrize("use_native", [True, False])
def test_segment_reduce_into_spans_same_bits(use_native):
    if use_native and not native.available():
        pytest.skip("compiled core not installed")
    rng = np.random.default_rng(5)
    v = rng.standard_normal((5000, 3)) * 1e6
    o = rng.integers(0, 40, 5000)
    for op in ("sum", "min", "max"):
        ref = native.segment_reduce(v, o, 40, op, use_native=use_native)
        out = np.full((40, 3), {"sum": 0.0, "min": np.inf, "max": -np.inf}[op])
        for s, e in rows.spans(5000, 700):
            native.segment_reduce_into(out, v[s:e], o[s:e], op, use_native=use_native)
        assert out.tobytes() == ref.tobytes()


def test_scatter_v2_does_not_depend_on_threads_or_spans(small_spans):
    g = _big_geo()
    nt = G.node_type("scatter", 2)
    p = dict(nt.defaults, count=200_000, seed=4, group="some")
    small_spans.setenv("ORRUNFX_ROW_WORKERS", "1")
    small_spans.setattr(rows, "MIN_ROWS", 10**9)
    ref = nt.cook(G.Ctx("s"), {"geometry": g}, p)["geometry"]
    small_spans.setenv("ORRUNFX_ROW_WORKERS", "4")
    small_spans.setattr(rows, "MIN_ROWS", 2000)
    small_spans.setattr(rows, "SPAN", 3 * geo_nodes.SCATTER_BLOCK)
    _same(ref, nt.cook(G.Ctx("s"), {"geometry": g}, p)["geometry"])
    src = ref.read("point", "sourceprim")
    assert ref.count("point") == 200_000 and g.select("prim", "some")[src].all()
    assert np.allclose(np.linalg.norm(ref.read("point", "N"), axis=1), 1)
    # every point lies on the plane of its source triangle's prim (prims here are triangles)
    a, b, c = (g.P[g.vertex_point[g.prim_start[src] + k]] for k in range(3))
    assert np.allclose(np.einsum("ij,ij->i", ref.P - a, np.cross(b - a, c - a)), 0, atol=1e-9)


def test_twins_same_bits_with_threads(small_spans):
    rng = np.random.default_rng(1)
    p = rng.standard_normal((10_007, 3))
    m = rng.random(3 * 3).reshape(3, 3)
    mask = rng.random(len(p)) < 0.5
    small_spans.setattr(rows, "MIN_ROWS", 10**9)
    ref = [native.transform_points(p, m, (1, 2, 3), (0, 1, 0), k, use_native=False) for k in (None, mask)]
    ref_u = [native.unit_rows(p.copy(), k, use_native=False) for k in (None, mask)]
    small_spans.setattr(rows, "MIN_ROWS", 2000)
    for k, r, ru in zip((None, mask), ref, ref_u):
        assert native.transform_points(p, m, (1, 2, 3), (0, 1, 0), k, use_native=False).tobytes() == r.tobytes()
        assert native.unit_rows(p.copy(), k, use_native=False).tobytes() == ru.tobytes()
