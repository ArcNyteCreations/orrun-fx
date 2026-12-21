# SPDX-License-Identifier: GPL-3.0-or-later
"""F6 clean quads from fields (docs/FIELD_MODELING.md "F6 Clean topology"): the remesher's pieces each do their
one job (creases from the store's planes, the smoothest cross field, triangle pairing, subdivision, UVs, the
Warp sweep against its numpy reference), small parts meet the gate's lines, the full gate set meets them at
gate size (slow), and the Field Quad Remesh node hands the result on as geometry."""

import time

import numpy as np
import pytest
from orrunfx.core import native
from orrunfx.fields.model import FieldModel
from orrunfx.unified import bricks as B
from orrunfx.unified import quadmesh as QM

from orrunfx_testing import assert_fast


def _store(model, res):
    lo, hi = model.bounds()
    return B.BrickStore.from_field(model, float(np.max(hi - lo)) / res)


@pytest.fixture(scope="module")
def box():
    m = FieldModel.build("box", {"kind": "box", "size": [0.6, 0.4, 0.3], "round": 0.0})
    return m, _store(m, 96)


@pytest.fixture(scope="module")
def parts():
    return QM.gate_parts()


def _check(q, faces=None, quads=0.95, valence4=0.90, sharp=0.98, dist=0.002, angles=0.95):
    assert q["quads"] >= quads, q
    assert q["valence4"] >= valence4, q
    assert q["sharp_on_edges"] >= sharp, q
    assert q["distance_p95"] <= dist, q
    assert q["angles_ok"] >= angles, q
    assert q["flipped"] == 0 and q["degenerate"] == 0, q
    assert q["open_edges"] == 0, q  # closed, consistently wound
    if faces:
        assert 0.85 * faces <= q["faces"] <= 1.15 * faces, q


def _closed(F: np.ndarray) -> bool:
    """Every edge used by exactly two faces, once each way."""
    e = []
    for f in F:
        f = f[f >= 0]
        e += [(int(f[a]), int(f[(a + 1) % len(f)])) for a in range(len(f))]
    e = np.asarray(e)
    fwd = set(map(tuple, e))
    return len(fwd) == len(e) and all((b, a) in fwd for a, b in e)


def test_box_keeps_its_edges_and_corners(box):
    m, st = box
    qm = QM.remesh(st, m, faces=600)
    q = QM.quality(qm, m, st)
    # a box side whose length is not a whole number of edges needs a 3/5 pair somewhere on it: the lattice
    # size is not yet snapped to the spans between creases (QuadriFlow's integer step), so valence is looser
    _check(q, faces=600, quads=0.99, valence4=0.85, sharp=0.95, angles=0.90)
    assert _closed(qm.F)
    # every box corner is a mesh vertex
    for c in np.array(np.meshgrid([-0.3, 0.3], [-0.2, 0.2], [-0.15, 0.15])).reshape(3, -1).T:
        assert np.linalg.norm(qm.V - c, axis=1).min() < 0.01, c
    assert q["uv_stretch_ok"] > 0.99 and q["uv_charts"] >= 6  # at least one flat chart per side


def test_creases_come_from_the_stored_planes_and_grid_aligned_edges(box):
    m, st = box
    d = QM.dense(st, m)
    on = d.V[d.on_crease]
    # every crease vertex is on one of the box's 12 edges: two coordinates at their extremes
    ext = np.isclose(np.abs(on), [0.3, 0.2, 0.15], atol=0.02 * 0.6).sum(1)
    assert (ext >= 2).mean() > 0.99
    t = d.T[d.on_crease & ~d.corner]
    assert (np.abs(t).max(1) > 0.999).mean() > 0.97  # along an axis (bar a few cells next to a corner)
    assert d.corner.sum() >= 8


def test_smoothest_cross_field_is_flat_on_flat_faces(box):
    m, st = box
    d = QM.dense(st, m)
    lv = QM.hierarchy(d, 0.05)[0]
    QM._curvature(lv, m)
    Q = QM.orient_global(lv, 0.1)
    flat = np.abs(lv.N).max(1) > 0.999
    err = np.degrees(np.arccos(np.clip(np.abs(Q[flat]).max(1), -1, 1)))
    assert np.percentile(err, 99) < 2.0  # no local minimum: the whole face lines up with its edges


def test_triangles_walk_to_each_other_and_become_a_quad():
    # a strip with six vertices along the bottom and four along the top: a triangle at each end and three
    # quads between. Pairing walks from one triangle to the other through the strip, re-cutting it as quads.
    P = np.array([[x, 0.0, 0.0] for x in range(6)] + [[x + 0.5, 1.0, 0.0] for x in range(4)])
    b = lambda i: i  # noqa: E731
    t = lambda i: 6 + i  # noqa: E731
    faces = [[b(0), b(1), t(0)]]
    faces += [[b(i), b(i + 1), t(i), t(i - 1)] for i in range(1, 4)]
    faces += [[b(4), b(5), t(3)]]
    out = QM.pair_triangles(P, faces, set())
    assert all(len(f) == 4 for f in out) and len(out) == 4
    area = sum(np.linalg.norm(np.cross(P[f[2]] - P[f[0]], P[f[3]] - P[f[1]])) / 2 for f in out)
    assert np.isclose(area, 4.0)  # same region covered: (5 + 3) / 2 x 1


def test_sharp_edges_block_pairing():
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float)
    faces = [[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]]
    assert sum(len(f) == 4 for f in QM.pair_triangles(P, faces, set())) >= 1
    blocked = {QM._ekey(0, 2), QM._ekey(1, 2), QM._ekey(1, 5)}
    assert all(len(f) == 3 for f in QM.pair_triangles(P, faces, blocked))


def test_conformal_size_keeps_quads_round_a_ring(parts):
    m = parts["knob"]
    st = _store(m, 160)
    q1 = QM.quality(QM.remesh(st, m, faces=1500, uv=False, subdivide=False), m, st)
    q0 = QM.quality(QM.remesh(st, m, faces=1500, uv=False, subdivide=False, conformal=0.0), m, st)
    assert q1["valence4"] > q0["valence4"] + 0.02, (q1, q0)


def test_subdivided_layout_is_all_quads(parts):
    m = parts["hull"]
    st = _store(m, 160)
    qm = QM.remesh(st, m, faces=1500, subdivide=True)
    q = QM.quality(qm, m, st)
    _check(q, faces=1500, quads=0.99, valence4=0.90, dist=0.006, angles=0.90)
    assert QM._thin_features(QM.dense(_store(parts["hatch"], 160), parts["hatch"]), 0.07)


def test_uvs_are_charts_without_mirrors_or_overlaps_outside_the_unit_square(parts):
    m = parts["bracket"]
    st = _store(m, 160)
    qm = QM.remesh(st, m, faces=1500)
    q = QM.quality(qm, m, st)
    assert q["uv_stretch_ok"] >= 0.95
    uv = qm.uv[qm.F >= 0]
    assert (uv >= -1e-9).all() and (uv <= 1 + 1e-9).all()
    # seams: no chart crosses a sharp edge
    sharp = {QM._ekey(int(a), int(b)) for a, b in qm.sharp}
    _, ef = QM._face_adjacency(qm.F, set())
    for e, fs in ef.items():
        if e in sharp and len(fs) == 2:
            assert qm.chart[fs[0]] != qm.chart[fs[1]]


@pytest.mark.parametrize("name", ["hull", "bracket", "knob"])
def test_gate_parts_small(parts, name):
    """The gate set at half its resolution and under a third of its faces (fast enough for every run). The
    gate's own lines are for gate size (slow test below); here edges are 1.8 times longer, so distance, valence,
    angle and crease lines are looser guards, and the hatch's 2.4-cell grooves are left to the full-size run."""
    m = parts[name]
    st = _store(m, 200)
    qm = QM.remesh(st, m, faces=1500)
    _check(QM.quality(qm, m, st), faces=1500, quads=0.99, valence4=0.85, sharp=0.93, dist=0.006, angles=0.90)


@pytest.mark.slow
@pytest.mark.serial
@pytest.mark.parametrize("name", ["hull", "bracket", "hatch", "knob"])
def test_gate_at_full_size(parts, name):
    """F6 gate: 5,000 quads from a 400-cell field under 30 s (the remesh; building the U1 store first takes
    another 12-19 s here and is U1's to speed up), and every quality line."""
    m = parts[name]
    st = _store(m, 400)
    t = time.perf_counter()
    qm = QM.remesh(st, m, faces=5000)
    assert_fast(time.perf_counter() - t, 30.0, f"F6 gate {name}: 5,000 quads from a 400-cell store")
    _check(QM.quality(qm, m, st), faces=5000)


def test_field_quad_remesh_node():
    from orrunfx.core import nodegraph as G
    from orrunfx.core.commands import Engine

    assert G.NODE_TYPES["field_quad_remesh"].help
    e = Engine()
    e.create_node("field_box", "box", {"size": [0.6, 0.4, 0.3]})
    e.create_node("field_quad_remesh", "q", {"faces": 600})
    e.connect("box", "field", "q", "field")
    g = e.geometry("q")
    sizes = np.diff(g.prim_start)
    assert (sizes == 4).mean() > 0.99 and 500 < len(sizes) < 700
    assert {"N"} <= set(g.attribs["point"]) and "uv" in g.attribs["vertex"]
    assert {"shape", "chart"} <= set(g.attribs["prim"])
    assert g.group("point", "crease").sum() > 50
    e.set_node_param("q", "uvs", False)
    assert "uv" not in e.geometry("q").attribs["vertex"]


def test_a_face_walk_that_crosses_itself_is_cut_into_simple_loops():
    # the walk 0 1 2 3 1 4: vertex 1 twice -> loops 1 2 3 and 4 0 1
    loops = QM._simple_loops([0, 1, 2, 3, 1, 4])
    assert sorted(map(sorted, loops)) == [[0, 1, 4], [1, 2, 3]]
    # a loop and the same loop backwards cancel; a lone edge back and forth goes
    assert QM._simple_loops([0, 1, 2, 5, 2, 1]) == []
    assert QM.open_edges([[0, 1, 2], [0, 2, 1]]) == 0 and QM.open_edges([[0, 1, 2]]) == 3


@pytest.mark.skipif(not native.has("quad_positions"), reason="orrunfx_core (compiled core) not installed")
def test_compiled_position_sweeps_give_the_same_bits(box):
    model, store = box
    levels = QM.hierarchy(QM.dense(store, model), 0.03)
    for lv in levels[:2]:
        assert lv.crease.any() and lv.corner.any()
        g = QM._Graph(lv)
        rng = np.random.default_rng(0)
        Q = QM._unit(QM._tangent(rng.normal(size=lv.V.shape), lv.N))
        start = lv.V + QM._tangent(rng.normal(size=lv.V.shape), lv.N) * 0.01
        S = rng.uniform(0.02, 0.04, len(lv.V))
        a, b = start.copy(), start.copy()
        QM._pos_sweeps(lv, g, Q, a, S, 3, use_native=False)
        QM._pos_sweeps(lv, g, Q, b, S, 3, use_native=True)
        assert np.array_equal(a, b) and not np.array_equal(a, start)


def test_face_normals_are_the_one_face_ones():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 3))
    F = np.stack([rng.permutation(30)[:4] for _ in range(50)])
    F[::3, 3] = -1
    assert np.array_equal(QM._face_normals(P, F), [QM._face_normal(P, f[f >= 0]) for f in F])
    assert QM._face_normals(P, F[:0]).shape == (0, 3)
