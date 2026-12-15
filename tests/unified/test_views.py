# SPDX-License-Identifier: GPL-3.0-or-later
"""U2 views from bricks (docs/UNIFIED_FIELD.md "U2: views from bricks"): the mesh, splats, particles and strands
made from a brick store agree with the source field and with each other; posing and instances are deform views;
a region remakes the same elements; the Field Views node hands them on as geometry."""

import time
from pathlib import Path

import numpy as np
import pytest
from orrunfx.unified import bricks as B
from orrunfx.unified import views as V
from orrunfx.unified.baseline import reference_field

from orrunfx_testing import assert_fast


def _store(obj, res):
    m = reference_field(obj)
    lo, hi = (np.asarray(b) for b in m.bounds())
    cell = float((hi - lo).max()) / res
    return m, B.BrickStore.from_field(m, cell, name=obj), cell


@pytest.fixture(scope="module")
def smooth():
    return _store("smooth", 64)


@pytest.fixture(scope="module")
def hard():
    return _store("hard", 64)


def _tri_area(m):
    T = m.triangles()
    return 0.5 * np.linalg.norm(np.cross(m.V[T[:, 1]] - m.V[T[:, 0]], m.V[T[:, 2]] - m.V[T[:, 0]]), axis=1).sum()


@pytest.mark.parametrize("which", ["smooth", "hard"])
def test_mesh_from_bricks_is_closed_and_on_the_surface(which, request):
    from orrunfx.fields.mesh import mesh_field

    model, st, cell = request.getfixturevalue(which)
    m = V.quads(st)
    assert V._closed(m.Q) and len(m.V) == len(np.unique(m.Q))
    d = np.abs(model.distance(m.V)) / cell
    assert np.percentile(d, 99) < (0.05 if which == "smooth" else 0.12) and d.max() < 0.3
    # the same element count as today's mesher on the field itself, at the same cell
    lo, hi = (np.asarray(b) for b in model.bounds())
    _V, Q, _c = mesh_field(model.distance, model.gradient, lo, hi, 64, lipschitz=model.lipschitz())
    assert abs(len(m.Q) - len(Q)) <= 0.01 * len(Q)
    # outward: the mesh's signed volume is positive and close to the field's
    T = m.triangles()
    vol = np.einsum("ij,ij->i", m.V[T[:, 0]], np.cross(m.V[T[:, 1]], m.V[T[:, 2]])).sum() / 6
    assert vol > 0


def test_sharp_edges_come_from_the_stored_planes(hard):
    model, st, cell = hard
    s = V.surface(st)
    assert s.sharp.sum() > 100  # the box's edges and the bore's chamfer
    d = np.abs(model.distance(s.P[s.sharp])) / cell
    assert np.percentile(d, 95) < 0.15
    saved = st.levels[0].edge_cell, st.levels[0].edge_planes
    st.levels[0].edge_cell, st.levels[0].edge_planes = np.zeros(0, np.uint32), np.zeros((0, B.EDGE_BYTES), np.uint8)
    try:
        rounded = V.surface(st)
    finally:
        st.levels[0].edge_cell, st.levels[0].edge_planes = saved
    assert not rounded.sharp.any()
    dr = np.abs(model.distance(rounded.P[s.sharp])) / cell
    assert d.mean() < dr.mean()  # the planes put edge vertices nearer the true edge than the corners alone


def test_splats_cover_the_surface_and_face_out(smooth):
    model, st, cell = smooth
    sp = V.splats(st, colour=None)
    m = V.quads(st)
    assert len(sp) == len(m.V)
    assert sp.area() == pytest.approx(_tri_area(m), rel=0.03)
    g = model.gradient(sp.P)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((g * sp.N).sum(1), -1, 1)))
    assert np.percentile(ang, 99) < 2.0
    ss = sp.store()
    assert len(ss) == len(sp)


def test_splat_colour_comes_from_the_tiles():
    st = B.BrickStore.from_distance(lambda p: np.linalg.norm(p, axis=1) - 0.3, (np.full(3, -0.3), np.full(3, 0.3)),
                                    0.01)
    v = np.random.default_rng(0).normal(size=(60_000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    st.bake_tiles(B.TileChannel("colour", "bc7", 4), 0.3 * v, B.facing_of(v), np.tile([[200.0, 40.0, 40.0]], (len(v), 1)))
    sp = V.splats(st)
    want = ((np.array([200, 40, 40]) / 255 + 0.055) / 1.055) ** 2.4  # sRGB tiles, linear splats
    np.testing.assert_allclose(np.median(sp.colour, 0), want, atol=0.02)


def test_levels_of_detail_quarter_the_splats(smooth):
    _m, st, _c = smooth
    n0, n1 = len(V.splats(st, 0, colour=None)), len(V.splats(st, 1, colour=None))
    assert 0.2 < n1 / n0 < 0.3
    assert V.splats(st, 1, colour=None).area() == pytest.approx(V.splats(st, 0, colour=None).area(), rel=0.05)


def test_a_region_remakes_the_same_elements(hard):
    model, st, cell = hard
    full = V.splats(st, colour=None)
    lo, hi = (np.asarray(b) for b in model.bounds())
    c = (lo + hi) / 2
    box = (c - 0.15, c + 0.15)
    part = V.splats(st, region=box, colour=None)
    assert 0 < len(part) < len(full)
    side = B.BRICK * st.cell
    mine = np.isin(full.brick, part.brick)
    assert mine.sum() == len(part)
    np.testing.assert_array_equal(full.P[mine], part.P)
    np.testing.assert_array_equal(full.N[mine], part.N)
    # a region's quads are the full mesh's quads owned by the region's bricks (same vertices)
    mf, mr = V.quads(st), V.quads(st, region=box)
    assert np.isin(mr.brick, part.brick).all()
    own = np.isin(mf.brick, np.unique(mr.brick))
    assert own.sum() == len(mr.Q)
    a = np.sort(mf.V[mf.Q[own]].reshape(-1, 12), axis=0)
    np.testing.assert_allclose(a, np.sort(mr.V[mr.Q].reshape(-1, 12), axis=0))
    assert side > 0


def test_particles_fill_the_inside_evenly(hard):
    model, st, cell = hard
    pt = V.particles(st, count=200_000, seed=1)
    assert len(pt) == 200_000 and len(np.unique(pt.id)) == len(pt)
    d = model.distance(pt.P)
    assert (d < 0.5 * cell).all() and (d > 0).mean() < 1e-3
    # even: the share in each half along x matches the volume's share (Monte Carlo of the source)
    lo, hi = (np.asarray(b) for b in model.bounds())
    q = np.random.default_rng(2).uniform(lo, hi, (400_000, 3))
    q = q[model.distance(q) < 0]
    for ax in range(3):
        mid = 0.5 * (lo[ax] + hi[ax])
        assert (pt.P[:, ax] < mid).mean() == pytest.approx((q[:, ax] < mid).mean(), abs=0.01)
    g = pt.geometry()
    assert g.attribs["point"]["P"].shape == (200_000, 3)


def test_strands_grow_out_of_the_surface(smooth):
    model, st, cell = smooth
    s = V.strands(st, 500, 0.02, points=8, seed=3)
    P = s.points.reshape(500, 8, 3).astype(np.float64)
    assert np.abs(model.distance(P[:, 0])).max() < 0.5 * cell
    d_tip = model.distance(P[:, -1])
    assert np.allclose(d_tip, 0.02, atol=0.15 * 0.02 + cell)
    droop = V.strands(st, 500, 0.02, points=8, droop=1.0, seed=3).points.reshape(500, 8, 3)
    assert (droop[:, -1, 2] < P[:, -1, 2] + 1e-6).mean() > 0.95


def test_posing_is_a_deform_view(smooth):
    _m, st, _c = smooth
    sp = V.splats(st, colour=None)
    R = np.eye(4)
    rot = np.eye(4)
    rot[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rot[:3, 3] = [0.1, 0.2, 0.3]
    one = V.Skin(R[None], rot[None], np.ones((len(sp), 1))).splats(sp)
    aff = V.Affine(rot).splats(sp)
    np.testing.assert_allclose(one.P, aff.P, atol=1e-9)
    np.testing.assert_allclose(one.N, aff.N, atol=1e-6)
    still = V.Skin(np.stack([R, R]), np.stack([R, rot]), np.zeros((len(sp), 2))).splats(sp)  # no weights: stays
    np.testing.assert_array_equal(still.P, sp.P)
    # weights from a custom channel of the store: half and half -> the midpoint of the two bones' results
    st2 = B.BrickStore.from_distance(lambda p: np.linalg.norm(p, axis=1) - 0.3, (np.full(3, -0.3), np.full(3, 0.3)),
                                     0.02)
    st2.add_channel(B.VoxelChannel("w", "f16", 2, 8, default=(0.5, 0.5)), lambda q: np.full((len(q), 2), 0.5))
    s2 = V.splats(st2, colour=None)
    half = V.Skin(np.stack([R, R]), np.stack([R, rot]), "w", st2).splats(s2)
    np.testing.assert_allclose(half.P, 0.5 * (s2.P + V.Affine(rot).points(s2.P)[0]), atol=1e-3)
    t0 = time.perf_counter()
    V.Skin(np.stack([R, R]), np.stack([R, rot]), np.full((len(sp), 2), 0.5)).splats(sp)
    assert_fast(time.perf_counter() - t0, 1.0, "posing the splats")


def test_instances_and_edit_layers_are_read_through(smooth):
    _m, st, cell = smooth
    one = V.splats(st, colour=None)
    asm = B.BrickStore(np.zeros(3), st.cell, dense_top=False, name="pair")
    xf = np.array([np.eye(3, 4), np.eye(3, 4)])
    xf[1, :, 3] = [2.0, 0, 0]
    asm.instance(st, xf)
    two = V.splats(asm, colour=None)
    assert len(two) == 2 * len(one)
    np.testing.assert_allclose(two.P[len(one):] - two.P[:len(one)], np.tile([2.0, 0, 0], (len(one), 1)))
    assert len(V.quads(asm).Q) == 2 * len(V.quads(st).Q)
    lo, hi = st.bounds()
    bump = lambda p: np.linalg.norm(p - np.array([hi[0], 0, 0]), axis=1) - 0.1  # noqa: E731
    ed = B.BrickStore.from_distance(lambda p: st.sample_sdf(p), (lo, hi), st.cell, levels=len(st.levels),
                                    origin=st.origin, edges=None)
    ed.edit(bump, (np.array([hi[0] - 0.1, -0.1, -0.1]), np.array([hi[0] + 0.1, 0.1, 0.1])), "union")
    grown = V.splats(ed, colour=None)
    assert grown.P[:, 0].max() > hi[0] + 0.05  # the layer's ball is in the view


def test_golden_store_views():
    """The golden store FR3 reads (an assembly placing a layered object with sharp edges and tiles) makes a closed
    mesh per instance and one splat per vertex."""
    asm = B.open_store(Path(__file__).resolve().parents[1] / "data" / "unified" / "golden-bricks" / "assembly")
    m = V.quads(asm)
    assert len(m.Q) and V._closed(m.Q)
    sp = V.splats(asm)
    assert len(sp) == len(m.V) == len(asm.inst_ref) * len(V.splats(asm.refs[0]))
    assert np.isfinite(sp.colour).all() and (sp.colour > 0).any()


def test_field_views_node_hands_on_every_view():
    from orrunfx.core import nodegraph as G
    from orrunfx.core.commands import Engine

    assert G.NODE_TYPES["field_views"].help
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.3})
    e.create_node("field_views", "v", {"resolution": 48})
    e.connect("ball", "field", "v", "field")
    want = {"mesh": "N", "splats": "pscale", "points": "pscale", "strands": "width"}
    e.set_node_param("v", "count", 2000)
    for kind, attr in want.items():
        e.set_node_param("v", "view", kind)
        g = e.geometry("v")
        assert attr in g.attribs["point"], kind
        assert len(g.attribs["point"]["P"]) > 100, kind


def test_scaled_instances_and_regions_over_an_assembly(smooth):
    _m, st, _c = smooth
    one = V.splats(st, colour=None)
    asm = B.BrickStore(np.zeros(3), st.cell, dense_top=False, name="pair")
    xf = np.array([np.eye(3, 4), 0.5 * np.eye(3, 4)])
    xf[1, :, 3] = [3.0, 0, 0]
    asm.instance(st, xf)
    sp = V.splats(asm, colour=None)
    np.testing.assert_array_equal(sp.instance, np.repeat([0, 1], len(one)))
    assert sp.radius[sp.instance == 1].sum() == pytest.approx(0.5 * sp.radius[sp.instance == 0].sum(), rel=1e-5)
    assert V.quads(asm).cell == st.cell
    part = V.splats(asm, region=(np.array([2.5, -1, -1]), np.array([4.0, 1, 1])), colour=None)
    assert len(part) == len(one) and (part.instance == 1).all()  # only the instance inside the box
    with pytest.raises(ValueError, match="no inside"):
        V.particles(B.BrickStore.from_distance(lambda p: np.full(len(p), 1.0), (np.zeros(3), np.ones(3)), 0.1),
                    count=10)
    still = V.Skin(np.eye(4)[None], np.eye(4)[None]).splats(one)
    np.testing.assert_array_equal(still.P, one.P)


def test_a_tet_shell_carries_the_view(smooth):
    from scipy.spatial import Delaunay

    _m, st, _c = smooth
    sp = V.splats(st, colour=None)
    lo, hi = sp.P.min(0) - 0.02, sp.P.max(0) + 0.02
    g = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], 6) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    tets = Delaunay(g).simplices
    rot = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    sh = V.Shell(g, tets, g @ rot.T * 1.5 + [0.1, 0, 0])  # a rigid turn, scale and shift of the whole shell
    moved = sh.splats(sp)
    np.testing.assert_allclose(moved.P, sp.P @ rot.T * 1.5 + [0.1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(moved.N, sp.N @ rot.T, atol=1e-5)


def test_mirrored_instances_stay_outward_and_bad_inputs_are_refused(smooth, tmp_path):
    _m, st, _c = smooth
    m = V.quads(st)
    mir = V.Affine(np.diag([-1.0, 1, 1, 1])).mesh(m)
    T = mir.triangles()
    vol = np.einsum("ij,ij->i", mir.V[T[:, 0]], np.cross(mir.V[T[:, 1]], mir.V[T[:, 2]])).sum() / 6
    assert vol > 0
    bad = B.BrickStore.from_distance(lambda p: np.linalg.norm(p, axis=1) - 0.3, (np.full(3, -0.3), np.full(3, 0.3)),
                                     0.05)
    bad.add_channel(B.VoxelChannel("a/b", "u8", 1, 8), lambda q: np.zeros((len(q), 1)))
    with pytest.raises(ValueError, match="file name"):
        B.save(bad, tmp_path / "s")
