# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported meshes as pieces that have an inside (unified/mesh_repair.py)."""

import numpy as np
import pytest

from orrunfx.unified import bricks as B
from orrunfx.unified import materials as M
from orrunfx.unified import mesh_repair as MR
from orrunfx.unified import meshsdf

CELL = 0.01


def box(lo, hi, faces="xXyYzZ", out=True):
    """An axis box's chosen sides (lower case: the low side), as separate triangles, looking outward."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    P = []
    for f in faces:
        a = "xyz".index(f.lower())
        b, c = (a + 1) % 3, (a + 2) % 3
        q = np.zeros((4, 3))
        q[:, a] = hi[a] if f.isupper() else lo[a]
        q[:, b] = [lo[b], hi[b], hi[b], lo[b]]
        q[:, c] = [lo[c], lo[c], hi[c], hi[c]]
        q = q if f.isupper() == out else q[::-1]
        P += [q[0], q[1], q[2], q[0], q[2], q[3]]
    return np.array(P)


def mesh(*pieces):
    P = np.concatenate(pieces)
    return P, np.arange(len(P)).reshape(-1, 3)


def bake(P, T, repaired):
    part = M.C.Part(name="p", points=P, tris=T, uv=np.zeros((len(P), 2)), texture=np.zeros((2, 2, 3), np.uint8))
    return M.part_store(part, CELL, repaired=repaired)


def test_a_bolt_cap_with_no_bottom_grows_no_stalk():
    """Arc's pod, 2026-12-27: bolt caps with no bottom on a panel grew stalks. The cap becomes a small solid; as one surface
    signed by the nearest face it does not (the check sees the old fault)."""
    from orrunfx.unified.views import surface

    panel = box([0, 0, 0], [0.6, 0.6, 0.05])
    bolts = [box([x, x, 0.05], [x + 0.04, x + 0.04, 0.07], "xXyYZ") for x in (0.1, 0.3, 0.5)]
    P, T = mesh(panel, *bolts, box([0.3, 0.1, 0.05], [0.34, 0.14, 0.07], "xXyYZ", out=False))
    r = MR.repair(P, T, CELL)
    assert (r.closed, r.turned, r.sheets) == (4, 1, 0) and not r.thin
    assert MR.said([r]) == "4 open caps closed, 1 inside-out piece turned"
    d = r.distance(CELL)
    assert (d(np.array([[0.12, 0.12, 0.06], [0.32, 0.12, 0.06], [0.2, 0.2, 0.02]])) < 0).all()  # bolts and panel are solid
    assert surface(bake(P, T, r)).P[:, 2].max() < 0.07 + CELL
    assert surface(bake(P, T, None)).P[:, 2].max() > 0.07 + 2 * CELL


def test_a_sheet_becomes_a_plate_behind_its_face():
    P, T = mesh(box([0, 0, 0], [0.5, 0.5, 0.0], "Z"))
    r = MR.repair(P, T, CELL)
    assert r.sheets == 1 and not r.solids
    q = np.array([[0.25, 0.25, z] for z in (0.02, 0.0, -CELL, -MR.PLATE_CELLS * CELL, -0.06)] + [[0.7, 0.25, -0.001]])
    d = r.distance(CELL)(q)
    assert d[0] == pytest.approx(0.02) and abs(d[1]) < 1e-9 and d[2] < 0 and abs(d[3]) < 1e-9 and d[4] > 0
    assert d[5] > 0.1  # past its edge there is nothing, whichever side of the sheet the point is on


def test_a_hollow_stays_hollow_but_an_inside_out_piece_is_turned():
    P, T = mesh(box([0, 0, 0], [0.5, 0.5, 0.5]), box([0.1] * 3, [0.4] * 3, out=False), box([1, 0, 0], [1.5, 0.5, 0.5], out=False))
    r = MR.repair(P, T, CELL)
    assert (r.closed, r.turned, r.sheets) == (0, 1, 0)
    d = r.distance(CELL)(np.array([[0.25] * 3, [0.05] * 3, [1.25, 0.25, 0.25], [0.75, 0.25, 0.25]]))
    assert d[0] > 0 and d[1] < 0 and d[2] < 0 and d[3] > 0


def test_mixed_windings_are_made_to_agree():
    """Two faces of a closed box and one triangle of a sheet run the wrong way: the rest decides."""
    P, T = mesh(box([0, 0, 0], [0.5, 0.5, 0.5], "xXyY"), box([0, 0, 0], [0.5, 0.5, 0.5], "zZ", out=False))
    r = MR.repair(P, T, CELL)
    assert r.turned == 0 and r.sheets == 0
    assert np.allclose(r.distance(CELL)(np.array([[0.25, 0.25, 0.4], [0.25, 0.25, 0.6]])), [-0.1, 0.1])


def test_pieces_pushed_through_each_other_leave_no_hole():
    """A block's side buried in another block must not open a gap where they cross."""
    P, T = mesh(box([0, 0, 0], [0.5, 0.5, 0.5]), box([0.45, 0.1, 0.1], [1.0, 0.4, 0.4]))
    r = MR.repair(P, T, CELL)
    assert len(r.solids) == 2
    q = np.array([[0.475, 0.25, 0.25], [0.499, 0.25, 0.25], [0.451, 0.25, 0.25]])
    assert (r.distance(CELL)(q) < 0).all()


def test_a_folded_sheet_is_a_shell_and_pieces_save_and_load():
    s = box([0, 0, 0], [0.5, 0.5, 0.0], "Z")
    P, T = mesh(s, s[::-1], box([0, 0, 1], [0.5, 0.5, 1.5]), box([1, 0, 0], [1.5, 0.5, 0.0], "Z"))
    r = MR.repair(P, T, CELL)
    assert r.sheets == 2 and r.flats is not None and r.plates
    back = MR.Repaired.load(r.arrays())
    assert (back.closed, back.turned, back.sheets) == (r.closed, r.turned, r.sheets)
    q = np.random.default_rng(0).uniform(-0.2, 1.7, (400, 3))
    assert np.array_equal(back.distance(CELL)(q), r.distance(CELL)(q))


def test_a_closed_mesh_reads_as_before():
    """One closed piece: the same bits as the plain mesh distance."""
    P, T = mesh(box([0, 0, 0], [0.5, 0.4, 0.3]))
    q = np.random.default_rng(0).uniform(-0.2, 0.7, (400, 3))
    r = MR.repair(P, T, CELL)
    assert np.allclose(r.distance(CELL)(q), meshsdf.distance(P, T)[0](q), atol=1e-12)
    a, b = bake(P, T, r), bake(P, T, None)
    assert isinstance(a, B.BrickStore) and np.array_equal(a.levels[0].sdf, b.levels[0].sdf)


def test_a_hollow_piece_all_inside_out_stays_hollow():
    """Both walls of a box look the wrong way: both are turned, and the room in it stays empty."""
    P, T = mesh(box([0, 0, 0], [0.5] * 3, out=False), box([0.1] * 3, [0.4] * 3))
    r = MR.repair(P, T, CELL)
    assert r.turned == 2
    assert (np.sign(r.distance(CELL)(np.array([[0.25] * 3, [0.05] * 3, [0.6] * 3]))) == [1, -1, 1]).all()


def test_a_hollow_belongs_to_the_smallest_piece_around_it():
    """A hollow ball in a hollow room: its own room is cut from it, not from the walls."""
    P, T = mesh(box([0] * 3, [1.0] * 3), box([0.1] * 3, [0.9] * 3, out=False),
                box([0.3] * 3, [0.7] * 3), box([0.4] * 3, [0.6] * 3, out=False))
    r = MR.repair(P, T, CELL)
    assert r.turned == 0
    d = r.distance(CELL)(np.array([[0.05] * 3, [0.2] * 3, [0.35] * 3, [0.5] * 3]))
    assert (np.sign(d) == [-1, 1, -1, 1]).all()


def test_pieces_that_share_one_corner_are_told_apart():
    """A cap whose corner is on a box's corner is still a cap, and the box still a box."""
    P, T = mesh(box([0] * 3, [0.5] * 3), box([0.5] * 3, [0.54, 0.54, 0.52], "xXyYZ"))
    r = MR.repair(P, T, CELL)
    assert (r.closed, r.turned, r.sheets) == (1, 0, 0) and not r.thin
    assert (r.distance(CELL)(np.array([[0.25] * 3, [0.52, 0.52, 0.51]])) < 0).all()


def test_a_cap_with_one_side_the_wrong_way_still_gets_its_lid():
    P, T = mesh(box([0] * 3, [0.04, 0.04, 0.02], "xyYZ"), box([0] * 3, [0.04, 0.04, 0.02], "X", out=False), box([1, 0, 0], [1.5, 0.5, 0.5]))
    r = MR.repair(P, T, CELL)
    assert (r.closed, r.sheets) == (1, 0)
    assert r.distance(CELL)(np.array([[0.02, 0.02, 0.01]]))[0] < 0


def test_sheets_close_to_each_other_keep_their_own_plates():
    """Two sheets one cell apart: the front of one doesn't cut the other's plate away."""
    P, T = mesh(box([0, 0, 0], [0.5, 0.5, 0.0], "Z"), box([0, 0, CELL], [0.5, 0.5, CELL], "Z"))
    r = MR.repair(P, T, CELL)
    assert r.sheets == 2 and len(r.plates) == 2
    z = np.array([0.9, 0.5, -0.5, -1.0, -2.0, -2.6]) * CELL
    d = r.distance(CELL)(np.stack([np.full(6, 0.2), np.full(6, 0.3), z], 1))
    assert (d[:5] < 0).all() and d[5] > 0


def test_a_cap_too_large_for_a_fine_bake_is_closed_in_a_coarse_one():
    """Twelve cells across is a plate; in the view's coarser cells it is a few across and gets its lid."""
    P, T = mesh(box([0] * 3, [0.12, 0.12, 0.06], "xXyYZ"), box([1, 0, 0], [4, 3, 0.5]))
    r = MR.repair(P, T, CELL)
    q = np.array([[0.06, 0.06, 0.02]])
    for m in (r, MR.Repaired.load(r.arrays())):
        assert m.sheets == 1 and m.distance(CELL)(q)[0] > 0
        assert m.distance(3 * CELL)(q)[0] < 0


def test_textures_follow_a_turned_piece_and_a_plates_back():
    """The colors of an inside-out box look outward like its faces do, and a plate's back wears its front's."""
    B1, S = box([0] * 3, [0.5] * 3, out=False), box([1, 0, 0], [1.5, 0.5, 0.0], "Z")
    P, T = mesh(B1, S)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    part = M.C.Part(name="p", points=P, tris=T, uv=P[:, :2], texture=np.zeros((2, 2, 3), np.uint8), normals=np.repeat(n, 3, 0))
    r = MR.repair(P, T, CELL)
    d = r.dress(part, CELL)
    X = d.points[d.tris]
    face = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    mid = X.mean(1)
    inbox = mid[:, 0] < 0.75
    assert inbox.sum() == 12 and (np.einsum("ij,ij->i", face[inbox], mid[inbox] - 0.25) > 0).all()
    assert (np.einsum("ij,ikj->ik", face, d.normals[d.tris]) > 0).all()  # shading normals go with their faces
    assert np.allclose(d.uv[d.tris], X[..., :2])  # and every corner keeps its place in the texture
    back = X[~inbox & (face[:, 2] < 0)]
    assert len(back) == 2 and np.allclose(back[..., 2], -MR.PLATE_CELLS * CELL)
    closed = M.C.Part(name="p", points=P[:0], tris=T[:0], uv=P[:0, :2], texture=part.texture)
    assert MR.repair(*mesh(box([0] * 3, [0.5] * 3)), CELL).dress(closed, CELL) is closed


def test_a_crumpled_scrap_gets_no_lid_and_corners_hold_an_open_piece_together():
    """The pod's armor: faces that meet only at corners are one sheet, and a small scrap with a bent rim is a plate, since a
    lid would fold through it and fill the space around it."""
    a = box([0, 0, 0], [0.04, 0.04, 0], "Z")
    b = box([0.04, 0.04, 0], [0.08, 0.08, 0], "Z")
    r = MR.repair(*mesh(a, b), CELL)
    assert r.sheets == 1 and r.closed == 0
    bent = np.array([[0, 0, 0], [0.04, 0, 0.03], [0.04, 0.04, 0], [0, 0, 0], [0.04, 0.04, 0], [0, 0.04, 0.03]], float)
    r = MR.repair(*mesh(bent, box([1, 0, 0], [1.5, 0.5, 0.5])), CELL)
    assert (r.closed, r.sheets) == (0, 1)
