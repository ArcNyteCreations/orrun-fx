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
    assert r.sheets == 2 and r.flats is not None and r.plates is not None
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
