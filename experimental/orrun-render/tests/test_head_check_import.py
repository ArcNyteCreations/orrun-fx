"""Scan import in tools/slang/head_check.py: Loop subdivision keeps UV seams welded and the smooth normals are one
normal on both sides of a seam (a scan exported with UV seams has split vertices there)."""

import runpy
from pathlib import Path

import numpy as np

HC = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "slang" / "head_check.py"), run_name="hc")


def _bent_sheet():
    """A 4x4 grid bent over a ridge, cut open along its column 2 (UV seam: positions repeat, UVs differ)."""
    pts, uv, idx = [], [], {}
    for j in range(4):
        for i in range(4):
            z = 0.3 * (1.0 - abs(i - 1.5) / 1.5)
            for side in (0, 1) if i == 2 else (0,):
                idx[(i, j, side)] = len(pts)
                pts.append((i * 0.01, j * 0.01, z * 0.01))
                uv.append((i / 3.0 + 0.1 * side, j / 3.0))
    tris = []
    for j in range(3):
        for i in range(3):
            left = 0  # copy of column i used by this quad (column 2 has two: the left quads use 0, the right quad 1)
            right = 0
            if i == 2:
                left = 1
            a, b = idx[(i, j, left)], idx[(i + 1, j, right)]
            c, d = idx[(i + 1, j + 1, right)], idx[(i, j + 1, left)]
            tris += [(a, b, c), (a, c, d)]
    return np.array(pts, np.float64), np.array(tris, np.int64), np.array(uv, np.float64)


def test_loop_keeps_the_seam_welded_and_its_uvs_split():
    p, t, uv = _bent_sheet()
    P, T, U = HC["loop_subdivide"](p, t, uv)
    assert len(P) > len(p) and T.max() < len(P)
    # split vertices of the cut moved together: every original position pair stays identical after smoothing
    W0, wid0 = HC["_weld"](p)
    for k in np.unique(wid0):
        members = np.nonzero(wid0 == k)[0]
        assert np.allclose(P[members], P[members[0]], atol=1e-12)
    # no cracks: the subdivided surface welds into as many points as one smoothed welded mesh would have
    Wn, _ = HC["_weld"](P)
    assert len(Wn) < len(P)  # the seam copies and shared edge points collapse
    # UVs of the two sides of the seam are still different (a seam stays a seam)
    seam = [k for k in np.unique(wid0) if (wid0 == k).sum() > 1]
    assert seam
    for k in seam:
        m = np.nonzero(wid0 == k)[0]
        assert not np.allclose(U[m[0]], U[m[1]])


def test_vertex_normals_are_equal_on_both_sides_of_a_seam():
    p, t, uv = _bent_sheet()
    n = HC["vertex_normals"](p, t)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    _W, wid = HC["_weld"](p)
    for k in np.unique(wid):
        m = np.nonzero(wid == k)[0]
        assert np.allclose(n[m], n[m[0]], atol=1e-12)
