# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H6b: overlapping scales that never pass through each other, at rest and when the skin bends."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.hair import Strands
from orrunfx.hair.grow import scatter_roots
from orrunfx.hair.scales import layer_scales, plates_cross


def _patch(count=300, even=True):
    e = Engine()
    e.create_node("grid", "body", {"size": [0.2, 0.2, 0], "rows": 41, "columns": 41})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1, "even": even})
    e.create_node("groom_fibres", "groom", {"kind": "scale", "flow": [1.0, 0.0, 0.0]})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    return e


def _bend(st: Strands, R: float):
    """Wrap a flat patch (skin up, +z) onto the inside of a cylinder of radius R about y: the skin goes concave
    and the scales crowd together, each turning rigidly with the skin under its root."""
    off = st.offsets
    P, N = st.points.astype(np.float64), st.normal.astype(np.float64)
    skin_n = np.zeros((len(st), 3))
    for s in range(len(st)):
        r = P[off[s]].copy()
        c, si = np.cos(r[0] / R), np.sin(r[0] / R)
        M = np.array([[c, 0, -si], [0, 1, 0], [si, 0, c]])
        P[off[s]:off[s + 1]] = np.array([R * si, r[1], R - R * c]) + (P[off[s]:off[s + 1]] - r) @ M.T
        N[off[s]:off[s + 1]] = N[off[s]:off[s + 1]] @ M.T
        skin_n[s] = M @ [0.0, 0.0, 1.0]
    return Strands(P.astype(np.float32), st.counts, st.width, N.astype(np.float32), st.kind, st.root_tri,
                   st.root_uvw, st.ids), skin_n


def test_scales_never_pass_through_at_rest_or_bent():
    """Gate: scales overlap at rest and when posed, and no plate passes through another."""
    st = Strands.from_geometry(_patch().geometry("groom"))
    up = np.tile([0.0, 0.0, 1.0], (len(st), 1))
    assert plates_cross(st) > 0  # the groom alone lets them cut through each other
    out, rep = layer_scales(st, up)
    assert plates_cross(out) == 0 and rep["crowded"] == 0
    assert rep["max_lift_deg"] < 15.0  # they lie nearly flat, as scales do
    for R in (0.1, 0.05):
        posed, skin_n = _bend(st, R)
        assert plates_cross(posed) > 50  # bending crowds them
        out, rep = layer_scales(posed, skin_n)
        assert plates_cross(out) == 0 and rep["crowded"] == 0, R
        assert rep["max_lift_deg"] < 20.0
    # lifting turns plates about their roots: roots stay, lengths stay
    off = st.offsets
    assert np.allclose(out.points[off[:-1]], posed.points[off[:-1]], atol=1e-6)
    seg = lambda s: np.linalg.norm(s.points[off[1:] - 1] - s.points[off[:-1]], axis=1)
    assert np.allclose(seg(out), seg(posed), rtol=1e-5)


def test_side_by_side_scales_narrow_and_top_ones_rise():
    st = Strands.from_geometry(_patch().geometry("groom"))
    out, rep = layer_scales(st, np.tile([0.0, 0.0, 1.0], (len(st), 1)), min_width=0.5)
    w = out.prim_extra["width_scale"]
    assert rep["narrowed"] > 0 and w.min() >= 0.5 - 1e-6 and w.max() == 1.0
    assert rep["lifted"] > 0


def test_even_roots_are_evenly_spaced():
    from scipy.spatial import cKDTree

    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    T = np.array([[0, 1, 2], [0, 2, 3]])
    d = {}
    for even in (False, True):
        r = scatter_roots(P, T, 500, seed=3, even=even)
        assert len(r.positions) == 500
        d[even] = cKDTree(r.positions).query(r.positions, 2)[0][:, 1]
    assert d[True].min() > 4 * d[False].min()  # no two follicles on top of each other
    assert d[True].std() / d[True].mean() < 0.5 * d[False].std() / d[False].mean()


def test_scale_layering_node():
    e = _patch(200)
    e.create_node("hair_scales", "layers", {})
    e.connect("groom", "fibres", "layers", "fibres")
    e.connect("body", "geometry", "layers", "body")
    st = Strands.from_geometry(e.geometry("layers"))
    assert plates_cross(st) == 0
    assert "width_scale" in st.prim_extra and "crowded" in st.prim_extra
    # other kinds pass through untouched
    e2 = Engine()
    e2.create_node("sphere_mesh", "body", {"radius": 0.1})
    e2.create_node("hair_roots", "roots", {"count": 50})
    e2.create_node("groom_fibres", "groom", {"kind": "fur"})
    e2.create_node("hair_scales", "layers", {})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin"), ("groom", "fibres", "layers", "fibres")]:
        e2.connect(*a)
    assert np.array_equal(Strands.from_geometry(e2.geometry("layers")).points,
                          Strands.from_geometry(e2.geometry("groom")).points)


@pytest.mark.parametrize("path", ["g.usda", "g.npz"])
def test_narrowed_scales_export_narrow(tmp_path, path):
    e = _patch(200)
    e.create_node("hair_scales", "layers", {})
    e.connect("groom", "fibres", "layers", "fibres")
    st = Strands.from_geometry(e.geometry("layers"))
    if path.endswith("npz"):
        from orrunfx.hair.splats import fibre_gaussians

        g = fibre_gaussians(st)
        assert g.scales[:, 1].min() < 0.75 * g.scales[:, 1].max()
    else:
        res = e.export_hair("layers", str(tmp_path / path))
        assert res["ribbons"] == 200


def test_scale_layering_passes_a_mesh_through():
    """A mesh wired into Scale Layering (no fibres among its prims) comes out unchanged instead of failing
    (UI monkey, issue 193)."""
    e = Engine()
    e.create_node("grid", "body", {})
    e.create_node("hair_scales", "sc", {})
    e.connect("body", "geometry", "sc", "fibres")
    e.connect("body", "geometry", "sc", "body")
    assert e.geometry("sc").count("prim") == e.geometry("body").count("prim")
