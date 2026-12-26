# SPDX-License-Identifier: GPL-3.0-or-later
"""NURBS curves and surfaces against exact answers and scipy (docs/plans/modeling-round-two.md part D)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import curves as CV
from orrunfx.fields.core import nurbs as NB

P = np.random.default_rng(1).uniform(-0.3, 0.3, (4000, 3))


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("kind", ["endpoint", "uniform"])
def test_the_basis_is_scipys(order, kind):
    n = 9
    U = NB.knots(n, order, kind)
    t = np.linspace(U[order - 1], U[n], 401)[:-1]
    s = NB.span_of(U, order, t)
    for der in (0, 1, 2):
        B = np.zeros((len(t), n))
        np.put_along_axis(B, s[:, None] - order + 1 + np.arange(order), NB.basis(U, order, t, s, der), 1)
        ref = np.stack([np.nan_to_num(BSpline(U, np.eye(n)[i], order - 1)(t, nu=der)) for i in range(n)], 1)
        assert np.abs(B - ref).max() <= 1e-12 * max(1.0, np.abs(ref).max())
        assert np.abs(B.sum(1) - (der == 0)).max() <= 1e-12 * max(1.0, np.abs(ref).max())


def test_nine_points_make_an_exact_circle():
    s = np.sqrt(0.5)
    ring = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]]
    pts = [{**CV.point([*c, 0.0]), "weight": 1.0 if i % 2 == 0 else s} for i, c in enumerate(ring)]
    U = [0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1]
    C = CV.sample(pts, False, "nurbs", 50, 3, U)[0]
    assert np.abs(np.linalg.norm(C, axis=1) - 1.0).max() < 1e-12


def test_subdividing_keeps_the_curve():
    rng = np.random.default_rng(3)
    pts = [
        {**CV.point(c, 1 + 0.1 * i, 10.0 * i), "weight": 1.0 + i % 3} for i, c in enumerate(rng.uniform(-1, 1, (7, 3)))
    ]
    new, U, order = CV.subdivide_nurbs(pts, range(7), 4)
    assert len(new) == 13 and order == 4
    a, b = CV.nurbs_of(pts, False, 4), CV.nurbs_of(new, False, 4, U)
    t = np.linspace(0, 1, 500)
    assert np.abs(NB.curve(a[0], a[1], a[2], 4, t) - NB.curve(b[0], b[1], b[2], 4, t)).max() < 1e-10


def test_a_curve_still_works_after_subdividing_it_in_any_type():
    e = Engine()
    c = e.curve_new("c", [[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0]])["node"]
    e.curve_edit(c, "type", kind="nurbs")
    a = CV.nurbs_of(e.curve_points(c)["points"], False, 4)
    e.curve_edit(c, "subdivide", [0, 1])  # three points: the curve is of order 3 whatever the node says
    d = e.curve_points(c)
    b = CV.nurbs_of(d["points"], False, d["order"], d["knots"])
    t = np.linspace(0, 1, 200)
    assert a[3] == b[3] == 3
    assert np.abs(NB.curve(a[0], a[1], a[2], 3, t) - NB.curve(b[0], b[1], b[2], 3, t)).max() < 1e-10
    for kind in ("bezier", "nurbs"):
        e.curve_edit(c, "type", kind=kind)
        e.curve_edit(c, "subdivide", [0, 1])
        assert e.curve_points(c)["points"] and e.field(c) is not None
    e.curve_edit(c, "type", kind="bezier")
    e.curve_edit(c, "subdivide")
    e.curve_edit(c, "type", kind="nurbs")
    assert e.field(c) is not None


def test_a_closed_curve_is_smooth_where_it_closes():
    pts = [CV.point(c) for c in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.5])]
    C = CV.sample(pts, True, "nurbs", 200)[0]
    assert np.allclose(C[0], C[-1], atol=0)
    a, b = C[1] - C[0], C[-1] - C[-2]
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) > 0.9999


def test_spheres_tori_and_tubes_are_exact_distances():
    e = Engine()
    for shape, ref in (
        ("sphere", np.linalg.norm(P, axis=1) - 0.1),
        ("torus", np.hypot(np.hypot(P[:, 0], P[:, 1]) - 0.1, P[:, 2]) - 0.03),
        ("tube", np.hypot(np.abs(np.hypot(P[:, 0], P[:, 1]) - 0.1), np.maximum(np.abs(P[:, 2]) - 0.1, 0)) - 0.005),
    ):
        n = e.nurbs_new("s", shape)["node"]
        e.set_node_param(n, "thickness", 0.01 if shape == "tube" else 0.0)
        e.set_node_param(n, "depth", 0.2)
        assert np.abs(e.field(n).distance(P) - ref).max() < 1e-6, shape


def test_points_as_far_from_one_side_as_from_another():
    """A torus's core circle and a ball's axis, where Newton's steps have almost nothing to go by."""
    e = Engine()
    r = np.random.default_rng(0)
    a = r.uniform(0, 2 * np.pi, 5000)
    core = np.c_[0.1 * np.cos(a), 0.1 * np.sin(a), 0 * a]
    axis = np.c_[np.zeros((2000, 2)), r.uniform(-0.09, 0.09, 2000)]
    for shape, p in (("torus", core + r.normal(0, 1e-4, core.shape)), ("torus", core + r.normal(0, 1e-3, core.shape)),
                     ("sphere", axis), ("sphere", r.normal(0, 1e-3, (2000, 3)))):  # fmt: skip
        n = e.nurbs_new("s", shape)["node"]
        e.set_node_param(n, "thickness", 0.0)
        want = np.hypot(np.hypot(p[:, 0], p[:, 1]) - 0.1, p[:, 2]) - 0.03
        want = want if shape == "torus" else np.linalg.norm(p, axis=1) - 0.1
        f = e.field(n)
        assert np.abs(f.distance(p) - want).max() < 1e-9
        assert np.abs(f.recipe().distance(p) - want).max() < 1e-9  # numpy too


def test_wavy_sheets_against_a_dense_search():
    for seed in range(3):
        r = np.random.default_rng(seed)
        s = NB.sheet(0.4, 0.4, 6, 6)
        Q = np.array(s["points"])
        Q[:, 2] = r.uniform(-0.08, 0.08, 36)
        S = NB.Surface({**s, "points": Q.tolist(), "thickness": 0.01})
        p = r.uniform([-0.2, -0.2, -0.12], [0.2, 0.2, 0.12], (3000, 3))
        g = np.linspace(0, 1, 500)
        near = cKDTree(S.derivs(np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2), 0)[0]).query(p)[0]
        assert (S.distance(p) + 0.005 <= near + 1e-5).all()  # nothing on the surface is nearer than what it found


def test_scaling_weights_keeps_a_ball_round():
    e = Engine()
    n = e.nurbs_new("s", "sphere")["node"]
    e.set_node_param(n, "thickness", 0.0)
    d = e.field(n).distance(P)
    e.nurbs_edit(n, "weight", list(range(45)), factor=1.25)
    assert np.abs(e.field(n).distance(P) - d).max() < 1e-9
    e.nurbs_edit(n, "weight", [0], factor=1.25)  # a pole: round about its axis still
    a = np.linspace(0, 2 * np.pi, 50)
    ring = np.c_[0.04 * np.cos(a), 0.04 * np.sin(a), np.full(50, -0.08)]
    assert np.ptp(e.field(n).distance(ring)) < 1e-9


def test_a_bent_sheet_is_as_far_as_the_nearest_point_a_search_finds():
    e = Engine()
    n = e.nurbs_new("s", "sheet")["node"]
    e.nurbs_edit(n, "move", [5, 6], by=[0, 0, 0.15])
    e.nurbs_edit(n, "move", [9], by=[0.03, 0, -0.1])
    e.nurbs_edit(n, "weight", [9], weight=4.0)
    s = NB.Surface({**e.nurbs_points(n), "thickness": 0.01})
    u = np.linspace(0, 1, 301)
    uv = np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)
    S = s.derivs(uv, 0)[0]
    p = P[:150]
    want = []
    for q in p:
        i = np.argmin(((S - q) ** 2).sum(1))
        r = minimize(lambda x, q=q: float(((s.derivs(x[None], 0)[0][0] - q) ** 2).sum()), uv[i], bounds=[(0, 1)] * 2,
                     method="L-BFGS-B", options={"ftol": 1e-16, "gtol": 1e-12})  # fmt: skip
        want.append(np.sqrt(min(r.fun, ((S[i] - q) ** 2).sum())) - 0.005)
    assert np.abs(e.field(n).distance(p) - want).max() < 1e-5


def test_edits_keep_a_ball_closed_and_an_inserted_row_keeps_the_shape():
    e = Engine()
    n = e.nurbs_new("s", "sphere")["node"]
    e.set_node_param(n, "thickness", 0.0)
    d = e.field(n).distance(P)
    e.nurbs_edit(n, "insert", [0], along="u")
    r = e.nurbs_edit(n, "insert", [2], along="v")
    assert (r["nu"], r["nv"]) == (10, 6)
    assert np.abs(e.field(n).distance(P) - d).max() < 1e-9
    e.nurbs_edit(n, "move", [1], by=[0.01, 0, -0.02])  # a seam point: its twin goes along
    e.nurbs_edit(n, "weight", [1], weight=2.0)
    assert e.nurbs_points(n)["closed"]
    assert e.field(n).distance(np.zeros((1, 3)))[0] < 0


def test_what_cannot_be_done_is_said():
    e = Engine()
    n = e.nurbs_new("s", "sheet")["node"]
    e.set_node_param(n, "thickness", 0.0)
    assert e.field(n) is None
    assert "open edges" in str(e.node_status()["nodes"][n])
    with pytest.raises(CommandError, match="indices"):
        e.nurbs_edit(n, "move", [99], by=[0, 0, 1])
    c = e.curve_new("c", [[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]])["node"]
    e.curve_edit(c, "type", kind="nurbs")
    e.curve_edit(c, "subdivide")
    assert e.curve_points(c)["knots"] != "endpoint"
    e.curve_edit(c, "delete", [1])
    assert e.curve_points(c)["knots"] == "endpoint"
    e.curve_edit(c, "cyclic")
    with pytest.raises(CommandError, match="open it first"):
        e.curve_edit(c, "subdivide")
    with pytest.raises(CommandError, match="weight"):
        e.curve_edit(c, "set", [0], weight=0)
