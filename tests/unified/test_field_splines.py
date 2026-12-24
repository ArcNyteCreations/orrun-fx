# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves and sweeps (docs/plans/modeling-build.md acceptance 5 and 7): Bezier = de Casteljau, sweep distance vs
a dense polyline reference, taper radii exact at the ends, snapped points on the surface, curve deform, edits."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import curves as CV


def _bern(p0, p1, p2, p3, t):
    t = t[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def test_bezier_matches_the_bernstein_form():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(4, 3))
    t = np.linspace(0, 1, 50)
    assert np.abs(CV.bezier(*P, t) - _bern(*P, t)).max() < 1e-12


def _curve(e, pts, **params):
    e.create_node("field_spline", "c", {"points": json.dumps(CV.recalc([CV.point(p) for p in pts])), **params})
    return e.field("c")


def test_circle_sweep_matches_a_dense_polyline_reference():
    e = Engine()
    pts = [[0, 0, 0], [0.1, 0.05, 0], [0.2, 0.0, 0.05], [0.3, 0.02, 0.0]]
    f = _curve(e, pts, radius=0.01, resolution=24)
    P = CV.sample(CV.recalc([CV.point(p) for p in pts]), False, "bezier", 400)[0]
    rng = np.random.default_rng(1)
    q = rng.uniform([-0.02, -0.04, -0.04], [0.32, 0.09, 0.09], (3000, 3))
    seg_a, seg_b = P[:-1], P[1:]
    ab = seg_b - seg_a
    t = np.clip(np.einsum("nkj,kj->nk", q[:, None] - seg_a[None], ab) / np.einsum("kj,kj->k", ab, ab), 0, 1)
    ref = np.linalg.norm(q[:, None] - (seg_a[None] + t[..., None] * ab[None]), axis=2).min(1) - 0.01
    near = np.abs(ref) < 0.02
    cell = 0.32 / 128
    assert np.abs(f.distance(q[near]) - ref[near]).max() < 0.5 * cell


def test_taper_radius_is_exact_at_the_ends():
    e = Engine()
    f = _curve(e, [[0, 0, 0], [0.3, 0, 0]], radius=0.02, taper=0.5, caps="flat")
    mid0, mid1 = np.array([[0.001, 0.0, 0.0]]), np.array([[0.3, 0.0, 0.0]])
    # on the end faces' rims: radius 0.02 at the start, 0.01 at the end
    assert abs(f.distance(np.array([[0.0005, 0.02, 0.0]]))[0]) < 2e-4
    assert abs(f.distance(np.array([[0.2995, 0.01, 0.0]]))[0]) < 2e-4
    assert f.distance(mid0)[0] < 0 and f.distance(mid1)[0] <= 1e-9


def test_rect_and_custom_profiles_and_twist():
    e = Engine()
    f = _curve(e, [[0, 0, 0], [0.3, 0, 0]], profile="rect", width=0.04, height=0.01, caps="flat", type="poly")
    assert f.distance(np.array([[0.15, 0.0, 0.0]]))[0] == pytest.approx(-0.005, abs=1e-4)
    e.set_node_param("c", "twist", 90.0)
    g = e.field("c")
    # a quarter turn at the far end: the wide side now points along z
    assert g.distance(np.array([[0.2999, 0.0, 0.018]]))[0] < 0
    e.set_node_param("c", "profile", "custom")
    e.set_node_param("c", "shape", "[[-0.01,-0.01],[0.01,-0.01],[0,0.01]]")
    assert e.field("c").distance(np.array([[0.15, 0.0, 0.0]]))[0] < 0


def test_curve_sweep_keeps_a_distance_bound():
    from orrunfx.fields.filters import measure

    e = Engine()
    f = _curve(e, [[0, 0, 0], [0.1, 0.08, 0], [0.2, 0.0, 0.06]], radius=0.01, taper=0.3, twist=180.0)
    assert measure(f, cell=0.003)["lipschitz_excess"] <= 0.05


def test_edits_add_extrude_subdivide_delete_cyclic_reverse_handle():
    e = Engine()
    e.curve_new("c", [[0, 0, 0], [0.1, 0, 0]])
    e.curve_edit("c", "extrude", co=[0.2, 0.05, 0])
    e.curve_edit("c", "add", co=[-0.1, 0, 0], at=0)
    assert len(e.curve_points("c")["points"]) == 4
    before = CV.sample(e.curve_points("c")["points"], False, "bezier", 64)[0]
    e.curve_edit("c", "subdivide", indices=[1, 2])
    pts = e.curve_points("c")["points"]
    assert len(pts) == 5
    after = CV.sample(pts, False, "bezier", 64)[0]
    # the shape is kept: every sample of the new curve lies on the old one
    d = np.linalg.norm(after[:, None] - before[None], axis=2).min(1)
    assert d.max() < 2e-3
    e.curve_edit("c", "delete", indices=[2])
    assert len(e.curve_points("c")["points"]) == 4
    e.curve_edit("c", "cyclic")
    assert e.curve_points("c")["cyclic"]
    first = e.curve_points("c")["points"][0]["co"]
    e.curve_edit("c", "reverse")
    assert e.curve_points("c")["points"][-1]["co"] == first
    e.curve_edit("c", "handle", indices=[0], handle="vector")
    assert e.curve_points("c")["points"][0]["handle"] == "vector"
    e.curve_edit("c", "move", indices=[1], right=[0.0, 0.1, 0.0])
    assert e.curve_points("c")["points"][1]["handle"] in ("aligned", "free")
    e.curve_edit("c", "set", indices=[0], radius=2.0, tilt=30.0)
    assert e.curve_points("c")["points"][0]["radius"] == 2.0
    e.undo()
    assert e.curve_points("c")["points"][0]["radius"] == 1.0
    with pytest.raises(CommandError):
        e.curve_edit("c", "move", indices=[99], co=[0, 0, 0])


def test_snap_puts_points_on_the_surface_within_a_quarter_cell():
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.2})
    e.curve_new("c", [[0.3, 0.0, 0.0], [0.0, 0.25, 0.1], [-0.1, 0.0, 0.3]])
    e.curve_edit("c", "snap", target="ball")
    P = np.array([p["co"] for p in e.curve_points("c")["points"]])
    cell = 0.4 / 128
    assert np.abs(np.linalg.norm(P, axis=1) - 0.2).max() < 0.25 * cell


def test_draw_fits_a_freehand_stroke():
    e = Engine()
    e.curve_new("c")
    t = np.linspace(0, np.pi, 200)
    stroke = np.stack([np.cos(t) * 0.1, np.sin(t) * 0.1, np.zeros_like(t)], 1)
    e.curve_edit("c", "draw", samples=stroke.tolist(), tolerance=0.002)
    pts = e.curve_points("c")["points"]
    assert 4 <= len(pts) < 40
    S = CV.sample(pts, False, "bezier", 32)[0]
    assert np.abs(np.linalg.norm(S[:, :2], axis=1) - 0.1).max() < 0.004


def test_curve_deform_lays_a_cylinder_on_the_curve():
    e = Engine()
    e.curve_new("path", [[0, 0, 0], [0.15, 0.1, 0], [0.3, 0.0, 0]])
    e.create_node("field_cylinder", "rod", {"radius": 0.01, "height": 0.2, "rotation": [0, 90, 0],
                                            "center": [0.1, 0, 0]})
    e.create_node("field_curve_deform", "cd", {"axis": "x"})
    e.connect("rod", "field", "cd", "field")
    e.connect("path", "field", "cd", "curve")
    f = e.field("cd")
    P, _, _, _ = CV.sample(e.curve_points("path")["points"], False, "bezier", 64)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    on = P[(s > 0.02) & (s < 0.18)]
    cell = 0.3 / 128
    assert np.abs(f.distance(on) + 0.01).max() < cell


@pytest.mark.parametrize("bad", [None, [None, 0, 0], [0, 0], [0, 0, float("nan")], "abc"])
def test_a_point_that_is_no_place_is_refused(bad):
    e = Engine()
    with pytest.raises(CommandError, match="three numbers"):
        e.curve_new("c", [bad, [1, 0, 0]])
    assert not (e.scene.graph or {}).get("nodes")
    e.curve_new("c")
    before = e.curve_points("c")
    for op in ({"op": "add", "co": bad}, {"op": "move", "indices": [0], "co": bad}, {"op": "move", "indices": [0], "left": bad}):
        if bad is not None:  # (None: not given)
            with pytest.raises(CommandError, match="three numbers|must be list"):
                e.curve_edit("c", **op)
    assert e.curve_points("c") == before


@pytest.mark.parametrize("points", ["[[0, 0], [1, 0, 0]]", "[null]", "[[NaN, 0, 0]]", '[{"left": [0, 0, 0]}]'])
def test_a_nodes_bad_point_is_a_graph_error(points):
    from orrunfx.core.curve_nodes import curve_points
    from orrunfx.core.nodegraph import GraphError

    with pytest.raises(GraphError, match="spline"):
        curve_points("spline", points)
