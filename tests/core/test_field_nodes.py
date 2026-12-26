# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling nodes (docs/FIELD_MODELING.md): exact shapes, seams, and the narrow-band mesher."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.field_nodes import field_geometry
from orrunfx.fields import mesh as M
from orrunfx.fields.mesh import mesh_field, split_quads
from orrunfx.fields.model import FieldError, FieldModel


def _engine() -> Engine:
    return Engine()


def _tris(g) -> tuple[np.ndarray, np.ndarray]:
    starts = g.prim_start
    assert np.all(np.diff(starts) == 3)
    return g.P, g.vertex_point.reshape(-1, 3)


def _closed(T: np.ndarray) -> bool:
    """Every edge is used once in each direction: closed, consistently wound, manifold."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = e[:, 0] * (T.max() + 1) + e[:, 1]
    rev = e[:, 1] * (T.max() + 1) + e[:, 0]
    return len(np.unique(key)) == len(key) and np.array_equal(np.sort(key), np.sort(rev))


def _volume(V, T) -> float:
    return float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0)


def _hull_with_port(e: Engine, seam="round", radius=0.015):
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "center": [0.011, 0.007, 0.003]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": seam, "radius": radius})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    e.create_node("field_to_mesh", "mesh", {"resolution": 96})
    e.connect("cut", "field", "mesh", "field")


def test_every_field_node_is_registered_with_help():
    names = [k for k, t in G.NODE_TYPES.items() if t.category == "field"]
    assert {"field_box", "field_sphere", "field_cylinder", "field_boolean", "field_groove", "field_shell",
            "field_mirror", "field_transform", "field_to_mesh"} <= set(names)
    for k in names:
        assert G.NODE_TYPES[k].help, k


def test_rotated_box_keeps_its_corners_sharp():
    e = _engine()
    e.create_node("field_box", "b", {"size": [1.0, 0.6, 0.4], "center": [0.013, 0.007, 0.003],
                                     "rotation": [0, 0, 17]})
    e.create_node("field_to_mesh", "m", {"resolution": 40})
    e.connect("b", "field", "m", "field")
    g = e.geometry("m")
    from orrunfx.fields.core import sdf

    R = sdf.rotation_matrix([0, 0, 17])
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.3, .3) for z in (-.2, .2)]) @ R.T + [.013, .007, .003]
    cell = (1.0 * abs(np.cos(np.radians(17))) + 0.6 * abs(np.sin(np.radians(17))) + 2 * 0.0) / 40
    worst = max(np.linalg.norm(g.P - c, axis=1).min() for c in corners)
    assert worst < 0.01 * cell, "corners land on the box's corners"
    V, T = _tris(g)
    assert _closed(T)
    assert _volume(V, T) == pytest.approx(0.24, rel=1e-3)


def test_subtract_with_fillet_is_closed_and_cut_faces_belong_to_the_cutter():
    e = _engine()
    _hull_with_port(e)
    g = e.geometry("mesh")
    V, T = _tris(g)
    assert _closed(T)
    shapes = set(g.attribs["prim"]["shape"])
    assert shapes == {"hull", "port"}
    bore = g.attribs["prim"]["shape"] == "port"
    centre = V[T[bore]].mean(axis=1)
    r = np.linalg.norm(centre[:, [0, 2]], axis=1)
    inner = np.abs(centre[:, 1]) < 0.25  # away from the filleted rims
    assert np.median(r[inner]) == pytest.approx(0.12, abs=0.003)
    n = g.attribs["point"]["N"]
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)


def test_round_seam_is_a_fillet_of_the_given_radius():
    """Two blocks in an L, round union of radius r: the inside corner becomes a quarter circle, whose middle
    is r (sqrt 2 - 1) from the corner line along the bisector."""
    r = 0.05
    a = FieldModel.build("a", {"kind": "box", "size": [1.0, 0.4, 0.2], "transform": {"translate": [0.3, 0.0, 0.1]}})
    b = FieldModel.build("b", {"kind": "box", "size": [0.2, 0.4, 1.0], "transform": {"translate": [-0.1, 0.0, 0.5]}})
    u = FieldModel.build("u", {"kind": "union", "children": ["a", "b"], "blend": "round", "radius": r}, [a, b])
    g = field_geometry(u, 160)
    # inside corner line: x = 0, z = 0.2, along y
    P = g.P
    d = np.stack([P[:, 0], P[:, 2] - 0.2], 1)
    on_bisector = (np.abs(d[:, 0] - d[:, 1]) < 0.004) & (d[:, 0] > 0) & (np.abs(P[:, 1]) < 0.15)
    assert on_bisector.sum() > 5
    gap = np.linalg.norm(d[on_bisector], axis=1)
    # the field itself: the arc's middle lies exactly on the surface
    p = np.array([[r - r / np.sqrt(2), 0.0, 0.2 + r - r / np.sqrt(2)]])
    assert abs(u.distance(p)[0]) < 1e-9
    # the mesh: within a quarter cell of it
    assert np.median(gap) == pytest.approx(r * (np.sqrt(2) - 1), abs=0.25 * (1.3 / 160))


def test_narrow_band_mesher_matches_the_dense_one():
    from orrunfx.fields.core.contour import contour

    a = FieldModel.build("a", {"kind": "box", "size": [1.0, 0.6, 0.4], "transform": {"rotate": [0, 0, 17]}})
    c = FieldModel.build("c", {"kind": "cylinder", "radius": 0.12, "height": 1.0, "transform": {"rotate": [90, 0, 0]}})
    f = FieldModel.build("f", {"kind": "subtract", "children": ["a", "c"], "blend": "chamfer", "radius": 0.03}, [a, c])
    lo, hi = f.bounds()
    V, Q, cell = mesh_field(f.distance, f.gradient, lo, hi, 64, lipschitz=f.lipschitz())
    T = split_quads(Q, V, f.distance)
    v2, t2 = contour(f.distance, f.gradient, lo, hi, cell)
    assert len(T) == len(t2)
    assert _volume(V, T) == pytest.approx(_volume(v2, t2), rel=1e-4)
    assert np.abs(f.distance(V)).max() < 0.2 * cell


def test_narrow_band_skips_empty_space():
    """Only blocks near the surface are sampled: a ball at 256 cells samples a small part of the dense grid."""
    f = FieldModel.build("s", {"kind": "sphere", "radius": 0.5})
    st: dict = {}
    V, Q, cell = mesh_field(f.distance, f.gradient, *f.bounds(), 384, stats=st)
    assert st["blocks_near"] < 0.2 * st["blocks"]
    assert st["corner_samples"] < 0.2 * 385**3
    assert _closed(split_quads(Q, V, f.distance))
    assert np.abs(f.distance(V)).max() < 0.1 * cell


def test_mesher_refuses_past_its_sample_limit(monkeypatch):
    monkeypatch.setattr(M, "MAX_CORNERS", 1000)
    f = FieldModel.build("s", {"kind": "sphere", "radius": 0.5})
    with pytest.raises(FieldError, match="lower the resolution"):
        mesh_field(f.distance, f.gradient, *f.bounds(), 64)


def test_quads_option_and_bounds_box_keep_the_mesh_closed():
    e = _engine()
    e.create_node("field_sphere", "s", {"radius": 0.5})
    e.create_node("field_to_mesh", "m", {"resolution": 48, "faces": "quads", "bounds": "box",
                                         "bounds_min": [-1, -1, 0.1], "bounds_max": [1, 1, 1]})
    e.connect("s", "field", "m", "field")
    g = e.geometry("m")
    assert np.all(np.diff(g.prim_start) == 4)
    assert g.P[:, 2].min() > 0.1 - 0.02
    assert "bounds" in set(g.attribs["prim"]["shape"])  # the flat cut is labelled as the bounds' face
    q = g.vertex_point.reshape(-1, 4)
    T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    assert _closed(T)


def test_half_space_needs_set_bounds():
    e = _engine()
    e.create_node("field_half_space", "h", {})
    e.create_node("field_to_mesh", "m", {"resolution": 16})
    e.connect("h", "field", "m", "field")
    with pytest.raises(CommandError, match="endless"):
        e.geometry("m")
    e.set_node_param("m", "bounds", "box")
    assert e.describe_geometry("m")["counts"]["prim"] > 0


def test_field_nodes_show_in_the_viewport_and_spreadsheet():
    e = _engine()
    _hull_with_port(e)
    e.set_node_flag("cut", "display", True)
    s = e.describe_geometry("cut")  # its brick store's surface points (one per surface cell): no mesh
    assert s["counts"]["point"] > 1000 and s["counts"]["prim"] == 0
    assert {a["name"] for a in s["attributes"]} >= {"P", "N", "shape"}
    e.set_node_flag("port", "template", True)
    assert e.node_status(0.0)["display"] == "cut"


def test_ops_shell_mirror_array_radial_groove_transform_cook():
    e = _engine()
    e.create_node("field_box", "plate", {"size": [0.4, 0.4, 0.05]})
    e.create_node("field_box", "line", {"size": [1.0, 0.001, 1.0], "center": [0, 0.05, 0]})
    e.create_node("field_groove", "panel", {"depth": 0.004, "width": 0.0015})
    e.connect("plate", "field", "panel", "field")
    e.connect("line", "field", "panel", "guide")
    e.create_node("field_cylinder", "bolt", {"radius": 0.01, "height": 0.08, "center": [0.15, 0, 0]})
    e.create_node("field_radial", "bolts", {"count": 8, "axis": "z"})
    e.connect("bolt", "field", "bolts", "field")
    e.create_node("field_boolean", "drill", {"mode": "subtract", "seam": "chamfer", "radius": 0.002})
    e.connect("panel", "field", "drill", "a")
    e.connect("bolts", "field", "drill", "b")
    e.create_node("field_mirror", "sym", {"axis": "x"})
    e.connect("drill", "field", "sym", "field")
    e.create_node("field_transform", "lift", {"translate": [0, 0, 1], "rotate": [0, 0, 45], "scale": 2.0})
    e.connect("sym", "field", "lift", "field")
    e.create_node("field_shell", "wall", {"thickness": 0.06})
    e.connect("lift", "field", "wall", "field")
    e.create_node("field_array", "row", {"count": 2, "step": [2.0, 0, 0]})
    e.connect("wall", "field", "row", "field")
    e.create_node("field_to_mesh", "m", {"resolution": 400})  # features down to a few cells across
    e.connect("row", "field", "m", "field")
    g = e.geometry("m")
    _, T = _tris(g)
    assert _closed(T)
    assert set(g.attribs["prim"]["shape"]) >= {"plate", "bolt"}
    assert g.P[:, 2].mean() == pytest.approx(1.0, abs=0.01)


def test_bad_values_are_refused_with_the_reason():
    e = _engine()
    with pytest.raises(CommandError):
        e.create_node("field_box", "b", {"size": [1, -1, 1]})
    e.create_node("field_boolean", "u", {})
    e.create_node("field_to_mesh", "m", {})
    e.connect("u", "field", "m", "field")
    with pytest.raises(CommandError, match="nothing is wired"):
        e.geometry("m")


def test_boolean_with_only_a_passes_it_through():
    e = _engine()
    e.create_node("field_sphere", "s", {})
    e.create_node("field_boolean", "u", {"mode": "subtract"})
    e.connect("s", "field", "u", "a")
    assert e.describe_geometry("u")["counts"]["prim"] == e.describe_geometry("s")["counts"]["prim"]


def test_same_graph_meshes_the_same_everywhere():
    a, b = _engine(), _engine()
    for e in (a, b):
        _hull_with_port(e)
    ga, gb = a.geometry("mesh"), b.geometry("mesh")
    assert np.array_equal(ga.P, gb.P)
    assert np.array_equal(ga.vertex_point, gb.vertex_point)


def test_field_graph_saves_and_loads(tmp_path):
    e = _engine()
    _hull_with_port(e)
    path = tmp_path / "hull.orrun"
    e.save_scene(str(path))
    f = _engine()
    f.load_scene(str(path))
    assert f.describe_geometry("mesh") == e.describe_geometry("mesh")
