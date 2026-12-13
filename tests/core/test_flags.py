# SPDX-License-Identifier: GPL-3.0-or-later
"""Display, bypass and template flags and node status badges (docs/NODE_GRAPH.md "Flags and badges")."""

import numpy as np
import pytest

from orrunfx.app import geo_overlay as O
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.core.geometry import Geometry


@pytest.fixture
def eng():
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 3, "columns": 3})
    e.create_node("transform_geometry", "t", {"translate": [0, 0, 1]})
    e.connect("g", "geometry", "t", "geometry")
    e.create_node("attribute_create", "a", {"name": "foo", "value": [1, 0, 0]})
    e.connect("t", "geometry", "a", "geometry")
    return e


def test_commands_are_mcp_tools():
    assert "set_node_flag" in COMMANDS and "get_node_status" in COMMANDS


def test_display_is_one_node_at_a_time(eng):
    eng.set_node_flag("t", "display")
    eng.set_node_flag("a", "display")
    st = eng.get_node_status()
    assert st["display"] == "a"
    assert st["nodes"]["a"]["display"] and not st["nodes"]["t"]["display"]
    eng.set_node_flag("a", "display", False)
    assert eng.get_node_status()["display"] is None
    eng.undo()
    assert eng.get_node_status()["display"] == "a"


def test_bypass_passes_the_input_through(eng):
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(1.0)
    eng.set_node_flag("t", "bypass")
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(0.0)  # as if the transform were not there
    assert eng.geometry("a").has_attrib("point", "foo")
    eng.set_node_flag("t", "bypass", False)
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(1.0)
    assert "flags" not in eng.scene.graph["nodes"]["t"]  # cleared flags leave no trace in the file


def test_bypass_with_no_input_gives_empty_geometry():
    e = Engine()
    e.create_node("transform_geometry", "t", {})
    e.set_node_flag("t", "bypass")
    assert e.geometry("t").count("point") == 0


def test_flags_refuse_nonsense(eng):
    with pytest.raises(CommandError, match="unknown flag"):
        eng.set_node_flag("t", "freeze")
    with pytest.raises(CommandError):
        eng.set_node_flag("nope", "bypass")
    solver = next((k for k, n in eng.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].category == "solver"), None)
    if solver is None:
        eng.set_tank([-1, -1, 0], [1, 1, 1])
        solver = next(k for k, n in eng.scene.graph["nodes"].items()
                      if G.NODE_TYPES[n["type"]].category == "solver")
    with pytest.raises(CommandError, match="cannot be bypassed"):
        eng.set_node_flag(solver, "bypass")
    with pytest.raises(CommandError, match="display"):
        eng.set_node_flag(solver, "display")


def test_flags_survive_save_and_describe(eng, tmp_path):
    eng.set_node_flag("g", "template")
    eng.set_node_flag("a", "display")
    d = eng.get_node("g")["flags"]
    assert d == {"display": False, "bypass": False, "template": True}
    path = tmp_path / "s.orrun"
    eng.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    st = e2.get_node_status()
    assert st["display"] == "a" and st["nodes"]["g"]["template"]


def test_deleting_the_displayed_node_clears_display(eng):
    eng.set_node_flag("a", "display")
    eng.delete_node("a")
    assert eng.get_node_status()["display"] is None
    assert "display" not in eng.scene.graph


def test_status_names_the_broken_node_and_waits_downstream(eng):
    eng.create_node("attribute_promote", "bad", {"name": "missing"})
    eng.connect("a", "geometry", "bad", "geometry")
    eng.create_node("blast", "after", {})
    eng.connect("bad", "geometry", "after", "geometry")
    st = eng.get_node_status()["nodes"]
    assert st["bad"]["error"] and "missing" in st["bad"]["error"]
    assert st["after"]["upstream_error"] == "bad" and not st["after"]["error"]
    assert not st["a"]["error"] and not st["a"]["upstream_error"]


def test_status_marks_time_dependent_nodes_and_their_downstream(eng):
    st = eng.get_node_status()["nodes"]
    assert not any(s["time_dependent"] for s in st.values())
    eng.set_expression("t", "translate", "F * 0.1", component="z")
    st = eng.get_node_status(frame=10)["nodes"]
    assert st["t"]["time_dependent"] and st["a"]["time_dependent"] and not st["g"]["time_dependent"]
    assert eng.geometry("a", frame=10).P[:, 2].max() == pytest.approx(1.0)


# -- what the viewport draws -------------------------------------------------------------------------
def test_overlay_build_faces_edges_and_points():
    grid = Geometry.from_polys(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [5, 5, 5]], float),
                               [[0, 1, 2, 3]])
    m = O.build(grid, "g")
    assert m.tris.shape == (2, 3)
    assert len(m.edges) == 8  # four edges as pairs
    assert len(m.crosses) == 1  # the loose point
    assert O.build(None) is None and O.build(Geometry()) is None


def test_overlay_draws_objects_as_boxes():
    pts = Geometry.from_points(np.array([[0, 0, 0], [1, 1, 1]], float))
    pts.set_attrib("point", "scale", np.array([[0.1, 0.2, 0.3]] * 2))
    m = O.build(pts)
    assert len(m.boxes) == 2 * 24 and len(m.crosses) == 0
    assert m.boxes[:, 2].max() == pytest.approx(1.3)


def test_thick_lines_are_the_same_width_in_pixels_at_any_depth():
    vp = np.eye(4)
    vp[3] = [0, 0, -1, 0]  # perspective: w = -z
    pts = np.array([[-0.5, 0, -1], [0.5, 0, -1], [-0.5, 0, -10], [0.5, 0, -10]], float)
    tris = O.thick_line_tris(vp, pts, width_px=6, w_px=1000, h_px=500)
    assert tris.shape == (12, 3)
    for seg in tris.reshape(2, 6, 3):
        height_px = (seg[:, 1].max() - seg[:, 1].min()) * 500 / 2
        assert height_px == pytest.approx(6, rel=1e-6)


def test_thick_lines_clip_at_the_camera():
    vp = np.eye(4)
    vp[3] = [0, 0, -1, 0]
    behind = np.array([[0, 0, 1], [1, 0, 2]], float)
    assert len(O.thick_line_tris(vp, behind, 4, 100, 100)) == 0
    across = np.array([[0, 0, 1], [0, 0, -2]], float)
    t = O.thick_line_tris(vp, across, 4, 100, 100)
    assert len(t) == 6 and np.isfinite(t).all()


def test_a_bypassed_unwired_field_node_shows_no_geometry():
    """UI monkey seed 2: a bypassed field node with nothing wired in passes None on; showing it (as a
    template) must give empty geometry, not crash."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_curve", "fc")
    e.set_node_flag("fc", "bypass", True)
    assert e.geometry("fc").count("point") == 0


def test_overlay_streams_a_huge_cloud_per_camera(monkeypatch):
    """A cloud over MAX_DRAW_POINTS is drawn from a streamed LOD (never its first N points): a near camera
    gets the points near it, and the camera's crosses stay inside the budget."""
    from orrunfx.core import stream

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 50_000)
    rng = np.random.default_rng(4)
    P = rng.random((120_000, 3)) * 10.0
    m = O.build(Geometry.from_points(P), "scatter")
    assert m.stream is not None and not len(m.points) and not len(m.crosses)
    assert m.stream.wait(60) and m.stream.error is None
    fov = np.radians(40)
    assert O.refresh_stream(m, (5, 5, 40), fov, 400, budget=5_000, wait=True) == "changed"
    assert 0 < len(m.crosses) <= 5_000
    np.testing.assert_allclose(m.points, [P.min(0), P.max(0)], rtol=1e-6)  # Frame All sees the true box
    assert O.refresh_stream(m, (5, 5, 40), fov, 400, budget=5_000) == "same"
    # off the UI thread: pending until the gather lands, the old crosses stay drawn meanwhile
    old = m.crosses
    assert O.refresh_stream(m, (5, 5, 30), fov, 400, budget=5_000) == "pending" and m.crosses is old
    m.stream_pick.result(30)
    assert O.refresh_stream(m, (5, 5, 30), fov, 400, budget=5_000) == "changed" and m.crosses is not old
    # close to a corner: the nearest chunks are drawn finest, every drawn point is a real input point there
    O.refresh_stream(m, (0.2, 0.2, 0.2), fov, 1080, budget=80_000, wait=True)  # chunks are 65,536 points
    near = m.crosses[np.linalg.norm(m.crosses - 0.2, axis=1) < 1.0]
    exact = {tuple(x) for x in P.astype(np.float32)[np.linalg.norm(P - 0.2, axis=1) < 1.0]}
    assert len(near) and sum(tuple(x) in exact for x in near) >= 0.9 * len(near)
    assert O.refresh_stream(None, (0, 0, 0), fov, 10) == "none"
    stream.forget()


def test_overlay_stream_falls_back_and_keeps_object_boxes(monkeypatch):
    from orrunfx.core import stream

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 1_000)
    P = np.random.default_rng(5).random((3_000, 3))
    m = O.build(Geometry.from_points(P), "cloud")
    m.stream.wait(60)
    m.stream.lod, m.stream.error = None, OSError("disk full")  # as if the build had failed
    assert O.refresh_stream(m, (0, 0, 5), 0.7, 300) == "failed"
    assert len(m.points) == 1_000 and len(m.crosses) == 1_000  # the old first-points drawing
    assert O.refresh_stream(m, (0, 0, 5), 0.7, 300) == "same"
    g = Geometry.from_points(P)
    g.set_attrib("point", "scale", np.full((3_000, 3), 0.1))
    assert O.build(g, "objects").stream is None  # instances keep their wire boxes
    stream.forget()


def test_overlay_streams_colours_objects_and_meshes(monkeypatch):
    """Streamed clouds keep their colour (Cd), huge object clouds draw boxes (real ones near, cubes for coarse
    nodes), huge meshes draw their LOD's triangles with flat normals, and Frame All sees the whole box."""
    from orrunfx.core import stream

    stream.forget()
    fov = np.radians(40)
    rng = np.random.default_rng(8)
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 20_000)
    P = rng.random((80_000, 3)) * 10.0
    g = Geometry.from_points(P)
    g.set_attrib("point", "Cd", np.repeat([[1.0, 0.0, 0.0]], len(P), 0))
    m = O.build(g, "red")
    assert m.stream_kind == "points" and m.stream.wait(60) and m.stream.error is None
    O.refresh_stream(m, (5, 5, 60), fov, 400, budget=3_000, wait=True)
    assert len(m.cross_rgb) == len(m.crosses) > 0
    np.testing.assert_allclose(m.cross_rgb, [[1.0, 0.0, 0.0]] * len(m.crosses), atol=1e-3)
    groups = O.colour_groups(m.crosses, m.cross_rgb)
    assert len(groups) == 1 and groups[0][1] == pytest.approx((1.0, 0.0, 0.0), abs=1e-3)
    small = Geometry.from_points(P[:100])
    small.set_attrib("point", "Cd", rng.random((100, 3)))
    assert len(O.build(small, "s").cross_rgb) == 100  # colour on a normal cloud too

    monkeypatch.setattr(O, "MAX_CROSSES", 10_000)
    objs = Geometry.from_points(P[:30_000])
    objs.set_attrib("point", "scale", np.full((30_000, 3), [0.01, 0.02, 0.03]))
    m = O.build(objs, "objects")
    assert m.stream_kind == "objects" and m.stream.wait(60) and m.stream.error is None
    O.refresh_stream(m, (0.1, 0.1, 0.1), fov, 1080, budget=40_000, wait=True)
    b = m.boxes.reshape(-1, 24, 3)
    assert 0 < len(b) <= 40_000
    ext = (b.max(1) - b.min(1)) / 2  # half extents: real boxes near the camera
    assert np.isclose(ext, [0.01, 0.02, 0.03], atol=1e-4).all(axis=1).any()
    O.refresh_stream(m, (5, 5, 400), fov, 300, budget=500, wait=True)
    assert len(m.boxes) <= 500 * 24 and len(m.boxes)

    monkeypatch.setattr(O, "MAX_DRAW_TRIS", 5_000)
    r = c = 80
    u, v = np.meshgrid(np.linspace(0, 10, c), np.linspace(0, 10, r))
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    mesh = Geometry.from_polys(np.stack([u.ravel(), v.ravel(), np.sin(u.ravel())], 1),
                               np.stack([i, i + 1, i + c + 1, i + c], -1).reshape(-1, 4))
    m = O.build(mesh, "terrain")
    assert m.stream_kind == "mesh" and m.stream.wait(60) and m.stream.error is None
    assert O.refresh_stream(m, (5, 5, 3), fov, 1080, wait=True) == "changed"
    assert len(m.tris) == O.tri_count(mesh) and len(m.normals) == len(m.points) == 3 * len(m.tris)
    np.testing.assert_allclose(m.box, [[0, 0, -1], [10, 10, 1]], atol=1e-3)
    O.refresh_stream(m, (5, 5, 3), fov, 1080, budget=2_000, wait=True)
    assert 0 < len(m.tris) <= 2_000
    m.stream_key, m.stream.lod, m.stream.error = None, None, OSError("disk full")
    assert O.refresh_stream(m, (5, 5, 3), fov, 1080) == "failed" and len(m.tris)  # old first-points faces
    assert len(m.edges)  # and their wires, as before streaming
    # a huge set of open curves (no "kind") has no faces to stream: drawn as wires, as before
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 50)
    curves = Geometry.from_polys(rng.random((200, 3)), np.arange(200).reshape(-1, 4), closed=False)
    m = O.build(curves, "curves")
    assert m.stream is None and len(m.edges) and not len(m.tris)
    stream.forget()
