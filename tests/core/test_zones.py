# SPDX-License-Identifier: GPL-3.0-or-later
"""Zones (for-each, repeat, simulation) and Bake (node networks N4, core/zones.py).

Each zone is checked against the same work done another way: by hand on the geometry, or with the plain nodes
chained N times, and the parallel evaluator against the serial walk."""

import math

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core import zones as Z
from orrunfx.core.geometry import Geometry


@pytest.fixture(autouse=True)
def _fresh_cache(tmp_path, monkeypatch):
    Z.CACHE.clear()
    monkeypatch.setenv("ORRUNFX_BAKE_DIR", str(tmp_path / "bakes"))
    yield
    Z.CACHE.clear()


def zone(g, kind, b=None, e=None):
    bt, et, _ = Z.KINDS[kind]
    b = g.add_node(bt, b or f"{kind}_start")
    e = g.add_node(et, e or f"{kind}_end")
    g.connect(b, "zone", e, "zone")
    return b, e


def three_boxes(g):
    """Three boxes as one geometry with a prim 'piece' attribute 0, 1, 2."""
    boxes = []
    for i in range(3):
        k = g.add_node("box_mesh", f"box{i}")
        t = g.add_node("transform_geometry", f"at{i}", {"translate": (3.0 * i, 0.0, 0.0)})
        a = g.add_node("attribute_create", f"tag{i}", {"name": "piece", "element": "prim", "type": "int", "value": (float(i), 0.0, 0.0)})
        g.connect(k, "geometry", t, "geometry")
        g.connect(t, "geometry", a, "geometry")
        boxes.append(a)
    m = g.add_node("merge_geometry", "boxes")
    for a in boxes:
        g.connect(a, "geometry", m, "geometry")
    return m


def cook(g, node, frame=0.0, workers=None):
    return g.evaluate(node, {}, frame=frame, workers=workers)


def serial(g, node, frame=0.0):
    return G._Run(g, {}, G.Cooked(), frame).value(node)


def test_attribute_create_params():
    # the helper above relies on these parameters
    assert {"name", "element", "type", "value"} <= set(G.NODE_TYPES["attribute_create"].params)


def test_foreach_pieces_matches_hand_work():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    b, e = zone(g, "foreach")
    g.connect(src, "geometry", b, "geometry")
    lift = g.add_node("transform_geometry", "lift", {"translate": (0.0, 0.0, 1.0)})
    g.set_expression(lift, "translate.z", "I * 2")  # pass i rises 2i
    g.connect(b, "piece", lift, "geometry")
    g.connect(lift, "geometry", e, "piece")
    out = cook(g, e)["geometry"]
    whole = cook(g, src)["geometry"]
    assert out.counts() == whole.counts()
    piece = whole.read("prim", "piece")
    # by hand: every point of piece i moves up 2i
    want = np.array(whole.P, dtype=float)
    for i in range(3):
        pts = np.unique(np.concatenate([whole.prim_points(k) for k in np.flatnonzero(piece == i)]))
        want[pts, 2] += 2.0 * i
    order_out = np.lexsort(out.P.T)
    order_want = np.lexsort(want.T)
    assert np.allclose(out.P[order_out], want[order_want])
    assert Z.STATS[G._Run(g, {}, G.Cooked()).key(e)]["passes"] == 3


def test_foreach_connected_points_primitives_copies():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    b, e = zone(g, "foreach")
    g.connect(src, "geometry", b, "geometry")
    g.connect(b, "piece", e, "piece")
    whole = cook(g, src)["geometry"]
    for over, attribute, passes in (("piece", "", 3), ("primitive", "", whole.count("prim")),
                                    ("point", "", whole.count("point")), ("copy", "", 4)):
        g.set_param(b, "over", over)
        g.set_param(b, "attribute", attribute)
        out = cook(g, e)["geometry"]
        assert Z.STATS[G._Run(g, {}, G.Cooked()).key(e)]["passes"] == passes, over
        if over in ("piece", "primitive"):
            assert out.counts()["prim"] == whole.counts()["prim"]
        if over == "piece":
            assert np.allclose(np.sort(out.P, axis=0), np.sort(whole.P, axis=0))
        if over == "primitive":  # each face is a pass of its own: shared corners are copied per face
            assert out.count("point") == 4 * whole.count("prim")
        if over == "copy":
            assert out.count("point") == 4 * whole.count("point")


def test_foreach_objects():
    g = G.Graph(G.empty())
    box = g.add_node("rigid_box", "crate")
    arr = g.add_node("array", "row", {"count": 4})
    g.connect(box, "objects", arr, "objects")
    b, e = zone(g, "foreach")
    g.set_param(b, "over", "object")
    g.connect(arr, "objects", b, "objects")
    up = g.add_node("transform", "up")
    g.set_expression(up, "translate.z", "I")
    g.connect(b, "object", up, "objects")
    g.connect(up, "objects", e, "object")
    got = cook(g, e)["objects"]
    src = cook(g, arr)["objects"]
    assert [x.name for x in got.rigid_boxes] == [x.name for x in src.rigid_boxes]
    for i, (a, s) in enumerate(zip(got.rigid_boxes, src.rigid_boxes, strict=True)):
        assert math.isclose(a.position[2], s.position[2] + i)


def test_repeat_matches_chained_nodes():
    g = G.Graph(G.empty())
    grid = g.add_node("grid", "grid", {"rows": 5, "columns": 5})
    b, e = zone(g, "repeat")
    g.set_param(b, "iterations", 4)
    g.connect(grid, "geometry", b, "geometry")
    t = g.add_node("transform_geometry", "step", {"translate": (0.5, 0.0, 0.0), "scale": (0.5, 0.5, 0.5)})
    g.connect(b, "geometry", t, "geometry")
    g.connect(t, "geometry", e, "geometry")
    out = cook(g, e)["geometry"]
    # the same four steps as plain nodes
    h = G.Graph(G.empty())
    last = h.add_node("grid", "grid", {"rows": 5, "columns": 5})
    for i in range(4):
        n = h.add_node("transform_geometry", f"s{i}", {"translate": (0.5, 0.0, 0.0), "scale": (0.5, 0.5, 0.5)})
        h.connect(last, "geometry", n, "geometry")
        last = n
    assert np.allclose(out.P, cook(h, last)["geometry"].P)
    g.set_param(b, "iterations", 0)
    assert np.allclose(cook(g, e)["geometry"].P, cook(g, grid)["geometry"].P)


def test_nested_foreach_in_repeat_and_serial_walk_agree():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    rb, re_ = zone(g, "repeat", "rep", "rep_end")
    g.set_param(rb, "iterations", 2)
    g.connect(src, "geometry", rb, "geometry")
    fb, fe = zone(g, "foreach", "each", "each_end")
    g.connect(rb, "geometry", fb, "geometry")
    t = g.add_node("transform_geometry", "nudge", {"translate": (0.0, 1.0, 0.0)})
    g.set_expression(t, "translate.y", "I + 1")
    g.connect(fb, "piece", t, "geometry")
    g.connect(t, "geometry", fe, "piece")
    g.connect(fe, "geometry", re_, "geometry")
    a = cook(g, re_, workers=4)["geometry"]
    b = serial(g, re_)["geometry"]
    c = cook(g, re_, workers=1)["geometry"]
    assert np.array_equal(a.P, b.P) and np.array_equal(a.P, c.P)
    whole = cook(g, src)["geometry"]
    # each pass of the repeat moves piece i by i + 1 in y: two passes = 2 (i + 1)
    piece_of_point = np.zeros(whole.count("point"), dtype=int)
    for k in range(whole.count("prim")):
        piece_of_point[whole.prim_points(k)] = whole.read("prim", "piece")[k]
    assert np.allclose(np.sort(a.P[:, 1]), np.sort(whole.P[:, 1] + 2.0 * (piece_of_point + 1)))


def test_per_pass_cache_reuses_upstream_body_nodes():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    b, e = zone(g, "foreach")
    g.connect(src, "geometry", b, "geometry")
    first = g.add_node("transform_geometry", "first", {"translate": (0.0, 0.0, 1.0)})
    second = g.add_node("transform_geometry", "second", {"translate": (1.0, 0.0, 0.0)})
    g.connect(b, "piece", first, "geometry")
    g.connect(first, "geometry", second, "geometry")
    g.connect(second, "geometry", e, "piece")
    cook(g, e)
    seen = []
    real = G._Run.cook_one

    def spy(self, k, value_of):
        seen.append(k)
        return real(self, k, value_of)

    G._Run.cook_one = spy
    try:
        g.set_param(second, "translate", (2.0, 0.0, 0.0))
        cook(g, e, workers=1)
    finally:
        G._Run.cook_one = real
    assert "first" not in seen and seen.count("second") == 3


def test_simulation_zone_matches_closed_form():
    g = G.Graph(G.empty())
    pts = g.add_node("line", "line")
    b, e = zone(g, "simulation")
    g.set_param(b, "start", 1)
    g.set_param(b, "substeps", 2)
    g.connect(pts, "geometry", b, "geometry")
    step = g.add_node("particle_step", "fall")
    g.connect(b, "geometry", step, "geometry")
    g.connect(step, "geometry", e, "geometry")
    p0 = np.array(cook(g, pts)["geometry"].P)
    assert np.allclose(cook(g, e, frame=1.0)["geometry"].P, p0)
    out = cook(g, e, frame=11.0)["geometry"]
    # semi-implicit Euler, 20 steps of 1/48 s under -9.81
    dt, v, z = 1.0 / 48.0, 0.0, 0.0
    for _ in range(20):
        v -= 9.81 * dt
        z += v * dt
    assert np.allclose(out.P[:, 2], p0[:, 2] + z)
    assert np.allclose(out.read("point", "v")[:, 2], v)
    # scrubbing back is a cache hit (no steps run); forward one frame runs one
    key = lambda f: G._Run(g, {}, G.Cooked(), f).key(e)  # noqa: E731
    cook(g, e, frame=5.0)
    assert Z.STATS[key(5.0)]["frames_run"] == 0
    cook(g, e, frame=12.0)
    assert Z.STATS[key(12.0)]["frames_run"] == 1
    # an edit upstream starts over
    g.set_param(step, "gravity", (0.0, 0.0, -1.0))
    cook(g, e, frame=12.0)
    assert Z.STATS[key(12.0)]["frames_run"] == 11


def test_simulation_reads_animated_outside_inputs_at_each_step():
    g = G.Graph(G.empty())
    pts = g.add_node("line", "line")
    b, e = zone(g, "simulation")
    g.connect(pts, "geometry", b, "geometry")
    wind = g.add_node("transform_geometry", "drift")
    g.set_expression(wind, "translate.x", "F * 0.01")  # moves by more each frame
    g.connect(b, "geometry", wind, "geometry")
    g.connect(wind, "geometry", e, "geometry")
    p0 = np.array(cook(g, pts)["geometry"].P)
    out = cook(g, e, frame=6.0)["geometry"]
    assert np.allclose(out.P[:, 0], p0[:, 0] + 0.01 * sum(range(2, 7)))


def test_unpaired_end_and_bypass_refused():
    g = G.Graph(G.empty())
    e = g.add_node("foreach_end", "lonely")
    with pytest.raises(G.GraphError, match="no start"):
        cook(g, e)
    with pytest.raises(G.GraphError, match="cannot be bypassed"):
        g.set_flag(e, "bypass", True)


def test_status_names_body_nodes_and_counts_passes():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    b, e = zone(g, "foreach")
    g.connect(src, "geometry", b, "geometry")
    g.connect(b, "piece", e, "piece")
    st = g.status(story=True)
    assert st[e]["error"] is None and st[e]["counts"]["geometry"]["faces"] == 18
    assert st[e]["zone"]["passes"] == 3


def test_bake_round_trip_reads_without_cooking_upstream():
    g = G.Graph(G.empty())
    pts = g.add_node("line", "line")
    b, e = zone(g, "simulation")
    g.connect(pts, "geometry", b, "geometry")
    step = g.add_node("particle_step", "fall")
    g.connect(b, "geometry", step, "geometry")
    g.connect(step, "geometry", e, "geometry")
    bake = g.add_node("bake", "keep", {"start": 1, "end": 6})
    g.connect(e, "geometry", bake, "geometry")
    live = {f: cook(g, bake, frame=float(f))["geometry"] for f in range(1, 7)}
    bid = "0123456789abcdef"
    for f in range(1, 7):
        Z.write_frame("", bid, f, cook(g, bake, frame=float(f)))
    g.set_param(bake, "baked", f"{bid}:1:6")
    Z.CACHE.clear()
    ev_plan = []
    from orrunfx.core.evaluator import Evaluator

    for f in range(1, 7):
        ev = Evaluator(g, {}, float(f))
        got = ev.run([bake])[bake]["geometry"]
        ev_plan.append(ev.plan)
        assert np.array_equal(got.P, live[f].P)
        if f > 1:  # frame 1 is the start state: no velocity yet
            assert np.array_equal(got.read("point", "v"), live[f].read("point", "v"))
    assert all(p == [bake] for p in ev_plan)  # nothing upstream is planned at baked frames
    ev = Evaluator(g, {}, 7.0)
    ev.run([bake])
    assert "line" in ev.plan  # past the baked range it is live again
    assert Z.delete_bake("", bid)
    Z.CACHE.clear()
    # frames deleted on disk (or a bake undone after a rebake) cook live again instead of failing
    assert np.array_equal(cook(g, bake, frame=3.0)["geometry"].P, live[3].P)


def test_bake_failure_leaves_no_partial_frames(monkeypatch):
    from orrunfx.core.commands import CommandError, Engine

    eng = Engine()
    eng.create_node("line", "line")
    bake = eng.create_node("bake", "keep", {"start": 1, "end": 4})["id"]
    eng.connect("line", "geometry", bake, "geometry")
    calls = []

    def boom(folder, bid, frame, value):
        calls.append(frame)
        if len(calls) == 2:
            raise ValueError("cannot write this")
        return real(folder, bid, frame, value)

    real = Z.write_frame
    monkeypatch.setattr(Z, "write_frame", boom)
    with pytest.raises(CommandError, match="bake stopped"):
        eng.bake_node(bake)
    root = Z.bake_dir("")
    assert not root.exists() or not any(p.is_file() for p in root.rglob("*"))
    assert not eng.scene.graph["nodes"][bake]["params"].get("baked")


def test_bake_objects_round_trip():
    g = G.Graph(G.empty())
    box = g.add_node("rigid_box", "crate")
    bake = g.add_node("bake", "keep", {"start": 0, "end": 0})
    g.connect(box, "objects", bake, "objects")
    out = cook(g, bake)
    Z.write_frame("", "fedcba9876543210", 0, out)
    back = Z.read_frame("", "fedcba9876543210", 0)
    assert back["objects"] == out["objects"]
    assert isinstance(back["geometry"], Geometry)


def test_simulation_inside_for_each_keeps_one_state_per_piece():
    g = G.Graph(G.empty())
    src = three_boxes(g)
    fb, fe = zone(g, "foreach", "each", "each_end")
    g.connect(src, "geometry", fb, "geometry")
    sb, se = zone(g, "simulation", "sim", "sim_end")
    g.set_param(sb, "start", 1)
    g.connect(fb, "piece", sb, "geometry")
    t = g.add_node("transform_geometry", "drift")
    g.set_param(t, "translate", (0.0, 1.0, 0.0))  # (I inside the simulation is its step, not the for-each pass)
    g.connect(sb, "geometry", t, "geometry")
    g.connect(t, "geometry", se, "geometry")
    g.connect(se, "geometry", fe, "piece")
    whole = cook(g, src)["geometry"]
    out = cook(g, fe, frame=4.0, workers=4)["geometry"]
    # each piece runs its own simulation from its own start: all three boxes stay where they were in x and z
    # (a state shared between passes would give three copies of the first box), three steps up in y
    assert np.allclose(np.sort(out.P[:, 0]), np.sort(whole.P[:, 0]))
    assert np.allclose(np.sort(out.P[:, 1]), np.sort(whole.P[:, 1] + 3.0))


def test_simulation_key_follows_earlier_keyframes():
    g = G.Graph(G.empty())
    pts = g.add_node("line", "line")
    b, e = zone(g, "simulation")
    g.set_param(b, "start", 1)
    g.connect(pts, "geometry", b, "geometry")
    t = g.add_node("transform_geometry", "push")
    g.connect(b, "geometry", t, "geometry")
    g.connect(t, "geometry", e, "geometry")
    g.set_keyframe(t, "translate.x", 1.0, 0.0, "linear")
    g.set_keyframe(t, "translate.x", 6.0, 0.0, "linear")
    key = lambda: G._Run(g, {}, G.Cooked(), 6.0).key(e)  # noqa: E731
    before = key()
    a = cook(g, e, frame=6.0)["geometry"]
    g.set_keyframe(t, "translate.x", 3.0, 1.0, "linear")  # the value at frame 6 is unchanged, the history is not
    assert key() != before
    b2 = cook(g, e, frame=6.0)["geometry"]
    assert not np.allclose(a.P[:, 0], b2.P[:, 0])


def test_copy_mode_without_input_is_empty():
    g = G.Graph(G.empty())
    b, e = zone(g, "foreach")
    g.set_param(b, "over", "copy")
    g.set_param(b, "copies", 3)
    out = cook(g, e)
    assert out["geometry"].count("point") == 0


def test_create_zone_refuses_a_place_that_is_no_place():
    from orrunfx.core.commands import CommandError, Engine

    for pos in ([None, None], [1.0], ["a", 2.0]):
        with pytest.raises(CommandError, match="pos is"):
            Engine().create_zone("repeat", pos=pos)


def test_create_zone_twice_gets_unique_ends():
    from orrunfx.core.commands import Engine

    eng = Engine()
    first = eng.create_zone("repeat")
    eng.delete_node(first["start"])  # repeat1_end stays, so the next start reuses the name repeat1
    second = eng.create_zone("repeat")
    assert second["end"] != first["end"]
    assert {second["start"], second["end"], first["end"]} <= set(eng.scene.graph["nodes"])
