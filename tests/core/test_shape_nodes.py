# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes for shapes, curves and edges give what Blender 5.3.1 gives (tests/data/geometry/make_shapes.py)."""

from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num, read, vec

from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry
from orrunfx.core.reshape import corners_of

D = dict(np.load(Path(__file__).parents[1] / "data" / "geometry" / "shapes.npz"))
P = V.attr("P", 3, "vector")
IDX = V.attr("index", 1, "integer", V.glob("index"))


def sheet():
    g = Geometry.from_polys(D["G"], D["Q"])
    g.set_attrib("vertex", "uv", np.column_stack([D["uv"], np.zeros(len(D["uv"]))]))
    g.set_attrib("point", "end", D["end"].astype(np.int64))
    g.set_attrib("point", "cost", D["cost"].astype(float))
    return g


def line(loop=False):
    p = D["line"][:5] if loop else D["line"]
    return Geometry.from_polys(p, [[*range(len(p)), 0]] if loop else [list(range(len(p)))], closed=False)


def volume(g):
    t, _ = g.triangles()
    a, b, c = (g.P[t[:, k]] for k in range(3))
    return (a * np.cross(b, c)).sum() / 6


def same_places(a, b, tol=1e-5):
    from scipy.spatial import cKDTree

    assert len(a) == len(b)
    assert cKDTree(a).query(b)[0].max() < tol


def test_box_hull_and_joined_points():
    pts = Geometry.from_points(D["P"])
    h = cook("shape_hull", {"geometry": pts})["geometry"]
    assert h.count("point") == D["hull_points"] and volume(h) == pytest.approx(float(D["hull_volume"]), rel=1e-5)
    flat = cook("shape_hull", {"geometry": Geometry.from_points(D["P"] * [1, 1, 0])})["geometry"]
    assert flat.count("prim") == 1
    b = cook("shape_bounds", {"geometry": pts})
    assert volume(b["geometry"]) == pytest.approx(np.prod(np.ptp(D["P"], axis=0)), rel=1e-6)
    close(read(pts, b["high"])[0], D["P"].max(0))
    two = Geometry.from_points(np.concatenate([D["P"], D["P"] + 0.004]))
    same_places(cook("shape_join", {"geometry": two}, distance=0.35)["geometry"].P, D["joined"])


def test_joining_a_mesh_keeps_its_faces():
    got = cook("shape_join", {"geometry": sheet()}, distance=0.3)["geometry"]
    same_places(got.P, D["joined_mesh"])
    assert abs(got.count("prim") - len(D["joined_faces"])) <= 1
    one = cook("shape_join", {"geometry": sheet(), "group": V.lit(0.0)}, by="number")["geometry"]
    assert one.count("point") == 1 and one.count("prim") == 0
    edge = cook("shape_join", {"geometry": sheet()}, by="along edges", distance=9.0)["geometry"]
    assert edge.count("point") == 1


def test_repeat_and_sort():
    g = sheet()
    r = cook("shape_repeat", {"geometry": g, "times": IDX}, on="prim")
    n = np.arange(49)
    assert r["geometry"].count("prim") == n.sum() and r["geometry"].count("point") == 4 * n.sum()
    assert read(r["geometry"], r["copy"], "prim").max() == 47
    s = cook("shape_sort", {"geometry": g, "by": P.z}, down=True)["geometry"]
    assert (np.diff(s.P[:, 2]) <= 0).all()
    close(np.sort(s.P[s.vertex_point], 0), np.sort(g.P[g.vertex_point], 0))
    f = cook("shape_sort", {"geometry": g, "by": P.x}, on="prim")["geometry"]
    assert (np.diff(read(f, P, "prim")[:, 0]) >= -1e-6).all() and volume(f) == pytest.approx(volume(g))
    half = cook("shape_sort", {"geometry": g, "by": P.z, "where": IDX < 10.0})["geometry"]
    np.testing.assert_array_equal(half.P[10:], g.P[10:])
    assert (np.diff(half.P[:10, 2]) >= 0).all()


@pytest.mark.parametrize("name", ["open", "loop"])
@pytest.mark.parametrize("how", ["least twist", "level"])
def test_curve_sides(name, how):
    k = f"n_{name}_{'M' if how == 'least twist' else 'Z'}_"
    g = line(name == "loop")
    got = cook("curve_normal", {"geometry": g}, how=how, tilt=np.degrees(0.3) if how == "least twist" else 0.0)["geometry"]
    close(got.P, D[k + "P"])
    close(got.read("point", "N"), D[k + "N"], 1e-4)


@pytest.mark.parametrize("name", ["open", "loop"])
def test_round_corners(name):
    g = line(name == "loop")
    for limit, r, key in ((False, 0.15, ""), (True, 5.0, "_limit")):
        got = cook("curve_fillet", {"geometry": g}, radius=r, count=4, limit=limit)["geometry"]
        same_places(np.unique(np.round(got.P, 5), axis=0), np.unique(np.round(D[f"fillet_{name}{key}"], 5), axis=0), 3e-3)
        assert got.count("prim") == 1 and not got.prim_closed.any()
        if name == "loop":
            assert got.vertex_point[0] == got.vertex_point[-1]


def test_a_place_along_a_curve():
    d = Geometry.from_points(np.column_stack([np.linspace(0, 1, 13), np.zeros((13, 2))]))
    got = cook("curve_sample", {"target": line(), "at": P.x, "value": P})
    close(read(d, got["position"]), D["curve_Position"], 1e-5)
    close(read(d, got["value"]), D["curve_Position"], 1e-5)
    close(read(d, got["tangent"]), D["curve_Tangent"], 1e-3)
    close(read(d, got["side"]), D["curve_Normal"], 1e-3)
    two = Geometry.merge([line(), line()])
    both = cook("curve_sample", {"target": two, "at": P.x}, all=True)
    close(read(d, both["position"])[3], D["curve_Position"][6], 1e-5)
    assert not read(d, cook("curve_sample", {"target": two, "at": P.x}, curve=7)["position"]).any()


def test_shortest_ways():
    g = sheet()
    end = V.attr("end", 1) > 0.5
    got = cook("edge_paths", {"end": end})
    close(read(g, got["cost"]), D["total"])
    nxt = read(g, got["next"]).astype(int)
    on = np.arange(64) != nxt
    close(read(g, got["cost"])[on] - 1, read(g, got["cost"])[nxt][on])  # each step is one nearer; which of two equal ways is free
    start = IDX > 62.5
    c = cook("edge_paths_curves", {"geometry": g, "start": start, "next": got["next"]})["geometry"]
    assert c.count("prim") == 1 and c.count("point") == int(D["total"][63]) + 1 == int(D["onway"].sum())
    assert read(g, cook("edge_paths_on", {"start": start, "next": got["next"]})["value"]).sum() == c.count("point")
    far = read(g, cook("edge_paths", {"end": end, "cost": num("cost")}, length=True)["cost"])
    assert (far[D["end"] == 0] > 0).all()


def test_edges_become_curves():
    g = sheet()
    rim = cook("curve_from_edges", {"geometry": g}, edges="borders")["geometry"]
    assert rim.count("prim") == 1 and rim.count("point") == 28 and rim.vertex_point[0] == rim.vertex_point[-1]
    every = cook("curve_from_edges", {"geometry": g})["geometry"]
    assert np.diff(every.prim_start).sum() - every.count("prim") == 2 * 7 * 8
    loops = cook("curve_from_edges", {"geometry": g}, edges="around faces")["geometry"]
    assert loops.count("prim") == 49 and (np.diff(loops.prim_start) == 5).all()
    box = cook("shape_bounds", {"geometry": g})["geometry"]
    sharp = cook("curve_from_edges", {"geometry": box}, edges="sharp", angle=80.0)["geometry"]
    assert np.diff(sharp.prim_start).sum() - sharp.count("prim") == 12
    assert not cook("curve_from_edges", {"geometry": box}, edges="sharp", angle=95.0)["geometry"].count("prim")


def test_curves_from_points_and_back_to_front():
    pts = Geometry.from_points(D["P"])
    c = cook("curve_make", {"geometry": pts, "group": V.f("floor", IDX / 20.0), "by": P.x})["geometry"]
    assert c.count("prim") == 4 and (np.diff(c.P[:20, 0]) >= 0).all()
    back = cook("curve_reverse", {"geometry": c})["geometry"]
    v, _n = corners_of(back, np.array([1]))
    np.testing.assert_array_equal(back.P[back.vertex_point[v]], c.P[20:40][::-1])
    loop = cook("curve_make", {"geometry": pts}, loop=True)["geometry"]
    assert loop.vertex_point[0] == loop.vertex_point[-1]
    info = cook("curve_info", step=1)
    np.testing.assert_array_equal(read(c, info["curve"]), np.repeat(np.arange(4), 20))
    np.testing.assert_array_equal(read(c, info["place"]), np.tile(np.arange(20), 4))
    share = read(c, info["share"]).reshape(4, 20)
    assert (share[:, 0] == 0).all() and np.allclose(share[:, -1], 1) and (np.diff(share, axis=1) > 0).all()
    np.testing.assert_array_equal(read(c, info["found"]), np.arange(80) % 20 != 19)
    top = cook("curve_point", {"curve": IDX, "by": P.z}, place=-1)["index"]
    i = read(c, top, "prim").astype(int)
    np.testing.assert_array_equal(i, c.P[:, 2].reshape(4, 20).argmax(1) + np.arange(4) * 20)
    for s in ("rectangle", "parallelogram", "trapezoid", "kite"):
        q = cook("curve_quad", shape=s, filled=True)["geometry"]
        assert abs(q.triangles()[0].shape[0]) == 2 and volume(q) == 0


def test_the_way_u_grows():
    g = sheet()
    got = read(g, cook("uv_tangent")["value"], "vertex")
    turn = np.degrees(np.arccos(np.clip((got * D["tangent"]).sum(1), -1, 1)))
    assert np.median(turn) < 3 and turn.max() < 12  # Blender cuts and weighs the bent faces its own way


def test_materials_by_name_and_number():
    g = sheet()
    g.set_attrib("prim", "material", np.array(["steel"] * 20 + ["glass"] * 29, object), type="string")
    is_glass = cook("material_info", material="glass")
    assert read(g, is_glass["value"], "prim").sum() == 29
    np.testing.assert_array_equal(np.unique(read(g, is_glass["index"], "prim")), [0, 1])
    new = cook("material_change", {"geometry": g}, old="glass", new="rubber")["geometry"]
    assert list(np.unique(new.read("prim", "material").astype(str))) == ["rubber", "steel"]
    swap = cook("material_change", {"geometry": g, "index": 1.0 - is_glass["index"]}, by="number")["geometry"]
    assert (swap.read("prim", "material") == "glass").sum() == 20
    named = cook("shape_name", {"geometry": g}, name="hull")["geometry"]
    assert named.read("detail", "name")[0] == "hull"
    assert vec("P").size == 3


def test_an_outline_carried_along_a_curve():
    rail = Geometry.from_polys(np.array([[0.0, 0, 0], [0, 0, 5]]), [[0, 1]], closed=False)
    rail = cook("curve_normal", {"geometry": rail, "side": V.vec(1.0, 0.0, 0.0)}, how="free")["geometry"]
    outline = cook("curve_quad", width=2.0, height=4.0)["geometry"]
    got = cook("curve_tube", {"geometry": rail, "outline": outline}, radius=0.5)["geometry"]
    np.testing.assert_allclose(np.ptp(got.P, axis=0), [1, 2, 5], atol=1e-9)
    assert got.count("prim") == 4
    tris, _ = got.triangles()
    a, b, c = (got.P[tris[:, k]] for k in range(3))
    away = (np.cross(b - a, c - a) * ((a + b + c) / 3 - [0, 0, 2.5])).sum(1)
    assert (away > 0).all()
    plain = cook("curve_tube", {"geometry": rail})["geometry"]
    assert plain.count("prim") == 12 and plain.has_attrib("point", "N")
