# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that look at other geometry give what Blender 5.3.1 gives (tests/data/geometry/make_lookup.py)."""

from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num, read, vec

from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry

D = dict(np.load(Path(__file__).parents[1] / "data" / "geometry" / "lookup.npz"))


def sheet():
    g = Geometry.from_polys(D["G"], D["Q"])
    g.set_attrib("vertex", "uv", np.column_stack([D["uv"], np.zeros(len(D["uv"]))]))
    g.set_attrib("point", "gval", D["gval"].astype(float))
    g.set_attrib("prim", "gid", D["gid"].astype(np.int64))
    return g


def dots():
    g = Geometry.from_points(D["P"])
    g.set_attrib("point", "ids", D["ids"].astype(np.int64))
    g.set_attrib("point", "val", D["val"].astype(float))
    g.set_attrib("point", "vec", D["vec"].astype(float))
    return g


IDS = V.attr("ids", 1, "integer")


@pytest.mark.parametrize("to", ["faces", "edges", "points"])
def test_nearest_on_shape(to):
    got = cook("near_surface", {"target": sheet(), "value": num("gval")}, to=to)
    # Blender cuts these bent faces along their other diagonal in places, so faces agree to that difference
    tol = 0.02 if to == "faces" else 1e-5
    close(read(dots(), got["distance"]), D["prox_d_" + to.upper()], tol)
    if to != "faces":
        close(read(dots(), got["position"]), D["prox_p_" + to.upper()], tol)
    assert read(dots(), got["found"]).all()


def test_nearest_on_shape_by_group():
    got = cook("near_surface", {"target": sheet(), "group": V.attr("gid", 1, "integer"), "own_group": IDS})
    ok = read(dots(), got["found"]) > 0
    np.testing.assert_array_equal(ok, D["proxg_ok"])
    d = np.linalg.norm(read(dots(), got["position"]) - D["P"], axis=1)
    close(d[ok], np.linalg.norm(D["proxg_p"] - D["P"], axis=1)[ok], 0.02)


def test_ray_hit():
    got = cook("near_ray", {"target": sheet(), "value": num("gval")}, direction=(0.2, 0.1, -1.0), length=1.5)
    hit = read(dots(), got["hit"]) > 0
    np.testing.assert_array_equal(hit, D["ray_Hit"])
    close(read(dots(), got["position"]), D["ray_Position"], 0.02)
    close(read(dots(), got["distance"]), D["ray_Distance"], 0.02)
    assert ((read(dots(), got["normal"]) * D["ray_Normal"]).sum(1)[hit] > 0.98).all()


@pytest.mark.parametrize(("on", "name"), [("point", "POINT"), ("prim", "FACE"), ("vertex", "CORNER")])
def test_nearest_element(on, name):
    same = read(dots(), cook("near_element", {"target": sheet()}, on=on)["index"]) == D["near_" + name]
    assert same.all() if on == "point" else same.mean() > 0.95  # a bent face cut the other way can lose to its neighbour


def test_values_read_elsewhere():
    s, d = sheet(), dots()
    at = V.vec(V.attr("P", 3).x * 0.5 + 0.5, V.attr("P", 3).y * 0.5 + 0.5, 0.0)
    got = cook("near_uv", {"target": s, "value": num("gval"), "uv": at})
    ok = read(d, got["found"]) > 0
    np.testing.assert_array_equal(ok, D["uvs_ok"])
    # on a face's other half the two cuts of a square mix other corners: most places agree, all stay between the corners
    assert np.mean(np.abs(read(d, got["value"]) - D["uvs"]) < 1e-4) > 0.6
    close(read(d, cook("near_index", {"target": s, "value": num("gval"), "index": IDS})["value"]), D["at"])
    own = cook("near_index", {"value": num("val"), "index": IDS})["value"]
    close(read(d, own), D["val"][D["ids"]])
    assert not read(d, cook("near_index", {"value": num("val")}, index=999)["value"]).any()


def test_neighbours_and_clusters():
    d = dots()
    np.testing.assert_array_equal(read(d, cook("near_neighbour")["index"]), D["nn"])
    np.testing.assert_array_equal(read(d, cook("near_neighbour", {"group": IDS})["index"]), D["nng"])

    def same(a, b):  # the same points together, whatever the clusters are called
        a, b = (np.unique(x, return_inverse=True)[1] for x in (a, b))
        np.testing.assert_array_equal(a[:, None] == a, b[:, None] == b)

    same(read(d, cook("near_cluster", distance=0.6)["value"]), D["clus"])


@pytest.mark.parametrize(("k", "name"), [("s", "val"), ("v", "vec")])
def test_running_totals_and_spread(k, name):
    v = num(name) if k == "s" else vec(name)
    got = cook("near_accumulate", {"value": v, "group": IDS})
    for o in ("Leading", "Trailing", "Total"):
        close(read(dots(), got[o.lower()]), D[f"acc_{k}_{o}"], 1e-4, o)
    got = cook("near_statistics", {"value": v, "group": IDS})
    close(read(dots(), got["variance"]), D[f"var_{k}"])
    close(read(dots(), got["deviation"]), D[f"dev_{k}"])
    a = D[name]
    for i in range(3):
        m = D["ids"] == i
        close(read(dots(), got["median"])[m], np.broadcast_to(np.median(a[m], 0), a[m].shape))
        close(read(dots(), got["most"])[m], np.broadcast_to(a[m].max(0), a[m].shape))


def test_a_chain_of_matrices():
    m = V.combine_transform(vec("vec"), V.from_euler(vec("vec")), V.lit(1.0))
    got = cook("near_accumulate", {"value": m, "group": IDS})
    for o in ("Leading", "Trailing", "Total"):
        close(read(dots(), got[o.lower()]).transpose(0, 2, 1), D[f"acc_m_{o}"].reshape(-1, 4, 4), 1e-3, o)


def test_blur():
    s = sheet()
    close(read(s, cook("near_blur", {"value": num("gval")}, times=5, weight=0.7)["value"]), D["blur"])
    close(read(s, cook("near_blur", {"value": num("gval")}, times=3)["value"], "prim"), D["blur_f"])


def test_attributes_copied_over():
    s = sheet()
    fine = Geometry.from_points(D["G"] + [0, 0, 0.001])
    got = cook("attribute_transfer", {"geometry": fine, "source": s}, names="g* ^gid uv")["geometry"]
    close(got.read("point", "gval"), D["gval"], 0.02)
    close(got.read("point", "uv")[:, 0], D["G"][:, 0] * 0.5 + 0.5, 0.01)
    assert not got.has_attrib("point", "gid")
    back = cook("attribute_transfer", {"geometry": fine, "source": s}, names="gval", by="order")["geometry"]
    np.testing.assert_array_equal(back.read("point", "gval"), s.read("point", "gval"))


def test_inside_and_the_value_at_the_nearest_place():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.create_node("box_mesh", "box", {})
    box = e.geometry("box")
    d = Geometry.from_points(np.array([[0.1, 0, 0], [3.0, 0, 0]]))
    got = cook("near_surface", {"target": box})
    np.testing.assert_array_equal(read(d, got["inside"]), [1, 0])
    np.testing.assert_allclose(read(d, got["value"]), read(d, got["position"]), atol=1e-6)
    edges = cook("near_surface", {"target": box}, to="edges")
    np.testing.assert_allclose(read(d, edges["value"]), read(d, edges["position"]), atol=1e-6)
