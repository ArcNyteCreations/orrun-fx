# SPDX-License-Identifier: GPL-3.0-or-later
"""The feather nodes (docs/plans/feathers.md F3 to F6): several types on one body, painted placement, a wing, layering, barbs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_feather_layers import crossings

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry
from orrunfx.core.nodegraph import NODE_TYPES, GraphError
from orrunfx.hair import feather as F
from orrunfx.hair import feather_layers as FL
from orrunfx.hair import feather_nodes as FN


def cook(name, /, final=False, _in=None, **params):
    """One node on its own."""
    t = NODE_TYPES[name]
    return t.cook(SimpleNamespace(node_id=name, final=final), _in or {}, {**t.defaults, **params})


def shape(name, **kw):
    return cook("feather_shape", name=name, **kw)["type"]


def coat(n=400, seed=0):
    """Feathers standing on a flat square metre, on its skin."""
    skin = cook_grid()
    xy = np.random.default_rng(seed).uniform(-0.45, 0.45, (n, 2))
    P = np.zeros((n, 9, 3))
    P[..., :2] = xy[:, None]
    P[..., 1] += np.linspace(0, 0.05, 9)
    P[..., 2] = 0.002 + 0.2 * np.linspace(0, 0.05, 9)
    return FN._feathers(P, np.broadcast_to([0.0, 0.0, 1.0], P.shape).copy()), skin, xy


def cook_grid(k=41):
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, k), np.linspace(-0.5, 0.5, k), indexing="ij")
    i = np.arange(k * k).reshape(k, k)
    quads = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return Geometry.from_polys(np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()]), list(quads))


def stroke(brush, a, b, radius=0.1, strength=1.0):
    return {"brush": brush, "radius": radius, "strength": strength, "points": [a, b]}


def share(g, name):
    return np.asarray(g.read("prim", f"type_{name}"), float)


def sheets(g):
    c = FN.Coat(SimpleNamespace(node_id="t"), g)
    P, N, L = c.even(FN.STATIONS)
    return FL.Sheets(P, N, *FN._vane(c, FN.STATIONS, L))


# -- types on a body --------------------------------------------------------------------------------------------------------------------
def test_chance_gives_each_feather_one_type_in_the_shares_asked_for():
    g, _, _ = coat(6000)
    out = cook("feather_types", _in={"feathers": g, "types": [shape("a"), shape("b", kind="down")]}, amounts="b 3, a 1")["feathers"]
    a, b = share(out, "a"), share(out, "b")
    assert set(np.unique(np.r_[a, b])) == {0.0, 1.0} and np.allclose(a + b, 1)
    assert abs(b.mean() - 0.75) < 0.03
    L = FN.Coat(None, out).even(9)[2]
    assert np.all(np.abs(L[a > 0] / 0.06 - 1) <= 0.1 + 1e-6) and np.all(np.abs(L[b > 0] / 0.035 - 1) <= 0.1 + 1e-6)


def test_painted_strokes_decide_the_type_inside_and_leave_the_rest():
    g, skin, xy = coat(3000)
    rows = [stroke("b", [-0.4, 0.2, 0], [0.4, 0.2, 0]), stroke("none", [-0.4, -0.2, 0], [0.4, -0.2, 0], 0.05)]
    paint = cook("feather_paint", strokes=json.dumps(rows))["strokes"]
    types = [shape("a"), shape("b", kind="down")]
    out = cook("feather_types", _in={"feathers": g, "types": types, "strokes": paint}, amounts="1, 0")["feathers"]
    root = np.asarray(out.P)[out.vertex_point[out.prim_start[:-1]]][:, :2]

    def near(p, y, r):
        return np.hypot(np.maximum(np.abs(p[:, 0]) - 0.4, 0), p[:, 1] - y) <= r

    assert np.array_equal(share(out, "b") > 0, near(root, 0.2, 0.1))
    assert len(root) == (~near(xy, -0.2, 0.05)).sum() and not near(root, -0.2, 0.05).any()
    only = cook("feather_types", _in={"feathers": g, "types": types, "strokes": paint}, painted=True)["feathers"]
    assert only.count("prim") == near(xy, 0.2, 0.1).sum()


def test_a_number_on_the_skin_named_as_the_type_says_where_it_grows():
    g, skin, _ = coat(3000)
    x = np.asarray(skin.P)[:, 0]
    skin.set_attrib("point", "a", (x < 0).astype(float))
    skin.set_attrib("point", "b", (x >= 0).astype(float))
    out = cook("feather_types", _in={"feathers": g, "types": [shape("a"), shape("b")], "skin": skin})["feathers"]
    rx = np.asarray(out.P)[out.vertex_point[out.prim_start[:-1]]][:, 0]
    clear = np.abs(rx) > 0.03
    assert np.array_equal((share(out, "b") > 0)[clear], (rx > 0)[clear])


def test_a_blend_of_two_equal_types_is_that_type():
    g, _, _ = coat(20)
    a, b = shape("a"), shape("b")
    one = cook("feather_types", _in={"feathers": g, "types": [a]}, pick="blend")
    two = cook("feather_types", _in={"feathers": g, "types": [a, b]}, pick="blend")
    s1 = cook("feather_strands", _in={"feathers": one["feathers"], "types": [one["types"]]})["geometry"]
    s2 = cook("feather_strands", _in={"feathers": two["feathers"], "types": [two["types"]]})["geometry"]
    assert np.abs(np.asarray(s1.P) - np.asarray(s2.P)).max() < 1e-6


def test_mirrored_feathers_are_mirror_images():
    P = np.zeros((2, 9, 3))
    P[:, :, 0] = [[0.1], [-0.1]]
    P[..., 1] = np.linspace(0, 0.2, 9)
    g = FN._feathers(P, np.broadcast_to([0.0, 0.0, 1.0], P.shape).copy())
    t = shape("w", kind="flight")
    out = cook("feather_types", _in={"feathers": g, "types": [t]}, mirror=True, size_variation=0.0)
    s = cook("feather_strands", _in={"feathers": out["feathers"], "types": [out["types"]]}, make="sheets", colour_variation=0.0)["geometry"]
    Q = np.asarray(s.P).reshape(2, FN.STATIONS, -1, 3)
    assert np.abs(Q[0] * [-1, 1, 1] - Q[1][:, ::-1]).max() < 1e-6


def test_names_and_amounts_that_make_no_sense_are_refused_plainly():
    g, _, _ = coat(5)
    with pytest.raises(GraphError, match="letters, digits"):
        shape("my feather")
    with pytest.raises(GraphError, match="two feather types"):
        cook("feather_types", _in={"feathers": g, "types": [shape("a"), shape("a")]})
    with pytest.raises(GraphError, match="Amounts"):
        cook("feather_types", _in={"feathers": g, "types": [shape("a")]}, amounts="q 2")
    paint = cook("feather_paint", strokes=json.dumps([stroke("q", [0, 0, 0], [1, 0, 0])]))["strokes"]
    with pytest.raises(GraphError, match="not wired in"):
        cook("feather_types", _in={"feathers": g, "types": [shape("a")], "strokes": paint})
    with pytest.raises(GraphError, match="strokes must be"):
        cook("feather_paint", strokes="{")


# -- a wing ------------------------------------------------------------------------------------------------------------------------------
def wing(fold=0.0, **kw):
    m = cook("main_feathers", fold=fold)
    b = cook("feathers_between", _in={"main": m["feathers"], "arm": m["arm"]}, **kw)["feathers"]
    types = [shape("flight", kind="flight"), shape("covert", kind="covert")]
    return m, cook("feather_types", _in={"feathers": b, "types": types}, pick="layer", own_length=True, bend=0.0, size_variation=0.0)


def test_feathers_between_hold_the_main_ones_exactly():
    m = cook("main_feathers", count=5)
    b = cook("feathers_between", _in={"main": m["feathers"], "arm": m["arm"]}, count=17, rows=0, variation=0.0)["feathers"]
    M = FN.Coat(None, m["feathers"]).even(13)[0]
    B = FN.Coat(None, b).even(13)[0]
    assert len(B) == 17 and np.abs(B[::4] - M).max() < 1e-6


@pytest.mark.parametrize("fold", [0.0, 0.5, 0.95, 1.0])
def test_a_whole_wing_through_the_nodes_has_no_crossings(fold):
    _, w = wing(fold)
    before = sheets(w["feathers"])
    out = cook("feather_layering", _in={"feathers": w["feathers"]})["feathers"]
    after = sheets(out)
    assert not crossings(after) and np.asarray(out.read("prim", "crowded")).max() < 4e-4
    assert np.abs(after.P[:, 0] - before.P[:, 0]).max() < 1e-9
    layer = np.asarray(out.read("prim", "layer"))
    assert np.array_equal(share(out, "covert") > 0, layer > 0)


def test_feathers_follow_their_main_ones():
    a, b = cook("main_feathers"), cook("main_feathers", fold=0.5)
    w = cook("feathers_between", _in={"main": a["feathers"], "arm": a["arm"]}, rows=0, variation=0.0, count=13)["feathers"]
    same = cook("follow_feathers", _in={"feathers": w, "rest": a["feathers"], "main": a["feathers"]})["feathers"]
    assert np.abs(np.asarray(same.P) - np.asarray(w.P)).max() < 1e-9
    moved = cook("follow_feathers", _in={"feathers": w, "rest": a["feathers"], "main": b["feathers"]})["feathers"]
    M = FN.Coat(None, b["feathers"]).even(17)[0]
    assert np.abs(FN.Coat(None, moved).even(17)[0][::2] - M).max() < 0.004
    with pytest.raises(GraphError, match="same ones"):
        cook("follow_feathers", _in={"feathers": w, "rest": a["feathers"], "main": cook("main_feathers", count=3)["feathers"]})


# -- layering and barbs --------------------------------------------------------------------------------------------------------------------
def test_layering_leaves_clear_feathers_exactly_as_they_are():
    P = np.zeros((3, 7, 3))
    P[:, :, 0] = np.arange(3)[:, None]
    P[..., 1] = np.linspace(0, 0.06, 7)
    g = FN._feathers(P, np.broadcast_to([0.0, 0.0, 1.0], P.shape).copy())
    out = cook("feather_layering", _in={"feathers": g})["feathers"]
    assert np.array_equal(np.asarray(out.P), np.asarray(g.P)) and not np.asarray(out.read("prim", "crowded")).any()


def test_strands_make_fewer_in_the_view_and_all_in_the_final():
    g, _, _ = coat(6)
    t = cook("feather_types", _in={"feathers": g, "types": [shape("a")]})
    io = {"feathers": t["feathers"], "types": [t["types"]]}
    view, full = (cook("feather_strands", final=f, _in=io, make="ribbons")["geometry"] for f in (False, True))
    assert full.count("prim") > 4 * view.count("prim")
    lo, hi = np.asarray(full.P).min(0), np.asarray(full.P).max(0)
    assert np.abs(np.asarray(view.P).min(0) - lo).max() < 0.004 and np.abs(np.asarray(view.P).max(0) - hi).max() < 0.004
    n = np.asarray(full.read("point", "N"))
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)
    lines = cook("feather_strands", _in=io, make="curves")["geometry"]
    B = F.from_geometry(t["types"])[0].count
    assert lines.count("prim") == 6 * (2 * B + 1) and not np.asarray(lines.prim_closed).any()


@pytest.fixture
def own_cache(tmp_path, monkeypatch):
    """Feather pictures go to the test's own folder."""
    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "imports"))
    return tmp_path / "feathers"


def test_a_textured_coat_is_bent_sheets_that_wear_their_types_pictures(own_cache):
    g, _, _ = coat(30)
    t = cook("feather_types", _in={"feathers": g, "types": [shape("a"), shape("b", kind="down")]}, amounts="1, 1")
    io = {"feathers": t["feathers"], "types": [t["types"]]}
    out = cook("feather_strands", _in=io, texture_size=256)["geometry"]
    kept = sorted(own_cache.glob("drawn-*.png"))
    assert len(kept) == 2  # one file for each type
    assert out.count("prim") < 30 * 400  # sheets, not thousands of barbs
    uv = np.asarray(out.read("point", "uv"))
    assert uv.min() >= 0 and uv.max() <= 1
    assert np.allclose(np.linalg.norm(np.asarray(out.read("point", "N")), axis=1), 1, atol=1e-3)
    # a sheet covers what the barbs cover
    bars = cook("feather_strands", _in=io, make="ribbons", final=True)["geometry"]
    for f in (np.min, np.max):
        assert np.abs(f(np.asarray(out.P), 0) - f(np.asarray(bars.P), 0)).max() < 0.01
    when = [k.stat().st_mtime_ns for k in kept]
    cook("feather_strands", _in=io, texture_size=256)
    assert [k.stat().st_mtime_ns for k in kept] == when and len(list(own_cache.iterdir())) == 2  # used again, not drawn again


def test_drawn_splines_become_a_feather_and_the_whole_chain_cooks_in_a_graph():
    e = Engine()
    from orrunfx.fields import curves as CV

    for k, x in enumerate((-0.02, 0.0, 0.03)):
        pts = [[0, 0, 0], [x, 0.05, 0], [x, 0.12, 0], [0, 0.2 if x == 0 else 0.19, 0]]
        e.create_node("field_spline", f"l{k}", {"points": json.dumps(CV.recalc([CV.point(p) for p in pts])), "cyclic": False})
    e.create_node("curves_from_splines", "lines")
    e.create_node("feather_shape", "drawn", {"name": "drawn"})
    e.create_node("sphere_mesh", "body", {"radius": 0.3, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 120, "even": True})
    e.create_node("groom_fibres", "groom", {"kind": "feather"})
    for t, name in (("feather_types", "types"), ("feather_layering", "layers"), ("feather_strands", "strands")):
        e.create_node(t, name)
    for k in range(3):
        e.connect(f"l{k}", "field", "lines", "splines")
    for a in (("lines", "curves", "drawn", "curves"), ("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin"), ("groom", "fibres", "types", "feathers"), ("drawn", "type", "types", "types"),
              ("types", "feathers", "layers", "feathers"), ("body", "geometry", "layers", "body"), ("layers", "feathers", "strands", "feathers"),
              ("types", "types", "strands", "types")):  # fmt: skip
        e.connect(*a)
    t = F.from_geometry(e.geometry("drawn"))[0]
    assert t.name == "drawn" and t.length == pytest.approx(0.2, rel=0.02)
    s = sheets(e.geometry("layers"))
    d = np.linalg.norm(s.samples(np.arange(len(s.P))).reshape(-1, 3) - [0, 0, 1.0], axis=1)
    assert not crossings(s) and d.min() > 0.298
    assert e.geometry("strands").count("prim") > 10_000


# -- commands --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("what", ["sphere_mesh", "field_sphere"])
def test_add_feathers_covers_a_shape_and_moves_with_it(what):
    e = Engine()
    ball = e.add_shape(what, "Ball", {"radius": 0.2, **({"center": [0, 0, 0]} if what == "sphere_mesh" else {})})
    got = e.add_feathers(kinds=["contour", "down"], count=80)
    assert got["id"] == ball["id"] and [o["name"] for o in e.list_objects()["objects"]] == ["Ball"]
    P = np.asarray(e.geometry(got["nodes"]["strands"]).P)
    assert np.linalg.norm(P, axis=1).max() > 0.202
    e.transform_object("Ball" if ball["id"] == "Ball" else ball["id"], move=[1.0, 0.0, 0.0])
    end = e.list_objects()["objects"][0]["node"]
    assert np.allclose(np.asarray(e.geometry(end).P), P + [1.0, 0.0, 0.0], atol=1e-5)
    n = e.geometry(got["nodes"]["types"]).count("prim")
    stroke_ = e.groom_stroke(got["nodes"]["paint"], [[0.0, 0.0, 0.2], [0.0, 0.05, 0.19]], radius=0.1, invert=True)
    assert stroke_["brush"] == "none" and e.geometry(got["nodes"]["types"]).count("prim") < n
    with pytest.raises(CommandError, match="already"):
        e.add_feathers()
    e.undo(), e.undo(), e.undo()
    assert not any(k["type"].startswith("feather") for k in e.scene.graph["nodes"].values())


def test_add_feathers_says_what_is_wrong():
    e = Engine()
    with pytest.raises(CommandError, match="pick a shape"):
        e.add_feathers()
    e.add_shape("sphere_mesh")
    for bad in ({"kinds": ["wool"]}, {"count": -1}, {"length": float("nan")}):
        with pytest.raises(CommandError):
            e.add_feathers(**bad)


def test_add_wing_makes_an_object_that_folds_by_key():
    e = Engine()
    e.add_shape("sphere_mesh", "Ball")
    a, b = e.add_wing(feathers=10, rows=1), e.add_wing("Left", feathers=10, rows=1, other_side=True)
    assert [o["name"] for o in e.list_objects()["objects"]] == ["Ball", "Wing", "Left"]
    P, Q = (np.asarray(e.geometry(k["nodes"]["strands"]).P) for k in (a, b))
    assert np.abs(P.max(0)[1] + Q.min(0)[1]) < 0.01 and np.abs(P.max(0)[0] - Q.max(0)[0]) < 0.01  # a pair
    e.set_node_param(a["nodes"]["main"], "fold", 1.0)
    assert np.ptp(np.asarray(e.geometry(a["nodes"]["strands"]).P)[:, 0]) < 0.6 * np.ptp(P[:, 0])


def test_a_saved_wing_opens_the_same(tmp_path):
    e = Engine()
    n = e.add_wing(feathers=8, rows=1, fold=0.3)["nodes"]["strands"]
    e.save_scene(str(tmp_path / "wing.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "wing.orrun"))
    assert np.array_equal(np.asarray(e.geometry(n).P), np.asarray(f.geometry(n).P))
