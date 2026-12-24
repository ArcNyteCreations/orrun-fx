# SPDX-License-Identifier: GPL-3.0-or-later
"""What a review of the plants found: parts of one plant in the wind, hand edits that stay put, places along curves, and more
(docs/PLANTS.md)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry
from orrunfx.plants.motion import ONE, Wind, blow, react
from orrunfx.scatter import Along, Skin, scatter


def hill(n=40, half=15.0, high=5.0):
    x, y = np.meshgrid(np.linspace(-half, half, n + 1), np.linspace(-half, half, n + 1))
    P = np.stack([x.ravel(), y.ravel(), high * np.exp(-(x**2 + y**2) / 60).ravel()], 1)
    i = np.arange(n * n) + np.repeat(np.arange(n), n)
    return P, np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])


def pose(g, i):
    k = int(np.flatnonzero(np.asarray(g.read("point", "id")) == i)[0])
    return np.array(g.P[k]), np.array(I.axes(g)[k])


# -- one plant in the wind -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grown():
    out = {}
    for level in ("near", "close"):
        e = Engine()
        e.create_node("plant", "p", {"species": "hazel" if level == "near" else "birch", "age": 4.0, "seed": 2})
        e.create_node("grow_plant", "g", {"level": level, "trunk": False, "leaves": 3000})
        e.connect("p", "plant", "g", "plant")
        out[level] = e.geometry("g")
    return out


@pytest.mark.parametrize("level", ["near", "close"])
def test_all_parts_of_a_plant_bend_as_one(grown, level):
    g = grown[level]
    assert g.has_attrib("point", ONE) and I.is_copy(g).any()
    w = Wind(14.0, 0.0, 0.0, 30.0, 1.0, 0.0, 0.0)  # only the bend, so that parts at one height go equally far
    a, b = I.real(g), I.real(blow(g, w, 1.0, eye=(3, 0, 1), own_within=8.0))
    want = blow(a, w, 1.0)  # laid out as one mesh there is no telling its parts apart
    way = np.linalg.norm(want.P - a.P, axis=1)
    off = np.linalg.norm(b.P - want.P, axis=1)
    assert way.max() > 0.1 and off.max() < (1e-6 if level == "near" else 0.1 * way.max())


def test_a_plant_that_was_moved_bends_the_same(grown):
    g = grown["near"]
    w, T = Wind(14.0, 0.0, 0.0), np.eye(4)
    T[:3, 3] = [10.0, -4.0, 2.0]
    away = I.place(g, T @ I.matrices(g))
    still = blow(g, replace_gusts(w), 1.0)
    assert np.allclose(I.real(blow(away, replace_gusts(w), 1.0)).P - T[:3, 3], I.real(still).P, atol=1e-6)


def replace_gusts(w):
    from dataclasses import replace

    return replace(w, gusts=0.0)


@pytest.mark.parametrize("level", ["near", "close"])
def test_a_plant_leans_from_someone_as_one(grown, level):
    g = grown[level]
    out, near = react(g, np.array([[0.3, 0.0, 0.0]]), 1.5)
    a, b = I.real(g).P, I.real(out).P
    assert near.min() > 0.5 and len(np.unique(np.round(near, 6))) == 1
    q = np.random.default_rng(0).integers(0, len(a), (300, 2))  # stiff: every distance stays
    assert np.allclose(np.linalg.norm(a[q[:, 0]] - a[q[:, 1]], axis=1), np.linalg.norm(b[q[:, 0]] - b[q[:, 1]], axis=1), atol=1e-5)
    assert np.abs(b - a).max() > 0.1


def test_plants_beside_a_single_one_still_move_on_their_own(grown):

    pts = Geometry.from_points([[20.0, 0, 0], [40.0, 0, 0]])
    many = I.make(pts, [grown["near"]], np.zeros(2, int), np.eye(3))
    both = Geometry.merge([grown["near"], many])
    out = blow(both, Wind(10.0, 0.0), 2.0)
    P = I.real(out).P
    assert I.real(both).count("point") == len(P)
    assert np.isclose(np.asarray(out.P)[:, 0].max(), 40.0)


def test_plant_mode_finds_a_tree_that_has_wind():
    from orrunfx.app.plant_draw import affine

    e = Engine()
    e.plants_add("one oak", center=[10, 0, 0])
    k = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "grow_plant")
    assert np.allclose(affine(e.scene.graph, k)[0], [10, 0, 0])
    e.plants_wind()
    assert any(n["type"] == "plant_wind" for n in e.scene.graph["nodes"].values())
    assert np.allclose(affine(e.scene.graph, k)[0], [10, 0, 0])


# -- hand edits ------------------------------------------------------------------------------------------------------
@pytest.fixture
def crates():
    e = Engine()
    e.create_node("grid", "floor", {"size": [20.0, 20.0, 20.0], "plane": "XY"})
    e.create_node("box_mesh", "crate")
    e.create_node("scatter_things", "s", {"density": 0.1, "seed": 3})
    e.connect("floor", "geometry", "s", "surface")
    e.connect("crate", "geometry", "s", "things")
    return e


@pytest.mark.parametrize("params", [{}, {"face": "point", "face_at": [100.0, 0, 0], "turn_low": 0.0, "turn_high": 0.0}, {"axis": "x", "lean": 30.0, "flip": 0.5, "sink": 0.2},
                                    {"on": "inside", "density": 40.0}])  # fmt: skip
def test_pinning_changes_nothing_and_reset_undoes_it(crates, params):
    e = crates
    if params.get("on") == "inside":
        e.create_node("box_mesh", "room")
        e.disconnect("floor", "geometry", "s", "surface")
        e.connect("room", "geometry", "s", "surface")
    for k, v in params.items():
        e.set_node_param("s", k, v)
    g = e.geometry("s")
    n, i = g.count("point"), int(g.read("point", "id")[n_mid(g)])
    P, A = pose(g, i)
    e.scatter_edit("s", "pin", ids=[i])
    g = e.geometry("s")
    new = int(np.asarray(g.read("point", "id")).min())
    Q, B = pose(g, new)
    assert g.count("point") == n and new < 0
    assert np.allclose(P, Q, atol=1e-3) and np.allclose(A, B, atol=1e-3)
    e.scatter_edit("s", "change", ids=[new], scale=2.0, turn=90.0)
    assert np.isclose(np.linalg.norm(pose(e.geometry("s"), new)[1][:, 0]), 2 * np.linalg.norm(A[:, 0]), rtol=1e-3)
    e.scatter_edit("s", "paint", points=[[90, 90]])  # beside a pinned thing the brushes work on
    e.scatter_edit("s", "erase", points=[[90, 90]], size=5.0)
    e.scatter_edit("s", "reset", ids=[new])
    g = e.geometry("s")
    assert g.count("point") == n and np.allclose(pose(g, i)[0], P) and np.allclose(pose(g, i)[1], A)


def n_mid(g):
    return g.count("point") // 2


def test_a_thing_that_is_not_there_is_refused(crates):
    for action, more in (("put", {"points": [[2, 2]]}), ("paint", {"points": [[2, 2]]}), ("change", {"ids": [int(crates.geometry("s").read("point", "id")[0])]})):
        for k in (7, -1):
            with pytest.raises(CommandError, match="no thing number"):
                crates.scatter_edit("s", action, thing=k, **more)
    assert crates.scatter_edit("s", "put", points=[[2, 2]], thing=0)["added"] == 1


def test_painting_follows_the_amount(crates):
    e = crates
    e.set_node_param("s", "amount", 2000)  # on 400 m²: 5 a m²
    n = e.scatter_edit("s", "paint", points=[[-2.5, 0], [2.5, 0]], size=2.0)["added"]
    area = 5 * 4 + np.pi * 4
    assert 0.5 * 5 * area < n < 1.3 * 5 * area


def test_painting_things_that_stay_together(crates):
    e = crates
    e.create_node("box_mesh", "lid")
    e.connect("lid", "geometry", "s", "things")
    e.set_node_param("s", "together", True)
    e.set_node_param("s", "density", 2.0)
    assert e.scatter_edit("s", "paint", points=[[0, 0]], size=3.0)["added"] > 5
    assert e.geometry("s").count("point")


# -- along curves ----------------------------------------------------------------------------------------------------
def test_short_curves_share_the_places():
    many = Along([[[i, 0, 0], [i, 0, 0.3]] for i in range(1000)])
    for even in (True, False):
        for density in (0.5, 1.6, 1.7, 5.0):
            assert abs(len(many.places(density, 1, even)) - 300 * density) < 25


def test_a_change_by_hand_never_lands_on_another_post():
    row = Along([[[0, 0, 0], [10, 0, 0]]])
    a, b = (dict(zip(s.id.tolist(), s.P[:, 0], strict=True)) for s in (row.places(1.0, 1), row.places(1.2, 1)))
    assert len(a) == 10 and len(b) == 12 and not any(k in b and not np.isclose(b[k], x) for k, x in a.items())
    a, b = (dict(zip(s.id.tolist(), s.P[:, 0], strict=True)) for s in (row.places(1.0, 1, False), row.places(1.2, 1, False)))
    assert all(np.isclose(b[k], x) for k, x in a.items())  # by chance: more only adds
    bent = Along([[[0, 0, 0], [5, 0, 0.1], [10, 0, 0]]])
    assert np.array_equal(row.places(1.0, 1).id, bent.places(1.0, 1).id)  # and a curve that moves keeps them


# -- surfaces --------------------------------------------------------------------------------------------------------
def test_a_mesh_says_its_height_fast_and_beside_it_its_edge():
    P, T = hill()
    s = Skin(P, T)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-14, 14, (2, 20_000))
    Q, N, know = s.at(x, y)
    assert np.abs(Q[:, 2] - 5 * np.exp(-(x**2 + y**2) / 60)).max() < 0.03 and N[:, 2].min() > 0.5 and len(know["slope"]) == len(x)
    assert np.allclose(s.at(np.array([30.0]), np.array([0.0]))[0][0], [15, 0, P[np.isclose(P[:, 0], 15) & np.isclose(P[:, 1], 0), 2][0]])


def test_a_trail_stays_on_its_mesh():
    e = Engine()
    e.create_node("grid", "floor", {"size": [30.0, 30.0, 30.0], "plane": "XY"})
    e.create_node("trail", "t", {"places": "-20 0; 20 0", "fine": 60})
    e.connect("floor", "geometry", "t", "surface")
    with pytest.raises(CommandError, match="off the land"):
        e.geometry("t", "line")
    e.set_node_param("t", "places", "-10 0; 10 0")
    assert np.abs(e.geometry("t", "line").P[:, 0]).max() < 10.1


def test_a_map_is_pictured_over_its_whole_terrain(tmp_path):
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 5})
    e.own_map_add("glow")
    k = e.own_maps()["maps"][0]["node"]
    if not any(ln["to"] == k and ln["in"] == "terrain" for ln in e.scene.graph["links"]):
        e.connect("land", "terrain", k, "terrain")
    e.land_draw(k, {"kind": "spot", "at": [0, 0], "width": 10.0})
    box = e.own_map_picture("glow", str(tmp_path / "m.png"), 33)["extent"]
    from orrunfx.core import nodegraph as G

    assert np.allclose(box, G.Graph(e.scene.graph).evaluate("land", frame=1.0)["terrain"].extent())


# -- cutting back and leaving out --------------------------------------------------------------------------------------
def test_a_later_trim_never_grows_a_plant_back():
    e = Engine()
    e.create_node("plant", "p", {"species": "oak"})
    for k, a in (("one", 4.0), ("two", 9.0), ("three", 0.0)):
        e.create_node("plant_trim", k, {"above": a})
    e.connect("p", "plant", "one", "plant")
    e.connect("one", "plant", "two", "plant")
    e.connect("two", "plant", "three", "plant")
    from orrunfx.core import nodegraph as G

    assert G.Graph(e.scene.graph).evaluate("three", frame=1.0)["plant"].above == 4.0


@pytest.mark.parametrize("last,left", [(0, 5), (2, 3), (5, 0), (7, 0)])
def test_leaving_out_more_than_there_are_leaves_none(last, left):
    e = Engine()
    e.create_node("box_mesh", "b")
    e.create_node("copies_array", "a", {"count": 5, "last": last})
    e.connect("b", "geometry", "a", "things")
    assert e.geometry("a").count("point") == left


# -- copies that move, in finals ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("turned", [False, True])
def test_copies_moved_by_keys_blur(turned):
    pytest.importorskip("orrunrender")
    from orrunrender.scene import Scene

    from orrunfx.render.orrun import add_motion

    V, T = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([[0, 1, 2]])

    def at(f):
        c, s = (np.cos(0.1 * f), np.sin(0.1 * f)) if turned else (1.0, 0.0)
        M = np.tile(np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0.0]]), (4, 1, 1))
        M[:, 0, 3] = np.arange(4) * 3 + 0.2 * f
        sc = Scene()
        sc.add_mesh("m", V, T, sc.add_material(), copies=M)
        return sc

    now, a, b = at(0), at(-1), at(1)
    notes = add_motion(now, a, b, 0.5)
    m = now.meshes[0]
    assert not notes
    if not turned:
        assert np.allclose(m.copy_move, [0.2, 0, 0])
    else:
        assert np.allclose(m.vertices_next, b.meshes[0].real().vertices) and np.allclose(m.vertices_prev, a.meshes[0].real().vertices)


def test_a_scatter_by_hand_with_axes_is_checked():
    from orrunfx.scatter import ScatterError

    P, T = hill(4)
    with pytest.raises(ScatterError, match="axes"):
        scatter(Skin(P, T), {"density": 0.1, "by_hand": json.loads('{"add": [{"at": [0, 0], "axes": [1, 2]}]}')})


# -- drawing on the land ------------------------------------------------------------------------------------------------
def test_the_pointer_meets_the_mesh_that_things_stand_on():
    from orrunfx.app.land_draw import MapLook

    P, T = hill()
    e = Engine()
    e.create_node("grid", "floor", {"size": [30.0, 30.0, 30.0], "plane": "XY"})
    e.create_node("transform_geometry", "up", {"translate": [0.0, 0.0, 5.0]})
    e.connect("floor", "geometry", "up", "geometry")
    e.create_node("scatter_things", "s", {})
    e.connect("up", "geometry", "s", "surface")
    look = MapLook(lambda: e.scene.graph, lambda: None)
    look.ask("s", 0.0)
    look.wait()
    d = np.array([1.0, 0.0, -0.5])
    assert look.error == "" and np.allclose(look.hit(np.array([-4.0, 0, 7.0]), d / np.linalg.norm(d)), [0, 0, 5.0], atol=1e-3)
