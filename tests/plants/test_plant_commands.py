# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for plants and the user's own maps (docs/PLANTS.md)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core import plant_commands as PC
from orrunfx.core.commands import CommandError, Engine


@pytest.fixture
def land():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    return e


def test_a_community_grows_on_the_scenes_terrain_and_is_one_undo_step(land):
    n = len(land.scene.graph["nodes"])
    r = land.plants_add("meadow", size=20.0, climate="temperate")["nodes"]
    g = G.Graph(land.scene.graph).evaluate(r["plants"])["geometry"]
    assert g.count("point") > 100
    land.undo()
    assert len(land.scene.graph["nodes"]) == n


def test_one_plant_needs_no_ground():
    e = Engine()
    r = e.plants_add("one fern", center=[2.0, 0.0, 0.0])["nodes"]
    assert e.scene.graph["display"] == r["moved"]


def test_plants_beside_something_shown_get_their_own_output(land):
    land.create_node("box_mesh", "crate", {})
    land.set_node_flag("crate", "display", True)
    r = land.plants_add("fern", size=20.0)["nodes"]
    assert r["shown"] in land.effect_outputs()
    assert land.scene.graph["display"] == "crate"


def test_plant_settings_are_checked_and_can_go_back(land):
    land.create_node("plant", "p", {"species": "oak"})
    land.plant_set("p", {"leaf.length": 0.3, "leaf.outline": "heart"})
    s = G.Graph(land.scene.graph).evaluate("p")["plant"].species
    assert s.leaf.length == 0.3
    assert s.leaf.outline == "heart"
    land.plant_set("p", {"leaf.length": None})
    assert G.Graph(land.scene.graph).evaluate("p")["plant"].species.leaf.length == PC_oak().leaf.length
    for bad in ({"leaf.lenght": 1}, {"leaf.outline": "banana"}, {"leaf.length": "long"}, {"leaf.length": float("nan")}):
        with pytest.raises(CommandError):
            land.plant_set("p", bad)


def PC_oak():
    from orrunfx.plants.presets import preset

    return preset("oak")


def test_there_is_no_map_until_one_is_added(land):
    assert land.own_maps()["maps"] == []
    nid = land.own_map_add("Old roads")["node"]
    assert [m["name"] for m in land.own_maps()["maps"]] == ["Old roads"]
    with pytest.raises(CommandError):
        land.own_map_add("old roads")
    land.land_draw("Old roads", {"kind": "line", "points": [[-50, 0], [50, 0]], "width": 20})
    land.land_draw("Old roads", {"kind": "line", "points": [[0, -50], [0, 50]], "width": 20})
    v, _box = PC.map_picture(land.scene.graph, nid, 65, box=(-60, -60, 60, 60))
    assert v[32, 32] == pytest.approx(1.0)  # crossings add up, to the map's most
    land.land_draw("Old roads", {"kind": "line", "points": [[0, -50], [0, 50]], "width": 40}, at=1)
    land.land_draw("Old roads", at=0)
    assert [m["width"] for m in land.own_maps()["maps"][0]["marks"]] == [40]


def test_strokes_and_lines_reach_the_terrains_own_mask_and_spline(land):
    land.create_node("terrain_mask", "mask", {})
    land.create_node("terrain_spline", "river", {})
    land.land_draw("mask", {"kind": "brush", "points": [[0, 0], [100, 0]], "size": 20})
    land.land_draw("mask", {"kind": "spot", "at": [0, 50], "size": 10, "erase": True})
    p = land.scene.graph["nodes"]["mask"]["params"]
    assert p["source"] == "paint"
    from orrunfx.terrain.shapes import eval_mask

    w = eval_mask({**p, "kind": "mask"}, np.array([50.0, 50.0]), np.array([0.0, 60.0]), {}, (-500.0, -500.0, 500.0, 500.0))
    assert w[0] > 0.9
    assert w[1] < 0.1
    land.land_draw("river", {"kind": "line", "points": [[0, 0], [30, 5]], "width": 12})
    assert land.scene.graph["nodes"]["river"]["params"]["width"] == 12


@pytest.mark.parametrize("mark", [{"kind": "blot"}, {"kind": "line", "points": [[0, 0]]}, {"kind": "spot"}, {"kind": "brush", "points": [["a", 0]]}, "x"])
def test_bad_marks_are_refused_and_change_nothing(land, mark):
    land.own_map_add("m")
    was = json.dumps(land.scene.graph)
    with pytest.raises(CommandError):
        land.land_draw("m", mark)
    assert json.dumps(land.scene.graph) == was


def test_a_map_as_a_picture(land, tmp_path):
    land.own_map_add("pool")
    land.land_draw("pool", {"kind": "spot", "at": [0, 0], "size": 100})
    r = land.own_map_picture("pool", str(tmp_path / "p.png"), 65)
    assert (tmp_path / "p.png").exists()
    assert r["range"][1] > 0.9


def test_the_list_names_everything():
    r = Engine().plants_list(settings="leaf")
    assert len(r["plants"]) >= 45
    assert "leaf.length" in r["settings"]


# -- signs of life, and the Library ---------------------------------------------------------------------------------
from orrunfx.plants.sets import SIGNS  # noqa: E402


def _hilly(e):
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})


@pytest.mark.parametrize("what", [k for k, s in SIGNS.items() if not s.trail])
def test_every_sign_of_life_lies_on_the_land(what):
    e = Engine()
    _hilly(e)
    steps = len(e._undo)
    made = e.life_add(what, on="land", size=120.0, seed=2, density=2.0)["nodes"]
    assert len(e._undo) == steps + 1
    layer = next(n for n in made if e.scene.graph["nodes"][n]["type"] == "scatter_things")
    g = e.geometry(layer)
    n = g.count("point")
    assert n > 0 and len(g.refs) >= 1
    assert np.abs(np.asarray(g.P)[:, :2]).max() <= 60.0 + 1e-6
    if SIGNS[what].burnt:
        assert np.linalg.norm(np.asarray(g.P)[:, :2], axis=1).max() <= 20.0


def test_a_trail_treads_down_what_grows_there():
    e = Engine()
    _hilly(e)
    layer = e.plants_add("meadow grass", on="land", size=30.0)["nodes"]["plants"]
    made = e.life_add("animal trail", on="land", size=24.0)["nodes"]
    press = next(n for n in made if n.endswith("_trodden"))
    links = e.scene.graph["links"] if "links" in e.scene.graph else e.scene.graph["edges"]
    assert any(ln["from"] == layer and ln["to"] == press for ln in links)
    assert not any(ln["from"] == layer and ln["to"] != press for ln in links)
    before, after = e.geometry(layer), e.geometry(press)
    assert after.count("point") <= before.count("point")
    assert e.geometry(next(n for n in made if e.scene.graph["nodes"][n]["type"] == "footprints")).count("point") > 20


def test_signs_are_refused_in_words():
    e = Engine()
    with pytest.raises(CommandError, match="old logs"):
        e.life_add("dragons")
    with pytest.raises(CommandError, match="nothing to grow on"):
        e.life_add("old logs")


def test_the_library_lists_and_places_plants():
    e = Engine()
    rows = e.library_search(kind="plant")["items"]
    refs = {r["ref"] for r in rows}
    assert {"plant:oak", "growth:broadleaf_forest", "life:old_logs"} <= refs
    out = e.library_place("plant:fly_agaric", position=[1.0, 2.0, 0.0])
    assert out["placed"] == "Fly agaric"
    _hilly(e)
    made = e.library_place("life:old_stumps", target="land")
    assert e.geometry(next(n for n in made["nodes"] if e.scene.graph["nodes"][n]["type"] == "scatter_things")).count("point") > 0


@pytest.mark.parametrize("kind", ["savanna", "desert"])
def test_a_community_brings_the_climate_it_lives_in(land, kind):
    r = land.plants_add(kind, size=60.0)
    assert "note" not in r and land.scene.graph["nodes"][r["nodes"]["climate"]]["params"]["kind"] == kind
    assert land.geometry(r["nodes"]["plants"], frame=0).count("point") > 0
    out = land.plants_add("mixed forest", size=20.0)  # the scene's climate counts from now on, and the answer says it is wrong
    assert "can't live" in out["note"] and "temperate" in out["note"]


def test_a_wood_past_the_size_limit_reaches_the_renderer_as_copies(land, monkeypatch):
    from orrunfx.core import geometry
    from orrunfx.plants import stand
    from orrunfx.render.orrun import shot_from_engine

    monkeypatch.setattr(stand, "SHARED", 100_000)  # (a full-detail wood holds 8 GB, too much beside other tests)
    land.plants_add("fern", size=20.0)
    land.plants_add("birch wood", size=30.0)
    monkeypatch.setattr(geometry, "MAX_ELEMENTS", 2_000_000, raising=True)
    shot = shot_from_engine(land)
    assert not shot.notes and sum(m.copies is not None for m in shot.meshes) > 20
