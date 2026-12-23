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
