# SPDX-License-Identifier: GPL-3.0-or-later
"""The finished places a scene can start from (docs/plans/scene-starters.md)."""

import json
import math

import numpy as np
import pytest

from orrunfx.core import validate as V
from orrunfx.core.commands import PRESETS, Engine
from orrunfx.core.places import LAKE, PLACES, RUIN


@pytest.fixture(params=list(PLACES))
def placed(request):
    e = Engine()
    e.new_scene(request.param, seed=7)
    return request.param, e


def test_places_are_listed_as_a_group():
    e = Engine()
    group = {p["name"]: p["group"] for p in e.describe_presets()}
    assert {k for k, g in group.items() if g == "Places"} == set(PLACES) and group["dam_break"] == "Simulations"
    assert list(PRESETS)[0] == "fluid_tank_gate"  # the templates come first, as before
    from orrunfx.library import sources

    assert {f"start:{k}" for k in PLACES} <= {r["ref"] for r in sources.find()}


def test_a_place_is_a_whole_scene(placed, tmp_path):
    """It is valid, has a camera, light and something shown, and a file holds all of it."""
    name, e = placed
    s = e.scene
    V.validate_scene(s)
    assert s.settings.seed == 7
    assert s.render.camera and s.lighting and s.lighting["atmosphere"]
    assert not s.lighting.get("floor") and not s.lighting.get("backdrop")  # no studio left in it
    types = [n["type"] for n in s.graph["nodes"].values()]
    assert s.graph.get("display") or "effect_output" in types
    e.save_scene(str(tmp_path / "place.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "place.orrun"))
    assert json.dumps(f.scene.graph, sort_keys=True) == json.dumps(s.graph, sort_keys=True)
    assert f.scene.lighting == s.lighting and f.scene.render == s.render


def test_nodes_stand_apart_in_the_graph(placed):
    pos = [tuple(n["pos"]) for n in placed[1].scene.graph["nodes"].values()]
    assert len(set(pos)) == len(pos)


@pytest.mark.parametrize("name", ["cottage_interior", "cave"])
def test_what_a_place_builds(name):
    """The meshes are made, stay in reach, and the camera stands free inside the room."""
    from scipy.spatial import cKDTree

    e = Engine()
    e.new_scene(name)
    shell = e.geometry("walls_mesh" if name == "cottage_interior" else "cavern_rough")
    P = shell.P
    eye = np.array(e.scene.render.camera["eye"])
    assert (P.min(0) < eye).all() and (P.max(0) > eye).all()
    assert cKDTree(P).query(eye)[0] > 0.2


def test_the_ground_is_where_a_place_expects_it():
    """The numbers in core/places.py belong to these terrains: the camera stands on the ground, and the lake has a shore."""
    from orrunfx.terrain import presets as TP
    from orrunfx.terrain.ground import reader

    def ground(name, x, y):
        return float(reader(TP.preset(name), 0.5)(np.array([x]), np.array([y]))[0])

    for place, land in (("mountain_morning", None), ("old_ruin", "river_plain"), ("night_lake", "glacial_valley")):
        e = Engine()
        e.new_scene(place)
        x, y, z = e.scene.render.camera["eye"]
        own = land or float(reader(e._terrain("layers")[1], 0.5)(np.array([x]), np.array([y]))[0])  # the mountain has a terrain of its own
        under = own if land is None else max(ground(land, x, y), LAKE if place == "night_lake" else -math.inf)
        assert 0.8 < z - under < 3.0, place
    assert abs(ground("river_plain", RUIN[0], RUIN[1]) - RUIN[2]) < 0.5
    assert ground("glacial_valley", 0.0, 150.0) > LAKE + 1.0 > LAKE - 1.0 > ground("glacial_valley", -38.0, 68.0)
