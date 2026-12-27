# SPDX-License-Identifier: GPL-3.0-or-later
"""Scatter, own-map and trail nodes in a graph, on a mesh and on a terrain (docs/PLANTS.md)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import Engine


@pytest.fixture
def e():
    e = Engine()
    e.create_node("grid", "ground", {"size": [40.0, 40.0, 0.0]})
    e.create_node("box_mesh", "ball", {})
    e.create_node("scatter_things", "s", {"density": 0.5, "name": "stones"})
    e.connect("ground", "geometry", "s", "surface")
    e.connect("ball", "geometry", "s", "things")
    return e


def cook(e, node, out="geometry"):
    return G.Graph(e.scene.graph).evaluate(node)[out]


def test_things_land_on_the_surface(e):
    g = cook(e, "s")
    n = g.count("point")
    assert 600 < n < 1000
    assert np.abs(g.P[:, :2]).max() <= 20.0 + 1e-6
    assert I.real(g).count("point") == 8 * n


def test_a_rule_from_your_own_map_holds(e):
    e.create_node("own_map", "m", {"name": "power"})
    e.create_node("own_map_spot", "spot", {"at": [5.0, 0.0, 0.0], "size": 6.0})
    e.create_node("scatter_where", "r", {"what": "power", "low": 0.5, "use_high": False, "soft": 0.0})
    e.connect("m", "map", "spot", "map")
    e.connect("spot", "map", "r", "map")
    e.connect("r", "rule", "s", "rules")
    P = cook(e, "s").P
    assert len(P) > 5
    assert np.hypot(P[:, 0] - 5, P[:, 1]).max() < 6.0


def test_a_second_layer_keeps_away_from_the_first(e):
    from scipy.spatial import cKDTree

    e.create_node("scatter_things", "t", {"density": 0.5, "name": "pegs", "seed": 5})
    e.create_node("scatter_near", "away", {"layer": "stones", "keep": "away", "within": 1.0})
    for a, o, b, i in (("ground", "geometry", "t", "surface"), ("ball", "geometry", "t", "things"), ("s", "geometry", "t", "before"), ("away", "rule", "t", "rules")):
        e.connect(a, o, b, i)
    a, b = cook(e, "s"), cook(e, "t")
    assert cKDTree(a.P[:, :2]).query(b.P[:, :2])[0].min() >= 1.0 - 1e-6


def test_a_trail_on_a_terrain_presses_growth_down(e):
    e.create_node("terrain_macro", "macro", {"size": 64, "cell": 30.0, "steps": 10})
    e.create_node("trail", "path", {"places": "-300 0; 300 100", "width": 20.0, "wander": 0.0, "use": 1.0})
    e.connect("macro", "terrain", "path", "terrain")
    r = G.Graph(e.scene.graph).evaluate("path")
    line = r["line"].P
    assert len(line) > 5
    assert np.ptp(line[:, 2]) > 0
    e.create_node("scatter_things", "grass", {"density": 0.002, "name": "grass"})
    e.connect("macro", "terrain", "grass", "terrain")
    e.connect("ball", "geometry", "grass", "things")
    e.create_node("press_down", "press", {})
    e.connect("grass", "geometry", "press", "geometry")
    e.connect("path", "map", "press", "map")
    assert 0 < cook(e, "press").count("point") < cook(e, "grass").count("point")


def test_filled_from_hollows_is_strong_low_down(e):
    e.create_node("terrain_macro", "macro", {"size": 64, "cell": 30.0, "steps": 10})
    e.create_node("own_map", "m", {"name": "pool"})
    e.create_node("own_map_fill", "f", {"of": "height", "low": 400.0, "high": 200.0})
    e.connect("macro", "terrain", "m", "terrain")
    e.connect("m", "map", "f", "map")
    e.create_node("grid", "g2", {"size": [1000.0, 1000.0, 0.0]})
    e.create_node("own_map_attribute", "a", {})
    e.connect("g2", "geometry", "a", "geometry")
    e.connect("f", "map", "a", "map")
    v = cook(e, "a").attrib("point", "pool")
    assert np.ptp(v) > 0.1
