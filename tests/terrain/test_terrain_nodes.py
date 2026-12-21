# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain nodes in the graph (docs/TERRAIN.md): every node cooks, features steer the macro layer, To Field
Model gives a field the viewport can show."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.terrain.core import Terrain

TERRAIN_NODES = {"terrain_macro", "terrain_preset", "terrain_shape", "terrain_spline", "terrain_mask",
                 "terrain_detail", "terrain_amplify", "terrain_strata", "terrain_noise", "terrain_climate",
                 "terrain_material", "terrain_scatter", "terrain_to_field"}


def test_every_terrain_node_is_registered_with_help_and_summary():
    names = {k for k, t in G.NODE_TYPES.items() if t.category == "terrain"}
    assert TERRAIN_NODES <= names
    for k in names:
        t = G.NODE_TYPES[k]
        assert t.help and t.summary, k


def _chain(e: Engine) -> None:
    e.create_node("terrain_spline", "river", {"spline": "river", "points": "-800 -200; 0 100; 800 0", "width": 90.0})
    e.create_node("terrain_shape", "cone", {"shape": "volcano", "radius": 400.0, "height": 300.0,
                                            "center": [300.0, 400.0, 0.0]})
    e.create_node("terrain_mask", "steep", {"source": "slope", "lo": 20.0, "hi": 90.0, "use": "strength"})
    e.create_node("terrain_macro", "macro", {"size": 64, "steps": 20})
    e.connect("river", "feature", "macro", "features")
    e.connect("cone", "feature", "macro", "features")
    prev = "macro"
    for typ, nid in (("terrain_detail", "detail"), ("terrain_amplify", "amp"), ("terrain_strata", "strata"),
                     ("terrain_noise", "noise"), ("terrain_climate", "climate"), ("terrain_material", "mat"),
                     ("terrain_scatter", "rocks")):
        e.create_node(typ, nid, {})
        e.connect(prev, "terrain", nid, "terrain")
        prev = nid
    e.connect("steep", "feature", "strata", "mask")
    e.create_node("terrain_to_field", "build", {"size": 200.0, "cell": 5.0})
    e.connect("rocks", "terrain", "build", "terrain")


def test_a_full_chain_cooks_into_a_field():
    e = Engine()
    _chain(e)
    out = G.Graph(e.scene.graph).evaluate("rocks")
    t = out["terrain"]
    assert isinstance(t, Terrain)
    assert [s["kind"] for s in t.stages] == ["detail", "amplify", "strata", "noise", "climate", "material", "scatter"]
    assert {f["kind"] for f in t.features} == {"spline", "shape"}
    assert t.stages[2]["mask"]["source"] == "slope"
    f = G.Graph(e.scene.graph).evaluate("build")["field"]
    lo, hi = f.bounds()
    assert hi[0] - lo[0] >= 200.0
    xs = np.array([0.0, 50.0])
    h = t.height(xs, xs)
    d = f.distance(np.stack([xs, xs, h], 1))
    assert np.abs(d).max() < 5.0


def test_preset_node_and_bad_wiring_say_why():
    e = Engine()
    e.create_node("terrain_preset", "p", {"preset": "hills"})
    t = G.Graph(e.scene.graph).evaluate("p")["terrain"]
    assert t.world["size"] == 160
    e.create_node("terrain_amplify", "a", {})
    with pytest.raises((G.GraphError, CommandError), match="nothing is wired"):
        G.Graph(e.scene.graph).evaluate("a")
    e.create_node("terrain_spline", "s", {"points": "1 2"})
    with pytest.raises((G.GraphError, CommandError), match="two points"):
        G.Graph(e.scene.graph).evaluate("s")
