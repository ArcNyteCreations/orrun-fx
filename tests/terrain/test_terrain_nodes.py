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
                 "terrain_erode", "terrain_river", "terrain_sea", "terrain_sculpt", "terrain_place", "terrain_colour", "terrain_cover",
                 "terrain_water", "terrain_amplify", "terrain_strata", "terrain_noise", "terrain_climate",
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
    for typ, nid in (("terrain_erode", "worn"), ("terrain_amplify", "amp"), ("terrain_strata", "strata"),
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
    assert [s["kind"] for s in t.stages] == ["erode", "amplify", "strata", "pattern", "climate", "material", "scatter"]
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
    assert t.world["size"] == 1025
    e.create_node("terrain_amplify", "a", {})
    with pytest.raises((G.GraphError, CommandError), match="nothing is wired"):
        G.Graph(e.scene.graph).evaluate("a")
    e.create_node("terrain_spline", "s", {"points": "1 2"})
    with pytest.raises((G.GraphError, CommandError), match="two points"):
        G.Graph(e.scene.graph).evaluate("s")


def test_terrain_commands_preview_build_export_and_undo(tmp_path):
    from orrunfx.core.terrain_commands import BUILD_NODE

    e = Engine()
    with pytest.raises(CommandError, match="no terrain"):
        e.terrain_info()
    e.create_node("terrain_macro", "macro", {"size": 48, "steps": 10})
    e.create_node("terrain_material", "mat", {})
    e.connect("macro", "terrain", "mat", "terrain")
    info = e.terrain_info(stats=True)
    assert info["node"] == "mat" and info["stages"] == ["material"]
    assert info["height_range"][1] > info["height_range"][0] and 0 < info["stats"]["slope_median"] < 60
    out = e.terrain_preview(str(tmp_path / "flow.png"), layer="flow", size=65)
    from orrunfx.terrain.images import read_rgb

    assert read_rgb(out["path"]).shape == (65, 65, 3)
    with pytest.raises(CommandError):
        e.terrain_preview(str(tmp_path / "x.png"), layer="nope")
    r = e.terrain_build(size=128.0, cell=8.0)
    g = e.scene.graph
    assert r["node"] == BUILD_NODE and g["display"] == BUILD_NODE
    assert {"from": "mat", "out": "terrain", "to": BUILD_NODE, "in": "terrain"} in g["links"]
    e.terrain_build(size=256.0, cell=8.0)  # the same node, updated
    assert e.scene.graph["nodes"][BUILD_NODE]["params"]["size"] == 256.0
    with pytest.raises(CommandError, match="8192"):
        e.terrain_build(size=65536.0, cell=0.5)
    e.undo()
    assert e.scene.graph["nodes"][BUILD_NODE]["params"]["size"] == 128.0
    idx = e.terrain_export(str(tmp_path / "tiles"), size=120.0, step=10.0, tile=8, formats=["exr", "png"])
    assert len(idx["tiles"]) == 4 and (tmp_path / "tiles" / "terrain_tiles.json").exists()
    with pytest.raises(CommandError, match="format"):
        e.terrain_export(str(tmp_path / "t2"), formats=["fbx"])


def test_a_map_stopped_before_its_first_look_is_made_once_nothing_holds_it(monkeypatch):
    from collections import OrderedDict

    from orrunfx.terrain import core as terrain_core
    from orrunfx.terrain.watch import TerrainWatch

    held = [True]  # another land was picked while this one was being laid
    e = Engine()
    w = TerrainWatch(lambda: e.scene.graph, held=lambda: held[0])
    monkeypatch.setattr(terrain_core, "_SOLVED", OrderedDict())  # another test may have laid this land already
    e.create_node("terrain_macro", "macro", {"size": 32, "steps": 5})
    assert w.current() is None
    w.wait(60)
    assert w.preview is None
    held[0] = False
    w.current()
    w.wait(60)
    assert w.current() is not None and not w.current().rough


def test_terrain_watch_follows_the_graph_and_previews_off_thread():
    from orrunfx.terrain.watch import TerrainWatch, shown_node

    e = Engine()
    w = TerrainWatch(lambda: e.scene.graph)
    assert w.current() is None and w.terrain is None
    e.create_node("terrain_macro", "macro", {"size": 48, "steps": 10})
    e.create_node("terrain_shape", "cone", {"shape": "volcano"})
    e.connect("cone", "feature", "macro", "features")
    assert shown_node(e.scene.graph) == "macro"  # a feature node is never what the board shows
    assert w.current() is None or w.current().key == w.terrain.key()
    w.wait(120)
    pv = w.current()
    assert pv is not None and pv.plan.shape == pv.height.shape == pv.flow.shape and pv.plan.dtype == np.uint8
    first = pv.key
    e.create_node("terrain_noise", "rough", {})
    e.connect("macro", "terrain", "rough", "terrain")
    w.current()  # the graph changed: a new preview starts, the old one is not shown for the new terrain
    w.wait(120)
    assert w.current().key != first and shown_node(e.scene.graph) == "rough"


def test_terrain_watch_runs_one_worker_and_sees_bypass():
    import threading

    from orrunfx.terrain.watch import TerrainWatch, signature

    gate, began = threading.Event(), threading.Event()
    made = []

    def slow(t):
        began.set()
        gate.wait(10)
        made.append(t.key())
        from orrunfx.terrain.preview import preview

        return preview(t, 33)

    e = Engine()
    w = TerrainWatch(lambda: e.scene.graph, make=slow)
    e.create_node("terrain_macro", "macro", {"size": 32, "steps": 5})
    w.current()
    assert began.wait(30)  # on a busy machine the worker could else start after the scrubbing
    for seed in range(2, 8):  # scrubbing the seed: one worker, and only the newest terrain is made next
        e.set_node_param("macro", "seed", seed)
        w.current()
        assert sum(th.name == "terrain-preview" for th in threading.enumerate()) == 1
    gate.set()
    w.wait(60)
    while w.busy():
        w.wait(60)
    # the first look that was under way, then the newest land: its first look and itself
    assert len(made) == 3 and w.current() is not None and w.current().key == made[-1]
    e.create_node("terrain_noise", "rough", {})
    e.connect("macro", "terrain", "rough", "terrain")
    before = signature(e.scene.graph)
    e.set_node_flag("rough", "bypass", True)
    assert signature(e.scene.graph) != before


def test_a_build_is_reused_while_shown_and_export_checks_overlap(tmp_path):
    from orrunfx.core import terrain_nodes as TN

    e = Engine()
    e.create_node("terrain_macro", "macro", {"size": 32, "steps": 5})
    e.terrain_build(size=64.0, cell=8.0)
    f = G.Graph(e.scene.graph).evaluate("terrain_build")["field"]
    baked = []
    real = TN.__dict__.get("to_bricks")
    import orrunfx.terrain.bricks as B

    orig = B.to_bricks
    B.to_bricks = lambda *a, **k: baked.append(1) or orig(*a, **k)
    try:
        again = G.Graph(e.scene.graph).evaluate("terrain_build")["field"]
    finally:
        B.to_bricks = orig
    assert real is None and not baked and again.nodes[again.root]["ref"] == f.nodes[f.root]["ref"]
    with pytest.raises(CommandError, match="overlap"):
        e.terrain_export(str(tmp_path / "x"), overlap=-3)
