# SPDX-License-Identifier: GPL-3.0-or-later
"""Taps, hoses and drains through the command API: presets, water from a field model, handles, edits (docs/LIQUID.md)."""

import numpy as np
import pytest

from orrunfx.core import handles as H
from orrunfx.core.commands import CommandError, Engine
from orrunfx.flip.tap_presets import TAP_PRESETS


def _engine():
    e = Engine()
    e.new_scene()
    return e


def _water(e, name):
    return next(b for b in e.scene.liquid_bodies if b.name == name)


def test_every_preset_makes_a_water():
    e = _engine()
    assert {r["name"] for r in e.list_tap_presets()} == set(TAP_PRESETS)
    for k, pre in TAP_PRESETS.items():
        e.create_tap(k, name=f"my_{k}")
        b = _water(e, f"my_{k}")
        assert b.flow == pre.set.get("flow", "inflow")
        assert b.lo[2] >= -1e-9  # on or over the floor
    assert len({b.cell for b in e.scene.liquid_bodies}) == 1  # all the same water
    for bad in ({"preset": "teapot"}, {"preset": "tap", "name": "my_tap"}, {"preset": "tap", "position": [0, 0]},
                {"preset": "tap", "size": 0}, {"preset": "tap", "litres": "lots"}, {"preset": "tap", "attach_to": "nobody"}):
        n = len(e.scene.liquid_bodies)
        with pytest.raises(CommandError):
            e.create_tap(**bad)
        assert len(e.scene.liquid_bodies) == n


def test_a_tap_joins_the_water_and_the_tank():
    e = _engine()
    e.set_tank([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0])
    e.create_object("liquid_body", "pool", lo=[-0.5, -0.5, 0.0], hi=[0.5, 0.5, 0.2], cell=0.05, viscosity=0.5, foam=0.0)
    e.create_tap("tap", name="tap", litres=2.0)
    b = _water(e, "tap")
    assert (b.viscosity, b.cell, b.litres) == (0.5, 0.05, 2.0)
    assert np.allclose(np.add(b.lo, b.hi) / 2, (0, 0, 0.6))
    e.undo()
    assert [b.name for b in e.scene.liquid_bodies] == ["pool"]


def test_a_tap_brings_its_tank():
    e = _engine()
    e.set_tank([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0])
    e.create_tap("tap", name="tap")
    g = e.scene.graph
    solver = next(k for k, n in g["nodes"].items() if n["type"] == "liquid_solver")
    assert any(g["nodes"][w["from"]]["type"] == "tank" and w["to"] == solver for w in g["links"])


def test_water_from_a_field_model():
    e = _engine()
    e.create_node("field_sphere", "ball", {"radius": 0.2, "center": [0, 0, 0.5]})
    e.water_from_model("ball", use="body", name="blob", cell=0.02)
    b = _water(e, "blob")
    assert b.shape == "model" and np.allclose(b.hi, (0.2, 0.2, 0.7), atol=0.03)
    e.water_from_model("ball", use="outflow", name="hole")
    assert _water(e, "hole").flow == "outflow" and _water(e, "hole").cell == 0.02
    for bad in ({"node": "nothing"}, {"node": "blob"}, {"node": "ball", "use": "sideways"}):
        with pytest.raises(CommandError):
            e.water_from_model(**bad)


def test_handles_turn_with_a_tap():
    p = {"lo": [-0.1, -0.1, 0.4], "hi": [0.1, 0.1, 0.6], "rotation": [0.0, 90.0, 0.0], "attach_to": "", "flow": "inflow", "ocean_wind": 0.0}
    box, turn = H.specs("liquid_body", p)
    d = H.describe(box, p)
    assert np.allclose(d["faces"]["+z"], (0.1, 0, 0.5))  # its own Z is the world's X now
    new = H.drag(box, p, "+z", to=[0.3, 0.0, 0.5])
    q = {**p, **new}
    e = H.describe(box, q)["faces"]
    assert np.allclose(e["+z"], (0.3, 0, 0.5)) and np.allclose(e["-z"], (-0.1, 0, 0.5))  # the other end stays
    assert np.allclose(H.describe(turn, p)["origin"], (0, 0, 0.5))
    assert H.specs("liquid_body", {**p, "attach_to": "crate"}) == ()
    assert [s.name for s in H.specs("liquid_body", {**p, "flow": "spring"})] == ["box"]


def test_what_a_water_node_says():
    e = _engine()
    e.create_tap("tap", name="tap")
    e.create_tap("drain", name="drain")
    e.create_object("liquid_body", "pool", lo=[0, 0, 0], hi=[1, 1, 1], cell=0.0075, foam=1.0)
    from orrunfx.core.nodegraph import Graph

    g = Graph(e.scene.graph)
    said = {k: "".join(t for t, _v in g.summary_parts(k)) for k in ("tap", "drain", "pool")}
    assert "comes in" in said["tap"] and "goes out" in said["drain"] and said["pool"].startswith("A box of water")
    assert not any("goes out" in said[k] for k in ("tap", "pool"))


def test_a_tap_is_keyed_shut_through_the_commands():
    e = _engine()
    e.create_tap("tap", name="tap")
    e.set_keyframe("tap", "on", 0)  # as it is: on
    e.set_keyframe("tap", "on", 48, 0)
    keys = _water(e, "tap").anim["on"]
    assert [k[:3] for k in keys] == [[0, 1.0, "constant"], [48, 0.0, "constant"]]
    assert e.evaluate_param("tap", "on", 47) == 1 and e.evaluate_param("tap", "on", 48) == 0
    for bad in (0.5, 2, "shut"):
        with pytest.raises(CommandError):
            e.set_keyframe("tap", "on", 10, bad)
    with pytest.raises(CommandError):
        e.set_keyframe("tap", "ground", 10, 1)  # not one that plays


def test_a_scaled_tap_scales_its_keys():
    e = _engine()
    e.create_tap("tap", name="tap", litres=0.0, speed=1.0)
    e.set_keyframe("tap", "litres", 0, 0.0, "linear")
    e.set_keyframe("tap", "litres", 24, 5.0, "linear")
    solver = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "liquid_solver")
    e.create_node("transform", "big", {"scale": 2.0})
    e.disconnect("tap", "objects", solver, "objects")
    e.connect("tap", "objects", "big", "objects")
    e.connect("big", "objects", solver, "objects")
    b = _water(e, "tap")
    assert b.speed == pytest.approx(2.0)
    assert b.anim["litres"][-1][1] == pytest.approx(40.0)


def test_a_tap_brings_no_floor_and_a_lost_model_still_opens(tmp_path):
    e = _engine()
    e.create_object("liquid_body", "falls", lo=[0, 0, 1], hi=[1, 1, 2], cell=0.1, ground=False)
    e.create_tap("drain", name="drain")
    assert not any(b.ground for b in e.scene.liquid_bodies)
    e.create_node("field_sphere", "ball", {"radius": 0.2, "center": [0, 0, 0.5]})
    e.water_from_model("ball", name="blob")
    path = tmp_path / "jug.orrun"
    e.save_scene(str(path))
    import json

    d = json.loads(path.read_text())
    n = d["graph"]["nodes"]
    n["ball"] = {**n["ball"], "type": "field_import", "params": {"path": str(tmp_path / "gone.glb"), "detail": 1.0, "scale": 1.0}}
    n["ball"].pop("version", None)
    path.write_text(json.dumps(d))
    e.load_scene(str(path))
    assert _water(e, "blob").model == "ball"


def test_keys_live_in_a_scene_without_a_graph():
    from orrunfx.core.nodegraph import graph_from_scene
    from orrunfx.scene.scene import LiquidBody, Scene

    keys = {"litres": [[0, 0.0, "linear"], [24, 5.0, "linear"]]}
    g = graph_from_scene(Scene(liquid_bodies=[LiquidBody("tap", flow="inflow", litres=2.0, anim=keys)]))
    data = g.data if hasattr(g, "data") else g
    assert data["nodes"]["tap"]["anim"] == keys
