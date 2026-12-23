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
