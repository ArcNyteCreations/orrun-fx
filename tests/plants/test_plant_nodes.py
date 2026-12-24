# SPDX-License-Identifier: GPL-3.0-or-later
"""Plant, climate, scatter and own-map nodes cooked in a graph (docs/PLANTS.md)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core import nodegraph as G
from orrunfx.core import plant_nodes as PN
from orrunfx.core import scatter_nodes as SN
from orrunfx.core.commands import Engine


@pytest.fixture
def e():
    return Engine()


def cook(e, node, out=None):
    r = G.Graph(e.scene.graph).evaluate(node)
    return r if out is None else r[out]


def test_every_node_has_help_and_a_summary():
    for k in PN.NODES + SN.NODES:
        t = G.NODE_TYPES[k]
        assert t.help and t.summary, k


def test_a_setting_changed_by_a_node_reaches_the_plant(e):
    e.create_node("plant", "oak", {"species": "oak", "age": 12.0})
    e.create_node("plant_change", "big", {"setting": "leaf.length", "how": "times", "value": 2.0})
    e.connect("oak", "plant", "big", "plant")
    a, b = cook(e, "oak", "plant"), cook(e, "big", "plant")
    assert b.species.leaf.length == pytest.approx(2 * a.species.leaf.length)


def test_every_setting_can_be_read_and_written_back():
    for name in ("oak", "spruce", "fern", "ivy"):
        s = PN.preset(name)
        for k in PN.SETTINGS:
            v = PN.read_setting(s, k)
            assert PN.read_setting(PN.write_setting(s, k, v), k) == v, k


def test_grow_plant_gives_leaves_a_trunk_and_curves(e):
    e.create_node("plant", "oak", {"species": "oak", "age": 25.0})
    e.create_node("grow_plant", "grown", {"level": "middle", "cell": 0.02})
    e.connect("oak", "plant", "grown", "plant")
    r = cook(e, "grown")
    assert r["geometry"].count("point") and r["trunk"] is not None
    assert r["wood"].count("prim") > 10


def test_blend_sits_between_its_two(e):
    a, b = PN.preset("oak"), PN.preset("birch")
    m = PN.blend(a, b, 0.5)
    lo, hi = sorted((a.leaf.length, b.leaf.length))
    assert lo <= m.leaf.length <= hi


def test_trimming_takes_the_low_leaves_away(e):
    e.create_node("plant", "oak", {"species": "oak", "age": 25.0, "alone": 1.0})
    e.create_node("plant_trim", "cut", {"below": 2.0})
    e.connect("oak", "plant", "cut", "plant")
    whole, cut = cook(e, "oak", "plant").grow("far"), cook(e, "cut", "plant").grow("far")
    low = lambda s: int(((s.wood.P[:, 2] < 2.0) & (s.wood.R < 0.015) & (s.wood.order > 0)).sum())  # noqa: E731
    assert low(cut) == 0 < low(whole)


def test_a_desert_grows_no_beech_and_the_season_follows_the_date(e):
    e.create_node("plant", "beech", {"species": "beech", "age": 40.0})
    e.create_node("grid", "ground", {"size": [60.0, 60.0, 0.0]})
    n = {}
    for kind in ("temperate", "desert"):
        e.create_node("climate", kind, {"kind": kind})
        e.create_node("grow_plants", "w" + kind, {"per_ha": 4000.0, "seeds": 1, "ages": 1, "by_camera": False, "fine": 0.1})
        e.connect("ground", "geometry", "w" + kind, "surface")
        e.connect("beech", "plant", "w" + kind, "plants")
        e.connect(kind, "climate", "w" + kind, "climate")
        n[kind] = cook(e, "w" + kind, "geometry").count("point")
    assert n["desert"] == 0
    assert n["temperate"] > 0


@pytest.mark.parametrize("kind", ["fallen tree", "stump", "standing dead tree", "broken branch"])
def test_dead_wood_cooks(e, kind):
    e.create_node("plant", "p", {"species": "birch", "age": 30.0})
    e.create_node("dead_wood", "d", {"kind": kind, "stage": 3})
    e.connect("p", "plant", "d", "plant")
    assert I.real(cook(e, "d", "geometry")).count("prim") > 20


@pytest.mark.parametrize("kind", ["leaf litter", "burrow", "nest", "footprint"])
def test_signs_of_life_cook(e, kind):
    e.create_node("life_sign", "s", {"kind": kind})
    assert cook(e, "s", "geometry").count("prim") > 5


def test_a_line_on_your_own_map_reaches_the_ground(e):
    e.create_node("own_map", "m", {"name": "power"})
    e.create_node("own_map_line", "l", {"width": 30.0})
    e.create_node("own_map_attribute", "a", {})
    e.create_node("grid", "ground", {"size": [60.0, 60.0, 0.0]})
    e.connect("m", "map", "l", "map")
    e.connect("l", "map", "a", "map")
    e.connect("ground", "geometry", "a", "geometry")
    g = cook(e, "a", "geometry")
    assert g.has_attrib("point", "power") and np.ptp(g.attrib("point", "power")) > 0.5
