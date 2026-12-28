# SPDX-License-Identifier: GPL-3.0-or-later
"""Branches drawn and trimmed by hand (docs/PLANTS.md "By hand")."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import GraphError
from orrunfx.core.plant_commands import plant_chain

LINE = [[0.0, 0.0, 3.0], [2.0, 0.0, 3.6], [5.0, 0.0, 5.0], [9.0, 0.0, 5.2]]


@pytest.fixture
def tree():
    e = Engine()
    r = e.plants_add("one birch")["nodes"]
    e.set_node_param(r["grown"], "level", "far")
    return e, r


def wood(e, r):
    p = G.Graph(e.scene.graph).evaluate(plant_chain(e.scene.graph, r["plant"])[-1])["plant"]
    return p.grow("far")


def reach(p):
    leaf = np.concatenate([o.P for k, o in p.leafy.parts.items() if k.startswith("leaf")])
    return float(p.wood.P[:, 0].max()), float(leaf[:, 0].max())


def test_a_drawn_branch_is_where_it_was_drawn_and_bears_leaves(tree):
    e, r = tree
    before = wood(e, r)
    e.plant_shape(r["grown"], "branch", LINE)
    p = wood(e, r)
    assert reach(before)[0] < 6.0 and 8.8 < reach(p)[0] < 11.5 and reach(p)[1] > 8.0
    n = len(before.wood)
    assert np.allclose(p.wood.P[:n], before.wood.P)  # what it had is as it was
    d = np.linalg.norm(p.wood.P[n:] - LINE[2], axis=1).min()
    assert d < 0.25
    on = p.wood.parent[n]
    assert 0 <= on < n and p.wood.R[n] <= p.wood.R[on] + 1e-9  # it grows from the tree, and is no thicker


def test_a_cut_takes_older_branches_and_leaves_newer_ones(tree):
    e, r = tree
    e.plant_shape(r["plant"], "branch", LINE)
    cut = e.plant_shape(r["plant"], "cut", [[6.0, 0.0, 5.0]], size=1.5)
    assert reach(wood(e, r))[0] < 6.0
    e.plant_shape(r["plant"], "branch", LINE)
    assert reach(wood(e, r))[0] > 8.8
    chain = [e.scene.graph["nodes"][k]["type"] for k in plant_chain(e.scene.graph, cut["node"])]
    assert chain == ["plant", "plant_branches", "plant_trim", "plant_branches"]
    e.plant_shape(r["plant"], "clear")
    assert reach(wood(e, r))[0] < 6.0


def test_strokes_in_a_row_share_a_node_and_undo_one_by_one(tree):
    e, r = tree
    a = e.plant_shape(r["plant"], "branch", LINE)["node"]
    assert e.plant_shape(r["plant"], "branch", (np.array(LINE) * [-1, 1, 1]).tolist())["node"] == a
    assert wood(e, r).wood.P[:, 0].min() < -8.8
    e.undo()
    assert wood(e, r).wood.P[:, 0].min() > -6.0 and reach(wood(e, r))[0] > 8.8


def test_a_tree_of_nothing_but_drawn_lines(tree):
    e, r = tree
    node = e.plant_shape(r["plant"], "branch", [[0, 0, 0], [0.5, 0, 2], [0, 0, 5]])["node"]
    e.set_node_param(node, "only", True)
    p = wood(e, r)
    assert p.height() < 8.0 and (p.wood.parent < 0).sum() == 1 and (p.wood.order == 0).any()
    assert e.geometry(r["grown"]).count("prim") > 50


def test_shaping_says_what_is_wrong(tree):
    e, r = tree
    for bad in ({"action": "branch", "points": [[0, 0, 1]]}, {"action": "cut", "points": []}, {"action": "cut", "points": [[0, 0, 1]], "size": 0.0},
                {"action": "bend"}, {"action": "branch", "points": [[0, 0, 1], [0, 0, float("nan")]]}):
        with pytest.raises(CommandError):
            e.plant_shape(r["plant"], **bad)
    f = e.plants_add("one fern")["nodes"]
    with pytest.raises(CommandError, match="branches"):
        e.plant_shape(f["plant"], "branch", LINE)
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    s = e.plants_add("birch", on="land", size=20.0)["nodes"]
    e.plant_shape(s["plant"], "branch", LINE)
    with pytest.raises((GraphError, CommandError), match="Scatter Objects"):
        e.geometry(s["plants"])
