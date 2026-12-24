# SPDX-License-Identifier: GPL-3.0-or-later
"""Scattered things changed by hand: painted, erased, put, moved, changed, removed, pinned and reset (docs/PLANTS.md)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.scatter import Skin


@pytest.fixture
def field():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    e.create_node("box_mesh", "crate")
    e.create_node("scatter_things", "crates", {"density": 0.02, "size": 60.0, "seed": 3})
    e.connect("land", "terrain", "crates", "terrain")
    e.connect("crate", "geometry", "crates", "things")
    return e


def seen(e, node="crates", layer=None):
    g = e.geometry(node)
    i = np.asarray(g.read("point", "id"))
    P = np.asarray(g.P)
    on = np.ones(len(i), bool) if layer is None else np.asarray(g.read("point", "layer")) == layer
    return dict(zip(i[on].tolist(), P[on], strict=True))


def test_put_move_change_remove_and_reset(field):
    e, was = field, seen(field)
    i, j = list(was)[:2]
    new = e.scatter_edit("crates", "put", points=[[3.0, 4.0]], scale=2.0, turn=90.0)["newest"]
    now = seen(e)
    assert new < 0 and np.allclose(now[new][:2], [3, 4]) and len(now) == len(was) + 1
    e.scatter_edit("crates", "move", ids=[i], points=[[-7.0, 2.0]])
    e.scatter_edit("crates", "move", ids=[new], points=[[5.0, 5.0]])
    e.scatter_edit("crates", "remove", ids=[j])
    now = seen(e)
    assert np.allclose(now[i][:2], [-7, 2]) and np.allclose(now[new][:2], [5, 5]) and j not in now
    land = e.geometry("crates")
    k = int(np.flatnonzero(np.asarray(land.read("point", "id")) == i)[0])
    s = float(np.linalg.norm(land.read("point", "axes_x")[k]))
    e.scatter_edit("crates", "change", ids=[i], scale=1.5, turn=30.0)
    g = e.geometry("crates")
    assert np.isclose(np.linalg.norm(g.read("point", "axes_x")[k]), 1.5 * s)
    e.scatter_edit("crates", "reset", ids=[i])
    assert np.allclose(seen(e)[i], was[i])
    e.scatter_edit("crates", "reset")
    now = seen(e)
    assert now.keys() == was.keys() and e.scene.graph["nodes"]["crates"]["params"]["by_hand"] == ""
    e.undo()
    assert j not in seen(e)


def test_painting_is_as_dense_as_the_rest_and_erasing_clears(field):
    e = field
    e.set_node_param("crates", "density", 0.5)
    before = len(seen(e))
    n = e.scatter_edit("crates", "paint", points=[[-20, 0], [20, 0]], size=5.0, strength=2.0)["added"]
    area = 40 * 10 + np.pi * 25
    assert 0.5 * area < n < 1.3 * area  # (twice the density of the rest, spaced apart)
    new = np.array([p for i, p in seen(e).items() if i < 0])
    assert np.abs(new[:, 1]).max() <= 5.0 + 1e-3
    from scipy.spatial import cKDTree

    assert cKDTree(new[:, :2]).query(new[:, :2], k=2)[0][:, 1].min() > 0.5
    e.scatter_edit("crates", "erase", points=[[-30, 0], [30, 0]], size=8.0, soft=0.0)
    left = np.array(list(seen(e).values()))
    assert len(left) < before and np.abs(left[np.abs(left[:, 0]) < 29, 1]).min() > 7.9


def test_pinned_things_stay_when_the_settings_change(field):
    e = field
    i = list(seen(e))[0]
    g = e.geometry("crates")
    k = int(np.flatnonzero(np.asarray(g.read("point", "id")) == i)[0])
    P, A = np.array(g.P[k]), np.array([g.read("point", a)[k] for a in ("axes_x", "axes_y", "axes_z")])
    e.scatter_edit("crates", "pin", ids=[i])
    e.set_node_param("crates", "seed", 99)
    e.set_node_param("crates", "density", 0.001)
    g = e.geometry("crates")
    k = int(np.flatnonzero(np.asarray(g.read("point", "id")) < 0)[0])
    assert np.allclose(g.P[k], P, atol=1e-3)
    assert np.allclose(np.array([g.read("point", a)[k] for a in ("axes_x", "axes_y", "axes_z")]), A, atol=1e-3)


def test_plants_and_whole_communities_take_edits():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    node = e.plants_add("birch wood", on="land", size=40.0)["nodes"]["plants"]
    e.set_node_param(node, "layers", "trees")
    was = seen(e, node, "trees")
    i = list(was)[0]
    e.scatter_edit(node, "move", ids=[i], points=[[1.0, 1.0]], layer="trees")
    new = e.scatter_edit(node, "put", points=[[-12.0, 9.0]], layer="trees")["newest"]
    now = seen(e, node, "trees")
    assert np.allclose(now[i][:2], [1, 1]) and np.allclose(now[new][:2], [-12, 9])
    e.scatter_edit(node, "pin", ids=[i], layer="trees")
    e.scatter_edit(node, "erase", points=[[-12.0, 9.0]], size=3.0)
    now = seen(e, node, "trees")
    assert new not in now and i not in now and any(np.allclose(p[:2], [1, 1], atol=1e-3) for k, p in now.items() if k < 0)
    with pytest.raises(CommandError, match="trees"):
        e.scatter_edit(node, "remove", ids=[1], layer="fish")


def test_things_put_on_a_mesh_stand_on_its_top():
    P = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 2], [0, 4, 2], [0, 0, 5], [1, 0, 5], [0, 1, 5]], float)
    s = Skin(P, [[0, 1, 2], [0, 2, 3], [4, 5, 6]], {"wet": P[:, 2]}, smooth=False)
    Q, N, know = s.at([2.0, 0.2, 9.0], [2.0, 0.2, 0.0])
    assert np.allclose(Q, [[2, 2, 1], [0.2, 0.2, 5], [4, 0, 0]]) and np.allclose(np.abs(N[1]), [0, 0, 1])
    assert np.isclose(know["wet"][0], 1.0)


def test_mistakes_are_refused_in_words(field):
    for kw, words in (({"action": "fly"}, "action is one of"), ({"action": "paint"}, "needs points"), ({"action": "move", "points": [[0, 0]]}, "needs ids"),
                      ({"action": "pin", "ids": [123456789]}, "is there now"), ({"action": "erase", "points": [[0, 0]], "size": -1}, "size")):  # fmt: skip
        with pytest.raises(CommandError, match=words):
            field.scatter_edit("crates", **kw)
    with pytest.raises(CommandError, match="not a Scatter"):
        field.scatter_edit("land", "erase", points=[[0, 0]])
