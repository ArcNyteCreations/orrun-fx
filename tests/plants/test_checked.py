# SPDX-License-Identifier: GPL-3.0-or-later
"""Mistakes an independent check of the plants found, kept from coming back."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from orrunfx.core import instances as I
from orrunfx.core import scene_view as V
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import GraphError
from orrunfx.plants import rules as R
from orrunfx.plants import signs as SG
from orrunfx.plants.plant import wood_of
from orrunfx.plants.presets import preset
from orrunfx.scatter import Ground, ScatterError, Skin, Within, scatter
from orrunfx.usermaps import MapError, check


def grid(size=40.0, n=41):
    x = np.linspace(0, size, n)
    X, Y = np.meshgrid(x, x)
    i = np.arange((n - 1) * n).reshape(n - 1, n)[:, :-1].ravel()
    return np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1), np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)])


def cube(size=10.0):
    P = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size
    return P, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def spacing(P, area, edge):
    """Mean distance to the nearest neighbour over what pure chance gives (1)."""
    lo, hi = P[:, :2].min(0) + edge, P[:, :2].max(0) - edge
    m = P[((P[:, :2] > lo) & (P[:, :2] < hi)).all(1)]
    return cKDTree(P).query(m, k=2)[0][:, 1].mean() * 2 * (len(P) / area) ** 0.5


@pytest.mark.parametrize("even", [True, False])
@pytest.mark.parametrize("make", [lambda: Ground((-30, -30, 70, 70)), lambda: Skin(*grid()), lambda: Within(*cube())], ids=["ground", "mesh", "inside"])
def test_more_density_keeps_every_place_and_its_id(make, even):
    g, before = make(), {}
    for d in (0.05, 0.0625, 0.08, 0.2, 0.31, 1.0):
        s = g.places(d, 3, even)
        now = dict(zip(s.id.tolist(), map(tuple, s.P), strict=True))
        assert len(now) == len(s)
        assert all(now.get(k) == v for k, v in before.items())
        want = d * g.area()
        assert abs(len(s) - want) < 5 * want**0.5 + 2
        before = now


def test_even_is_more_even_than_chance():
    P, T = grid(100.0, 81)
    for g in (Ground((0, 0, 100, 100)), Skin(P, T)):
        for d in (0.1, 0.4):
            assert spacing(g.places(d, 1, True).P, 1e4, 6.0) > 1.14
            assert 0.9 < spacing(g.places(d, 1, False).P, 1e4, 6.0) < 1.13


def test_a_change_by_hand_stays_with_its_thing_when_the_density_changes():
    g = Ground((0, 0, 200, 200))
    a = scatter(g, {"density": 0.002})
    i = str(int(a.id[5]))
    hand = {"move": {i: {"scale": 3.0}}, "remove": [int(a.id[9])]}
    for d in (0.0025, 0.004):
        b = scatter(g, {"density": d, "by_hand": hand})
        k = np.flatnonzero(b.id == int(i))
        assert len(k) == 1
        assert np.allclose(b.P[k[0]], a.P[5])
        assert int(a.id[9]) not in b.id


@pytest.mark.parametrize("hand", [{"move": {"1": {"thing": 7}}}, {"move": {"x": {}}}, {"add": [{"thing": 0}]}, {"add": [{"at": [1, float("nan")]}]}, {"erase": [{"size": 2}]}, {"wipe": []}, {"remove": "all"}, []])  # fmt: skip
def test_malformed_changes_by_hand_are_refused_in_words(hand):
    if hand == []:
        assert len(scatter(Ground(), {"by_hand": {}}))  # none at all is fine
        return
    with pytest.raises(ScatterError):
        scatter(Ground(), {"by_hand": hand})


def test_a_map_takes_no_endless_numbers():
    with pytest.raises(MapError):
        check({"name": "m", "marks": [{"kind": "spot", "at": [0.0, float("nan")], "size": 1.0}]})


@pytest.mark.parametrize("stage", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("name", ["oak", "spruce", "birch"])
def test_a_branch_on_the_ground_at_every_stage(name, stage):
    assert sum(len(q.T) for q in SG.limb(preset(name), 40.0, 1, stage))


def test_a_stump_that_broke_higher_than_the_tree():
    assert sum(len(q.T) for q in SG.stump(preset("birch"), 30.0, 1, 2, "snapped", 200.0).pieces)


def test_leaves_of_a_fallen_tree_are_above_the_ground():
    f = SG.fallen(preset("oak"), 40.0, 1, 1, "uprooted")
    leaves = [q.P[:, 2].min() for q in f.pieces if q.name == "leaf"]
    assert leaves
    assert min(leaves) > -0.1


def test_what_grows_on_an_old_log_is_smaller_than_a_tree():
    e = Engine()
    e.create_node("plant", "tree", {"species": "oak"})
    e.create_node("dead_wood", "log", {"stage": 4})
    e.connect("tree", "plant", "log", "plant")
    _lo, hi = I.box_of(e.geometry("log"))
    assert hi[2] < 5.0


@pytest.mark.parametrize("name", ["spruce", "fir", "pine", "oak"])
def test_young_trees_are_as_wide_as_they_should_be(name):
    s = preset(name)
    for age in (12, 25):
        assert R.extent(wood_of(s, age, 1)) > 0.6 * s.reach(age)


@pytest.mark.parametrize(("key", "bad"), [("crown.height", -5), ("crown.height_rate", 0), ("wood.power", 0), ("herb.head", "banana"), ("branching.stems", 10_000)])
def test_settings_no_plant_can_have_are_refused(key, bad):
    e = Engine()
    e.create_node("plant", "p", {"species": "oak"})
    with pytest.raises(CommandError):
        e.plant_set("p", {key: bad})


def test_every_setting_does_something():
    from orrunfx.core.plant_nodes import SETTINGS

    assert "rules.height" not in SETTINGS  # the crown's height and width say these
    assert "rules.length.2" not in SETTINGS


def box_scatter(**p):
    e = Engine()
    e.create_node("grid", "floor", {"size": [4.0, 4.0, 0.0]})
    e.create_node("box_mesh", "thing", {})
    e.create_node("scatter_things", "s", {"on": "surface", "density": 40.0, "scale_low": 1.0, "scale_high": 1.0, **p})
    e.connect("floor", "geometry", "s", "surface")
    e.connect("thing", "geometry", "s", "things")
    return e


def test_scatter_by_amount_and_a_share_in_the_view():
    assert box_scatter(amount=500).geometry("s").count("point") == pytest.approx(500, abs=8)
    e = box_scatter(amount=500, shown=0.2)
    assert e.geometry("s").count("point") == pytest.approx(100, abs=40)
    with V.final():
        assert e.geometry("s").count("point") == pytest.approx(500, abs=8)


def test_scatter_can_stand_another_side_up():
    for axis, k, sign in (("x", 0, 1), ("y", 1, 1), ("-z", 2, -1)):
        A = I.matrices(box_scatter(amount=50, axis=axis).geometry("s"))[:, :3, :3]
        assert np.allclose(A[:, :, k] * sign, [0, 0, 1], atol=1e-6)
        assert np.allclose(np.linalg.det(A), 1.0)


def test_lean_has_a_least():
    A = I.matrices(box_scatter(amount=300, lean=30.0, lean_least=20.0).geometry("s"))[:, :3, :3]
    a = np.degrees(np.arccos(np.clip(A[:, 2, 2], -1, 1)))
    assert a.min() >= 19.99
    assert a.max() <= 30.01


def test_near_trees_have_all_their_leaves_in_finals_only():
    e = Engine()
    e.create_node("plant", "p", {"species": "birch"})
    e.create_node("grow_plants", "wood", {"per_ha": 300.0, "size": 30.0})
    e.create_node("grid", "floor", {"size": [40.0, 40.0, 0.0]})
    e.connect("p", "plant", "wood", "plants")
    e.connect("floor", "geometry", "wood", "surface")
    e.set_render_settings(camera={"eye": [0.0, -15.0, 2.0], "target": [0.0, 0.0, 4.0], "fov": 40.0})

    def copies():
        return sum(len(m.M) for m in I.light(e.geometry("wood"), lambda a, b: True)[1])

    view = copies()
    with V.final():
        final = copies()
    assert view < 2_000
    assert final > 50_000
    assert copies() == view


def test_reeds_are_not_told_to_move_to_where_they_are():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    assert "note" not in e.plants_add("reeds", climate="temperate")


def test_a_mistake_in_a_scatter_is_the_nodes_own():
    with pytest.raises((GraphError, CommandError)):
        box_scatter(by_hand='{"add": [{"thing": 3, "at": [0, 0]}]}').geometry("s")
