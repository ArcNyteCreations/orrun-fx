# SPDX-License-Identifier: GPL-3.0-or-later
"""Wind and reacting plants (docs/PLANTS.md "Wind")."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry
from orrunfx.plants import motion as M
from orrunfx.plants.plant import summer
from orrunfx.plants.presets import preset
from orrunfx.plants.shape import made


def stem(n=60, h=10.0):
    return np.c_[np.zeros(n), np.zeros(n), np.linspace(0, h, n)]


def test_a_stem_bends_with_the_wind_and_keeps_its_length():
    w = M.Wind(15.0, gusts=0.0, branches=0.0, leaves=0.0)
    ahead = np.array([1.0, 0.0, 0.0])
    P = np.mean([M.bent(stem(), 0.0, 10.0, 15.0, w, t, 0.3, ahead) for t in np.linspace(0, 40, 200)], 0)
    assert P[-1, 0] > 0.5
    assert np.abs(P[0]).max() < 1e-9
    Q = M.bent(stem(), 0.0, 10.0, 15.0, w, 1.3, 0.3, ahead)
    assert np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() == pytest.approx(10.0, rel=1e-3)


def test_more_wind_bends_more_and_none_not_at_all():
    w = M.Wind(gusts=0.0)
    d = [np.linalg.norm(np.mean([M.bent(stem(), 0.0, 10.0, v, w, t, 0.3, np.array([1.0, 0, 0]))[-1] for t in np.linspace(0, 30, 90)], 0) - [0, 0, 10]) for v in (0.0, 4.0, 8.0, 16.0)]
    assert d[0] == 0
    assert d[1] < d[2] < d[3]


def test_a_tall_tree_sways_slower_than_grass():
    assert M.beat(25.0, 40.0) < M.beat(8.0, 12.0) < M.beat(0.4)
    assert 0.1 < M.beat(25.0, 40.0) < 0.5  # what is measured on grown conifers


def test_wood_and_leaves_stay_together():
    s = preset("oak")
    g = made(s, 20.0, 1, summer(s), "middle")
    whole = I.real(g)
    H = float(whole.P[:, 2].max())
    P = np.asarray(whole.P, float)
    w = M.Wind(12.0, leaves=0.0)
    a = M.bent(P, 0.0, H, 12.0, w, 2.0, 0.4, np.array([1.0, 0, 0]))
    near = np.random.default_rng(1).choice(len(P), 400)
    b = M.bent(P[near] + 1e-4, 0.0, H, 12.0, w, 2.0, 0.4, np.array([1.0, 0, 0]))
    assert np.linalg.norm(b - a[near], axis=1).max() < 2e-3  # a smooth field: what touches keeps touching


def forest(n=300):
    s = preset("birch")
    rng = np.random.default_rng(2)
    P = np.c_[rng.uniform(-100, 100, (n, 2)), np.zeros(n)]
    a = rng.uniform(0, 6.283, n)
    A = np.zeros((n, 3, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1], A[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0
    return I.make(Geometry.from_points(P), [made(s, 15.0, 1, summer(s), "far")], np.zeros(n, int), A)


def test_a_forest_leans_one_way_however_its_trees_are_turned():
    g = forest()
    w = M.Wind(18.0, 30.0, gusts=0.2, leaves=0.0, branches=0.0)
    b = M.blow(g, w, 3.0, 3)
    assert len(b.refs) < 3 * 12 * 3 + 1
    lean = []
    which, A = np.asarray(b.read("point", I.REF)), I.axes(b)
    for k in range(60):
        r = I.real(b.refs[which[k]])
        top = np.asarray(r.P)[np.asarray(r.P)[:, 2] > 0.8 * np.asarray(r.P)[:, 2].max()].mean(0)
        o = I.real(g.refs[0])
        was = np.asarray(o.P)[np.asarray(o.P)[:, 2] > 0.8 * np.asarray(o.P)[:, 2].max()].mean(0)
        lean.append(A[k] @ (top - was))
    lean = np.array(lean)[:, :2]
    d = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    assert ((lean @ d) / np.linalg.norm(lean, axis=1)).min() > 0.75  # it also swings a little across the wind


def test_the_same_frame_is_the_same_and_the_next_one_moves():
    g, w = forest(40), M.Wind(8.0)
    a, b, c = (I.real(M.blow(g, w, t)).P for t in (1.0, 1.0, 1.0 + 1 / 24))
    assert np.array_equal(a, b)
    step = np.linalg.norm(np.asarray(c) - a, axis=1)
    assert 0 < step.max() < 0.8


def test_the_nodes_move_a_scatter_and_reacting_plants_say_how_near():
    e = Engine()
    e.create_node("grid", "ground", {"size": [8.0, 8.0, 0.0]})
    e.create_node("plant", "p", {"species": "fern"})
    e.create_node("grow_plants", "ferns", {"per_ha": 20000.0, "by_camera": False, "seeds": 1, "ages": 1})
    e.create_node("plant_wind", "wind", {"speed": 8.0})
    e.create_node("box_mesh", "someone", {})
    e.create_node("plant_react", "shy", {"reach": 3.0})
    for a, o, b, i in (("ground", "geometry", "ferns", "surface"), ("p", "plant", "ferns", "plants"), ("ferns", "geometry", "wind", "geometry"), ("wind", "geometry", "shy", "geometry"), ("someone", "geometry", "shy", "by")):
        e.connect(a, o, b, i)
    g = G.Graph(e.scene.graph)
    a, b = g.evaluate("shy", frame=1.0)["geometry"], g.evaluate("shy", frame=9.0)["geometry"]
    assert not np.allclose(I.real(a).P, I.real(b).P)
    near = a.attrib("point", "near")
    d = np.linalg.norm(a.P[:, :2], axis=1)
    assert near[d < 1.0].min() > near[d > 3.8].max()


def meadow(e: Engine) -> None:
    e.create_node("grid", "ground", {"size": [8.0, 8.0, 0.0]})
    e.create_node("plant", "p", {"species": "fern"})
    e.create_node("grow_plants", "ferns", {"per_ha": 20000.0, "by_camera": False, "seeds": 1, "ages": 1})
    e.connect("ground", "geometry", "ferns", "surface")
    e.connect("p", "plant", "ferns", "plants")
    e.set_node_flag("ferns", "display")


def lean(e: Engine, node: str, frame: float = 12.0) -> np.ndarray:
    """How far the ferns are from where they stand without wind, on average, m."""
    g = G.Graph(e.scene.graph)
    a, b = (I.real(g.evaluate(k, frame=frame)["geometry"]).P for k in (node, "ferns"))
    return (np.asarray(a, float) - b)[:, :2].mean(0)


def test_plants_feel_the_scenes_wind_and_only_what_moves_air():
    e = Engine()
    meadow(e)
    e.create_force("push", "shove")
    e.create_force("wind", "gale", position=[0.0, 0.0, 1.0])
    made = e.plants_wind()
    assert made["forces"] == ["gale"] and e.scene.graph["display"] == made["nodes"][0]
    w = made["nodes"][0]
    assert e.scene.graph["nodes"][w]["params"]["speed"] == 0.0
    e.set_node_param("gale", "speed", 12.0)
    along = lean(e, w)
    assert along[0] > 0.01 and abs(along[1]) < 0.5 * along[0], along
    e.set_node_param("gale", "rotation", [0.0, 90.0, 180.0])  # it blows along its own Z: now to -x
    assert lean(e, w)[0] < -0.01
    for weights in ("plants 0", f"{w} 0", "* 0"):
        e.set_node_param("gale", "weights", weights)
        assert np.abs(lean(e, w)).max() < 1e-9, weights
    # asking again changes nothing, and a force made later is wired in by itself
    assert e.plants_wind("p")["nodes"] == [w]
    e.create_force("turbulence", "stir")
    assert {ln["from"] for ln in e.scene.graph["links"] if ln["to"] == w and ln["in"] == "forces"} == {"gale", "stir"}


def test_a_fan_moves_only_the_plants_in_front_of_it():
    from orrunfx.scene.scene import ForceObject

    fan = ForceObject("fan", type="wind", shape="ball", position=(0.0, 0.0, 0.5), radius=2.0, speed=10.0)
    v = M.air_of([fan], 24.0, 0.0)(np.array([[0.2, 0.0, 0.5], [9.0, 0.0, 0.5]]), 0.0)
    assert np.linalg.norm(v[0]) > 1.0 and np.linalg.norm(v[1]) == 0.0
    assert M.air_of([ForceObject("m", type="magnet")], 24.0, 0.0) is None


def test_a_wind_that_picks_up_does_not_rush_its_gusts():
    e = Engine()
    meadow(e)
    w = e.plants_wind(speed=2.0)["nodes"][0]
    assert M.travelled([[0.0, 2.0, "linear"], [2400.0, 2.0, "linear"]], 1200.0, 24.0) == pytest.approx(100.0)
    e.set_keyframe(w, "speed", 2400.0, 2.0)
    e.set_keyframe(w, "speed", 2424.0, 12.0)
    keys = e.scene.graph["nodes"][w]["anim"]["speed"]
    a, b = M.travelled(keys, 2411.0, 24.0), M.travelled(keys, 2412.0, 24.0)
    assert 2.0 / 24 < b - a < 12.0 / 24
    assert not np.allclose(lean(e, w, 2412.0), lean(e, w, 2413.0))


def test_wind_needs_plants():
    with pytest.raises(CommandError, match="no plants"):
        Engine().plants_wind()


def test_the_speed_written_down_is_the_way_to_the_next_moment():
    g, w = forest(12), M.Wind(14.0)
    dt = 1.0 / 96
    a = M.blow(g, w, 1.0, blur=dt)
    now = I.real(a)
    v = np.asarray(now.read("point", I.VELOCITY), float)
    assert np.allclose(I.real(M.blow(g, w, 1.0)).P, now.P)
    loose, many = I.light(a, lambda thing, k: True)  # copies that stay copies say the same as real ones
    assert loose is None or not loose.count("point")
    got = np.concatenate([(np.asarray(m.attrs.get(I.VELOCITY, np.zeros((len(m.M), 3))))[:, None] + (np.einsum("kij,nj->kni", m.M[:, :, :3], np.asarray(m.geo.read("point", I.VELOCITY), float))
                                                                    if m.geo.has_attrib("point", I.VELOCITY) else 0.0)).reshape(-1, 3) for m in many])
    assert np.linalg.norm(got, axis=1).max() == pytest.approx(np.linalg.norm(v, axis=1).max(), rel=1e-5)
    assert np.linalg.norm(got, axis=1).sum() == pytest.approx(np.linalg.norm(v, axis=1).sum(), rel=1e-4)
    assert 0.05 < np.linalg.norm(v, axis=1).max() < 40.0


def test_a_blurred_final_takes_the_wind_and_a_sharp_one_does_not():
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    e = Engine()
    meadow(e)
    e.set_node_param(e.plants_wind(speed=12.0)["nodes"][0], "own_within", 0.0)
    e.scene.graph["final"] = True
    shot = O.shot_from_engine(e, O.ShotCamera((0.0, -6.0, 1.5), (0.0, 0.0, 0.3)))
    sharp, _ = O.build_motion_scene(shot, 32, 32, 0.0)
    blurred, _ = O.build_motion_scene(shot, 32, 32, 0.5)
    assert sharp.shutter == 0.0 and blurred.shutter == 0.5
    assert any(m.vertices_prev is not None or m.copy_move is not None for m in blurred.meshes)
