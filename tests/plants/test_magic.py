# SPDX-License-Identifier: GPL-3.0-or-later
"""Drifting spores, and glow that something wakes (docs/PLANTS.md "Plants of no known world")."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core import looks
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.core.geometry import Geometry
from orrunfx.plants.looks import bark_look, flower_look, leaf_look
from orrunfx.plants.motes import Drift, drift
from orrunfx.plants.presets import preset
from orrunfx.plants.species import PlantError, blended, changed

GROUND = Geometry.from_points(np.random.default_rng(1).uniform(-2, 2, (400, 3)) + [0, 0, 2])


def test_a_mote_is_where_the_time_says_whatever_was_asked_before():
    d = Drift()
    a = drift(GROUND, 300, d, 7.25, 3)
    for t in (0.0, 100.0, 3.0):
        drift(GROUND, 300, d, t, 3)
    for x, y in zip(a, drift(GROUND, 300, d, 7.25, 3), strict=True):
        assert np.array_equal(x, y)


def test_motes_move_smoothly_and_are_gone_when_they_start_again():
    d = Drift(life=2.0, rise=0.2, wander=0.5, wind=0.4)
    step = 1 / 48
    P, _, f = drift(GROUND, 500, d, 0.0, 1)
    for k in range(1, 200):
        Q, _, g = drift(GROUND, 500, d, k * step, 1)
        far = np.linalg.norm(Q - P, axis=1)
        jumped = far > 6.0 * step
        assert np.minimum(f, g)[jumped].max(initial=0.0) < 0.05  # it only jumps to its next start while nobody sees it
        P, f = Q, g


def test_they_rise_or_sink_and_go_with_the_wind():
    still = Drift(wander=0.0, wind=0.0, rise=0.0)
    base = drift(GROUND, 800, still, 5.0)[0]
    up = drift(GROUND, 800, Drift(wander=0.0, wind=0.0, rise=0.5), 5.0)[0] - base
    down = drift(GROUND, 800, Drift(wander=0.0, wind=0.0, rise=-0.5), 5.0)[0] - base
    blown = drift(GROUND, 800, Drift(wander=0.0, wind=1.0, way=90.0, rise=0.0), 5.0)[0] - base
    assert up[:, 2].min() >= 0
    assert up[:, 2].mean() > 0.5
    assert np.allclose(up, -down)
    assert blown[:, 1].mean() > 1.0
    assert np.allclose(blown[:, [0, 2]], 0, atol=1e-9)


def test_they_stay_within_the_distance_they_may_wander():
    a, b = (drift(GROUND, 800, Drift(wander=w, wind=0.0, rise=0.0), 4.0)[0] for w in (0.0, 0.7))
    assert np.abs(a - b).max() <= 0.7 + 1e-9
    assert np.linalg.norm(a - b, axis=1).mean() > 0.1


def test_spores_leave_a_plant_and_anything_can_drift():
    e = Engine()
    e.create_node("plant", "p", {"species": "glowvein tree"})
    e.create_node("grow_plant", "tree", {"trunk": False})
    e.connect("p", "plant", "tree", "plant")
    e.create_node("plant_spores", "s", {"number": 250, "keep": False, "wander": 0.0, "rise": 0.0, "wind": 0.0})
    e.connect("tree", "geometry", "s", "geometry")
    g = e.geometry("s")
    lo, hi = I.bounds(e.geometry("tree"))
    lo, hi = lo.min(0), hi.max(0)
    assert g.count("point") == 250
    assert I.is_copy(g).all()
    P = np.asarray(g.P)
    assert (P >= lo - 0.01).all()
    assert (P <= hi + 0.01).all()
    e.set_node_param("s", "keep", True)
    assert e.geometry("s").count("point") == 250 + e.geometry("tree").count("point")
    e.create_node("box_mesh", "crate", {})
    e.connect("crate", "geometry", "s", "thing")
    e.set_node_param("s", "keep", False)
    e.set_node_param("s", "size", 0.2)
    e.set_node_param("s", "vary", 0.0)
    a, b = I.bounds(e.geometry("s"))
    assert 0.12 < (b - a).max() <= 0.2 * np.sqrt(3) + 1e-6
    e.set_node_param("s", "number", 0)
    assert e.geometry("s").count("point") == 0


def light_of(text: str, **values) -> float:
    """The most light a look gives out where these attributes stand."""
    n = 64
    at = np.stack([np.linspace(0, 1, n), np.zeros(n), np.zeros(n)], 1)
    given = {"at": at, "reflect": np.full((n, 3), 0.3), "through": np.full((n, 3), 0.2), "wood": np.stack([at[:, 0], at[:, 0] * 9, np.full(n, 0.2)], 1)}
    given |= {k: np.full(n, float(v)) for k, v in values.items()}
    return float(np.max(V.evaluate([looks.load(text)[0].emit], n, given)[0]))


@pytest.mark.parametrize(("part", "look", "name"), [("leaf", leaf_look, "glowvein tree"), ("flower", flower_look, "bell lantern")])
def test_glow_wakes_when_someone_is_near(part, look, name):
    s = preset(name)
    always = light_of(look(s))
    wakes = look(changed(s, **{part: {"glow_by": "near", "glow_rest": 0.1}}))
    assert always > 0
    assert light_of(wakes) == pytest.approx(0.1 * always, rel=1e-3)
    assert light_of(wakes, near=1.0) == pytest.approx(always, rel=1e-3)
    assert light_of(look(changed(s, **{part: {"glow_by": "map"}})), glow=0.5) == pytest.approx(0.5 * always, rel=1e-3)


def test_what_wakes_it_must_be_known_and_is_mixed_like_other_words():
    s = preset("ember willow")
    assert '"near"' in bark_look(changed(s, wood={"glow_by": "near"}))
    with pytest.raises(PlantError, match="glow by"):
        changed(s, leaf={"glow_by": "moonlight"})
    assert blended(s, changed(s, leaf={"glow_by": "near"}), 0.9).leaf.glow_by == "near"
