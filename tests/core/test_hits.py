# SPDX-License-Identifier: GPL-3.0-or-later
"""Effects set off by a hit: found at its frame and place, only when hard enough, the same on every replay (core/hits.py)."""

import numpy as np
import pytest

from orrunfx.core import hits as H
from orrunfx.core import nodegraph as G
from orrunfx.core import progress
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import AnimatedBox, Breakable, Keyframe, RigidBox, Scene


def sword_scene() -> Scene:
    """A blade 1 m long that travels 2 m along y in 6 frames past a post 10 cm across: its edge meets the post at
    y = -0.05 - 0.005, 0.945 of 2 m on the way: frame 2.835."""
    s = Scene()
    s.animated_boxes.append(AnimatedBox("sword", (0.02, 0.005, 0.5), [Keyframe(time=0, position=(0, -1, 1)), Keyframe(time=0.25, position=(0, 1, 1))]))
    s.animated_boxes.append(AnimatedBox("post", (0.05, 0.05, 1.0), [Keyframe(time=0, position=(0, 0, 1))]))
    return s


def test_a_swung_blade_hits_at_its_frame_and_place():
    (h,) = H.find(H.play(sword_scene(), 12), 24.0)
    assert (h.a, h.b) == ("sword", "post") and h.frame == pytest.approx(2.835, abs=0.01)
    assert h.at[1] == pytest.approx(-0.05, abs=0.006) and h.normal == pytest.approx((0, -1, 0), abs=1e-5)
    assert h.speed == pytest.approx(8.0, rel=0.01) and h.way == pytest.approx((0, 8, 0), abs=0.05)


def test_only_hard_enough_and_only_the_two_asked_for():
    T = H.play(sword_scene(), 12)
    assert len(H.find(T, 24.0, least=7.9)) == 1 and not H.find(T, 24.0, least=8.2)
    assert len(H.find(T, 24.0, of="sword", against="post")) == 1 and not H.find(T, 24.0, against="ground")
    assert H.find(T, 24.0, of="post")[0].a == "post"  # the one asked for is the one that hits
    with pytest.raises(ValueError, match="nobody"):
        H.find(T, 24.0, of="nobody")


@pytest.mark.usefixtures("vulkan")
def test_simulated_things_that_bounce_within_a_frame():
    s = Scene()
    s.rigid_boxes.append(RigidBox("box", (0, 0, 1.0), (0.1, 0.1, 0.1), density=500.0))
    (h,) = H.find(H.play(s, 30), 24.0)
    t = np.sqrt(2 * 0.9 / 9.81)
    assert (h.a, h.b) == ("box", "ground") and h.frame == pytest.approx(24 * t, abs=0.25)
    assert h.speed == pytest.approx(9.81 * t, rel=0.1) and h.at[2] == pytest.approx(0, abs=0.01) and np.abs(h.at[:2]).max() < 0.11
    s = Scene()
    s.breakables.append(Breakable("wall", (0, 0, 0.5), (0.6, 0.1, 0.5), pieces=8))
    s.rigid_boxes.append(RigidBox("ram", (0, -1.0, 0.6), (0.15, 0.15, 0.15), density=7800, velocity=(0, 9.0, 0)))
    first = H.find(H.play(s, 5), 24.0, of="ram", against="wall")[0]  # 0.75 m at 9 m/s: 2 frames
    assert first.frame == pytest.approx(2.0, abs=0.15) and first.speed == pytest.approx(9.0, rel=0.02)
    assert first.at[1] == pytest.approx(-0.1, abs=0.01)


def test_sparks_start_at_the_hit_and_replay_the_same():
    e = Engine()
    e.create_object("animated_box", "sword", half_extents=[0.02, 0.005, 0.5], keys=[{"time": 0, "position": [0, -1, 1]}, {"time": 0.25, "position": [0, 1, 1]}])
    e.create_object("animated_box", "post", half_extents=[0.05, 0.05, 1.0], keys=[{"time": 0, "position": [0, 0, 1]}])
    r = e.effect_at_hits("sparks", of="sword", seconds=0.5)
    assert len(r["hits"]) == 1 and r["hits"][0]["b"] == "post"
    at = lambda f: G.Graph(e.scene.graph).evaluate(r["nodes"]["sim_end"], {}, f, 24.0)["geometry"]  # noqa: E731
    assert at(2).count("point") == 0
    g = at(3)
    assert g.count("point") == 220 and np.linalg.norm(np.asarray(g.P) - r["hits"][0]["at"], axis=1).max() < 0.15
    assert (np.asarray(g.P)[:, 1] < -0.04).all()  # off the face that was hit, not through it
    assert np.array_equal(np.asarray(at(8).P), np.asarray(at(8).P)) and at(30).count("point") == 0
    e.set_node_param(r["nodes"]["hits"], "least_speed", 9.0)
    assert at(3).count("point") == 0
    e.set_node_param(r["nodes"]["hits"], "least_speed", 2.0)
    e.delete_object("post")  # the shot changed: look again
    e.create_object("animated_box", "post", half_extents=[0.05, 0.05, 1.0], keys=[{"time": 0, "position": [0, 0.5, 1]}])
    again = e.find_hits(r["nodes"]["hits"])["hits"]
    assert again[0]["frame"] == pytest.approx(4.33, abs=0.02)
    # a force field ripples where it is struck: the same points
    shield = e.create_node("energy_surface")["id"]
    ball = e.create_node("sphere_mesh")["id"]
    e.connect(ball, "geometry", shield, "geometry")
    e.connect(r["nodes"]["hits"], "geometry", shield, "hits")
    assert G.Graph(e.scene.graph).evaluate(shield, {}, 6, 24.0)["geometry"]


def test_dust_waits_for_its_hit():
    e = Engine()
    e.create_object("animated_box", "sword", half_extents=[0.02, 0.005, 0.5], keys=[{"time": 0, "position": [0, -1, 1]}, {"time": 0.25, "position": [0, 1, 1]}])
    e.create_object("animated_box", "post", half_extents=[0.05, 0.05, 1.0], keys=[{"time": 0, "position": [0, 0, 1]}])
    r = e.effect_at_hits("dust", of="sword", seconds=0.5)
    (s,), (d,) = e.scene.gas_sources, e.scene.gas_domains
    assert r["sources"] == [s.name] and s.start == 3 and s.end > 3 and np.all(np.array(d.lo) < s.center) and np.all(np.array(s.center) < d.hi)
    e.undo()
    assert not e.scene.gas_sources and not e.scene.gas_domains
    for bad in ({"kind": "rain"}, {"least_speed": 50.0}, {"of": "nobody"}, {"most": 0}, {"seconds": 0}):
        with pytest.raises(CommandError):
            e.effect_at_hits(**{"kind": "dust", "seconds": 0.5, **bad})


def test_a_box_that_hangs_on_another_hits_where_it_is_carried():
    e = Engine()
    e.create_object("animated_box", "arm", half_extents=[0.05, 0.05, 0.05], keys=[{"time": 0, "position": [0, -1, 1]}, {"time": 0.25, "position": [0, 1, 1]}])
    e.create_object("animated_box", "sword", half_extents=[0.02, 0.005, 0.2], keys=[{"time": 0, "position": [0, -1, 1.5]}])
    e.create_object("animated_box", "post", half_extents=[0.05, 0.05, 0.1], keys=[{"time": 0, "position": [0, 0, 1.6]}])
    e.attach_object("sword", "arm")
    r = e.effect_at_hits("sparks", of="sword", against="post", seconds=0.5)
    assert len(r["hits"]) == 1 and r["hits"][0]["speed"] == pytest.approx(8.0, rel=0.02)


def test_a_field_node_hits_too():
    e = Engine()
    ball = e.create_node("field_sphere")["id"]
    e.create_object("animated_box", "ram", half_extents=[0.1, 0.1, 0.1], keys=[{"time": 0, "position": [0, -3, 0]}, {"time": 0.5, "position": [0, 3, 0]}])
    r = e.effect_at_hits("sparks", of="ram", against=ball, seconds=0.5)
    assert len(r["hits"]) == 1 and r["hits"][0]["b"] == ball and r["hits"][0]["speed"] > 8


def test_bad_hits_on_a_node_are_told():
    with pytest.raises(ValueError, match="hits"):
        H.parse('[{"frame": 1}]')
    assert H.parse("") == []
    T = H.find(H.play(sword_scene(), 12), 24.0)
    assert H.parse(H.to_text(T))[0].frame == pytest.approx(T[0].frame, abs=1e-3)


def test_a_coupling_that_cannot_be_is_told_not_an_internal_error():
    """The UI stress run of 2026-12-29 (seed 48309) wired a Liquid Solver into a Rigid Solver, then asked for sparks at hits."""
    e = Engine()
    e.create_object("rigid_box", "crate", position=[0, 0, 2.0], half_extents=[0.1, 0.1, 0.1])
    e.create_object("liquid_body", "water", lo=[1.0, -0.1, 0.1], hi=[1.2, 0.1, 0.3], cell=0.05)
    e.set_coupling("liquid", "rigid", "one_way")
    with pytest.raises(CommandError, match="liquid -> rigid") as told:
        e.effect_at_hits("sparks", seconds=0.2)
    assert "internal error" not in str(told.value)


def test_the_look_for_hits_says_how_far_it_is_and_can_be_stopped():
    e = Engine()
    e.create_object("rigid_box", "crate", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    before, seen = e.scene.to_dict(), []
    with progress.reporting(lambda done, total, _m: seen.append((done, total, progress.where()))):
        e.effect_at_hits("sparks", seconds=1.0)
    for step in ((1, 2, "Playing the shot"), (2, 2, "Looking for hits")):
        assert [d for d, n, at in seen if at == step and n == 24 and d] == list(range(1, 25)), step
    e.undo()
    for k in (1, 2):  # Cancel at frame 3 of either step: nothing is added
        seen.clear()
        with pytest.raises(progress.Stopped), progress.reporting(lambda done, *_: seen.append((progress.where()[0], done)), lambda k=k: (k, 3) in seen):
            e.effect_at_hits("sparks", seconds=1.0)
        assert max(seen) == (k, 3) and e.scene.to_dict() == before
