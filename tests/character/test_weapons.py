# SPDX-License-Identifier: GPL-3.0-or-later
"""Swords, shields and hands that hold them (docs/plans/sword-and-shield.md). Shapes and grips are checked by numbers; no pictures."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orrunfx.character import holding as H
from orrunfx.character import person as P
from orrunfx.character import weapons as W
from orrunfx.core import attach as AT
from orrunfx.core.commands import CommandError, Engine

PEOPLE = {"man": P.Spec(age=40, sex="male"), "woman": P.Spec(age=30, sex="female"), "child": P.Spec(age=8, sex="female")}


@pytest.fixture(scope="module")
def people(tmp_path_factory):
    out = tmp_path_factory.mktemp("holders")
    return {n: P.build(n.title(), s, out, look=False)[0] for n, s in PEOPLE.items()}


@pytest.fixture
def scene(people):
    e = Engine()
    e.create_object("character", "Man", package=people["man"], tier="far")
    return e


def loose_edges(s) -> int:
    e = np.concatenate([s.tris[:, [0, 1]], s.tris[:, [1, 2]], s.tris[:, [2, 0]]])
    n = len(s.points)
    a, b = np.unique(e[:, 0] * n + e[:, 1], return_counts=True), np.unique(e[:, 1] * n + e[:, 0], return_counts=True)
    return 0 if np.array_equal(a[0], b[0]) and a[1].max() == 1 else 1


@pytest.mark.parametrize(("guard", "pommel"), list(zip(W.GUARDS, W.POMMELS, strict=True)))
def test_a_sword_is_closed(guard, pommel):
    assert loose_edges(W.sword(W.Sword(guard=guard, pommel=pommel))) == 0


@pytest.mark.parametrize(("shape", "pattern"), [(W.SHAPES[i % len(W.SHAPES)], p) for i, p in enumerate(W.PATTERNS)])
def test_a_shield_is_closed(shape, pattern):
    assert loose_edges(W.shield(W.Shield(shape=shape, pattern=pattern, border=0.03, boss=0.6, bulge=0.3, detail=0.012))) == 0


def test_a_sword_weighs_and_balances_as_a_real_one():
    s = W.sword(W.Sword())
    kg, at = W.weight(s)
    assert 0.9 < kg < 1.4 and 0.05 < at[2] - 0.05 < 0.18  # (the guard is half a grip over the middle of it)


def skin_of(package: str, side: str, bends: dict):
    """The skin with a hand closed, and that hand's (joint: place)."""
    from orrunfx.character.core.rig import control
    from orrunfx.character.core.skinning import PlainSkin, world_from_spec
    from orrunfx.scene.scene import Character
    from orrunfx.solvers.character import load_character, rig_limits

    lim = rig_limits(package)
    q = np.array([bends.get(tuple(d), 0.0) for d in lim.dofs])
    ch = load_character(Character(name="x", package=package))
    world = world_from_spec(ch, control.euler_of(lim, q))
    s = PlainSkin(ch)
    s.set_pose(world)
    s.step_frame()
    return s.points(), world, list(ch.skeleton.joints)


@pytest.mark.parametrize("who", PEOPLE)
@pytest.mark.parametrize("side", ["l", "r"])
@pytest.mark.parametrize("radius", [0.011, 0.014, 0.018])  # (a child's hand: as thick for its size)
def test_fingers_close_on_the_grip_without_going_into_it(people, who, side, radius):
    radius *= 0.8 if who == "child" else 1.0
    g = H.grasp(people[who], side, radius)
    x, world, names = skin_of(people[who], side, g.bends)
    wrist = world[names.index(f"{side}_wrist")]
    F = np.linalg.inv(wrist @ g.place)
    p = x @ F[:3, :3].T + F[:3, 3]
    near = p[(np.abs(p[:, 2]) < 0.05) & (np.hypot(p[:, 0], p[:, 1]) < 0.12)]
    r = np.hypot(near[:, 0], near[:, 1])
    assert r.min() > radius - 0.005, f"{1000 * (radius - r.min()):.1f} mm inside"
    round_it = np.histogram(np.arctan2(near[:, 1], near[:, 0])[r < radius + 0.008], bins=8, range=(-math.pi, math.pi))[0]
    assert (round_it > 0).sum() >= 6, round_it  # held from nearly all round
    assert g.slack < 0.004


def places(e, frame: float):
    return AT.Places(e.scene.graph, e.scene, frame, e.motion)


def grip_in_hand(e, key: str, side: str, frame: float) -> np.ndarray:
    """An object's own coordinates, as the wrist has them."""
    return np.linalg.inv(places(e, frame).place("Man", "BONE", f"{side}_wrist")) @ drawn(e, key, frame)


def drawn(e, key: str, frame: float) -> np.ndarray:
    return places(e, frame).carried(key) @ e._own_frame(key, frame)[1]


def curl(e, side: str, frame: float) -> float:
    from orrunfx.solvers.character import pose_at

    return float(np.abs(pose_at(e.scene.characters[0], frame / e.scene.settings.fps).get(f"{side}_middle2", [0, 0, 0])).max())


def waving(e):
    turns = {"r_uparm.ry": 60.0, "r_uparm.rz": 20.0, "r_wrist.rx": 10.0, "r_index1.rz": 5.0}
    e.anim_layer("Man", "wave", mode="replace", channels={k: [[0, 0.0, "linear"], [24, v, "linear"]] for k, v in turns.items()})


def test_a_sword_is_held_the_right_way_round_and_stays(scene):
    e = scene
    e.add_shape("sword", params={"position": [2.0, 1.0, 0.5], "rotation": [20.0, 40.0, 70.0]})
    key = e.list_objects()["objects"][0]["id"]
    waving(e)
    steps = len(e._undo)
    got = e.hold_object("Man", key)
    assert got["object"] == key and got["slack_mm"] < 4 and len(e._undo) == steps + 1
    a, b = grip_in_hand(e, key, "r", 0.0), grip_in_hand(e, key, "r", 24.0)
    assert np.allclose(a, b, atol=1e-6)
    on = places(e, 0.0)
    thumb, little = (on.place("Man", "BONE", f"r_{n}1")[:3, 3] for n in ("index", "pinky"))
    blade = drawn(e, key, 0.0)[:3, 2]
    grip = drawn(e, key, 0.0)[:3, 3]
    assert np.linalg.norm(grip - 0.5 * (thumb + little)) < 0.06
    assert blade @ (thumb - little) / np.linalg.norm(thumb - little) > 0.8  # the point comes out by the thumb
    e.undo()
    assert [ly["name"] for ly in e.scene.characters[0].layers] == ["wave"] and not AT.children(e.scene.graph, "Man")


def test_taken_up_and_put_down_in_the_shot(scene):
    from orrunfx.solvers.character import pose_at

    e = scene
    waving(e)
    key = e.add_shape("sword", params={"position": [0.5, -0.5, 0.0]})["id"]
    before = drawn(e, key, 5.0)
    open_hand = pose_at(e.scene.characters[0], 2 / e.scene.settings.fps)
    e.hold_object("Man", key, frame=12, from_here=True)
    e.let_go("Man", "right", frame=20, from_here=True)
    c, fps = e.scene.characters[0], e.scene.settings.fps
    shut = lambda f: curl(e, "r", f)  # noqa: E731
    assert np.allclose(drawn(e, key, 5.0), before)
    assert np.allclose(grip_in_hand(e, key, "r", 12.0), grip_in_hand(e, key, "r", 19.0), atol=1e-6)
    assert np.allclose(drawn(e, key, 20.0), drawn(e, key, 24.0))
    assert shut(12) > 20 and shut(16) == pytest.approx(shut(12), abs=0.1) and shut(20) == pytest.approx(shut(12), abs=0.1)
    assert shut(2) < 2 and shut(26) < 2
    assert np.allclose(pose_at(c, 2 / fps).get("r_index1", [0, 0, 0]), open_hand.get("r_index1", [0, 0, 0]), atol=0.1)


def test_a_shield_clears_the_arm_and_its_armor(scene):
    e = scene
    e.character_armor("Man", "knight")
    got = e.hold_object("Man", "shield", "left")
    n = next(n for n in e.scene.graph["nodes"].values() if n["type"] == "shield")
    room = n["params"]["room"]
    c = e.scene.characters[0]
    to_shield = np.linalg.inv(grip_in_hand(e, got["object"], "l", 0.0))
    arm = H.arm_points(c, "l") @ to_shield[:3, :3].T + to_shield[:3, 3]
    assert len(arm) > 500
    assert W.room_for(W.Shield(), arm, spare=0.0) < room
    with pytest.raises(CommandError, match="left arm"):
        e.hold_object("Man", got["object"], "right")


@pytest.mark.parametrize("item", list(H.LIBRARY))
def test_the_librarys_weapons_have_a_grip(scene, item):
    e = scene
    key = e.add_shape("library_model", params={"item": item, "scale": 1.5, "position": [1.0, 0.0, 0.0]})["id"]
    made, own = e._own_frame(key, 0.0)
    assert e._grip_of(made)[0] is H.LIBRARY[item]
    assert np.allclose(own @ [0.0, 0.1, 0.0, 1.0], [1.0, 0.15, 0.0, 1.0])


def test_anything_else_needs_its_handle_said(scene):
    e = scene
    key = e.add_shape("field_box")["id"]
    with pytest.raises(CommandError, match="is held is not known"):
        e.hold_object("Man", key)
    e.hold_object("Man", key, at=[0, 0, 0], along=[0, 0, 1], radius=0.02, close=False)
    assert not e.scene.characters[0].layers
    for bad, said in (({"hand": "both"}, "left or right"), ({"front": [0, 0, 1], "at": [0, 0, 0]}, "along it"), ({"radius": 3.0, "at": [0, 0, 0]}, "radius")):
        with pytest.raises(CommandError, match=said):
            e.hold_object("Man", key, **bad)
    e.let_go("Man")
    with pytest.raises(CommandError, match="holds nothing"):
        e.let_go("Man")


def test_saved_and_opened(scene, tmp_path):
    e = scene
    got = e.hold_object("Man", "sword")
    before = grip_in_hand(e, got["object"], "r", 0.0)
    e.save_scene(str(tmp_path / "a.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "a.orrun"))
    assert np.allclose(grip_in_hand(f, got["object"], "r", 0.0), before) and f.scene.characters[0].layers[0]["name"] == "hold right"


def test_the_grip_said_is_in_the_objects_own_metres(scene):
    e = scene
    a = e.add_shape("shield", params={"position": [2.0, 1.0, 0.5], "rotation": [0.0, 0.0, 90.0]})["id"]
    e.hold_object("Man", a, "left", at=[0.0, 0.02, 0.38], along=[-1, 0, 0], front=[0, 0, -1], radius=0.012, lean=0.0)
    wrist = places(e, 0.0).place("Man", "BONE", "l_wrist")[:3, 3]
    rim = drawn(e, a, 0.0) @ [0.0, 0.02, 0.38, 1.0]
    assert np.linalg.norm(rim[:3] - wrist) < 0.12
    b = e.add_shape("field_box", params={"center": [3.0, 0.0, 0.0]})["id"]
    e.hold_object("Man", b, at=[0, 0, 0], radius=0.02)
    assert np.linalg.norm(drawn(e, b, 0.0)[:3, 3] - places(e, 0.0).place("Man", "BONE", "r_wrist")[:3, 3]) < 0.12


def test_a_shield_keeps_the_wrist_straight(scene):
    from orrunfx.solvers.character import pose_at

    e = scene
    e.anim_layer("Man", "bend", mode="replace", channels={"l_wrist.rx": [[0, 30.0, "linear"]]})
    e.hold_object("Man", "shield", "left")
    assert np.abs(pose_at(e.scene.characters[0], 0.0).get("l_wrist", [0, 0, 0])).max() < 1e-6
    e.let_go("Man")
    assert np.abs(pose_at(e.scene.characters[0], 0.0)["l_wrist"]).max() > 20


def test_from_hand_to_hand(scene):
    e = scene
    waving(e)
    key = e.hold_object("Man", "sword")["object"]
    e.hold_object("Man", key, "left", frame=12, from_here=True)
    assert np.allclose(grip_in_hand(e, key, "r", 0.0), grip_in_hand(e, key, "r", 11.0), atol=1e-6)
    assert np.allclose(grip_in_hand(e, key, "l", 12.0), grip_in_hand(e, key, "l", 24.0), atol=1e-6)
    assert curl(e, "r", 11) > 20 and curl(e, "r", 19) < 2 and curl(e, "l", 0) < 2 and curl(e, "l", 13) > 20
    e.let_go("Man", "left")  # as if the left hand had never taken it
    assert np.allclose(grip_in_hand(e, key, "r", 0.0), grip_in_hand(e, key, "r", 24.0), atol=1e-6)
    assert curl(e, "r", 19) > 20 and curl(e, "l", 13) < 2


def test_a_hand_holds_one_thing(scene):
    e = scene
    a = e.hold_object("Man", "sword")["object"]
    b = e.hold_object("Man", "sword")["object"]
    from orrunfx.character.holding_commands import held_by

    c = e.scene.characters[0]
    assert a != b and held_by(e.scene, c, "right") == [b] and not AT.stages((e.scene.graph.get("props") or {}).get(a))
    e.hold_object("Man", a, frame=10, from_here=True)
    assert held_by(e.scene, c, "right", 5.0) == [b] and held_by(e.scene, c, "right", 12.0) == [a]
    with pytest.raises(CommandError, match="later in the shot"):
        e.hold_object("Man", "shield", "right", at=[0, 0, 0.3], frame=4, from_here=True)


def test_an_earlier_take_up_keeps_the_later_letting_go(scene):
    e = scene
    waving(e)
    key = e.add_shape("sword")["id"]
    e.hold_object("Man", key, frame=12, from_here=True)
    e.let_go("Man", "right", frame=20, from_here=True)
    e.hold_object("Man", key, frame=5, from_here=True)
    assert curl(e, "r", 6) > 20 and curl(e, "r", 19) > 20 and curl(e, "r", 27) < 2
    with pytest.raises(CommandError, match="at frame 2"):
        e.let_go("Man", frame=2, from_here=True)
    e.let_go("Man")
    assert not AT.stages((e.scene.graph.get("props") or {}).get(key)) and [ly["name"] for ly in e.scene.characters[0].layers] == ["wave"]


def test_letting_go_gives_back_what_it_hung_on_before(scene):
    e = scene
    cart = e.add_shape("field_box")["id"]
    cup = e.add_shape("sword")["id"]
    e.attach_object(cup, cart)
    e.hold_object("Man", cup, frame=12, from_here=True)
    e.let_go("Man")
    st = AT.stages(e.scene.graph["props"][cup])
    assert [s.parent for s in st] == [cart]


def test_a_keyed_sword_is_taken_up_where_it_is(scene):
    e = scene
    e.add_shape("sword")
    node = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "sword")
    for f, v in ((0, 0.0), (10, 1.0)):
        e.set_keyframe(node, "position", f, v, "linear", "x")
    key = e.list_objects()["objects"][0]["id"]
    e.hold_object("Man", key, frame=10, from_here=True)
    assert np.linalg.norm(drawn(e, key, 10.0)[:3, 3] - places(e, 10.0).place("Man", "BONE", "r_wrist")[:3, 3]) < 0.12
