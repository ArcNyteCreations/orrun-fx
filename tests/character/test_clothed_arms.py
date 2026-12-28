"""Arm room (character/clothed_arms.py): a dressed person's arms are held clear of their body."""

import numpy as np
import pytest

from orrunfx.character import clothed_arms as arm_room
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import load_character, pose_at, worn_pose, worn_pose_at


@pytest.fixture(scope="module")
def woman(tmp_path_factory):
    from orrunfx.character import person as P

    return str(P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("people"), look=False)[0])


@pytest.fixture
def e(woman):
    e = Engine()
    e.create_object("character", "Ann", package=woman, tier="far")
    return e


def through(c, pose, side):
    """How far [m] the lower arm's skin is inside the body's flank (negative: clear by that much), by the posed skin itself."""
    from scipy.spatial import KDTree

    from orrunfx.character.core.skinning import world_from_spec

    a = arm_room._arms(c.package)
    w = np.asarray(world_from_spec(load_character(c), pose), float)
    body, n = a._at(a.trunk, w), a._at(a.trunk, w, turn=True)
    x = a._at(a.arms[side][2], w)
    d, i = KDTree(body).query(x)
    flank = (d < 0.1) & (np.abs(n[i][:, 0]) > 0.6)
    return -float(((x - body[i]) * n[i]).sum(1)[flank].min(initial=1.0))


def test_a_walks_hands_pass_beside_the_hips_without_a_jump(e):
    e.character_motion("Ann", "walk", frame=0, seconds=2.0)
    c = e.scene.characters[0]
    bare = max(through(c, pose_at(c, f / 24), "r") for f in range(0, 48, 4))
    assert bare > 0.01  # the motion alone still puts her hand into her hip
    c.arm_room = 0.01
    held = [worn_pose_at(c, f / 24) for f in range(48)]
    assert max(through(c, p, s) for p in held[::4] for s in "lr") < 0.002
    for joint in ("l_uparm", "r_uparm"):  # no faster than the motion itself, but for a degree or two
        was = np.array([pose_at(c, f / 24).get(joint, (0, 0, 0)) for f in range(48)])
        now = np.array([p[joint] for p in held])
        assert np.abs(np.diff(now, axis=0)).max() < np.abs(np.diff(was, axis=0)).max() + 4.0


def test_a_clear_pose_stays_as_it_is(e):
    c = e.scene.characters[0]
    c.arm_room = 0.01
    assert worn_pose(c, {}, 0.0) == {}  # arms out at rest
    c.arm_room = 0.0
    p = {"l_uparm": [0.0, 60.0, 0.0]}
    assert worn_pose(c, p, 0.0) is p


def test_clothes_set_it_and_a_person_can_turn_it_off(e):
    c = e.scene.characters[0]
    e.dress("a wool tunic", character="Ann")
    c = e.scene.characters[0]
    assert 0.005 < c.arm_room < 0.04
    one = c.arm_room
    e.dress("a linen shirt, a wool coat", character="Ann")
    assert e.scene.characters[0].arm_room > one
    e.dress("a wool tunic", character="Ann")
    assert e.scene.characters[0].arm_room == one  # lighter clothes need less
    e.set_param("Ann", "arm_room", 0.05)
    e.dress("a linen shirt, a wool coat", character="Ann")
    assert e.scene.characters[0].arm_room == 0.05  # chosen by hand
    e.set_param("Ann", "arm_room", 0.0)
    e.dress("a wool tunic", character="Ann")
    assert e.scene.characters[0].arm_room == 0.0
    with pytest.raises((CommandError, ValueError)):
        e.set_param("Ann", "arm_room", 2.0)
    e.take_off_outfit("Ann")
    e.dress("a wool tunic", character="Ann")
    assert e.scene.characters[0].arm_room == one
    e.take_off_outfit("Ann")
    assert e.scene.characters[0].arm_room == 0.0


def test_deleting_the_clothes_lets_the_arms_down(e):
    e.dress("a tunic", character="Ann")
    r = e.scene.outfits[0]
    assert e.scene.characters[0].arm_room > 0
    for n in list(r["pieces"]):
        e.delete_object(n)
    assert not e.scene.outfits and e.scene.characters[0].arm_room == 0.0
