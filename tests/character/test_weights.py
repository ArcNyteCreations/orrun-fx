# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin weights painted on a person (docs/POSING.md, "Skin weights")."""

import numpy as np
import pytest

pytest.importorskip("pxr")
from orrunfx.character import person as P  # noqa: E402
from orrunfx.character import weights as W  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.flesh import setup  # noqa: E402
from orrunfx.scene.scene import character_from_dict  # noqa: E402
from orrunfx.solvers.character import load_character  # noqa: E402


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("weights"), look=False)[0]


@pytest.fixture
def e(package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far", output="mesh")
    return e


def state(e):
    ch = load_character(e.scene.find("Ann"))
    net = W.net_of(ch)
    return ch, net, W.dense(ch.body, len(ch.skeleton.joints))


def of(net, w, joint):
    return w[:, net.section(joint)].sum(1)


def top(e, joint):
    return e.skin_weights("Ann", joint)["strongest"][0][:3]


def test_a_stroke_moves_shares_and_they_go_on_adding_up_to_one(e):
    _ch, net, was = state(e)
    p = top(e, "l_lowarm")
    got = e.weight_paint("Ann", "l_uparm", [p], radius=0.04, strength=1.0)
    _ch, net, w = state(e)
    near = np.linalg.norm(net.x - p, axis=1)
    assert of(net, w, "l_uparm")[near.argmin()] > 0.99
    moved = np.abs(w - was).max(1) > 1e-3
    assert got["changed"] >= moved.sum() > 20 and near[moved].max() < 0.04  # only under the brush
    assert np.allclose(w.sum(1), 1, atol=1e-6)
    assert e.skin_weights("Ann", at=p)["at"]["shares"]
    e.undo()
    assert np.array_equal(state(e)[2], was)


def test_what_the_last_bone_loses_its_parent_takes(e):
    p = top(e, "l_lowarm")
    e.weight_paint("Ann", "l_lowarm", [p], radius=0.03, how="set", value=0.0)
    shares = e.skin_weights("Ann", at=p)["at"]["shares"]
    assert all("uparm" in j or "wrist" in j for j in shares), shares
    assert abs(sum(shares.values()) - 1) < 1e-3


def test_a_finger_does_not_paint_its_neighbour(e):
    _ch, net, was = state(e)
    tip = net.tip(net.bone("l_index2"))
    path, r = [net.x[net.first[net.tree.query(tip)[1]]].tolist()], 0.05
    mine = of(net, was, "l_middle2") + of(net, was, "l_middle3") > 0.9
    near = np.linalg.norm(net.x - path[0], axis=1) < 0.9 * r
    assert (mine & near).any()  # the next finger is within the brush
    e.weight_paint("Ann", "l_index2", path, radius=r)
    _ch, net, w = state(e)
    assert np.abs(w - was)[mine].max() < 1e-3
    e.weight_paint("Ann", "l_index2", path, radius=r, through=True)
    assert np.abs(state(e)[2] - was)[mine & near].max() > 0.1


def test_locked_bones_keep_theirs(e):
    _ch, net, was = state(e)
    k = np.argmax(np.minimum(of(net, was, "l_uparm"), of(net, was, "l_lowarm")))  # the elbow: both hold it
    locks = [net.joints[i] for i in net.section("l_uparm")]
    e.rig_setup("Ann", weight_locks=locks)
    e.weight_paint("Ann", "l_lowarm", [net.x[k].tolist()], radius=0.05)
    e.weight_tool("Ann", "smooth", amount=1.0)
    w = state(e)[2]
    at = [net.joints.index(j) for j in locks]
    assert np.allclose(w[:, at], was[:, at], atol=2e-4)
    with pytest.raises(CommandError, match="locked"):
        e.weight_paint("Ann", "l_uparm", [net.x[k].tolist()])


def test_the_tools(e):
    _ch, net, base = state(e)
    e.weight_paint("Ann", "l_uparm", [top(e, "l_lowarm")], radius=0.05)
    e.weight_tool("Ann", "mirror", side="l")
    _ch, net, w = state(e)
    at, off, swap = net.mirrored()
    ones = w[net.first]
    good = (off < 1e-3) & (net.x[net.first][:, 0] < -0.01)
    assert good.any() and np.allclose(ones[good], ones[at][:, swap][good], atol=2e-3)
    e.weight_tool("Ann", "limit", amount=3)
    assert (state(e)[2] > 1e-4).sum(1).max() <= 3
    e.weight_tool("Ann", "release", "l_wrist")
    assert of(net, state(e)[2], "l_wrist").max() < 1e-4
    e.weight_tool("Ann", "envelope", "l_wrist", radius=0.05)
    assert of(net, state(e)[2], "l_wrist").max() > 0.99
    e.weight_tool("Ann", "levels", "l_wrist", low=0.5, high=0.9)
    e.weight_tool("Ann", "invert", "l_wrist")
    a, b = net.at[net.bone("l_uparm")], net.at[net.bone("l_lowarm")]
    e.weight_tool("Ann", "gradient", "l_uparm", start=a.tolist(), end=b.tolist())
    e.weight_tool("Ann", "clean", amount=0.05)
    assert np.allclose(state(e)[2].sum(1), 1, atol=1e-6)
    assert e.weight_tool("Ann", "restore")["painted"] == 0
    assert "weights" not in e.scene.find("Ann").rig and np.allclose(state(e)[2], base)
    for bad in ({"tool": "comb"}, {"tool": "levels"}, {"tool": "gradient", "joint": "l_uparm"}, {"tool": "smooth", "amount": 3}):
        with pytest.raises(CommandError):
            e.weight_tool("Ann", **bad)


def test_the_paint_is_saved_and_leaves_the_flesh_as_set_up(e):
    e.weight_paint("Ann", "l_uparm", [top(e, "l_lowarm")], radius=0.05)
    c = e.scene.find("Ann")
    ch = load_character(c)
    assert ch is load_character(c) and ch.as_made is not ch
    assert setup._key(ch) == setup._key(ch.as_made)  # a stroke doesn't set the muscles up anew
    import dataclasses
    import json

    back = character_from_dict(json.loads(json.dumps(dataclasses.asdict(c))))
    assert back.rig == c.rig and np.array_equal(load_character(back).body.joint_weights, ch.body.joint_weights)
    with pytest.raises(ValueError, match="rig weights"):
        character_from_dict({**dataclasses.asdict(c), "rig": {"weights": {"points": 3, "data": "???"}}})


def test_the_painted_skin_moves_with_its_new_bone(e):
    from orrunfx.character.core.flesh.pose import world_from_spec
    from orrunfx.character.core.skinning import lbs

    _ch, net, _w = state(e)
    p = top(e, "l_lowarm")
    i = int(np.linalg.norm(net.x - p, axis=1).argmin())
    e.weight_paint("Ann", "l_uparm", [p], radius=0.04)
    ch = load_character(e.scene.find("Ann"))
    world = world_from_spec(ch, {"l_lowarm": [0, 0, 60]})
    b = ch.body
    pts = lbs(b.points, ch.skeleton, b.joint_indices, b.joint_weights, world)
    was = lbs(b.points, ch.skeleton, ch.as_made.body.joint_indices, ch.as_made.body.joint_weights, world)
    assert np.linalg.norm(pts[i] - b.points[i]) < 2e-3 < 0.02 < np.linalg.norm(was[i] - b.points[i])


def test_colours_run_from_blue_to_red():
    c = W.colours(np.array([0.0, 0.5, 1.0]))
    assert c[0].argmax() == 2 and c[1].argmax() == 1 and c[2].argmax() == 0
