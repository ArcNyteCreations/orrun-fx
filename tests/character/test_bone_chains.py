# SPDX-License-Identifier: GPL-3.0-or-later
"""What single bones are made of, bendy bones, and backs and tails bent by a few points (docs/POSING.md)."""

import numpy as np
import pytest

from orrunfx.character import person as P
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import load_character, moves_until, root_at, root_matrix, worn_pose_at


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("chains"), look=False)[0]


@pytest.fixture
def e(body):
    e = Engine()
    e.create_object("character", "Ann", package=body, tier="far", position=[0.5, 0.0, 0.0])
    return e


def joints(e, f=0.0):
    """{joint: its matrix in the scene}."""
    from orrunfx.character.core.skinning import world_from_spec

    c = e._find("Ann")
    ch, t = load_character(c), f / c.fps
    M = root_matrix(root_at(c, t))
    M[:3, 3] += c.position
    return dict(zip(ch.skeleton.joints, M @ world_from_spec(ch, worn_pose_at(c, t)), strict=True))


def bend(e, f=0.0):
    """How far the bendy bones move each skin point."""
    from orrunfx.character.core.skinning import world_from_spec
    from orrunfx.character.skin_shapes import on_skin

    c = e._find("Ann")
    ch, t = load_character(c), f / c.fps
    got = on_skin(c, ch, world_from_spec(ch, worn_pose_at(c, t)), t)
    return np.zeros(len(ch.body.positions)) if got is None else np.linalg.norm(got, axis=1)


def test_a_back_follows_its_points_and_keeps_its_bones(e):
    was = joints(e)
    got = e.add_bone_curve("Ann", "c_spine1")
    names = got["joints"]
    assert len(got["points"]) == 3 and names[0] == "c_spine0"
    assert np.allclose(joints(e)[names[-1]], was[names[-1]], atol=1e-9)  # nothing pulled, nothing moved
    e.pull_bone_curve("Ann", got["id"], 2, by=[0.0, 0.0, 0.0], frame=0)
    out = e.pull_bone_curve("Ann", got["id"], 2, by=[0.08, 0.0, 0.0], frame=24)
    assert np.allclose(np.subtract(out["points"][1], got["points"][1]), [0.08, 0, 0], atol=2e-4)
    now = joints(e, 24)
    assert np.linalg.norm(now[names[1]][:3, 3] - was[names[1]][:3, 3]) > 0.01
    assert np.allclose(joints(e, 0)[names[1]], was[names[1]], atol=1e-7)

    def lengths(w):
        return [np.linalg.norm(w[a][:3, 3] - w[b][:3, 3]) for a, b in zip(names, names[1:], strict=False)]

    assert np.allclose(lengths(now), lengths(was), atol=1e-7)
    assert moves_until(e._find("Ann")) >= 24 / e._find("Ann").fps
    to = e.pull_bone_curve("Ann", got["id"], 3, to=[0.6, 0.05, 1.5], frame=24)
    assert np.allclose(to["points"][2], [0.6, 0.05, 1.5], atol=2e-4)
    e.remove_bone_curve("Ann", got["id"])
    assert np.allclose(joints(e, 24)[names[1]], was[names[1]], atol=1e-9) and not e._find("Ann").channels
    e.undo()
    assert np.allclose(joints(e, 24)[names[1]], now[names[1]], atol=0.1)


def test_a_bendy_forearm_bends_its_skin_only_when_shaped(e):
    e.set_bone("Ann", "l_lowarm", {"segments": 8})
    assert bend(e).max() < 1e-5
    e.set_bone("Ann", "l_lowarm", {"curve_in_x": 0.0}, frame=0)
    e.set_bone("Ann", "l_lowarm", {"curve_in_x": 0.05}, frame=24)
    far = bend(e, 24)
    assert bend(e).max() < 1e-5 and 0.005 < far.max() < 0.06 and (far > 1e-4).mean() < 0.2  # the forearm, not the body
    assert e.bone_settings("Ann", "l_lowarm", 24)["values"]["curve_in_x"] == pytest.approx(0.05)


def test_a_bone_that_does_not_turn_with_the_one_before(e):
    e.set_bone("Ann", "l_wrist", {"rotation": False})
    was = joints(e)["l_wrist"]
    e.char_rig_key("Ann", 0, {"l_uparm": {"flexion": 40.0}})
    now = joints(e)["l_wrist"]
    assert np.linalg.norm(now[:3, 3] - was[:3, 3]) > 0.05 and np.allclose(now[:3, :3], was[:3, :3], atol=1e-6)


def test_a_bone_that_moves_no_skin(e):
    from orrunfx.character.weights import dense

    c = e._find("Ann")
    j = [i for i, n in enumerate(load_character(c).skeleton.joints) if n.startswith("l_lowarm")]
    n = len(load_character(c).skeleton.joints)
    assert dense(load_character(c).body, n)[:, j].sum() > 1
    e.set_bone("Ann", "l_lowarm", {"deform": False})
    W = dense(load_character(e._find("Ann")).body, n)
    assert W[:, j].sum() == 0 and np.allclose(W.sum(axis=1), 1, atol=1e-5)


def test_what_is_refused(e):
    for bad in ({"segments": 0}, {"scale": "big"}, {"what": 1}, {}):
        with pytest.raises(CommandError):
            e.set_bone("Ann", "l_lowarm", bad)
    with pytest.raises(CommandError, match="can't be keyed"):
        e.set_bone("Ann", "l_lowarm", {"segments": 4}, frame=3)
    with pytest.raises(CommandError, match="no curve"):
        e.pull_bone_curve("Ann", "tail", 1, by=[0, 0, 1])
    got = e.add_bone_curve("Ann", "c_spine1")
    with pytest.raises(CommandError, match="point: 1 to 3"):
        e.pull_bone_curve("Ann", got["id"], 4, by=[0, 0, 1])
    with pytest.raises(CommandError, match="already bends"):
        e.add_bone_curve("Ann", "c_spine1", to="c_spine3", id="other")
