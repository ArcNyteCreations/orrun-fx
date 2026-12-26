# SPDX-License-Identifier: GPL-3.0-or-later
"""The posing controls: joints in plain words, whole hands and feet, limbs that travel, locks and groups (docs/RIG_MODE.md)."""

import numpy as np
import pytest

from orrunfx.character import controls as C
from orrunfx.character import person as P
from orrunfx.character.commands import _rig_limits
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import pose_at, pose_dofs


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("controls"), look=False)[0]


@pytest.fixture
def ann(package):
    e = Engine()
    e.create_object("character", "Ann", package=package, tier="far", output="mesh")
    return e


def state(e, frame=0.0):
    c = e.scene.characters[0]
    lim = _rig_limits(c.package, c.limits)
    return lim, np.array(pose_dofs(lim, pose_at(c, frame / c.fps, lim)), float).reshape(-1)


def at(lim, q, *joints):
    return lim.world(q[None])[1][0, [lim.sk.index(j) for j in joints]]


def test_every_control_has_a_name_a_person_would_use(ann):
    got = ann.list_controls("Ann")
    labels = [r["label"] for rows in got["groups"].values() for r in rows]
    assert len(labels) == len(set(labels)) and {"Hips", "Left elbow", "Right thumb, tip", "Head"} <= set(labels)
    assert not [x for x in labels if "_" in x or "twist" in x.lower()]
    assert "Other" not in got["groups"] and len(labels) < 60
    for rows in got["groups"].values():
        for r in rows:
            assert r["turns"], r["label"]


def test_a_typed_angle_comes_back_and_moves_nothing_else(ann):
    ann.pose_hand("Ann", "l", "Fist")
    lim, before = state(ann)
    for joint, angles in (("l_uparm", {"flexion": 60, "abduction": 12}), ("l_lowarm", {"flexion": 95}), ("root", {"turn": 170}),
                          ("c_head", {"rotation": 55}), ("l_index1", {"spread": 14})):  # fmt: skip
        ann.pose_joint("Ann", joint, angles)
        for d, x in angles.items():
            before[lim._index[joint, d]] = x
    assert np.abs(state(ann)[1] - before).max() < 0.01
    with pytest.raises(CommandError, match="Left elbow has no"):
        ann.pose_joint("Ann", "l_lowarm", {"abduction": 3})


@pytest.mark.parametrize("order", C.ORDERS)
def test_typed_xyz_turns_about_the_bodys_own_axes(ann, order):
    ann.pose_joint("Ann", "l_uparm", {"X": 20, "Y": -35, "Z": 50}, order=order)
    lim, q = state(ann)
    assert C.read_xyz(lim, q, "l_uparm", order) == pytest.approx([20, -35, 50], abs=0.01)


def test_a_hand_curls_and_spreads_as_a_whole(ann):
    out = ann.pose_hand("Ann", "r", curl=0.5)
    assert all(v == pytest.approx(0.5, abs=1e-6) for v in out["hand"]["curl"].values())
    tips = [f"r_{f}_null" for f in C.FINGERS]
    ann.pose_hand("Ann", "r", "Flat")
    flat = at(*state(ann), *tips)
    ann.pose_hand("Ann", "r", spread=1.0)
    wide = at(*state(ann), *tips)
    gaps = lambda t: np.linalg.norm(np.diff(t, axis=0), axis=1)  # noqa: E731
    assert (gaps(wide) > gaps(flat) + 0.002).all() and gaps(wide).sum() > 1.3 * gaps(flat).sum()
    left = at(*state(ann), "l_index_null")
    assert np.abs(left - at(state(ann)[0], np.zeros(state(ann)[0].D), "l_index_null")).max() < 1e-6  # the other hand rests


def test_a_foot_rolls_up_on_its_ball(ann):
    ann.pose_joint("Ann", "l_upleg", {"flexion": 14})
    ann.pose_joint("Ann", "l_lowleg", {"flexion": 28})
    ann.pose_foot("Ann", "l", 0.0)
    flat = at(*state(ann), "l_talocrural", "l_ball")
    out = ann.pose_foot("Ann", "l", 40.0)
    up = at(*state(ann), "l_talocrural", "l_ball")
    assert out["roll"] == pytest.approx(40, abs=0.5)
    assert np.linalg.norm(up[1] - flat[1]) < 0.002 and up[0, 2] > flat[0, 2] + 0.03
    ann.pose_foot("Ann", "l", 0.0)
    assert np.abs(at(*state(ann), "l_talocrural", "l_ball") - flat).max() < 0.003


def test_a_dragged_arm_goes_straight_and_switching_moves_nothing(ann):
    ann.pose_joint("Ann", "l_uparm", {"flexion": 5}, frame=0)
    ann.pose_joint("Ann", "l_uparm", {"flexion": 110}, frame=24)
    ann.pose_joint("Ann", "c_spine1", {"flexion": 20}, frame=24)
    frames = range(0, 25, 3)
    turned = [at(*state(ann, f), "l_wrist")[0] for f in frames]
    ann.limb_travel("Ann", "l_arm", "drag", frame=0)
    dragged = [at(*state(ann, f), "l_wrist")[0] for f in frames]
    assert np.linalg.norm(dragged[0] - turned[0]) < 1e-4 and np.linalg.norm(dragged[-1] - turned[-1]) < 1e-4
    way = (dragged[-1] - dragged[0]) / np.linalg.norm(dragged[-1] - dragged[0])
    off = lambda pts: max(np.linalg.norm((p - pts[0]) - ((p - pts[0]) @ way) * way) for p in pts)  # noqa: E731
    assert off(dragged) < 0.001 < 0.02 < off(turned)
    mid = at(*state(ann, 12), "l_wrist", "l_lowarm")
    ann.limb_travel("Ann", "l_arm", "turn", frame=12)  # back in the middle: the frame it is done at stays
    assert np.abs(at(*state(ann, 12), "l_wrist", "l_lowarm") - mid).max() < 1e-4


def test_a_locked_angle_stays_when_the_hand_is_dragged(ann):
    ann.rig_setup("Ann", locks={"l_lowarm": ["flexion"]})
    lim, was = state(ann)
    ann.pose_drag("Ann", "l_wrist", [0.05, -0.2, 0.15], relative=True)
    now = state(ann)[1]
    k = lim._index["l_lowarm", "flexion"]
    assert now[k] == pytest.approx(was[k], abs=1e-6) and np.abs(now - was).max() > 5
    ann.rig_setup("Ann", locks={"l_lowarm": []})
    assert ann.scene.characters[0].rig == {}


def test_the_rigs_setup_is_checked_and_saved(ann, tmp_path):
    ann.rig_setup("Ann", groups={"Face": ["c_head", "c_jaw"]}, hidden=["Left hand"], look={"root": {"shape": "diamond", "colour": "#ff8800"}},
                  order={"c_head": "ZYX"}, limits="stop")  # fmt: skip
    ann.save_scene(str(tmp_path / "s.orrun"))
    e = Engine()
    e.load_scene(str(tmp_path / "s.orrun"))
    assert e.scene.characters[0].rig == ann.scene.characters[0].rig and e.scene.characters[0].limits == "stop"
    for bad in ({"groups": {"Body": ["root"]}}, {"locks": {"l_lowarm": ["nose"]}}, {"look": {"root": {"shape": "cow"}}}, {"order": {"root": "XXY"}}):
        with pytest.raises(CommandError):
            ann.rig_setup("Ann", **bad)
    ann.undo()
    assert ann.scene.characters[0].rig == {}


def test_the_simulated_bones_follow_every_control(ann):
    """The simulation reads the same matrices: a hand, a foot roll and a lean all move the bones it is driven by."""
    from orrunfx.character.core.flesh.pose import world_from_spec
    from orrunfx.solvers.character import load_character, worn_pose_at

    c = ann.scene.characters[0]
    ch = load_character(c)

    def world():
        return np.asarray(world_from_spec(ch, worn_pose_at(c, 0.0)))

    names = ch.skeleton.joints
    for do, joint in ((lambda: ann.pose_joint("Ann", "root", {"tilt": 25}), "l_uparm"), (lambda: ann.pose_foot("Ann", "l", 30), "l_talocrural"),
                      (lambda: ann.pose_hand("Ann", "l", "Fist"), "l_index3")):  # fmt: skip
        was = world()[names.index(joint)]
        do()
        assert np.abs(world()[names.index(joint)] - was).max() > 0.01, joint


def test_a_fist_is_tight_with_the_thumb_outside(ann):
    """Nothing left to hold: fingertips in the palm, fingers side by side, the thumb's pad across the index and middle fingers."""
    from orrunfx.character import fist as F

    ann.pose_hand("Ann", "l", "Fist")
    lim, q = state(ann)
    h = F.Hand(lim, "l")
    p = h.posed(q)[0][0]
    n, part = h.normals(p), h.part
    skin = lambda *which: F.Skin(p[np.isin(part, which)], n[np.isin(part, which)])  # noqa: E731
    palm = skin("palm")
    for f in C.FINGERS:
        off = palm.off(p[part == f"{f}3"])
        assert -0.012 < off.min() < 0.0, f"{f}: its tip presses the palm, {1000 * off.min():.1f} mm"
    for a, b in (("index2", "middle2"), ("middle2", "ring2"), ("ring2", "pinky2")):
        assert skin(b).off(p[part == a]).min() < 0.003, f"a gap between {a} and {b}"
    on = skin("index2", "middle2", "index3", "middle3")
    off = on.off(p[part == "thumb3"])
    assert -0.006 < off.min() < 0.001, "the thumb presses on the fingers and does not sink in"
    t = h.posed(q)[2][0]
    at = lambda j: t[lim.sk.index(f"l_{j}")]  # noqa: E731
    up = F._unit(sum(at(f"{f}1") for f in C.FINGERS))  # from the wrist to the knuckles
    out = F._unit(np.cross(at("index1") - at("pinky1"), up))  # the way the palm faces
    out = out if out @ (at("index2") - at("index1")) > 0 else -out
    assert np.median(off) > 0.002 and np.quantile(off, 0.9) > 0.007, "the thumb lies outside the fingers, not under them"
    # its nail looks out of the fist and up to the knuckles, and it got there without turning further than a thumb can
    tip = at("thumb_null") - at("thumb3")
    bend = q.copy()
    bend[h.index("thumb3", "flexion")] += 2.0
    pad = h.posed(bend)[2][0][lim.sk.index("l_thumb_null")] - at("thumb_null")
    nail = -F._unit(pad - F._unit(tip) * (pad @ F._unit(tip)))
    assert nail @ out > 0.3 and nail @ up > 0.3, (nail @ out, nail @ up)
    roll = [q[h.index(j, "opposition")] for j in ("thumb1", "thumb2")]
    assert -5.01 <= roll[0] <= 12.01 and -7.01 <= roll[1] <= 15.01
