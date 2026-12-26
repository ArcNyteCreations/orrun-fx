# SPDX-License-Identifier: GPL-3.0-or-later
"""The collarbone rises with the arm: only then, only for a skeleton that asks for it, and the same everywhere."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from orrunfx.character.core.full_body import zanatomy_body
from orrunfx.character.core.muscles import pose_world
from orrunfx.character.core.rig import collar
from orrunfx.character.core.rig import control as C
from orrunfx.character.core.rig.limits import JointLimits


@pytest.fixture(scope="module")
def pair():
    """One body without and with rising collarbones."""
    plain = zanatomy_body(ligaments=False)
    rising = copy.copy(plain)
    rising.skeleton = copy.copy(plain.skeleton)
    rising.skeleton.collar = collar.SHARE
    return plain, rising


def _turn(A, B):
    return np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))


def test_arms_down_stay_exactly_as_they_were(pair):
    plain, rising = pair
    for pose in ({}, {"l_uparm": {"abduction": -20}}, {"l_lowarm": {"flexion": 80}}, {"l_clavicle": {"elevation": 10}}):
        assert np.array_equal(pose_world(plain, pose), pose_world(rising, pose))


SIDE = {"l_uparm": {"abduction": 90}}


@pytest.mark.parametrize("pose", [SIDE, {"l_uparm": {"flexion": 90}, "l_lowarm": {"flexion": 40}}])
def test_raised_arm_lifts_its_collarbone_and_keeps_its_turn(pair, pose):
    plain, rising = pair
    a, b = (pose_world(ch, pose) for ch in pair)
    at = plain.skeleton.index
    assert 5 < _turn(a[at("l_clavicle")], b[at("l_clavicle")]) < 14
    lift = b[at("l_uparm"), :3, 3] - a[at("l_uparm"), :3, 3]
    assert 0.01 < lift[2] < 0.05
    for j in ("l_uparm", "l_lowarm", "l_wrist"):  # the arm looks as posed, only moved along with the shoulder
        assert np.allclose(a[at(j), :3, :3], b[at(j), :3, :3], atol=1e-5)
        assert np.allclose(b[at(j), :3, 3] - a[at(j), :3, 3], lift, atol=1e-6)
    assert np.array_equal(a[at("r_clavicle")], b[at("r_clavicle")])


def test_sets_in_smoothly():
    d = np.linspace(-30, 150, 1801)
    up = collar.lift(d, collar.SHARE)
    assert np.all(up[d <= 0] == 0) and np.all(np.diff(up) >= 0)
    assert np.abs(np.diff(up, 2)).max() < 1e-3  # no kink
    assert collar.lift(106.0, collar.SHARE) == pytest.approx(14, abs=0.1)


def test_reach_sees_the_risen_shoulder_and_limits_do_not(pair):
    plain, rising = (JointLimits(ch) for ch in pair)
    k = plain._index[("l_uparm", "abduction")]
    q = np.zeros((1, plain.D))
    q[0, k] = 90
    R, t = rising.world(q)
    assert np.allclose(t[0], pose_world(pair[1], {"l_uparm": {"abduction": 90}})[:, :3, 3], atol=1e-9)
    clav = plain.sk.index("l_clavicle")  # asked for alone, it still follows its arm
    assert np.allclose(rising.world(q, [clav])[0][0, clav], R[0, clav])
    assert np.array_equal(plain.values(q), rising.values(q))


def test_pinned_hand_stays_put(pair):
    lim = JointLimits(pair[1])
    q = np.zeros(lim.D)
    q[lim._index[("l_uparm", "abduction")]], q[lim._index[("l_lowarm", "flexion")]] = 70, 40
    q = np.asarray(lim.project(q)).reshape(-1)
    hand = lim.sk.index("l_wrist")
    goal = lim.world(q[None])[1][0, hand]
    r = C.solve_controls(lim, C.two_bone("l_wrist", goal))
    assert r.allowed and r.error[0] < 0.001
    shown = pose_world(pair[1], lim.as_pose(r.q))  # as the app draws it
    assert np.linalg.norm(shown[hand, :3, 3] - goal) < 0.0015


def test_switch_turns_it_off(pair, monkeypatch):
    monkeypatch.setattr(collar, "ON", False)
    pose = {"l_uparm": {"abduction": 90}}
    assert np.array_equal(pose_world(pair[0], pose), pose_world(pair[1], pose))


def test_many_frames_reach_as_well_as_before(pair):
    """The batched solver's slopes leave the collarbone's own rise out: it must still arrive."""
    errs = []
    for ch in pair:
        lim = JointLimits(ch)
        Q = np.zeros((12, lim.D))
        r = np.random.default_rng(2)
        for d, lo, hi in (("abduction", 20, 100), ("flexion", 0, 60)):
            Q[:, lim._index[("l_uparm", d)]] = r.uniform(lo, hi, 12)
        Q[:, lim._index[("l_lowarm", "flexion")]] = r.uniform(5, 80, 12)
        Q = np.asarray(lim.project(Q))
        hand = lim.sk.index("l_wrist")
        got, err = C.solve_frames(lim, C.two_bone("l_wrist", np.zeros(3)), lim.world(Q)[1][:, hand][:, None])
        assert np.all(lim.allowed(got))
        errs.append(err[:, 0].max())
    assert errs[1] < max(0.002, 1.5 * errs[0]), errs


def test_a_package_remembers_it(pair, tmp_path):
    from orrunfx.character.core.package import publish, read_character

    for ch, share in zip(pair, (0.0, collar.SHARE), strict=True):
        where = publish(ch, tmp_path / f"c{share}").path
        back = read_character(where)
        assert back.skeleton.collar == pytest.approx(share)
