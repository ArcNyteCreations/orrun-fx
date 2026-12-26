# SPDX-License-Identifier: GPL-3.0-or-later
"""Muscle paths that wrap over the joints they cross (rig/wrap.py)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.character.core.rig import build_plan
from orrunfx.character.core.rig.activation import Activation, Load
from orrunfx.character.core.rig.wrap import wrap_length, wrapped_lengths


def test_wrap_length_geometry():
    n = np.array([0.0, 0.0, 1.0])
    c = np.zeros(3)
    # clear of the cylinder: straight
    a, b = np.array([-2.0, 1.5, 0.0]), np.array([2.0, 1.5, 0.0])
    assert wrap_length(a, b, c, 1.0, n) == pytest.approx(4.0)
    # through the axis: two tangents of sqrt(3) and an arc of pi/3
    a, b = np.array([-2.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])
    assert wrap_length(a, b, c, 1.0, n) == pytest.approx(2 * np.sqrt(3) + np.pi / 3)
    # climbing along the axis: a helix, the hypotenuse of across and along
    b2 = b + np.array([0.0, 0.0, 0.5])
    assert wrap_length(a, b2, c, 1.0, n) == pytest.approx(np.hypot(2 * np.sqrt(3) + np.pi / 3, 0.5))
    # continuous at contact: just clear and just touching agree
    a, b = np.array([-2.0, 1.0 + 1e-7, 0.0]), np.array([2.0, 1.0 + 1e-7, 0.0])
    assert wrap_length(a, b, c, 1.0, n) == pytest.approx(4.0, abs=1e-6)


def test_biped_levers_are_left_as_drawn():
    """automuscle draws its elbow and knee levers (condyle vias): they never cut through"""
    act = Activation(build_plan("biped", skin=False).character)
    joints = ("@lowerarm.L", "@lowerarm.R", "@shin.L", "@shin.R")
    assert not any(n.startswith(("lowerarm_", "shin_")) and n.endswith(joints) for n in act.wraps.names)


@pytest.fixture(scope="module")
def human():
    from orrunfx.character.core.full_body import zanatomy_body

    return Activation(zanatomy_body())


def test_human_elbow_levers_keep_their_sign(human):
    """the atlas brachialis turned extensor past 60 degrees and the triceps lost its lever: wrapped,
    every elbow flexor flexes and every triceps head extends over the whole range"""
    lim = human.lim
    k = lim._index[("l_lowarm", "flexion")]
    Q = np.zeros((2 * 12, lim.D))
    a = np.linspace(lim.range_lo[k] + 2, lim.range_hi[k] - 2, 12)
    Q[0::2, k], Q[1::2, k] = a + 1, a - 1
    L = wrapped_lengths(lim, human.paths, human.wraps, Q)
    arm = -(L[0::2] - L[1::2]) / np.radians(2)
    names = human.names
    flexors = (
        "brachialis__s1.L",
        "brachialis__s2.L",
        "long_head_of_biceps_brachii.L",
        "short_head_of_biceps_brachii.L",
    )
    for n in flexors:
        assert arm[:, names.index(n)].min() > 0.002, n
    for n in ("medial_head_of_triceps_brachii.L", "long_head_of_triceps_brachii.L"):
        assert arm[:, names.index(n)].max() < -0.002, n


def test_human_curl(human):
    """10 kg curl, arm hanging: the elbow flexors hold it (unwrapped, the human missed 18 %)"""
    lim = human.lim
    s = np.linspace(0.0, 1.0, 12)
    Q = np.zeros((12, lim.D))
    Q[:, lim._index[("l_uparm", "abduction")]] = -42.0  # the A pose's arm let down
    Q[:, lim._index[("l_lowarm", "flexion")]] = (0.5 - 0.5 * np.cos(np.pi * s)) * 90
    fr = human.solve(Q, fps=6.0, loads=[Load("l_wrist", mass=10.0)])  # a two second curl
    k = lim._index[("l_lowarm", "flexion")]
    assert abs(fr.produced[-1, k] - fr.torque[-1, k]) <= 0.05 * abs(fr.torque[-1, k])
    assert max(fr.of("brachialis__s1.L").max(), fr.of("brachialis__s2.L").max()) >= 0.3
    assert fr.of("short_head_of_biceps_brachii.L").max() >= 0.5
