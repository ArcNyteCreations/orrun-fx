# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A6: control rig engine commands on a scene character (keys, pose, IK)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pxr")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


def test_key_a_solved_pose_and_read_it_back(package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "arm", package=package)
    assert e.get_object("arm")["keys"] == []
    from orrunfx.character.core.package import read_character
    from orrunfx.character.core.rig.limits import JointLimits

    lim = JointLimits(read_character(package))
    q = np.zeros(lim.D)
    q[lim._index[("upperarm.L", "flex")]] = 40.0
    q[lim._index[("lowerarm.L", "flex")]] = 70.0
    pose = lim.as_pose(q)
    out = e.char_rig_key("arm", 0.5, pose)
    assert out["keys"] == 1
    back = e.char_rig_pose("arm", 0.5)
    assert back["keyed"]
    got, want = lim.vector(back["pose"]), lim.vector(pose)
    assert np.abs(got - want).max() < 1e-2
    # before the first key the character holds it, exactly as it plays (A7: the Pose tool shows what plays)
    early = e.char_rig_pose("arm", 0.2)
    assert not early["keyed"] and np.abs(lim.vector(early["pose"]) - want).max() < 1e-2
    e.undo()
    assert e.get_object("arm")["keys"] == []


def test_rig_commands_refuse_a_non_character(package):
    e = Engine()
    e.new_scene()
    with pytest.raises(CommandError):
        e.char_rig_pose("nothing_here", 0.0)
