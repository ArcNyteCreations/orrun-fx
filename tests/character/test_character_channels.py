# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A7 part 4: per-joint keys (scene format 4, blend "channels": a limb retimed on its own) and
muscle channels (hand-keyed activations, and the motion's effort from A3) as they play."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("pxr")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.solvers.character import activation_at, pose_at  # noqa: E402

ARM = ["lowerarm.L", "upperarm.L"]  # sorted
SCENES = Path(__file__).parent.parent / "data" / "scenes"


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from splatchar.package import publish
    from splatchar.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


@pytest.fixture
def engine(package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=package, tier="far")
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 40.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 80.0}, "lowerarm.L": {"flex": 60.0}})
    return e


def named(e):
    return [(k["time"], sorted(j for j in k["pose"] if j in ARM)) for k in e.get_object("hero")["keys"]]


def test_per_joint_keys_play_whole_poses_exactly_as_before(engine):
    """Turning whole-pose keys into per-joint keys (every key naming every joint) keeps playback to the last bit,
    keyed frames and in-betweens alike (projection inside the limits included)."""
    e = engine
    from orrunfx.solvers.character import rig_limits

    lim = rig_limits(e.get_object("hero")["package"])
    rng = np.random.default_rng(3)
    for t in (1.5, 1.9, 2.3):
        e.char_rig_key("hero", t, lim.as_pose(lim.project(rng.normal(0.0, 40.0, (1, lim.D))).reshape(-1)))
    import copy

    old = copy.deepcopy(e.scene.find("hero"))
    assert old.blend == "limits"
    e.char_rig_move_keys("hero", [0.5], 0.0, joints=["lowerarm.L"])  # an edit that changes nothing converts
    c = e.scene.find("hero")
    assert c.blend == "channels" and all(len(k.pose) == len(lim._orrun_dof_names) for k in c.keys)
    for t in np.linspace(0.0, 2.6, 27):
        a, b = pose_at(c, float(t), lim), pose_at(old, float(t), lim)
        for j in set(a) | set(b):  # a joint listed at rest on one side only is the same pose
            assert np.allclose(a.get(j, np.zeros(3)), b.get(j, np.zeros(3)), atol=1e-9), (t, j)


def test_a_limb_is_retimed_on_its_own_in_one_undo_step(engine):
    e = engine
    before = e.char_rig_pose("hero", 1.0)["euler"]
    e.char_rig_move_keys("hero", [1.0], 0.5, joints=["lowerarm.L"])  # the forearm trails the upper arm
    assert e.scene.find("hero").blend == "channels"
    assert named(e) == [(0.5, ARM), (1.0, ["upperarm.L"]), (1.5, ["lowerarm.L"])]
    after = e.char_rig_pose("hero", 1.0)["euler"]
    assert np.allclose(after["upperarm.L"], before["upperarm.L"], atol=1e-6)  # the upper arm is where it was
    assert not np.allclose(after["lowerarm.L"], before["lowerarm.L"], atol=1e-3)  # the forearm not there yet
    late = e.char_rig_pose("hero", 1.5)["euler"]
    assert np.allclose(late["lowerarm.L"], before["lowerarm.L"], atol=1e-5)  # it lands half a second later
    e.undo()
    assert named(e) == [(0.5, ["upperarm.L"]), (1.0, ARM)] and e.scene.find("hero").blend == "limits"  # one step
    e.char_rig_move_keys("hero", [1.0], 0.0, joints=["lowerarm.L"])  # per-joint keys from here on
    assert named(e) == [(0.5, ARM), (1.0, ARM)]
    # copy a limb's part onto an existing key: only those joints change there
    up = e.char_rig_pose("hero", 0.5)["euler"]["upperarm.L"]
    e.char_rig_copy_key("hero", 1.0, 0.5, joints=["lowerarm.L"])
    assert np.allclose(e.char_rig_pose("hero", 0.5)["euler"]["lowerarm.L"], before["lowerarm.L"], atol=1e-5)
    assert np.allclose(e.char_rig_pose("hero", 0.5)["euler"]["upperarm.L"], up, atol=1e-6)
    e.undo()
    # delete a limb's part; stretch a limb's keys around a pivot, rounded to frames
    e.char_rig_delete_key("hero", 0.5, joints=["lowerarm.L"])
    assert named(e) == [(0.5, ["upperarm.L"]), (1.0, ARM)]
    e.undo()
    e.char_rig_scale_keys("hero", [0.5, 1.0], 2.0, pivot=0.5, fps=24.0, joints=["lowerarm.L"])
    assert named(e) == [(0.5, ARM), (1.0, ["upperarm.L"]), (1.5, ["lowerarm.L"])]
    e.undo()
    e.char_rig_delete_keys("hero", [0.5, 1.0], joints=ARM)
    assert e.get_object("hero")["keys"] == [] or all(not set(k["pose"]) & set(ARM) for k in e.get_object("hero")["keys"])


def test_per_joint_edits_refuse_euler_blending_and_bad_times(engine):
    e = engine
    e.set_param("hero", "blend", "euler")
    with pytest.raises(CommandError, match="Euler"):
        e.char_rig_move_key("hero", 1.0, 1.5, joints=["lowerarm.L"])
    e.set_param("hero", "blend", "limits")
    with pytest.raises(CommandError):
        e.char_rig_move_keys("hero", [0.7], 0.1, joints=["lowerarm.L"])  # no key there
    with pytest.raises(CommandError):
        e.char_rig_move_keys("hero", [1.0], -2.0, joints=["lowerarm.L"])  # before 0 s
    with pytest.raises(CommandError):
        e.char_rig_copy_key("hero", 1.0, 1.5, mirror=True, joints=["lowerarm.L"])


def test_format_3_scenes_keep_whole_pose_keys(tmp_path):
    """A format 3 file loads with blend "limits": a joint a key leaves out is at rest there, as it played."""
    e = Engine()
    out = e.load_scene(str(SCENES / "format3-character-whole-pose-keys.orrun"))
    assert out["upgraded"]
    c = e.scene.find("hero")
    assert c.blend == "limits" and c.muscles == {} and c.activation == "keys"
    # the forearm, named only by the second key: "limits" blends it from rest; "channels" would hold it
    import dataclasses

    w = pose_at(c, 0.5)["lowerarm.L"]
    assert np.allclose(w, 0.5 * np.array([60.0, 0.0, 0.0]))
    assert np.allclose(pose_at(dataclasses.replace(c, blend="channels"), 0.5)["lowerarm.L"], [60.0, 0.0, 0.0])
    p = tmp_path / "s.orrun"
    e.save_scene(str(p))
    import json

    d = json.loads(p.read_text())
    assert d["format"]["version"] >= 4 and d["characters"][0]["blend"] == "limits"


def test_muscle_channels_key_play_and_undo(engine):
    e = engine
    muscles = e.char_rig_muscles("hero", "lowerarm.L")["muscles"]
    flexor = next(m for m in muscles if "lowerarm_flex" in m)
    e.char_rig_muscle_key("hero", flexor, 0.5, 1.0)
    e.char_rig_muscle_key("hero", flexor, 1.0, 0.0)
    assert e.char_rig_muscles("hero")["keyed"][flexor] == [[0.5, 1.0, "smooth"], [1.0, 0.0, "smooth"]]
    c = e.scene.find("hero")
    assert activation_at(c, 0.5) == {flexor: 1.0} and activation_at(c, 0.75)[flexor] == pytest.approx(0.5)
    vals = e.char_rig_activation("hero", 0, 30)["values"][flexor]
    assert vals[12] == 1.0 and vals[24] == 0.0
    e.char_rig_muscle_delete_key("hero", flexor, 1.0)
    assert len(e.char_rig_muscles("hero")["keyed"][flexor]) == 1
    e.undo()
    assert len(e.char_rig_muscles("hero")["keyed"][flexor]) == 2
    e.char_rig_muscle_keys("hero", flexor, [])
    assert flexor not in e.char_rig_muscles("hero")["keyed"]
    for bad in ((flexor, 0.5, 1.5), ("no_such_muscle", 0.5, 0.5), (flexor, -1.0, 0.5)):
        with pytest.raises(CommandError):
            e.char_rig_muscle_key("hero", *bad)
    with pytest.raises(CommandError):
        e.set_param("hero", "activation", "magic")


def test_effort_from_motion_with_a_keyed_muscle_held(engine):
    """activation "motion": A3 works every muscle out of the keyed motion; a keyed muscle keeps its value."""
    e = engine
    e.set_param("hero", "activation", "motion")
    out = e.char_rig_activation("hero", 0, 36)
    assert out["activation"] == "motion" and out["values"]
    assert max(max(v) for v in out["values"].values()) > 0.05  # lifting the arm works some muscle
    flexor = next(m for m in e.char_rig_muscles("hero", "lowerarm.L")["muscles"] if "lowerarm_flex" in m)
    e.char_rig_muscle_key("hero", flexor, 0.0, 0.8, "constant")
    held = e.char_rig_activation("hero", 0, 36, muscles=[flexor])["values"][flexor]
    assert all(abs(v - 0.8) < 1e-6 for v in held)


def test_the_cook_poses_the_flesh_with_the_keyed_activation(engine):
    """The character solver hands each frame's activations to the flesh: a fully keyed flexor bulges the skin
    against the same motion with relaxed muscles."""
    e = engine
    e.set_param("hero", "tier", "crowd")
    relaxed = _skin(e)
    flexor = next(m for m in e.char_rig_muscles("hero", "lowerarm.L")["muscles"] if "lowerarm_flex_pos" in m)
    e.char_rig_muscle_key("hero", flexor, 0.0, 1.0, "constant")
    flexed = _skin(e)
    assert np.abs(flexed - relaxed).max() > 1e-4


def _skin(e):
    from orrunfx.core.simulation import Simulation

    e.scene.settings.device = "cpu"
    sim = Simulation(e.scene)
    sim.solvers["character"].advance_to(0.75)
    return sim.solvers["character"].skin_mesh("hero")[0].copy()


def test_mirrored_paste_of_a_limb_key_names_only_the_mirrored_limb(engine):
    e = engine
    e.char_rig_move_keys("hero", [1.0], 0.5, joints=["lowerarm.L"])  # per-joint keys; 1.5 holds the forearm only
    e.char_rig_copy_key("hero", 1.5, 2.0, mirror=True)
    k = next(k for k in e.get_object("hero")["keys"] if k["time"] == 2.0)
    assert set(k["pose"]) == {"lowerarm.R"}  # the legs and spine keep blending between their own keys


def test_motion_effort_is_never_worked_out_without_waiting(engine):
    """The UI thread asks with wait=False: until the effort is worked out it gets the keyed muscles only."""
    from orrunfx.solvers import character as CS
    from orrunfx.solvers.character import motion_activation

    CS._MOTION.clear()  # (an earlier test worked these keys out already)
    e = engine
    e.set_param("hero", "activation", "motion")
    c = e.scene.find("hero")
    assert motion_activation(c, 24.0, wait=False) is None and activation_at(c, 0.5, 24.0, wait=False) == {}
    motion_activation(c, 24.0)
    assert motion_activation(c, 24.0, wait=False) is not None and activation_at(c, 0.5, 24.0, wait=False)
