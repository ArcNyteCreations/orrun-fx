# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A8 part 2: a BVH file onto a character as keys (char_rig_import_bvh), the limb mapping
(char_rig_bvh_limbs), and the keys' root track (scene format 5) as the solver, undo and files see it. The clip is our
own walking rig's (tests/data/motion/biped_walk.bvh: a biped walking and turning 30 degrees a second, Z up, metres)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("pxr")

from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import place_points, root_at, root_matrix

DATA = Path(__file__).parent.parent / "data"
WALK = str(DATA / "motion" / "biped_walk.bvh")


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    from splatchar.package import publish
    from splatchar.rig import build_plan

    out = {}
    for plan in ("biped", "quadruped"):
        out[plan] = str(publish(build_plan(plan).character, str(tmp_path_factory.mktemp(plan)), note=plan).path)
    return out


def engine(package, **kw):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=package, tier="far", **kw)
    return e


def test_limbs_and_automatic_mapping(packages):
    e = engine(packages["quadruped"])
    info = e.char_rig_bvh_limbs("hero", WALK)
    assert {s["key"] for s in info["source"]} == {"leg.L.0", "leg.R.0", "arm.L.0", "arm.R.0"}
    assert {t["key"] for t in info["target"]} == {"leg.L.0", "leg.R.0", "leg.L.1", "leg.R.1"}
    # the dog's front legs follow the human legs a quarter step later (a four-legged walk)
    assert info["mapping"]["leg.L.1"] == ["leg.L.0", 0.25] and info["mapping"]["leg.R.0"] == ["leg.R.0", 0.0]
    assert info["up"] == "z" and info["unit"] == 1.0 and info["frames"] == 40
    with pytest.raises(CommandError):
        e.char_rig_bvh_limbs("hero", str(DATA / "motion" / "missing.bvh"))


def test_import_keys_every_frame_inside_the_limits_with_feet_planted(packages):
    """Biped to biped: one key per scene frame from the start, every pose allowed, feet kept within the A8 slide
    gate, the walk travelling and turning through the keys' root track; one undo step."""
    e = engine(packages["biped"])
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 30.0}})  # outside the clip: kept
    fps = e.scene.settings.fps
    r = e.char_rig_import_bvh("hero", WALK, start=0.5)
    assert r["imported"] == round(39 / 30 * fps) + 1 and r["limit_violations"] == 0
    assert max(r["foot_slide_mm"].values()) < 8.0, r["foot_slide_mm"]
    keys = e.get_object("hero")["keys"]
    assert keys[0]["time"] == 0.0 and keys[0]["root"] is None and len(keys) == r["imported"] + 1
    assert all(k["root"] is not None for k in keys[1:])
    c = e.scene.find("hero")
    first, last = root_at(c, 0.5), root_at(c, r["end"])
    # place: the clip starts where the character stands, facing its way
    assert np.allclose(first[:2], 0.0, atol=1e-6) and abs(first[3]) < 1e-9
    assert np.hypot(last[0], last[1]) > 0.5 and abs(last[3]) > 15.0  # walked and turned (30 deg/s for 1.3 s)
    assert root_at(c, 0.2) == first and root_at(c, 99.0) == last  # held before and after
    e.undo()
    assert len(e.get_object("hero")["keys"]) == 1


def test_mapping_edit_and_keys_every_n_frames(packages):
    """A limb mapped to nothing stays as the rig leaves it; every=3 keys every third frame (and the last)."""
    e = engine(packages["quadruped"])
    mapping = {"leg.L.0": ["leg.L.0", 0.0], "leg.R.0": ["leg.R.0", 0.0], "leg.L.1": ["leg.L.0", 0.5],
               "leg.R.1": ["leg.R.0", 0.5]}  # fmt: skip
    r = e.char_rig_import_bvh("hero", WALK, mapping=mapping, every=3)
    assert r["mapping"]["leg.L.1"] == ["leg.L.0", 0.5] and r["limit_violations"] == 0
    times = [k["time"] for k in e.get_object("hero")["keys"]]
    fps = e.scene.settings.fps
    frames = [round(t * fps) for t in times]
    assert frames[:3] == [0, 3, 6] and frames[-1] == round(39 / 30 * fps)
    with pytest.raises(CommandError):  # keys there already
        e.char_rig_import_bvh("hero", WALK, replace=False)
    for bad in ({"leg.L.0": ["arm.L.0", 0.0]}, {"leg.L.9": ["leg.L.0", 0.0]}, {"leg.L.0": ["leg.L.0", 1.5]},
                {"leg.L.0": None}):  # an arm cannot drive a leg; no such limb; phase past a step; no leg at all
        with pytest.raises(CommandError):
            e.char_rig_import_bvh("hero", WALK, mapping=bad)


def test_the_solver_moves_the_body_along_the_root_track(packages):
    e = engine(packages["biped"], position=(1.0, 2.0, 0.0))
    r = e.char_rig_import_bvh("hero", WALK)
    e.build()
    a = e.sim.solvers["character"].joints("hero")[:, :3, 3].mean(0)
    n = round(r["end"] * e.scene.settings.fps)
    e.step(n)
    b = e.sim.solvers["character"].joints("hero")[:, :3, 3].mean(0)
    want = root_at(e.scene.find("hero"), r["end"])
    assert np.linalg.norm((b - a)[:2] - np.asarray(want[:2])) < 0.25  # the skeleton went where the track says
    assert np.linalg.norm((b - a)[:2]) > 0.5


def test_root_matrix_and_place_points():
    m = root_matrix((1.0, 2.0, 3.0, 90.0))
    assert np.allclose(m[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) and np.allclose(m[:3, 3], [1, 2, 3])
    pts = np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 1.0]], np.float32)
    out = place_points(pts, (5.0, 0.0, 0.0), (0.0, 0.0, 0.0, 90.0))
    assert out.dtype == np.float32 and np.allclose(out, [[5.0, 0.0, 0.0], [5.0, 1.0, 1.0]])
    assert place_points(pts, (0, 0, 0), None) is pts


def test_root_keys_save_load_and_format_4_files(packages, tmp_path):
    e = engine(packages["biped"])
    e.char_rig_import_bvh("hero", WALK, every=6)
    p = tmp_path / "walk.orrun"
    e.save_scene(str(p))
    d = json.loads(p.read_text())
    # format 20 saves frame channels (the seconds keys are their view): the root is four channels
    chans = d["characters"][0]["channels"]
    assert d["format"]["version"] >= 20 and {"root.x", "root.y", "root.z", "root.yaw"} <= set(chans)
    e2 = Engine()
    e2.load_scene(str(p))
    a, b = e.scene.find("hero"), e2.scene.find("hero")
    for t in (0.0, 0.33, 1.0):
        assert np.allclose(root_at(a, t), root_at(b, t))
    old = Engine()
    out = old.load_scene(str(DATA / "scenes" / "format4-character-channel-keys.orrun"))
    assert out["upgraded"] and root_at(old.scene.find("hero"), 0.5) is None
    with pytest.raises(CommandError):  # a root is [x, y, z, yaw]
        e.set_param("hero", "keys", [{"time": 0.0, "pose": {}, "root": [1.0, 2.0]}])


def test_pose_edits_keep_the_walk_root_track(packages):
    """Keying, copying, mirroring and a limb's own key moves change poses only: the root track stays as imported."""
    e = engine(packages["biped"])
    r = e.char_rig_import_bvh("hero", WALK, every=6)
    c = e.scene.find("hero")
    times = np.linspace(0.0, r["end"], 23)
    before = [root_at(c, float(t)) for t in times]
    keys = [k["time"] for k in e.get_object("hero")["keys"]]
    e.char_rig_key("hero", keys[-1], {"upperarm.L": {"flex": 50.0}})  # replaces the last key
    e.char_rig_key("hero", (keys[1] + keys[2]) / 2, {"upperarm.L": {"flex": 20.0}})  # a new key between
    e.char_rig_copy_key("hero", keys[0], keys[3] + 0.01, mirror=True)
    e.char_rig_move_keys("hero", [keys[2]], 0.05, joints=["upperarm.L"])
    c = e.scene.find("hero")
    after = [root_at(c, float(t)) for t in times]
    assert np.allclose(before, after, atol=1e-5)


def test_older_euler_shots_are_not_changed_behind_the_animator(packages):
    e = engine(packages["biped"])
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 30.0}})
    e.set_param("hero", "blend", "euler")
    with pytest.raises(CommandError):  # other keys would blend differently
        e.char_rig_import_bvh("hero", WALK, start=1.0)
    e.char_rig_import_bvh("hero", WALK, start=0.0)  # the clip replaces every key: nothing else changes
    assert e.scene.find("hero").blend == "limits"
