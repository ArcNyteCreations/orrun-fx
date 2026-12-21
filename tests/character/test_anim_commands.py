# SPDX-License-Identifier: GPL-3.0-or-later
"""anim_* and skel_* commands (docs/plans/rig-foundation.md D8/D10): one store over characters, nodes and the scene;
handles survive the old char_rig_* commands; undo; skeleton schema of a real package; G6 BVH round trip."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("pxr")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402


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


def test_character_keys_are_frame_channels_in_one_store(engine):
    fps = engine.scene.settings.fps
    got = engine.anim_channels("hero")
    paths = {c["path"]: c for c in got["channels"]}
    assert "hero/upperarm.L.rx" in paths and paths["hero/upperarm.L.rx"]["first"] == pytest.approx(0.5 * fps)
    ev = engine.anim_evaluate(0.75 * fps, owner="hero", velocity=True)
    assert set(ev["values"]) == set(paths) and set(ev["velocity"]) == set(paths)


def test_handles_set_by_anim_survive_old_commands_and_undo(engine):
    fps = engine.scene.settings.fps
    engine.set_param("hero", "blend", "curves")
    p = "hero/upperarm.L.rx"
    f = engine.scene.find("hero").channels["upperarm.L.rx"][0][0]
    out = engine.anim_set_key(p, f, engine.anim_evaluate(f, paths=[p])["values"][p], interpolation="bezier",
                              handle_right=[4.0, 2.0], handle_type="free")  # fmt: skip
    assert out["dirty"][0] is None and out["dirty"][1] is not None  # first key: from the start
    # an old command edits the second key: the first key's handle stays
    engine.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 70.0}})
    k0 = engine.scene.find("hero").channels["upperarm.L.rx"][0]
    assert isinstance(k0, dict) and k0["hr"] == [4.0, 2.0]
    engine.undo()
    engine.undo()
    assert not isinstance(engine.scene.find("hero").channels["upperarm.L.rx"][0], dict)
    del fps


def test_extrapolation_on_character_channels_only(engine):
    out = engine.anim_set_channel("hero/upperarm.L.rx", extrapolation="cycle")
    assert out["extrapolation"] == "cycle" and out["dirty"] == [None, None]
    with pytest.raises(CommandError, match="no keys yet"):
        engine.anim_set_channel("hero/nope.rx", extrapolation="linear")
    with pytest.raises(CommandError):
        engine.anim_set_channel("hero/upperarm.L.rx", extrapolation="wobble")


def test_scene_channels_and_delete(engine):
    out = engine.anim_set_key("camera1/focus", 0, 2.0, interpolation="sine", easing="in_out")
    engine.anim_set_key("camera1/focus", 24, 4.0)
    assert engine.anim_evaluate(12, paths=["camera1/focus"])["values"]["camera1/focus"] == pytest.approx(3.0)
    out = engine.anim_delete_key("camera1/focus", 24)
    assert out["dirty"] == [0.0, None]
    with pytest.raises(CommandError, match="no key at frame"):
        engine.anim_delete_key("camera1/focus", 7)


def test_skel_info_and_export_of_a_character(engine, tmp_path):
    info = engine.skel_info("hero")
    names = [j["name"] for j in info["joints"]]
    assert "upperarm.L" in names and any(j["side"] == "L" for j in info["joints"])
    assert any(j["dofs"] for j in info["joints"]) and info["attachments"].get("muscle", 0) > 0
    out = engine.skel_export("hero", str(tmp_path / "hero_skel.json"))
    d = json.loads((tmp_path / "hero_skel.json").read_text())
    assert len(d["joints"]) == out["joints"] and d["attachments"]


def test_g6_clip_to_bvh_and_back_gives_the_same_pose():
    """G6 second method: a clip written as BVH (splatchar's writer) and read back through the schema adapter poses
    the same world matrices."""
    from splatchar.rig.bvh import read_bvh, write_bvh

    from orrunfx import skeleton as S

    text = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 1
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 0.1 0 -0.1
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 0 -0.4
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -0.1 0 -0.1
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 0 -0.4
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0416667
0 0 1 10 20 30 5 -15 25 -5 10 40
0.1 0 1 -10 0 45 35 0 -20 10 20 0
"""
    from orrunfx import anim
    from orrunfx.skeleton import rotation as R

    for clip in (read_bvh(text), read_bvh(write_bvh(read_bvh(text)))):
        sk = S.from_bvh(clip)
        assert [j.side for j in sk.joints] == ["C", "L", "L", "R", "R"]  # End Sites are joints too
        Rw, tw = _bvh_world(clip, R)
        # the clip as channels in one store: each joint's local turn as XYZ Euler keys, the root's travel
        chans = {}
        for j, (cols, names) in enumerate(zip(clip._columns(), clip.channels, strict=True)):
            if not names:
                continue
            Rl = np.broadcast_to(np.eye(3), (len(clip.frames), 3, 3)).copy()
            for k, nm in enumerate(names):
                ax = "xyz".index(nm[0].lower())
                if nm.lower().endswith("rotation"):
                    Rl = Rl @ R.rodrigues(np.eye(3)[ax], np.radians(clip.frames[:, cols][:, k]))
                else:
                    for f in range(len(clip.frames)):
                        chans.setdefault(f"clip/{clip.names[j]}.t{'xyz'[ax]}", []).append(
                            [f, float(clip.frames[f, cols][k]), "linear"])
            E = R.euler_of_matrix(Rl)
            for c in range(3):
                chans[f"clip/{clip.names[j]}.r{'xyz'[c]}"] = [[f, float(E[f, c]), "linear"] for f in range(len(E))]
        store = {"channels": chans, "layers": []}
        for f in range(len(clip.frames)):
            W = anim.owner_pose(store, "clip", float(f), sk, velocity=False).world
            assert np.allclose(W[:, :3, 3], tw[f], atol=1e-9) and np.allclose(W[:, :3, :3], Rw[f], atol=1e-9)


def _bvh_world(clip, R):
    """``Clip.world()`` with right-handed axis turns. splatchar's ``_axis_rotation`` turns Y the other way (its
    Y matrix is the transpose of the standard one), so the reference is rebuilt here with standard turns."""
    F = len(clip.frames)
    Rw = np.empty((F, len(clip.names), 3, 3))
    tw = np.empty((F, len(clip.names), 3))
    for j, (cols, ch) in enumerate(zip(clip._columns(), clip.channels, strict=True)):
        Rl = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        tl = np.broadcast_to(clip.offsets[j], (F, 3)).copy()
        for k, nm in enumerate(ch):
            ax = "xyz".index(nm[0].lower())
            if nm.lower().endswith("position"):
                tl[:, ax] += clip.frames[:, cols][:, k]
            else:
                Rl = Rl @ R.rodrigues(np.eye(3)[ax], np.radians(clip.frames[:, cols][:, k]))
        p = clip.parents[j]
        if p < 0:
            Rw[:, j], tw[:, j] = Rl, tl
        else:
            Rw[:, j] = Rw[:, p] @ Rl
            tw[:, j] = tw[:, p] + np.einsum("fab,fb->fa", Rw[:, p], tl)
    return Rw, tw
