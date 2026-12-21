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


# -- review regressions ---------------------------------------------------------------------------------------------
def test_one_euler_angle_keyed_under_whole_pose_blend_moves_only_that_angle(engine):
    """limits blend: keying hero/upperarm.L.rx at a time no pose key has keeps every other joint (and the other two
    angles) where they played, as char_rig_key would."""
    from orrunfx.solvers.character import pose_at

    c = engine.scene.find("hero")
    assert c.blend == "limits"
    sf = engine.scene.settings.fps
    t = 0.75
    before = {j: np.asarray(v, float) for j, v in pose_at(c, t).items()}
    engine.anim_set_key("hero/upperarm.L.rx", t * sf, float(before["upperarm.L"][0]) + 10.0)
    after = pose_at(engine.scene.find("hero"), t)
    for j, v in before.items():
        want = v + (np.array([10.0, 0, 0]) if j == "upperarm.L" else 0.0)
        assert np.allclose(after[j], want, atol=1e-6), j
    engine.undo()
    assert np.allclose(pose_at(engine.scene.find("hero"), t)["upperarm.L"], before["upperarm.L"])


def test_character_frames_are_scene_frames_whatever_its_fps(engine):
    c = engine.scene.find("hero")
    c.fps = 24.0
    engine.scene.settings.fps = 30.0
    ch = {x["path"]: x for x in engine.anim_channels("hero")["channels"]}["hero/upperarm.L.rx"]
    assert ch["first"] == pytest.approx(15.0)  # 0.5 s at 30 fps
    out = engine.anim_set_key("hero/upperarm.L.rx", 30.0, 12.0, interpolation="linear")
    assert any(abs(k[0] - 30.0) < 1e-9 for k in out["keys"])
    assert any(abs(k.time - 1.0) < 1e-9 for k in engine.scene.find("hero").keys)
    engine.anim_delete_key("hero/upperarm.L.rx", 15.0)


def test_view_edits_take_a_new_interpolation_but_keep_extrapolation_and_other_channels(engine):
    from orrunfx.anim import character as AC

    engine.anim_set_key("hero/muscle:biceps_brachii.L", 12.0, 0.4, interpolation="smooth")
    engine.anim_set_channel("hero/muscle:biceps_brachii.L", extrapolation="cycle")
    engine.anim_set_key("hero/upperarm.L.tx", 12.0, 0.01)
    c = engine.scene.find("hero")
    c.muscles = {m: [[k[0], k[1], "constant"] for k in ks] for m, ks in c.muscles.items()}
    ch = c.channels["muscle:biceps_brachii.L"]
    assert isinstance(ch, dict) and ch["extrapolation"] == "cycle"
    assert all(k[2] == "constant" for k in ch["keys"])
    engine.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 70.0}})
    c = engine.scene.find("hero")
    assert "upperarm.L.tx" in c.channels and c.channels["muscle:biceps_brachii.L"]["extrapolation"] == "cycle"
    assert not AC.view_path("upperarm.L.tx") and AC.view_path("root.yaw") and AC.view_path("muscle:x")


def test_character_channels_take_numbers_only(engine):
    with pytest.raises(CommandError, match="one number"):
        engine.anim_set_key("hero/upperarm.L.rx", 10.0, [1.0, 2.0, 3.0])
    with pytest.raises(CommandError, match="between 0 and 1"):
        engine.anim_set_key("hero/muscle:biceps_brachii.L", 10.0, 1.5)


def test_a_rest_key_survives_save_and_load(engine, tmp_path):
    from orrunfx.scene.scene import PoseKey
    from orrunfx.solvers.character import pose_at

    c = engine.scene.find("hero")
    c.keys = sorted([*c.keys, PoseKey(2.0, {}, None)], key=lambda k: k.time)
    p = tmp_path / "rest.orrun"
    engine.save_scene(str(p))
    e2 = Engine()
    e2.load_scene(str(p))
    c2 = e2.scene.find("hero")
    assert [k.time for k in c2.keys] == [k.time for k in c.keys]
    for t in (0.75, 1.5, 2.0):
        a, b = pose_at(c, t), pose_at(c2, t)
        assert set(a) == set(b) and all(np.allclose(a[j], b[j]) for j in a)


def test_rekeying_from_old_commands_keeps_a_bezier_or_eased_key():
    from orrunfx.core.nodegraph import Graph
    from orrunfx.core import animation as A

    keys = A.set_key([], 0.0, 0.0, "linear")
    keys = A.set_key(keys, 10.0, 1.0, "bezier", hl=[-2.0, 0.0], ht="free")
    keys = A.set_key(keys, 10.0, 2.0)  # the old default "smooth": the key keeps its curve
    assert keys[1]["i"] == "bezier" and keys[1]["v"] == 2.0
    assert A.set_key(keys, 10.0, 2.0, "linear")[1]["i"] == "linear"  # a real choice is taken
    # keys read back from JSON are plain dicts: the old commands read them through the key helpers
    g = Graph()
    g.add_node("rigid_box", "b")
    g.set_keyframe("b", "position.z", 0.0, 0.0)
    g.nodes["b"]["anim"]["position.z"] = json.loads(json.dumps(keys))  # as a load or undo snapshot gives them
    assert len(g.delete_keyframe("b", "position.z", 10.0)) == 1


def test_skel_info_lists_the_channels_the_anim_commands_take(engine):
    info = engine.skel_info("hero")
    chans = set(info["channels"])
    assert {"hero/upperarm.L.rx", "hero/root.yaw"} <= chans
    assert any(p.startswith("hero/muscle:") for p in chans)
    got = {c["path"] for c in engine.anim_channels("hero")["channels"]}
    assert got <= chans
