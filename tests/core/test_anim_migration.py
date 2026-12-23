# SPDX-License-Identifier: GPL-3.0-or-later
"""G1 / M4: scene format 21 moves character keys into frame channels and plays exactly as before.

Reference: ``tests/data/anim/golden_character_poses_format19.json``, poses, roots and muscle activations computed by
the code before the rigging foundation (main 7639d9f) from ``tests/data/scenes/format19-character-animation.orrun``
(4 characters: limits / channels / euler blends, partial-joint keys, roots, muscle keys; 30 fps; 20 times incl.
sub-frame)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.anim import keys as K
from orrunfx.scene import fileformat
from orrunfx.scene.scene import Character, Scene, character_from_dict

DATA = Path(__file__).resolve().parents[1] / "data"
SCENE = DATA / "scenes" / "format19-character-animation.orrun"
GOLDEN = DATA / "anim" / "golden_character_poses_format19.json"


@pytest.fixture(scope="module")
def lim():
    pytest.importorskip("splatchar")
    from splatchar.full_body import zanatomy_body
    from splatchar.rig.limits import JointLimits

    ch = zanatomy_body(ligaments=True)
    return JointLimits(ch, ligaments=ch.ligaments)


def _check(sc: Scene, lim):
    from orrunfx.solvers.character import activation_at, character_pose, pose_at, root_at

    gold = json.loads(GOLDEN.read_text())
    assert {c.name for c in sc.characters} == set(gold)
    for c in sc.characters:
        assert c.fps == 30.0 and c.channels
        for g in gold[c.name]:
            t = g["t"]
            pose = pose_at(c, t, lim)
            assert set(pose) == set(g["pose"]), (c.name, t)
            for j, v in g["pose"].items():
                assert np.abs(np.asarray(pose[j]) - v).max() < 1e-6, (c.name, t, j)
            r = root_at(c, t)
            assert (r is None) == (g["root"] is None)
            if r is not None:
                assert np.abs(np.asarray(r) - g["root"]).max() < 1e-6
            act = activation_at(c, t, fps=30.0)
            assert set(act) == set(g["act"]) and all(abs(act[m] - g["act"][m]) < 1e-6 for m in act)
            # the one evaluate call gives the same pose (its post step is the old blend)
            op = character_pose(c, t, lim, velocity=False)
            for j, v in g["pose"].items():
                assert np.abs(op.rotations[j] - v).max() < 1e-6


def test_g1_format19_characters_play_identically_after_migration(lim):
    data = json.loads(SCENE.read_text())
    out, done = fileformat.migrate(data)
    assert any("frame channels" in d for d in done)
    c0 = out["characters"][0]
    assert c0["fps"] == 30.0 and all(isinstance(k, list) for ks in c0["channels"].values() for k in ks)
    _check(Scene.from_dict(out), lim)


def test_g1_saved_format21_reopens_identically(lim, tmp_path):
    sc = Scene.load(SCENE)
    p = tmp_path / "v20.orrun"
    sc.save(p)
    saved = json.loads(p.read_text())
    assert saved["format"]["version"] == fileformat.FORMAT_VERSION >= 21
    assert all("keys" not in c and c["channels"] for c in saved["characters"])  # frames are the file's truth
    _check(Scene.load(p), lim)


def test_m4_muscle_keys_become_frames():
    sc = Scene.load(SCENE)
    c = sc.characters[0]
    ch = c.channels["muscle:biceps_brachii.L"]
    assert [K.frame(k) for k in ch] == pytest.approx([3.0, 18.0, 36.0, 45.0, 57.0])
    assert [K.interp(k) for k in ch] == ["smooth", "ease", "linear", "constant", "smooth"]


def test_curves_blend_uses_the_core_with_handles_and_velocity():
    from orrunfx.solvers.character import character_pose, pose_at

    c = Character("h", "p", fps=24.0, blend="curves", channels={
        "l_lowarm.rx": [K.make(0, 0.0, "bezier", hr=[6.0, 10.0], ht="free"), [24, 90.0, "linear"]],
        "root.x": {"keys": [[0, 0.0, "linear"], [24, 1.0, "linear"]], "extrapolation": "linear"}})  # fmt: skip
    p = pose_at(c, 0.5)
    assert 45.0 < p["l_lowarm"][0] < 90.0 and p["l_lowarm"][1] == 0.0
    op = character_pose(c, 2.0)
    assert op.root[0] == pytest.approx(2.0) and op.channel_rates["root.x"] == pytest.approx(1 / 24)
    assert c.keys and c.keys[0].pose["l_lowarm"][0] == 0.0  # the seconds view for the old commands


def test_old_commands_edit_keys_without_dropping_channel_handles():
    c = character_from_dict({"name": "h", "package": "p", "fps": 24.0, "blend": "curves", "channels": {
        "a.rx": [K.make(0, 0.0, "bezier", hr=[3.0, 1.0], ht="free"), [24, 1.0, "ease"]], "a.ry": [[0, 0.0, "ease"],
        [24, 0.0, "ease"]], "a.rz": [[0, 0.0, "ease"], [24, 0.0, "ease"]]}})  # fmt: skip
    keys = list(c.keys)
    keys[1].pose["a"] = (2.0, 0.0, 0.0)  # an old command moves the second key's value
    c.keys = keys
    assert c.channels["a.rx"][0]["hr"] == [3.0, 1.0]  # untouched key keeps its handle
    assert K.value(c.channels["a.rx"][1]) == 2.0


def test_fps_change_rescales_frames_and_keeps_seconds():
    sc = Scene.load(SCENE)
    c = sc.characters[1]
    before = {k.time for k in c.keys}
    f0 = K.frame(next(iter(c.channels.values()))[0])
    c.fps = 60.0
    assert K.frame(next(iter(c.channels.values()))[0]) == pytest.approx(f0 * 2)
    assert {k.time for k in c.keys} == before


def test_scene_layers_older_files_hold_for_a_character_stay_ignored(lim):
    """A format 22 file could hold scene layers aimed at a character, which never played (saved by main b653c47 from
    the format 20 file, with such a layer added): its characters play as that file's do."""
    from orrunfx.solvers.character import pose_at, root_at

    sc = Scene.load(DATA / "scenes" / "format22-character-before-layers.orrun")
    assert sc.anim["layers"] and not any(c.layers or c.live or c.contacts for c in sc.characters)
    old = Scene.load(DATA / "scenes" / "format20-character-keys.orrun")
    for a, b in zip(old.characters, sc.characters, strict=True):
        for t in np.linspace(0.0, 2.0, 9):
            pa, pb = pose_at(a, t, lim), pose_at(b, t, lim)
            assert set(pa) == set(pb) and all(np.abs(pa[j] - pb[j]).max() < 1e-9 for j in pa)
            assert root_at(a, t) == root_at(b, t)


def test_format27_layers_and_live_frames_play_as_saved(lim):
    """A layered character with live in-betweens and a held foot (saved by the build that added them)."""
    from orrunfx.character.motion import played_root
    from orrunfx.solvers.character import pose_at

    c = Scene.load(DATA / "scenes" / "format27-character-layers-live.orrun").characters[0]
    assert [ly["name"] for ly in c.layers] == ["physics", "look", "off"] and c.live and c.contacts
    assert any(K.extras(k).get("k") == "breakdown" for k in c.channels["l_uparm.rx"])
    for g in json.loads((DATA / "anim" / "golden_character_layers_format27.json").read_text()):
        pose = pose_at(c, g["t"], lim)
        for j, v in g["pose"].items():
            assert np.abs(pose[j] - v).max() < 1e-3, (g["t"], j)  # degrees: the live frames are solved
        assert np.abs(np.asarray(played_root(c, g["t"], lim)) - g["root"]).max() < 1e-5
    assert pose_at(c, 0.0)["c_neck"][0] == pytest.approx(5.0)  # its package is not here: keys and layers still play
