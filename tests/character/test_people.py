# SPDX-License-Identifier: GPL-3.0-or-later
"""People who stand, look and talk (docs/plans/talking-character.md): who they are, always dressed under 18, the face, the gaze,
the hair and the line in the video."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orrunfx.character import face as F
from orrunfx.character import hairdo as H
from orrunfx.character import person as P
from orrunfx.core.commands import CommandError, Engine
from orrunfx.flesh import setup
from orrunfx.flesh.model import TissueSettings
from orrunfx.hair.field import MeshSurface
from orrunfx.scene.scene import Character
from orrunfx.solvers.character import load_character


@pytest.fixture(scope="module")
def girl(tmp_path_factory):
    """(package, its Dressed mesh, joint places) of a ten year old."""
    out = tmp_path_factory.mktemp("people")
    got = {}
    real = P.dress_up

    def spy(coarse, W, names, joints, clothed):
        got.update(mesh=real(coarse, W, names, joints, clothed), joints=joints)
        return got["mesh"]

    P.dress_up = spy
    try:
        package, report = P.build("Girl", P.Spec(age=10), out, look=False)
    finally:
        P.dress_up = real
    assert report["fit_p90_mm"] < 2.0
    return package, got["mesh"], got["joints"]


@pytest.fixture
def scene(girl):
    e = Engine()
    e.create_object("character", "Girl", package=girl[0], tier="far")
    return e


# -- who ------------------------------------------------------------------------------------------------------------
def test_under_18_is_always_dressed():
    for age in (1, 5, 10, 14, 17, 17.99):
        with pytest.raises(ValueError, match="always wears"):
            P.Spec(age=age, base_layer=False)
    P.Spec(age=18, base_layer=False)
    e = Engine()
    with pytest.raises(CommandError, match="always wears"):
        e.new_person("Kid", age=12, base_layer=False)
    assert not e.scene.characters


def test_no_skin_under_the_clothes(girl):
    """Nothing of the trunk, hips or upper legs is in the package as skin: the cloth is all there is."""
    _package, m, j = girl
    skin = m.points[np.unique(m.tris[m.material == P.MATERIALS.index("skin")])]
    hip, knee, shoulder = (j[n] for n in ("l_upleg", "l_lowleg", "l_uparm"))
    low, high = hip[2] - 0.25 * (hip[2] - knee[2]), shoulder[2] - 0.02
    trunk = (skin[:, 2] > low) & (skin[:, 2] < high) & (np.abs(skin[:, 0]) < 0.9 * abs(shoulder[0]))
    assert not trunk.any()


def test_simulated_flesh_is_for_grown_ups(girl, scene):
    """The bones and muscles are an adult's: a child is refused before anything is worked out."""
    package = girl[0]
    ch = load_character(scene.scene.characters[0])
    assert "child" in setup.refusal(ch, package)
    with pytest.raises(ValueError, match="child"):
        setup.prepare(ch, package, TissueSettings())
    with pytest.raises(CommandError, match="child"):
        scene.flesh_setup("Girl")
    assert not setup.folder(package).exists()


def test_a_dressed_grown_up_has_a_closed_body_to_fill(girl, tmp_path):
    """No skin is kept under the clothes, so the flesh is made in the body the person was made from."""
    (tmp_path / "person.json").write_text(json.dumps(dataclasses.asdict(P.Spec(age=30))), encoding="utf-8")
    ch = load_character(Character("Ann", girl[0]))  # (only the joints' names are asked of it)
    points, faces, ji, jw, rigged = setup.surface(ch, str(tmp_path / "person.usda"))
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    links = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(points),) * 2)
    size = np.bincount(connected_components(links, directed=False)[1])
    assert size.max() > 0.9 * len(points)
    names = list(ch.skeleton.joints)
    np.testing.assert_allclose(jw.sum(1), 1, atol=1e-6)
    foot = points[:, 2] < 0.03  # its weights name the character's own joints: the soles go with joints down there
    sole = np.unique(ji[foot, jw[foot].argmax(1)])
    assert (np.asarray(ch.skeleton.bind)[sole, 2, 3] < 0.15).all(), [names[i] for i in sole]
    assert len(rigged.joints) == len(rigged.bind)


@pytest.mark.parametrize("sex", P.SEXES)
def test_grows_up(sex):
    tall = [np.ptp(P.shape(P.Spec(age=a, sex=sex))[P.part_points("body"), 2]) for a in (2, 6, 10, 14, 20)]
    assert all(b > a for a, b in zip(tall, tall[1:], strict=False))
    assert 1.1 < tall[2] < 1.5 and 1.5 < tall[-1] < 1.95


def test_the_data_leaves_intimate_shapes_out():
    d = P.data()
    names = " ".join(str(n) for k in d if k.endswith("names") for n in d[k]) + " ".join(d["mask"])
    assert not any(w in names.lower() for w in ("genital", "nipple", "breast", "penis", "areola", "buttock"))


# -- the face ---------------------------------------------------------------------------------------------------------
def test_eyes_are_real_ones_of_the_real_size(girl):
    """The iris is 11.8 mm across (it was 15 on these large eyeballs), the eyeballs follow the head, and no lid cuts the cornea."""
    from orrunfx.character import person_eyes as PE

    f = F.find(girl[0])
    rest = np.zeros((f.points, 3))
    rest[f.ids] = f.rest
    a = 0.7
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    _ball, (cap, _t, _n), now, _radius = PE.places(girl[0], rest @ turn.T + [1.0, 2.0, 0.0])
    assert 2 * np.hypot(cap[:, 0], cap[:, 1]).max() == pytest.approx(0.0118, abs=1e-4)
    assert 0.001 < cap[:, 2].max() - f.radius < 0.003
    for m, (_ids, centre, _lids, _least) in zip(now, f.eyes, strict=True):
        assert np.allclose(m[:, 3], turn @ centre + [1.0, 2.0, 0.0], atol=1e-5)
        assert np.allclose(m[:, 2], turn @ [0.0, -1.0, 0.0], atol=1e-4) and np.linalg.det(m[:, :3]) == pytest.approx(1.0)
    for shut in (0.0, 0.5, 1.0):
        p = f.rest + f.moves(f.vector({"eyeBlinkLeft": shut, "eyeLookUpLeft": 0.0}))
        x = p[f.eyes[0][2]] - f.eyes[0][1]
        r = np.linalg.norm(x, axis=1)
        far = r - PE.clear(f.radius, np.arccos(np.clip(-x[:, 1] / r, -1, 1)))
        assert far[f.above[0][1]].min() > 1e-4


@pytest.mark.parametrize("age, sex", [(4, "female"), (30, "female"), (30, "male"), (80, "male")])
def test_lips_touch_at_rest(age, sex, monkeypatch):
    """No black slit from the front. The artists' own mouths stand 0.6 mm open and more, and only the mouth moves to shut it."""
    spec = P.Spec(age=age, sex=sex)
    shut = P.shape(spec)
    monkeypatch.setattr(P, "close_lips", lambda p: p)
    was = P.shape(spec)
    assert P.lip_gap(was)[:, 2].max() > 6e-4
    assert np.median(P.lip_gap(shut)[:, 2]) < 5e-5 and P.lip_gap(shut)[:, 2].max() < 2.5e-4
    far = np.linalg.norm(shut - was, axis=1)
    lips = was[np.asarray(P.data()["mask"]["lips"]) > 0.5].mean(0)
    assert far.max() < 1.5e-3 and np.linalg.norm(was[far > 1e-4] - lips, axis=1).max() < 0.045


def test_the_iris_does_not_mirror_lamps():
    """A flat iris with a shine of its own threw the key light back as a grey veil over the whole eye, seen from the side. Only the
    cornea in front of it and the wet white shine."""
    pytest.importorskip("orrunrender")
    from orrunrender.scene import Scene

    from orrunfx.character import skin_eyes as SE
    from orrunfx.render import orrun as O

    radius = 0.0155
    white, iris = SE.ball({}, radius)
    b = O._Builder.__new__(O._Builder)
    b.sc, b.sets, b.worn, seen = Scene(), {}, [], []
    b.mesh = lambda name, *_a, **_k: seen.append(name)
    O._eyes(b, "her", (white, iris), SE.cornea(radius), [np.eye(4)[:3]])
    shine = {m.name: m.bsdf for m in b.sc.materials if m.name.startswith("her.")}
    assert shine["her.iris"].specular_ior_level == 0.0 and shine["her.iris"].coat_weight == 0.0
    assert shine["her.eye"].coat_weight > 0.0 and seen == ["her.cornea0"]
    assert [f.name for f in b.sc.fields] == ["her.eye0", "her.iris0"]
    at = np.array([[0.0, 0.0, SE._limbus_z(radius) + z] for z in (1e-5, 1e-4)])  # the iris lies over the white's flat front
    assert (white.distance(at) > 0).all() and np.sign(iris.distance(at)).tolist() == [-1.0, 1.0]


def test_lids_close_over_the_eyes(girl):
    face = F.find(girl[0])
    moved = face.rest + face.moves(face.vector({"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}))
    for (_ids, centre, lids, _least), (_i, _c, radius) in zip(face.eyes, girl[1].eyes, strict=True):
        was = np.linalg.norm(face.rest[lids] - centre, axis=1)  # (the corners of the eye touch it to begin with)
        assert (np.linalg.norm(moved[lids] - centre, axis=1) >= np.minimum(was, radius) - 1e-4).all()


def test_shapes_stay_on_their_side(girl):
    face = F.find(girl[0])
    for n in ("eyeBlinkLeft", "mouthSmileLeft", "browDownLeft"):
        d = np.linalg.norm(face.moves(face.vector({n: 1.0})), axis=1)
        assert d.max() > 1e-3
        assert np.average(face.rest[:, 0], weights=d) > 0.005  # the person's left is +X


def test_look_at_lands_on_the_target(scene):
    scene.character_motion("Girl", seconds=2)
    got = scene.character_look_at("Girl", [0.5, -3.0, 2.2], frame=10, seconds=0.5)
    assert got["short_by"] < 1.0
    assert 0 < got["head_turn"][1] < got["gaze"][1]  # the eyes do the rest
    with pytest.raises(CommandError):
        scene.character_look_at("Girl", [0.0, 5.0, 1.0], frame=10)  # behind them


def test_a_wide_look_takes_the_upper_back_along(scene):
    scene.character_motion("Girl", seconds=2)
    c = scene.scene.characters[0]

    def back():
        look = next(x["channels"] for x in c.layers if x["name"] == "look at")
        return max((abs(k[1]) for n, ks in look.items() if n.startswith("c_spine") for k in ks), default=0.0)

    scene.character_look_at("Girl", [0.0, -3.0, 1.3], frame=10, seconds=0.5)
    assert back() < 0.5  # a glance is for the eyes and head alone
    got = scene.character_look_at("Girl", [0.7, -3.0, 3.6], frame=10, seconds=0.5)
    assert 1.0 < back() < 10.0 and got["short_by"] < 1.0


def _gaze(c, frame):
    """(turn of the head, where the left eye points against the body), degrees to the left and up."""
    from orrunfx.character import gaze

    ch, w = gaze._world(c, frame / c.fps)
    turn, _ = gaze._head(ch, w)
    on = F.weights_at(c, F.find(c.package), frame / c.fps)
    names = F.find(c.package).names
    v = {d: float(on[list(names).index(f"eyeLook{d}Left")]) * F.TURN[d] for d in F.TURN}
    a, b = np.radians([v["Out"] - v["In"], v["Up"] - v["Down"]])
    d = turn @ np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    return np.array(gaze.angles(turn @ np.array([0.0, -1.0, 0.0]))), np.array(gaze.angles(d))


def test_the_head_moves_with_the_voice_and_the_eyes_stay(scene, tmp_path, monkeypatch):
    """Dips on the loud syllables, still again after the line, the gaze on its target throughout; off again with the line."""
    from orrunfx.audio import wav
    from orrunfx.audio.voice import lipsync

    rate = 24_000
    t = np.arange(int(1.5 * rate)) / rate
    loud = np.exp(-(((t - 0.4) / 0.06) ** 2)) + np.exp(-(((t - 1.1) / 0.06) ** 2))
    path = wav.write(tmp_path / "a.wav", 0.5 * loud * np.sin(2 * np.pi * 220 * t), rate, 24)
    flat = lipsync.FaceTrack(names=["jawOpen"], weights=np.full((90, 1), 0.2), fps=60.0)
    monkeypatch.setattr(lipsync, "track", lambda *a, **k: flat)
    scene.character_motion("Girl", seconds=4)
    scene.character_look_at("Girl", [0.5, -3.0, 2.0], frame=0, seconds=0.3)
    c = scene.scene.characters[0]
    fps = float(c.fps)
    frames = [round((1.0 + s) * fps) for s in (0.2, 0.4, 0.7, 1.1, 1.3, 2.2)]
    before = [_gaze(c, f) for f in frames]
    scene.character_say("Girl", sound=str(path), frame=round(fps), head=1.5)
    after = [_gaze(c, f) for f in frames]
    nod = np.array([a[0] - b[0] for a, b in zip(after, before, strict=True)])
    assert nod[1, 1] < -1.0 and nod[3, 1] < -1.0  # down on both syllables
    assert np.abs(nod[:-1]).max() < 12 and np.abs(nod[-1]).max() < 0.05
    assert max(np.abs(a[1] - b[1]).max() for a, b in zip(after, before, strict=True)) < 1.0
    scene.character_stop_saying("Girl", "line 1")
    gone = [_gaze(c, f) for f in frames]
    assert max(np.abs(np.subtract(a, b)).max() for a, b in zip(gone, before, strict=True)) < 0.1
    # the other way round: the look comes after the line, and the line goes first
    scene.character_say("Girl", sound=str(path), frame=round(fps), head=1.5)
    scene.character_look_at("Girl", [0.5, -3.0, 2.0], frame=0, seconds=0.3)
    line = c.speech[0]["name"]
    assert max(np.abs(_gaze(c, f)[1] - b[1]).max() for f, b in zip(frames, before, strict=True)) < 1.0
    scene.character_stop_saying("Girl", line)
    assert max(np.abs(np.subtract(_gaze(c, f), b)).max() for f, b in zip(frames, before, strict=True)) < 0.1
    scene.character_say("Girl", sound=str(path), frame=round(fps), head=0)
    said = next(x["channels"] for x in c.layers if x["name"] == c.speech[0]["name"])
    assert not any(n.startswith(("c_", "face:eyeLook")) for n in said)


def test_brows_keep_their_colour_without_hair(scene):
    scene.character_hair("Girl", "bob", "blonde")
    was = dict(scene.scene.characters[0].hairstyle)
    scene.character_hair("Girl", "none")
    now = scene.scene.characters[0].hairstyle
    assert "style" not in now and {k: now[k] for k in ("melanin", "redness")} == {k: was[k] for k in ("melanin", "redness")}


def test_expression_and_blink_are_undo_steps(scene):
    scene.face_expression("Girl", "smile", frame=10)
    assert scene.character_face("Girl", 10)["shapes"]["mouthSmileLeft"] == pytest.approx(0.55, abs=1e-3)
    scene.face_blink("Girl", 0, 100, at=[50])
    assert max(scene.character_face("Girl", f)["shapes"].get("eyeBlinkLeft", 0) for f in (49, 50, 51, 52)) > 0.9
    scene.undo()
    assert "blinks" not in scene.character_face("Girl", 50)["layers"]


# -- hair ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("style", list(H.STYLES))
def test_hair_grows_on_the_scalp_and_off_the_face(girl, style):
    h = H.grow(girl[0], {"style": style, "count": 4000})
    m = H.marks_of(P.shape(P.Spec(age=10)))
    assert H.on_scalp(h.roots, m).min() > 0
    rel = (h.guides - m.eye) / [m.half, 1, 1]
    before = (np.abs(rel[..., 0]) < 1.5) & (rel[..., 1] < 0.0) & (h.guides[..., 2] < m.brow)
    assert not before.any()
    q = h.guides.reshape(-1, 3)
    q = q[q[:, 2] > h.surface[0][:, 2].min() + 0.01]  # the head is open at the neck: no inside or outside below that
    assert len(q) > 0.5 * h.guides.shape[0] * h.guides.shape[1]
    d, _n, _p = MeshSurface(*h.surface).query(q)
    assert np.quantile(d, 0.01) > -2e-3  # not inside the head


def test_hair_settings_are_checked(scene):
    assert scene.character_hair("Girl", "bob", "black", {"wave": 0.5})["hair"]["melanin"] == H.COLOURS["black"][0]
    assert scene.character_hair("Girl", "bob")["hair"]["wave"] == 0.5  # kept
    for bad in ({"length": 9}, {"curls": 1}, {"count": "many"}):
        with pytest.raises(CommandError):
            scene.character_hair("Girl", "bob", settings=bad)
    with pytest.raises(CommandError):
        scene.character_hair("Girl", "mohawk")
    scene.character_hair("Girl", "none")
    black = dict(zip(("melanin", "redness"), H.COLOURS["black"], strict=True))
    assert scene.scene.characters[0].hairstyle == black  # no hair; the brows keep their colour


def test_hair_brows_and_lashes_follow_the_head_and_lids(girl):
    from orrunfx.character.core.package import read_character

    h = H.grow(girl[0], {"style": "bob", "count": 2000})
    ch = read_character(girl[0])
    rest = np.asarray(ch.body.points, float)
    bind = ch.skeleton.bind[list(ch.skeleton.joints).index("c_head")]
    mover = H.Mover(h, bind, 24.0, (0, 0, -9.81))
    mover.start(bind)
    still = mover.pose(bind, rest, rest, np.zeros(3))
    assert np.abs(still.face - h.face).max() < 1e-6
    assert np.linalg.norm(still.guides, axis=2).max() < 0.05  # it holds its shape
    turn = np.eye(4)
    turn[:3, :3] = [[0.94, -0.342, 0], [0.342, 0.94, 0], [0, 0, 1]]
    for _ in range(24):
        mover.step(turn @ bind)
    moved = rest @ turn[:3, :3].T
    pose = mover.pose(turn @ bind, moved, rest, np.zeros(3))
    assert np.allclose(pose.face, h.face @ turn[:3, :3].T, atol=2e-3)
    root = pose.hairs()[:, 0]
    assert np.allclose(root, h.roots @ turn[:3, :3].T, atol=2e-3)
    points, counts, widths, pigment = pose.curves()
    assert len(counts) == len(pigment) == 2000 + len(h.face) and counts.sum() == len(points) == len(widths)
    seg, rgb = pose.segments(500)
    assert len(seg) == 2 * len(rgb)


# -- the line in the video ------------------------------------------------------------------------------------------------
def _tone(path, seconds=0.5, rate=24_000):
    from orrunfx.audio import wav

    return wav.write(path, 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate), rate, 24)


def test_a_line_sounds_at_its_frame(scene, tmp_path):
    from orrunfx.audio import wav
    from orrunfx.audio.voice.onto_video import RATE, lines_of, mix

    c = scene.scene.characters[0]
    c.speech = [{"name": "line 1", "sound": str(_tone(tmp_path / "a.wav")), "start": 12.0, "volume": 1.0, "text": ""}]
    fps = scene.scene.settings.fps
    c.fps = fps
    got = lines_of(scene.scene, range(0, 48))
    assert got[0][1] == pytest.approx(12 / fps)
    x, rate = wav.read(mix(got, 48 / fps, tmp_path / "mix.wav"))
    assert rate == RATE and len(x) == round(48 / fps * RATE)
    loud = np.flatnonzero(np.abs(x[:, 0]) > 0.05)
    assert loud[0] / RATE == pytest.approx(12 / fps, abs=0.5 / fps)
    # a video that starts inside the line hears the rest of it
    late = lines_of(scene.scene, range(18, 48))
    x, _ = wav.read(mix(late, 30 / fps, tmp_path / "late.wav"))
    assert np.flatnonzero(np.abs(x[:, 0]) > 0.05)[0] < 100
    c.layers = [{"name": "line 1", "mode": "add", "weight": 1.0, "mute": True, "channels": {}}]
    assert lines_of(scene.scene, range(48)) == []


def test_the_video_has_the_line(scene, tmp_path):
    pytest.importorskip("orrunrender")
    av = pytest.importorskip("av")
    from orrunfx.audio.voice.onto_video import lines_of
    from orrunfx.render.orrun import _write_png, join_video

    c = scene.scene.characters[0]
    c.speech = [{"name": "line 1", "sound": str(_tone(tmp_path / "a.wav")), "start": 12.0, "volume": 1.0, "text": ""}]
    pngs = []
    for i in range(36):
        pngs.append(str(tmp_path / f"{i:04d}.png"))
        _write_png(pngs[-1], np.full((64, 64, 3), 0.2), 0.0, "Standard")
    fps = float(scene.scene.settings.fps)
    out = join_video(tmp_path / "clip.mp4", pngs, fps, {}, lines=lines_of(scene.scene, range(36)))
    assert not (tmp_path / "clip_voices.wav").exists()
    with av.open(out) as f:
        x = np.concatenate([a.to_ndarray()[0] for a in f.decode(audio=0)])
        rate = f.streams.audio[0].codec_context.sample_rate
    assert np.flatnonzero(np.abs(x) > 0.05)[0] / rate == pytest.approx(12 / fps, abs=1.5 / fps)


def test_speech_and_hair_are_saved(scene, tmp_path):
    scene.character_hair("Girl", "short", "red")
    c = scene.scene.characters[0]
    c.speech = [{"name": "line 1", "sound": "a.wav", "start": 3.0, "volume": 1.0, "text": "Hi"}]
    scene.save_scene(str(tmp_path / "s.orrun"))
    e = Engine()
    e.load_scene(str(tmp_path / "s.orrun"))
    again = e.scene.characters[0]
    assert again.speech == c.speech and again.hairstyle == c.hairstyle
    assert json.dumps(again.hairstyle)


# -- done twice -----------------------------------------------------------------------------------------------------
def _layer(e, name):
    return next(x["channels"] for x in e.scene.characters[0].layers if x["name"] == name)


def test_a_motion_put_on_twice_is_the_same_and_stands_on_the_floor(scene):
    scene.character_motion("Girl", "stand", frame=0, seconds=2)
    first = [(k.time, k.pose, k.root) for k in scene.scene.characters[0].keys]
    scene.character_motion("Girl", "stand", frame=0, seconds=2)
    assert [(k.time, k.pose, k.root) for k in scene.scene.characters[0].keys] == first
    scene.step(1)
    low = scene.sim.solvers["character"].skin_mesh("Girl")[0][:, 2].min()
    assert abs(low) < 0.02


def test_a_second_look_ends_the_first(scene):
    scene.character_motion("Girl", "stand", seconds=4)
    scene.character_look_at("Girl", [2.5, -3.0, 1.5], frame=0)
    scene.character_look_at("Girl", [-2.5, -3.0, 1.5], frame=40, seconds=0.5, hold=0.5)
    for n, keys in _layer(scene, "look at").items():
        assert keys[-1][0] <= 65 + 1e-6, n
        assert max(abs(b[1] - a[1]) for a, b in zip(keys, keys[1:], strict=False)) < 12.0, n


def test_blinks_put_on_again_leave_no_half_blinks(scene):
    from orrunfx.anim.curve import value_at

    scene.face_blink("Girl", 0, 100, at=[60, 99])
    scene.face_blink("Girl", 0, 100, at=[50])
    lid = _layer(scene, "blinks")["face:eyeBlinkLeft"]
    assert [round(float(value_at(lid, f)), 3) for f in (40, 60, 80, 101, 120)] == [0.0] * 5
    scene.face_blink("Girl", 53, 90, at=[70])  # begins inside a blink
    assert float(value_at(_layer(scene, "blinks")["face:eyeBlinkLeft"], 60)) == pytest.approx(0.0, abs=1e-6)


def test_a_sound_that_is_not_there_stops_the_render_before_it_starts(scene, tmp_path):
    from orrunfx.audio.voice import onto_video as V

    song = tmp_path / "song.wav"
    _tone(song)
    assert V.problem([(str(song), 0.0, 1.0)]) == ""
    assert "gone.wav" in V.problem([(str(tmp_path / "gone.wav"), 0.0, 1.0)])
    assert V.problem([], "gone.wav") == ""  # no line: as before
    av = pytest.importorskip("av")
    flac = tmp_path / "song.flac"
    with av.open(str(flac), "w") as f:
        st = f.add_stream("flac", rate=48_000, layout="mono")
        a = av.AudioFrame.from_ndarray((8000 * np.sin(np.arange(48_000) / 20)).astype(np.int16)[None], format="s16", layout="mono")
        a.rate = 48_000
        for x in (a, None):
            for p in st.encode(x):
                f.mux(p)
    got = V._sound(flac)
    assert got.shape[1] == 2 and abs(len(got) - 48_000) < 100 and np.abs(got).max() == pytest.approx(8000 / 32768, abs=0.02)


def test_hair_wakes_up_on_the_head(scene):
    scene.character_hair("Girl", "short")
    scene.character_motion("Girl", "stand", seconds=2)
    scene.step(2)
    so = scene.sim.solvers["character"]
    run = so.runs[0]

    def off():
        head = run.world[so._head(run)]
        x = run.hair.solver.points().reshape(-1, 3)
        rest = run.hair.hairdo.guides.reshape(-1, 3)
        m = head @ run.hair.unbind
        return np.abs(x - (rest @ m[:3, :3].T + m[:3, 3])).max()

    before = off()
    for policy in ("freeze", "catch_up"):
        so.set_relevance([0], policy)
        real = so._pose

        def walked(r, t, real=real):  # as if they walked 2 m meanwhile
            real(r, t)
            r.world = r.world.copy()
            r.world[:, 0, 3] += min(2.0, 2.0 * t)

        so._pose = walked
        so.advance_to(1.0 if policy == "freeze" else 1.5)
        so.set_relevance([1], policy)
        while so.missed:
            so.catch_up(1.0)
        so._pose = real
        assert off() < before + 0.05, policy


def test_live_poses_have_their_face_and_hair(scene):
    from orrunfx.solvers.character import live_head, pose_at

    scene.character_hair("Girl", "bob")
    scene.face_shapes("Girl", {"jawOpen": 0.8}, frame=5)
    c = scene.scene.characters[0]
    scene.step(5)
    so = scene.sim.solvers["character"]
    cooked, run = so.skin_mesh("Girl")[0], so.runs[0]
    bare = cooked.copy()
    bare[run.face.ids] -= run.face_now
    pts, (seg, rgb) = live_head(c, 5 / 24, pose_at(c, 5 / 24), bare)
    assert np.abs(pts - cooked).max() < 1e-4
    assert len(seg) == 2 * len(rgb) and seg[:, 2].max() > cooked[:, 2].max()


def test_plain_clothes_are_sheets_and_mapped_ones_are_baked():
    from orrunfx.character.body_look import plain_cloth
    from orrunfx.character.look_read import Material

    orm = np.full((4, 4, 3), (255, 230, 0), np.uint8)
    m = Material("shirt", np.full((4, 4, 3), 128, np.uint8), orm, np.full((4, 4), 255, np.uint8))
    assert plain_cloth(m) == pytest.approx([0.21586] * 3, abs=1e-4)
    for change in ({"name": "teeth"}, {"normal": np.zeros((4, 4, 3), np.uint8)}, {"alpha": np.zeros((4, 4), np.uint8)},
                   {"orm": np.full((4, 4, 3), (255, 60, 0), np.uint8)}):
        assert plain_cloth(Material(**{**vars(m), **change})) is None


def test_folded_sheets_keep_their_edges():
    from orrunfx.render.orrun import creased

    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1.0]])
    q, n = creased(p, [[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    assert len(q) == 12 and np.allclose(np.abs(n[:6]), [0, 0, 1]) and np.allclose(np.abs(n[6:]), [1, 0, 0])


def test_no_hair_in_the_nape_when_she_looks_up(scene):
    from scipy.spatial import KDTree

    scene.character_hair("Girl", "bob")
    scene.character_motion("Girl", "stand", seconds=3)
    scene.character_look_at("Girl", [0.7, -3.0, 3.0], frame=5, seconds=0.5)
    scene.step(40)
    so = scene.sim.solvers["character"]
    run, hair = so.runs[0], so.hair("Girl")
    ids, _tris = run.hair.hairdo.neck
    skin = so.skin_mesh("Girl")[0].astype(float)
    h = hair.hairdo
    p = ((h.guides + hair.guides) @ hair.head[:3, :3].T + hair.head[:3, 3])[:, 2:].reshape(-1, 3)
    p = p[KDTree(skin[ids]).query(p, distance_upper_bound=0.015)[0] < 0.015]
    assert len(p) > 100
    t = np.asarray(so.skin_faces("Girl")[1]).reshape(-1, 3)
    t = t[(np.abs(skin - p.mean(0)) < 0.25).all(1)[t].all(1)]
    used, small = np.unique(t, return_inverse=True)
    d = MeshSurface(skin[used], small.reshape(-1, 3)).query(p)[0]  # to the skin itself: 8 % are inside without the push
    assert np.mean(d < -1e-3) < 0.01 and d.min() > -5e-3
    assert hair.segments()[0].shape[1] == 3


def test_a_child_changed_after_the_check_is_still_dressed(tmp_path):
    s = P.Spec(age=10)
    object.__setattr__(s, "base_layer", False)
    with pytest.raises(ValueError):
        P.build("x", s, tmp_path, look=False)


def test_lights_go_round_the_whole_body(scene):
    """The scene map and a light preset know a person's body before anything is simulated, not only the point it stands on."""
    e = scene
    name = e.scene.characters[0].name
    lo, hi, _ = e._subject(name)
    assert hi[2] - lo[2] > 1.0 and abs(lo[2]) < 0.05
    e.apply_light_preset("portrait", subject=name, eye=[0.4, -1.8, 1.1])
    key = next(x for x in e.get_lighting()["lights"] if x["name"] == "key")
    assert key["position"][2] > hi[2] and key["size"] > 0.3  # above the head, not at the feet


def test_closed_lips_stay_on_the_mouth(girl):
    """mouthClose without an open jaw (lip sync asks for it on a w or b) moves nothing; with one it brings the lips back together."""
    f = F.find(girl[0])
    assert np.abs(f.moves(f.vector({"mouthClose": 1.0}))).max() < 1e-6  # m
    drop, shut = (f.moves(f.vector({"jawOpen": 0.5, "mouthClose": c})) for c in (0.0, 1.0))
    lip = np.abs(f.rest[:, 0]) < 0.006
    lip &= f.rest[:, 1] < np.percentile(f.rest[lip, 1], 35)  # the outside, not the teeth: those go with the jaw
    low = lip & (drop[:, 2] < 0.7 * drop[lip, 2].min())
    assert -0.25 * abs(drop[low, 2].mean()) < shut[low, 2].mean() <= 0.0


def test_no_lock_swings_over_the_parting(girl):
    """Hair lies flat along the parting of a bob (5 to 12% of it stood up there), and no guide crosses to the other side."""
    m = H.marks_of(P.shape(P.spec_of(girl[0])))
    for seed in (0, 2):
        h = H.grow(girl[0], H.settings_of({"style": "bob", "seed": seed}))
        x = h.guides[..., 0] - h.guides[:, :1, 0]
        assert (np.sign(x[:, -1:]) * x > -0.4 * m.half).all() and len(h.guides) > 0.9 * H.GUIDES
        p = H.HairPose(h, np.eye(4), None, h.face, np.zeros(3)).hairs()
        by = (np.abs(p[..., 0] - h.settings["part"] * m.half) < 0.006) & (p[..., 2] > m.eye[2] + 0.7 * m.tall)
        assert (MeshSurface(*h.surface).query(p[by][::4])[0] > 0.005).mean() < 0.01

