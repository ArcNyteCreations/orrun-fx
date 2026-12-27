# SPDX-License-Identifier: GPL-3.0-or-later
"""A captured motion cleaned up, and the clean-up commands on any channel (docs/plans/motion-cleanup.md A4 to A6)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from orrunfx.anim import curve as C
from orrunfx.anim import keys as K
from orrunfx.character import clean_motion as CM
from orrunfx.character import motion as M
from orrunfx.character import person as P
from orrunfx.character.commands import _key_poses
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import Graph

SHAKE = 1.5  # degrees on every degree of freedom, every frame


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("man", P.Spec(age=35, sex="male"), tmp_path_factory.mktemp("clean"), look=False)[0] if not os.environ.get("ORRUN_TEST_MAN") else os.environ["ORRUN_TEST_MAN"]


def recording(package, motion="walk", shake=SHAKE, seconds=3.0):
    """A ready motion (100STYLE, a free recording) with shake put on every joint; the engine and the motion before the shake."""
    e = Engine()
    e.create_object("character", "Ann", package=package, tier="far")
    e.character_motion("Ann", motion, frame=0, seconds=seconds)
    c = e.scene.find("Ann")
    lim = M._limits(c)
    fr = M.whole_frames(c)
    was = CM.taken(c, lim, fr)
    true = CM.track(c, lim, was)
    if shake:
        Q = true.q + np.random.default_rng(0).normal(size=true.q.shape) * shake * (np.ptp(true.q, axis=0) > 0.01)
        poses = _key_poses(lim, CM._inside(lim, Q), False)
        key = type(c.keys[0])
        c.keys = [key(float(f) / c.fps, {j: tuple(v) for j, v in p.items()}, tuple(r)) for f, p, r in zip(fr, poses, was.root, strict=True)]
    return e, c, lim, true


def off(c, lim, true) -> float:
    """How far the joints are from where they were recorded, in metres."""
    now = M.sample(c, true.frames, lim)
    return float(np.sqrt(((now.joints - true.joints) ** 2).sum(2).mean()))


def slide(c, lim, true) -> float:
    """Millimetres a foot slides between landing and leaving, by when it stood in the recording: its part that moves least.
    Not the two frames at either end: under the shake nothing can tell to the frame when a foot lifts."""
    now, worst = M.sample(c, true.frames, lim), 0.0
    on = M.contacts_of(c, lim, true)
    for f in M.feet(lim):
        for a, b in M.runs(on[f.joint]):
            if b - a >= 6:
                p = now.joints[a + 2 : b - 1][:, f.ids, :2]
                worst = max(worst, float(np.linalg.norm(p - np.median(p, axis=0), axis=2).max(0).min()))
    return 1000.0 * worst


@pytest.mark.parametrize("motion", ["walk", "wave"])
def test_a_shaken_recording_comes_out_clean_on_few_keys(package, motion):
    e, c, lim, true = recording(package, motion)
    _, calm, _, _ = recording(package, motion, 0.0)
    shaken, steps, slid = off(c, lim, true), len(e._undo), slide(c, lim, true)
    got = e.anim_clean_up("Ann")
    print(motion, got, shaken, off(c, lim, true), "feet", slid, slide(c, lim, true), slide(calm, lim, true))
    # The walk leaves 0.45 to 0.57, by which random shake it gets (8 tried, on this body before and after its elbows were moved onto
    # the bones: 19 mm on average both times); without the shake taken out of single joints it is 0.66 to 0.69. The wave: 0.42.
    assert off(c, lim, true) < 0.6 * shaken
    assert got["keys"] <= 0.36 * got["keys_before"]
    assert slide(c, lim, true) <= max(slide(calm, lim, true), 5.0)
    assert got["after"]["limit_breaks"] <= got["before"]["limit_breaks"]  # limits warn: a recording goes past them where the person did
    assert got["after"]["jerk"] < 0.2 * got["before"]["jerk"]
    frames = {t: tuple(round(K.frame(k), 4) for k in C.channel_parts(ch)[0]) for t, ch in c.channels.items()}
    assert len(set(frames.values())) == 1  # every key is a whole pose
    assert len(e._undo) == steps + 1
    e.undo()
    assert off(e.scene.find("Ann"), lim, true) == pytest.approx(shaken)


def test_a_calm_recording_stays_as_it_is(package):
    e, c, lim, true = recording(package, "wave", 0.0)
    e.anim_clean_up("Ann", sigma=0.0, allowed=0.0)
    assert off(c, lim, true) < 0.002


def test_part_of_a_motion(package):
    e, c, lim, true = recording(package, "walk")
    before = M.sample(c, true.frames, lim).joints
    e.anim_clean_up("Ann", start=20, end=50)
    after = M.sample(c, true.frames, lim).joints
    moved = np.linalg.norm(after - before, axis=2).max(1)
    outside = (true.frames <= 19) | (true.frames >= 51)
    assert moved[outside].max() < 1e-3 and moved[25:45].max() > 0.01
    assert np.linalg.norm(after[20] - before[20], axis=1).max() < 2e-3  # it joins on without a jump


def test_as_many_keys_as_asked(package):
    e, c, _lim, _ = recording(package, "walk")
    assert e.anim_clean_up("Ann", keys=12)["keys"] <= 12
    assert len(c.keys) <= 12


def test_words_for_what_cannot_be(package):
    e, _c, _lim, _ = recording(package, "wave", 0.0, 1.0)
    for bad in ({"shake": -1}, {"sigma": float("nan")}, {"keys": 1}, {"start": 5, "end": 6}):
        with pytest.raises(CommandError):
            e.anim_clean_up("Ann", **bad)


# -- any channel -------------------------------------------------------------------------------------------------------------
@pytest.fixture
def eng():
    e = Engine()
    e.create_node("transform", name="t")
    r = np.random.default_rng(2)
    wave = lambda f, a: a * np.sin(f / 6.0)  # noqa: E731
    e.set_keyframes_many([
        {"node": "t", "param": "translate", "component": c, "keys": [[f, float(wave(f, 1.0 + i) + r.normal() * 0.1), "smooth"] for f in range(61)]}
        for i, c in enumerate("xyz")])  # fmt: skip
    return e


def played(e, chan, frames=range(61), node="t"):
    return np.array([Graph(e.scene.graph).channel_value(node, chan, f) for f in frames])


def test_smooth_and_decimate_a_prop(eng):
    was, steps = played(eng, "translate.x"), len(eng._undo)
    eng.anim_smooth("t", sigma=2.0, width=6)
    now = played(eng, "translate.x")
    true = np.sin(np.arange(61) / 6.0)
    assert np.std(now[8:-8] - true[8:-8]) < 0.7 * np.std(was[8:-8] - true[8:-8])
    got = eng.anim_decimate("t", allowed=0.02)
    assert got["keys"] < 0.4 * got["keys_before"]
    assert np.abs(played(eng, "translate.x") - now).max() <= 0.02 + 1e-6
    assert len(eng._undo) == steps + 2
    eng.undo(), eng.undo()
    assert np.array_equal(played(eng, "translate.x"), was)


def test_only_the_part_asked_for(eng):
    was = played(eng, "translate.y")
    eng.anim_smooth("t/translate.y", method="butterworth", cutoff=2.0, start=20, end=40)
    now = played(eng, "translate.y")
    assert np.array_equal(now[:20], was[:20]) and np.array_equal(now[41:], was[41:]) and np.abs(now - was)[20:41].max() > 0.01
    eng.anim_decimate("t/translate.y", mode="ratio", ratio=0.5, start=20, end=40)
    assert len(eng.get_animation("t")["channels"]["translate.y"]["keys"]) <= 40 + 10


def test_clean_keyframes(eng):
    eng.set_keyframes("t", "scale", [[f, 1.0 if f < 10 else 2.0, "linear"] for f in range(21)])
    got = eng.anim_decimate("t/scale", mode="clean")
    assert got == {"channels": 1, "keys_before": 21, "keys": 4}


def test_flips_on_a_prop(eng):
    r = np.random.default_rng(1)
    E = np.cumsum(r.normal(size=(40, 3)) * 9.0, axis=0)
    bad = E.copy()
    bad[13:20] += [360.0, 0.0, -360.0]
    bad[25] = [bad[25, 0] + 180, 180 - bad[25, 1], bad[25, 2] + 180]
    eng.create_node("transform_geometry", name="g")
    eng.set_keyframes_many([{"node": "g", "param": "rotate", "component": c, "keys": [[f, float(bad[f, i]), "linear"] for f in range(40)]}
                            for i, c in enumerate("xyz")])  # fmt: skip
    got = eng.anim_fix_flips("g")
    assert got["keys_fixed"] == 8
    now = np.stack([played(eng, f"rotate.{c}", range(40), "g") for c in "xyz"], 1)
    assert np.allclose(now, E, atol=1e-9)
    assert eng.anim_fix_flips("g") == {"channels": 0, "keys_fixed": 0}


def test_bake_takes_modifiers_in(eng):
    eng.anim_set_channel("t/translate.x", modifiers=[{"type": "spring", "frames": 10}])
    was = played(eng, "translate.x", range(81))
    steps = len(eng._undo)
    eng.anim_bake_channels("t/translate.x", end=80)
    assert np.allclose(played(eng, "translate.x", range(81)), was, atol=1e-9)
    assert not eng.get_animation("t")["channels"]["translate.x"].get("modifiers") and len(eng._undo) == steps + 1


def test_scene_channels_too(eng):
    for f in range(20):
        eng.anim_set_key("wind/strength", f, float(f % 2))
    eng.anim_set_channel("wind/strength", modifiers=[{"type": "limits", "max": 5.0}])
    eng.anim_smooth("wind/strength", sigma=3.0, width=9)
    ch = eng.scene.anim["channels"]["wind/strength"]
    assert ch["modifiers"] and np.ptp([K.value(k) for k in ch["keys"]][5:15]) < 0.1


KINDS = ("smooth", "bezier", "linear", "ease", "sine", "constant")


@pytest.mark.parametrize("kind", KINDS)
def test_fewer_keys_in_a_part_leave_the_rest_alone(kind):
    e = Engine()
    e.create_node("transform_geometry", name="t")
    r = np.random.default_rng(3)
    keys = [[f, float(np.sin(f / 9.0) + 0.05 * r.normal()), kind if f < 18 or f > 40 else "smooth"] for f in range(0, 61, 2)]
    e.set_keyframes("t", "translate", keys, component="x")
    fine = np.arange(0, 60.01, 0.25)
    was = played(e, "translate.x", fine)
    got = e.anim_decimate("t", allowed=0.15, start=17, end=43)
    now, inside = played(e, "translate.x", fine), (fine >= 18) & (fine <= 42)
    assert got["keys"] < got["keys_before"] - 3
    assert np.abs(now - was)[~inside].max() < 1e-6
    assert np.abs(now - was)[inside].max() <= 0.15 + 1e-6, "between the frames too"


def test_a_curve_held_at_a_frame_is_the_same_curve():
    r = np.random.default_rng(5)
    for kind in ("smooth", "bezier", "linear", "constant", "ease"):
        keys = [K.make(float(f), [float(v) for v in r.normal(size=2)], kind) for f in (0, 7, 10, 24, 31)]
        for f in (0, 3.5, 7, 12.25, 24, 30.9, 31):
            new = C.held_at(keys, f)
            assert any(abs(K.frame(k) - f) < 1e-9 for k in new)
            for x in np.arange(0, 31.01, 0.3):
                assert np.allclose(C.value_at(new, x), C.value_at(keys, x), atol=1e-6), (kind, f, x)


def test_noise_is_as_near_between_the_frames(eng):
    r = np.random.default_rng(0)
    eng.set_keyframes("t", "translate", [[f, float(v), "linear"] for f, v in enumerate(r.normal(size=61) * 3)], component="z")
    fine = np.arange(0, 60.01, 0.25)
    was = played(eng, "translate.z", fine)
    eng.anim_decimate("t/translate.z", allowed=0.5)
    assert np.abs(played(eng, "translate.z", fine) - was).max() <= 0.5 + 1e-6


def test_flips_in_a_part_do_not_move_to_its_end(eng):
    eng.create_node("transform_geometry", name="g")
    eng.set_keyframes("g", "rotate", [[10 * i, v, "linear"] for i, v in enumerate((0.0, 20.0, 390.0, 400.0, 410.0))], component="z")
    assert eng.anim_fix_flips("g", start=10, end=30)["keys_fixed"] == 2
    assert played(eng, "rotate.z", range(0, 41, 10), "g").tolist() == [0.0, 20.0, 30.0, 40.0, 50.0]


def test_flips_turn_the_handles_of_y_over(eng):
    E = np.array([[0.0, 10.0, 0.0], [10.0, 30.0, 5.0], [20.0, 50.0, 10.0], [30.0, 60.0, 20.0]])
    slope = [2.0, 3.0, 1.0]
    bad, turned = E.copy(), [1.0, 1.0, 1.0]
    bad[2] = [E[2, 0] + 180, 180 - E[2, 1], E[2, 2] + 180]
    eng.create_node("transform_geometry", name="g")
    for i, c in enumerate("xyz"):
        for name, Y in (("g", bad),):
            ks = []
            for n in range(4):
                s = slope[i] * (-1.0 if i == 1 and n == 2 else 1.0) * turned[i]
                ks.append(K.make(10.0 * n, float(Y[n, i]), "bezier", hl=[-3.0, -3.0 * s], hr=[3.0, 3.0 * s], ht="aligned"))
            eng.set_keyframes(name, "rotate", ks, component=c)
    eng.anim_fix_flips("g")
    want = [K.make(10.0 * n, float(E[n, 1]), "bezier", hl=[-3.0, -9.0], hr=[3.0, 9.0], ht="aligned") for n in range(4)]
    fine = np.arange(0, 30.1, 0.5)
    assert np.allclose(played(eng, "rotate.y", fine, "g"), [C.value_at(want, float(f)) for f in fine], atol=1e-9)


def test_bake_takes_an_expression_in(eng):
    eng.create_node("transform_geometry", name="g")
    eng.set_keyframes("g", "translate", [[0, 0.0, "linear"], [10, 10.0, "linear"]], component="x")
    eng.set_expression("g", "translate", "value * 2", "x")
    eng.anim_set_channel("g/translate.x", modifiers=[{"type": "limits", "max": 12.0}])
    was = [eng.evaluate_param("g", "translate", frame=float(f)) for f in range(11)]
    n = len(eng._undo)
    eng.anim_bake_channels("g/translate.x")
    assert [eng.evaluate_param("g", "translate", frame=float(f)) for f in range(11)] == was and len(eng._undo) == n + 1
    assert not (eng.scene.graph["nodes"]["g"].get("expr") or {}).get("translate.x")
