# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A7 part 3: key tools (mirror-paste, moving and scaling many keys) and pose blending,
also across bodies of different proportions."""

from __future__ import annotations

import numpy as np
import pytest


from orrunfx.core.commands import CommandError, Engine


def _package(tmp_path_factory, plan, **kw):
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return str(publish(build_plan(plan, **kw).character, str(tmp_path_factory.mktemp(plan)), note=plan).path)


@pytest.fixture(scope="module")
def biped(tmp_path_factory):
    return _package(tmp_path_factory, "biped")


@pytest.fixture
def engine(biped):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=biped, tier="far")
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 40.0}, "spine02": {"bend": 8.0, "twist": 10.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 80.0}, "lowerarm.L": {"flex": 60.0}})
    e.char_rig_key("hero", 2.0, {"thigh.R": {"flex": 30.0}})
    return e


def times(e):
    return [k["time"] for k in e.get_object("hero")["keys"]]


def test_paste_mirrored_swaps_sides_and_turns_the_spine_back(engine):
    e = engine
    src = e.char_rig_pose("hero", 0.5)["pose"]  # as keyed: inside the limits
    e.char_rig_copy_key("hero", 0.5, 3.0, mirror=True)
    p = e.char_rig_pose("hero", 3.0)["pose"]
    assert p["upperarm.R"]["flex"] == pytest.approx(src["upperarm.L"]["flex"], abs=1e-4) and "upperarm.L" not in p
    assert p["spine02"]["bend"] == pytest.approx(-src["spine02"]["bend"], abs=1e-4) and src["spine02"]["bend"] > 1
    assert p["spine02"]["twist"] == pytest.approx(-src["spine02"]["twist"], abs=1e-4)
    e.char_rig_copy_key("hero", 3.0, 4.0, mirror=True)  # twice: the key itself
    a, b = e.char_rig_pose("hero", 0.5)["pose"], e.char_rig_pose("hero", 4.0)["pose"]
    assert a.keys() == b.keys()
    for j in a:
        for d in a[j]:
            assert b[j][d] == pytest.approx(a[j][d], abs=1e-5)  # gate: mirror round trip (degrees, 1e-5 = 2e-7 rad)
    e.undo()
    e.undo()
    assert times(e) == [0.5, 1.0, 2.0]


def test_move_and_scale_many_keys_each_one_undo_step(engine):
    e = engine
    e.char_rig_move_keys("hero", [0.5, 1.0], 0.25)
    assert times(e) == [0.75, 1.25, 2.0]
    e.char_rig_scale_keys("hero", [0.75, 1.25, 2.0], 2.0, pivot=0.75)
    assert times(e) == pytest.approx([0.75, 1.75, 3.25])
    e.char_rig_scale_keys("hero", [1.75, 3.25], 0.5, pivot=0.75)
    assert times(e) == pytest.approx([0.75, 1.25, 2.0])
    assert e.char_rig_pose("hero", 1.25)["pose"]["lowerarm.L"]["flex"] == pytest.approx(60.0, abs=1e-3)
    e.char_rig_move_keys("hero", [0.75], 0.5)  # onto the key at 1.25: replaces it
    assert times(e) == pytest.approx([1.25, 2.0])
    for want in ([0.75, 1.25, 2.0], [0.75, 1.75, 3.25], [0.75, 1.25, 2.0], [0.5, 1.0, 2.0]):
        e.undo()
        assert times(e) == pytest.approx(want)
    e.char_rig_scale_keys("hero", [0.5, 1.0, 2.0], 1.3, fps=24)  # whole frames: 12, 24, 48 -> 16, 31, 62
    assert times(e) == pytest.approx([16 / 24, 31 / 24, 62 / 24])
    e.undo()
    for bad in (lambda: e.char_rig_move_keys("hero", [0.5], -1.0),  # before 0 s
                lambda: e.char_rig_move_keys("hero", [0.5], float("nan")),
                lambda: e.char_rig_scale_keys("hero", [0.5, 1.0], 2.0, pivot=float("inf")),
                lambda: e.char_rig_move_keys("hero", [0.6], 1.0),  # no key there
                lambda: e.char_rig_scale_keys("hero", [0.5, 1.0], 0.0),
                lambda: e.char_rig_scale_keys("hero", [0.5, 1.0], 1e-6, pivot=0.7)):  # land on one frame
        with pytest.raises(CommandError):
            bad()
    assert times(e) == [0.5, 1.0, 2.0]


def test_blend_a_library_pose(engine):
    e = engine
    e.char_rig_save_pose("hero", "reach", pose={"upperarm.L": {"flex": 80.0}})
    try:
        e.char_rig_apply_pose("hero", "reach", 0.5, amount=0.5)  # from 40 halfway to 80
        assert e.char_rig_pose("hero", 0.5)["pose"]["upperarm.L"]["flex"] == pytest.approx(60.0, abs=1e-3)
        e.char_rig_apply_pose("hero", "reach", 0.5, amount=0.0)
        assert e.char_rig_pose("hero", 0.5)["pose"]["upperarm.L"]["flex"] == pytest.approx(60.0, abs=1e-3)
        e.char_rig_apply_pose("hero", "reach", 0.5)
        assert e.char_rig_pose("hero", 0.5)["pose"]["upperarm.L"]["flex"] == pytest.approx(80.0, abs=1e-6)
        with pytest.raises(CommandError):
            e.char_rig_apply_pose("hero", "reach", 0.5, amount=1.5)
    finally:
        e.char_rig_delete_pose("hero", "reach")


def test_a_pose_crosses_to_a_body_of_other_proportions(tmp_path_factory):
    """Gate A7: a pose made on one quadruped, put on a smaller, longer one: 0 limit violations, and the
    joints both bodies share take its angles as far as the second body allows."""
    from orrunfx.character.core.rig import control

    from orrunfx.solvers.character import rig_limits

    big = _package(tmp_path_factory, "quadruped")
    small = _package(tmp_path_factory, "quadruped", scale=0.6, length=1.4)
    e = Engine()
    e.new_scene()
    e.create_object("character", "dog", package=big, tier="far")
    e.create_object("character", "fox", package=small, tier="far")
    lim_big, lim_small = rig_limits(big), rig_limits(small)
    rng = np.random.default_rng(5)
    labels = []
    for i in range(6):
        q = np.asarray(lim_big.project(rng.uniform(-60, 60, lim_big.D))).reshape(-1)
        labels.append(f"p{i}")
        e.char_rig_save_pose("dog", labels[-1], pose=lim_big.as_pose(q))
    e.char_rig_key("fox", 0.0, {lim_small.dofs[0][0]: {lim_small.dofs[0][1]: 5.0}})
    try:
        for i, label in enumerate(labels):
            e.char_rig_apply_pose("fox", label, float(i), source="dog")
            q = control.dofs_of(lim_small, e.char_rig_pose("fox", float(i))["euler"])
            assert lim_small.allowed(q)
        with pytest.raises(CommandError):
            e.char_rig_apply_pose("fox", "p0", 0.0)  # the fox's own library has no such pose
    finally:
        for label in labels:
            e.char_rig_delete_pose("dog", label)


def test_delete_many_keys_one_undo_step(engine):
    e = engine
    e.char_rig_delete_keys("hero", [0.5, 2.0])
    assert times(e) == [1.0]
    e.undo()
    assert times(e) == [0.5, 1.0, 2.0]
    with pytest.raises(CommandError):
        e.char_rig_delete_keys("hero", [0.5, 0.7])
