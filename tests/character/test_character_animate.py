# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A7: animating a character (key edits, pose library, blended poses, skeleton bake to USD)."""

from __future__ import annotations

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


def times(e):
    return [k["time"] for k in e.get_object("hero")["keys"]]


def test_pose_blends_between_keys_as_it_plays(engine):
    from orrunfx.solvers.character import pose_at

    mid = engine.char_rig_pose("hero", 0.75)
    assert not mid["keyed"] and 40.0 < mid["pose"]["upperarm.L"]["flex"] < 80.0
    want = pose_at(engine.scene.find("hero"), 0.75)
    assert np.allclose(mid["euler"]["upperarm.L"], want["upperarm.L"])
    assert engine.char_rig_pose("hero", 2.0)["pose"]["lowerarm.L"]["flex"] == pytest.approx(60.0, abs=1e-2)


def test_dope_sheet_rows_and_room(engine):
    info = engine.char_rig_keys("hero")
    assert [k["time"] for k in info["keys"]] == [0.5, 1.0]
    assert info["joints"] == ["upperarm.L", "lowerarm.L"]  # skeleton order
    first, second = info["keys"]
    assert first["joints"] == ["upperarm.L"] and set(second["joints"]) == {"upperarm.L", "lowerarm.L"}
    assert info["limbs"] == [{"name": info["limbs"][0]["name"], "joints": ["upperarm.L", "lowerarm.L"]}]
    assert 0.0 <= second["room"] <= 1.0 and set(second["joint_room"]) == set(second["joints"])
    if second["room"] < 1.0:  # the tightest joint is named, with its cause in plain words
        assert second["tightest"] and second["why"]


def test_move_copy_delete_keys_each_one_undo_step(engine):
    e = engine
    e.char_rig_move_key("hero", 0.5, 0.25)
    assert times(e) == [0.25, 1.0]
    e.char_rig_copy_key("hero", 1.0, 2.0)
    assert times(e) == [0.25, 1.0, 2.0]
    assert e.get_object("hero")["keys"][2]["pose"] == e.get_object("hero")["keys"][1]["pose"]
    e.char_rig_move_key("hero", 2.0, 1.0)  # onto another key: replaces it
    assert times(e) == [0.25, 1.0]
    e.char_rig_delete_key("hero", 0.25)
    assert times(e) == [1.0]
    for want in ([0.25, 1.0], [0.25, 1.0, 2.0], [0.25, 1.0], [0.5, 1.0]):
        e.undo()
        assert times(e) == want
    with pytest.raises(CommandError):
        e.char_rig_delete_key("hero", 0.75)
    with pytest.raises(CommandError):
        e.char_rig_move_key("hero", 0.5, -1.0)


def test_pose_library_round_trip(engine, package, tmp_path):
    e = engine
    out = e.char_rig_save_pose("hero", "reach up", 1.0)
    assert out["poses"] == ["reach up"] and out["joints"] == 2
    assert "reach up" in e.char_rig_poses("hero")["poses"]
    e.char_rig_apply_pose("hero", "reach up", 3.0)
    assert times(e) == [0.5, 1.0, 3.0]
    a = e.char_rig_pose("hero", 1.0)["pose"]
    b = e.char_rig_pose("hero", 3.0)["pose"]
    for j in a:
        for d in a[j]:
            assert a[j][d] == pytest.approx(b[j][d], abs=1e-2)
    # a library is per body: a second scene with the same package sees it
    f = Engine()
    f.new_scene()
    f.create_object("character", "other", package=package)
    assert "reach up" in f.char_rig_poses("other")["poses"]
    # an explicit pose (the Pose tool's controls) is saved inside the limits
    e.char_rig_save_pose("hero", "wild", pose={"lowerarm.L": {"flex": 400.0}})
    e.char_rig_apply_pose("hero", "wild", 4.0)
    assert e.char_rig_pose("hero", 4.0)["pose"]["lowerarm.L"]["flex"] < 180.0
    e.char_rig_delete_pose("hero", "wild")
    e.char_rig_delete_pose("hero", "reach up")
    assert e.char_rig_poses("hero")["poses"] == []
    with pytest.raises(CommandError):
        e.char_rig_apply_pose("hero", "reach up", 0.0)
    with pytest.raises(CommandError):
        e.char_rig_save_pose("hero", "  ", 0.0)


def test_bake_writes_the_skeleton_as_usdskel(engine, tmp_path):
    """The crash-safe frame cache records each frame's skeleton; the USD bake turns it into a UsdSkel
    animation whose joints land where the solver had them."""
    from pxr import Usd, UsdGeom, UsdSkel

    from orrunfx.core.cache import _DiskFrames

    e = engine
    out = e.bake(6, path=str(tmp_path / "shot.orc"))
    assert out["status"] == "done"
    e.export_cache(str(tmp_path / "shot.usda"))
    stage = Usd.Stage.Open(str(tmp_path / "shot.usda"))
    skels = [p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    assert len(skels) == 1
    query = UsdSkel.Cache().GetSkelQuery(UsdSkel.Skeleton(skels[0]))
    assert query and query.GetAnimQuery()
    frames = _DiskFrames(tmp_path / "shot.orc")
    for i in (0, len(frames) - 1):
        f = frames[i]
        got = query.ComputeJointWorldTransforms(UsdGeom.XformCache(Usd.TimeCode(f["frame"])))
        usd = np.array([np.array(m).T for m in got])
        assert np.abs(usd - f["joints"]["hero"]).max() < 1e-5


def test_a_damaged_pose_library_is_never_wiped(engine, package):
    from orrunfx.character.commands import _library_path

    e = engine
    path = _library_path(package)
    assert path.name.endswith(".poses.json") and path.name.startswith(type(path)(package).name)
    e.char_rig_save_pose("hero", " kept ", 1.0)
    assert "kept" in e.char_rig_poses("hero")["poses"]
    e.char_rig_apply_pose("hero", "kept ", 2.0)  # names are trimmed everywhere
    good = path.read_text(encoding="utf-8")
    path.write_text(good[: len(good) // 2], encoding="utf-8")  # cut short, as by a crash or a bad edit
    assert e.char_rig_poses("hero")["poses"] == []  # reads as empty...
    with pytest.raises(CommandError):
        e.char_rig_save_pose("hero", "new", 1.0)  # ...but a save refuses to overwrite it
    assert path.read_text(encoding="utf-8") == good[: len(good) // 2]
    path.unlink()


def _twisty(e):
    """Two allowed keys whose plain Euler in-betweens leave the body's limits (found by a seeded search)."""
    from splatchar.rig import control

    from orrunfx.solvers.character import rig_limits

    lim = rig_limits(e.get_object("hero")["package"])
    rng = np.random.default_rng(1)
    Q = lim.project(rng.normal(0.0, 50.0, (60, lim.D)))
    for i in range(0, len(Q), 2):
        ea, eb = control.euler_of(lim, Q[i]), control.euler_of(lim, Q[i + 1])
        mid = {j: 0.5 * (np.asarray(ea.get(j, (0, 0, 0))) + np.asarray(eb.get(j, (0, 0, 0)))) for j in set(ea) | set(eb)}
        if not lim.allowed(control.dofs_of(lim, mid)):
            return lim, Q[i], Q[i + 1]
    pytest.skip("no Euler in-between left the limits")


def test_in_betweens_stay_inside_the_limits(engine):
    """Format 3: in-betweens blend the joints' degrees of freedom and come back inside the body's limits
    (old Euler blending left them on a third of random key pairs); keyed frames are the keys themselves."""
    from orrunfx.solvers.character import pose_at

    e = engine
    lim, qa, qb = _twisty(e)
    e.char_rig_key("hero", 0.5, lim.as_pose(qa))
    e.char_rig_key("hero", 1.0, lim.as_pose(qb))
    c = e.scene.find("hero")
    assert c.blend == "limits"
    for t in np.linspace(0.5, 1.0, 11):
        q = lim.vector(e.char_rig_pose("hero", float(t))["pose"])
        assert lim.allowed(q), t
    assert np.allclose(lim.vector(e.char_rig_pose("hero", 1.0)["pose"]), qb, atol=1e-4)
    # the same keys blended the old way leave the limits somewhere along the way
    e.set_param("hero", "blend", "euler")
    from splatchar.rig import control

    c = e.scene.find("hero")
    assert any(not lim.allowed(control.dofs_of(lim, {j: list(v) for j, v in pose_at(c, float(t)).items()}))
               for t in np.linspace(0.5, 1.0, 11))


def test_older_scenes_keep_euler_blending(engine, tmp_path):
    """A format 2 scene loads with blend "euler", so it plays as it was saved; new characters get "limits"."""
    import json
    from pathlib import Path

    old = Path(__file__).parent.parent / "data" / "scenes" / "format2-character-euler-blend.orrun"
    e = Engine()
    e.load_scene(str(old))
    assert e.scene.find("hero").blend == "euler"
    assert engine.scene.find("hero").blend == "limits"
    with pytest.raises((CommandError, ValueError)):
        engine.set_param("hero", "blend", "slerp")
    p = tmp_path / "s.orrun"
    e.save_scene(str(p))
    assert json.loads(p.read_text())["characters"][0]["blend"] == "euler"
