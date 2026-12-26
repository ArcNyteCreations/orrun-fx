# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A8 part 3: USD skeletal animation in (char_rig_motion_limbs / char_rig_import_motion), follow-
through for tails and spare limbs, and the batched key work that makes long clips quick.

The reference for the USD reader is the BVH reader: the same walk written as a BVH file (Z up, metres) and as a
UsdSkel animation the way most tools write one (Y up, centimetres, joint paths, 30 fps) must give the same keys."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pxr")

from orrunfx_testing import fbx
from orrunfx.core.commands import CommandError, Engine

FPS = 30.0
FRAMES = 60


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    """Our biped's turning walk as a BVH file and as a USD file (Y up, centimetres), and a USD file whose skeleton
    has no animation."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel
    from orrunfx.character.core.rig import build_plan
    from orrunfx.character.core.rig.bvh import Y_UP, write_bvh
    from orrunfx.character.core.rig.limits import JointLimits
    from orrunfx_walk import clip_of, walk
    from orrunfx.character.core.skeleton import joint_paths

    d = tmp_path_factory.mktemp("usdmotion")
    lim = JointLimits(build_plan("biped").character)
    w = walk(lim, frames=FRAMES, fps=FPS, turn=30.0)
    clip = clip_of(lim, w.q, w.root, w.yaw, FPS)
    (d / "walk.bvh").write_text(write_bvh(clip))

    R, t = clip.world()  # (F, J, 3, 3), (F, J, 3): Z up, metres
    M = Y_UP.T  # Z up -> Y up
    R = np.einsum("ab,fjbc,cd->fjad", M, R, M.T)
    t = 100.0 * np.einsum("ab,fjb->fja", M, t)  # centimetres
    par = np.asarray(clip.parents)
    paths = joint_paths(list(clip.names), list(clip.parents))

    def local(Rf, tf):
        out = []
        for j, p in enumerate(par):
            if p < 0:
                Rl, tl = Rf[j], tf[j]
            else:
                Rl, tl = Rf[p].T @ Rf[j], Rf[p].T @ (tf[j] - tf[p])
            m = np.eye(4)
            m[:3, :3], m[3, :3] = Rl.T, tl  # USD: row vectors
            out.append(Gf.Matrix4d(m.tolist()))
        return out

    rest_t = 100.0 * (clip.rest() @ M.T)
    rest_local = local(np.broadcast_to(np.eye(3), (len(par), 3, 3)), rest_t)
    rest_world = []
    for j in range(len(par)):
        m = np.eye(4)
        m[3, :3] = rest_t[j]
        rest_world.append(Gf.Matrix4d(m.tolist()))

    def write(path, animated=True):
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        stage.SetTimeCodesPerSecond(FPS)
        stage.SetFramesPerSecond(FPS)
        stage.SetStartTimeCode(1)
        stage.SetEndTimeCode(FRAMES)
        UsdSkel.Root.Define(stage, "/Walker")
        skel = UsdSkel.Skeleton.Define(stage, "/Walker/Skel")
        skel.CreateJointsAttr(paths)
        skel.CreateRestTransformsAttr(rest_local)
        skel.CreateBindTransformsAttr(rest_world)
        if animated:
            anim = UsdSkel.Animation.Define(stage, "/Walker/Skel/Anim")
            anim.CreateJointsAttr(paths)
            for f in range(FRAMES):
                anim.SetTransforms(local(R[f], t[f]), Usd.TimeCode(f + 1))
            UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([Sdf.Path("/Walker/Skel/Anim")])
        stage.GetRootLayer().Save()
        return str(path)

    return {"bvh": str(d / "walk.bvh"), "usd": write(d / "walk.usda"), "still": write(d / "still.usda", False)}


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return {p: str(publish(build_plan(p).character, str(tmp_path_factory.mktemp(p)), note=p).path)
            for p in ("biped", "quadruped", "winged")}  # fmt: skip


def engine(package):
    e = Engine()
    e.new_scene()
    e.scene.settings.fps = FPS
    e.create_object("character", "hero", package=package, tier="far")
    return e


def test_usd_limbs_units_and_axes_from_the_stage(packages, clips):
    e = engine(packages["quadruped"])
    info = e.char_rig_motion_limbs("hero", clips["usd"])
    assert info["kind"] == "usd" and info["skeleton"] == "/Walker/Skel" and info["skeletons"] == ["/Walker/Skel"]
    assert info["unit"] == 0.01 and info["up"] == "y"  # the stage's own metersPerUnit and upAxis
    assert info["frames"] == FRAMES and info["fps"] == FPS
    assert {s["key"] for s in info["source"]} == {"leg.L.0", "leg.R.0", "arm.L.0", "arm.R.0"}
    assert info["mapping"]["leg.L.1"] == ["leg.L.0", 0.25]
    assert [t["key"] for t in info["tails"]] == ["tail.0"] and info["tails"][0]["joints"][0] == "tail01"
    with pytest.raises(CommandError, match="no animated skeleton"):
        e.char_rig_motion_limbs("hero", clips["still"])
    with pytest.raises(CommandError, match="no animated skeleton 'Nope'"):
        e.char_rig_motion_limbs("hero", clips["usd"], prim="Nope")
    with pytest.raises(CommandError, match="BVH, FBX, glTF or USD"):
        e.char_rig_motion_limbs("hero", clips["usd"].replace(".usda", ".mov"))


@pytest.mark.parametrize("ext", [fbx(), "glb"])
def test_fbx_and_gltf_motion_is_the_usd_motion(packages, clips, tmp_path, ext):
    """The same walk through FBX and glTF gives the keys the USD file gives (docs/plans/file-interchange.md)."""
    from orrunfx import interchange as X

    d = X.read(clips["usd"])
    p = tmp_path / f"walk.{ext}"
    X.write(d, p)
    a, b = engine(packages["biped"]), engine(packages["biped"])
    info = b.char_rig_motion_limbs("hero", str(p))
    assert info["kind"] == ("fbx" if ext == "fbx" else "gltf") and info["frames"] == FRAMES and info["unit"] == 1.0
    a.char_rig_import_motion("hero", clips["usd"], follow=0.0)
    b.char_rig_import_motion("hero", str(p), follow=0.0)
    ka, kb = a.scene.characters[0].keys, b.scene.characters[0].keys
    assert len(ka) == len(kb)
    for x, y in zip(ka, kb, strict=True):
        assert abs(x.time - y.time) < 1e-6 and x.pose.keys() == y.pose.keys()
        for j in x.pose:
            off = (np.array(x.pose[j]) - np.array(y.pose[j]) + 180.0) % 360.0 - 180.0
            assert np.abs(off).max() < 0.5, j


@pytest.mark.parametrize("ext", [fbx(), "glb", "usdc", "abc"])
def test_a_character_goes_out_with_its_skeleton(packages, tmp_path, ext):
    """export_scene: the joints stand where the recording has them, and the skin follows them by the package's weights
    (Alembic holds no skeleton: there the recorded skin itself)."""
    from orrunfx import interchange as X
    from orrunfx.interchange import model as M
    from orrunfx.solvers.character import load_character

    e = engine(packages["biped"])
    ch = load_character(e.scene.characters[0])
    arm = next(j for j in ch.skeleton.joints if "upperarm" in j)
    e.set_param("hero", "keys", [{"time": 0.0, "pose": {}}, {"time": 0.1, "pose": {arm: [0.0, 40.0, 0.0]}}])
    e.start_recording()
    e.step(3)
    out = e.export_scene(str(tmp_path / f"c.{ext}"), skeletons="on")
    d = X.read(tmp_path / f"c.{ext}")
    rec = e.recorder.frames
    if ext == "abc":
        skin = next(i for i, n in enumerate(d.nodes) if n.name == "hero_skin")
        assert np.abs(d.world_points(skin) - np.stack([f["skins"]["hero"] for f in rec])).max() < 1e-5
        return
    assert any("skeleton" in n for n in out["notes"])
    i = next(i for i, n in enumerate(d.nodes) if isinstance(n.data, M.Skeleton))
    sk = d.nodes[i].data
    want = np.stack([f["joints"]["hero"] for f in rec])
    got = M.moved(np.broadcast_to(d.world(i), (len(rec), 4, 4)), sk.posed()[..., :3, 3])
    order = [sk.names.index(j) for j in ch.skeleton.joints]
    assert np.abs(got[:, order] - want[:, :, :3, 3]).max() < 1e-4
    skin = next(i for i, n in enumerate(d.nodes) if isinstance(n.data, M.Mesh))
    m = want @ np.linalg.inv(ch.skeleton.bind)
    b = ch.body
    rest = np.c_[b.points, np.ones(len(b.points))]
    w = b.joint_weights / b.joint_weights.sum(1, keepdims=True)
    posed = np.einsum("nk,fnkab,nb->fna", w, m[:, b.joint_indices], rest)[..., :3]
    p = d.world_points(skin)
    for f in range(len(rec)):  # some formats split points, so compare where the corners are
        c = posed[f][b.face_indices]
        q = p[f][d.nodes[skin].data.indices]
        if len(c) == len(q):
            assert np.abs(c - q).max() < 1e-4
        else:
            assert np.abs(c.min(0) - q.min(0)).max() < 1e-4 and np.abs(c.max(0) - q.max(0)).max() < 1e-4


def test_usd_import_matches_the_same_walk_from_bvh(packages, clips):
    """Reference: the same walk read from BVH. Keys at the same times, roots within a millimetre, poses within a
    half a degree (the USD file stores float quaternions), every pose allowed, feet planted."""
    a, b = engine(packages["biped"]), engine(packages["biped"])
    ra = a.char_rig_import_motion("hero", clips["bvh"], follow=0.0)
    rb = b.char_rig_import_motion("hero", clips["usd"], follow=0.0)
    assert ra["imported"] == rb["imported"] == FRAMES
    assert rb["limit_violations"] == 0 and max(rb["foot_slide_mm"].values()) < 8.0
    ka, kb = a.scene.find("hero").keys, b.scene.find("hero").keys
    assert [k.time for k in ka] == pytest.approx([k.time for k in kb])
    root = max(np.abs(np.subtract(x.root, y.root)[:3]).max() for x, y in zip(ka, kb, strict=True))
    turn = max(abs(x.root[3] - y.root[3]) for x, y in zip(ka, kb, strict=True))
    assert root < 1e-3 and turn < 0.1
    worst = max(abs(float(u) - float(v)) for x, y in zip(ka, kb, strict=True) for j in x.pose
                for u, v in zip(x.pose[j], y.pose.get(j, [0.0, 0.0, 0.0]), strict=True))  # fmt: skip
    assert worst < 0.5
    e = engine(packages["biped"])
    e.char_rig_import_motion("hero", clips["usd"])
    assert e.undo() and not e.scene.find("hero").keys  # one undo step


def test_tail_follows_through_and_stays_in_limits(packages, clips):
    """A quadruped under the human walk: with follow-through its tail swings off where the body would carry it
    (the keyed tail without it), every pose still allowed; follow 0 leaves the tail as keyed."""
    from orrunfx.character.core.rig.limits import JointLimits  # noqa: F401 - the package is there

    from orrunfx.solvers.character import rig_limits

    e = engine(packages["quadruped"])
    stiff = e.char_rig_import_motion("hero", clips["usd"], follow=0.0)
    keys0 = [dict(k.pose) for k in e.scene.find("hero").keys]
    loose = e.char_rig_import_motion("hero", clips["usd"], follow=0.8)
    keys1 = [dict(k.pose) for k in e.scene.find("hero").keys]
    assert stiff["follow_m"] == {} and loose["follow_m"]["tail.0"] > 0.005
    assert loose["limit_violations"] == 0
    lim = rig_limits(packages["quadruped"])
    tail = [j for j in lim.sk.joints if j.startswith("tail") and j != "tail_end"]
    moved = max(abs(float(u) - float(v)) for x, y in zip(keys0, keys1, strict=True) for j in tail
                for u, v in zip(x.get(j, [0, 0, 0]), y.get(j, [0, 0, 0]), strict=True))  # fmt: skip
    assert moved > 0.5  # degrees: the tail's keys changed
    legs = [j for j in lim.sk.joints if j.startswith(("hip", "knee", "thigh", "shin", "foot"))]
    same = max((abs(float(u) - float(v)) for x, y in zip(keys0, keys1, strict=True) for j in legs if j in x
                for u, v in zip(x[j], y.get(j, [0, 0, 0]), strict=True)), default=0.0)  # fmt: skip
    assert same < 1e-6  # the legs are the clip's, untouched
    with pytest.raises(CommandError, match="follow"):
        e.char_rig_import_motion("hero", clips["usd"], follow=1.5)


def test_wings_follow_through_under_a_human_clip(packages, clips):
    """A winged biped: the human arms drive its arms (the pair most like them), its wings swing after the body;
    a leg may not be mapped to follow."""
    e = engine(packages["winged"])
    info = e.char_rig_motion_limbs("hero", clips["usd"])
    assert info["mapping"]["arm.L.0"] == ["follow", 0.0] and info["mapping"]["arm.L.1"] == ["arm.L.0", 0.0]
    r = e.char_rig_import_motion("hero", clips["usd"], follow=0.7)
    assert r["follow_m"]["arm.L.0"] > 0.005 and r["follow_m"]["arm.R.0"] > 0.005 and r["limit_violations"] == 0
    with pytest.raises(CommandError, match="cannot follow through"):
        e.char_rig_import_motion("hero", clips["usd"], mapping={"leg.L.0": "follow", "leg.R.0": ["leg.R.0", 0.0]})


def test_old_bvh_commands_keep_their_behaviour(packages, clips):
    """char_rig_import_bvh is char_rig_import_motion without follow-through, and also reads USD."""
    e = engine(packages["quadruped"])
    r = e.char_rig_import_bvh("hero", clips["usd"])
    assert r["follow_m"] == {} and r["imported"] == FRAMES
    assert e.char_rig_bvh_limbs("hero", clips["bvh"])["kind"] == "bvh"


def test_batched_key_work_matches_one_at_a_time(packages):
    """The batched Euler <-> degrees of freedom and limit checks (what makes a long import quick) give what the
    one-pose functions give."""
    from orrunfx.character.core.rig import control

    from orrunfx.solvers.character import rig_limits

    lim = rig_limits(packages["winged"])
    rng = np.random.default_rng(3)
    Q = np.array([lim.project(rng.uniform(lim.range_lo, lim.range_hi)) for _ in range(12)])
    Q[2] = 0.0
    E = control.euler_of_many(lim, Q)
    for q, e in zip(Q, E, strict=True):
        one = control.euler_of(lim, q)
        assert one.keys() == e.keys() and all(np.allclose(one[j], e[j], atol=1e-9) for j in one)
    B = control.dofs_of_many(lim, E)
    for e, b in zip(E, B, strict=True):
        assert np.allclose(control.dofs_of(lim, e), b, atol=1e-9)
    many = control.reach_many(lim, Q)
    for q, m in zip(Q, many, strict=True):
        one = control.reach(lim, q)
        assert one.keys() == m.keys()
        assert all(abs(one[j]["margin"] - m[j]["margin"]) < 1e-5 and one[j]["why"] == m[j]["why"] for j in one)
