# SPDX-License-Identifier: GPL-3.0-or-later
import json

import numpy as np
import pytest
from orrunfx_package_check import validate_path
from pxr import Usd, UsdGeom, UsdSkel

from orrunfx.character.core import conventions as C
from orrunfx.character.core.package import publish
from orrunfx.character.core.skeleton import anny_joint_names, anny_joints, joint_paths
from orrunfx.character.core.skinning import axis_angle, lbs, rotate_about_joint, world_transforms
from orrunfx.character.core.stub import stub_arm


@pytest.fixture
def published(tmp_path):
    ch = stub_arm()
    return ch, publish(ch, tmp_path, note="test", date="2026-12-11T00:00:00Z")


def test_anny_skeleton_has_104_joints_parents_first():
    js = anny_joints()
    assert len(js) == 104
    seen = set()
    for name, parent in js:
        assert parent is None or parent in seen
        seen.add(name)
    names = anny_joint_names()
    assert "upperarm01.L" in names and "upperarm01.R" in names
    paths = joint_paths(names, [names.index(p) if p else -1 for _, p in js])
    assert UsdSkel.Topology(paths).Validate()[0]


def test_package_layout_and_conventions(published):
    ch, pub = published
    vdir = pub.path.parent
    assert pub.version == "stub_arm_v001"
    assert sorted(p.name for p in vdir.iterdir()) == sorted(
        ["stub_arm.usda", "geo.usda", "rig.usda", "anatomy.usda"]
    )
    stage = Usd.Stage.Open(str(pub.path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    root = stage.GetDefaultPrim()
    assert root.GetPath() == "/StubArm" and root.IsA(UsdSkel.Root)
    assert root.GetAttribute("splatchar:format").Get() == C.FORMAT == "splatchar.package/1"
    assert root.GetAttribute("insideout:measure:height_cm").Get() == pytest.approx(175.0)
    proxy = stage.GetPrimAtPath("/StubArm/Geo/Body_Proxy")
    assert proxy.GetAttribute("insideout:collider").Get() is True
    assert len(UsdGeom.Mesh(proxy).GetPointsAttr().Get()) == len(ch.body.points)  # inherits the body
    assert root.GetAttribute("splatchar:bodyModel").Get() == "stub"
    versions = json.loads((vdir.parent / "versions.json").read_text())
    assert versions["format"] == C.FORMAT and versions["versions"][0]["version"] == pub.version


def test_stub_validates_clean(published):
    _, pub = published
    issues = validate_path(pub.path)
    assert [i for i in issues if i.severity == "error"] == []


def test_pixar_skinning_matches_ours(published):
    ch, pub = published
    stage = Usd.Stage.Open(str(pub.path))
    elbow = axis_angle([0, 1, 0], np.radians(-80))
    local = rotate_about_joint(ch.skeleton, {"lowerarm01.L": elbow})
    world = world_transforms(ch.skeleton, local)
    ours = lbs(ch.body.points, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, world)
    # pose the same way through UsdSkel
    from pxr import Gf, Vt

    anim = UsdSkel.Animation.Define(stage, "/StubArm/Anim")
    skel = UsdSkel.Skeleton(stage.GetPrimAtPath("/StubArm/Skel"))
    anim.CreateJointsAttr(skel.GetJointsAttr().Get())
    rot, tr = [], []
    for m in local:
        rot.append(Gf.Quatf(Gf.Matrix4d(m.T.tolist()).ExtractRotationQuat()))
        tr.append(Gf.Vec3f(*m[:3, 3].tolist()))
    anim.CreateRotationsAttr(Vt.QuatfArray(rot))
    anim.CreateTranslationsAttr(Vt.Vec3fArray(tr))
    anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(local)))
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetPrimAtPath("/StubArm"))
    cache.Populate(root, Usd.TraverseInstanceProxies())
    skq = cache.GetSkelQuery(skel)
    body = stage.GetPrimAtPath("/StubArm/Geo/Body")
    sq = cache.GetSkinningQuery(body)
    xf = skq.ComputeSkinningTransforms(Usd.TimeCode.Default())
    pts = Vt.Vec3fArray(UsdGeom.Mesh(body).GetPointsAttr().Get())
    assert sq.ComputeSkinnedPoints(xf, pts, Usd.TimeCode.Default())
    np.testing.assert_allclose(np.asarray(pts), ours, atol=1e-4)


def test_breaking_change_is_refused(tmp_path):
    ch = stub_arm()
    publish(ch, tmp_path)
    smaller = stub_arm(rings=20)
    with pytest.raises(ValueError, match="topology"):
        publish(smaller, tmp_path, allow_breaking=False)
    pub = publish(smaller, tmp_path, allow_breaking=True)
    assert pub.number == 2 and pub.breaking


@pytest.mark.parametrize("name", ["日本", "?", "__"])
def test_a_name_with_no_latin_letters_still_makes_a_package(tmp_path, name):
    ch = stub_arm()
    ch.name = name
    pub = publish(ch, tmp_path, note="test", date="2026-12-11T00:00:00Z")
    assert pub.path.name == "character.usda" and Usd.Stage.Open(str(pub.path)).GetDefaultPrim()
