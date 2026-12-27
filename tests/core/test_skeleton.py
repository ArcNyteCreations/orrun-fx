# SPDX-License-Identifier: GPL-3.0-or-later
"""Skeleton schema gates (docs/plans/rig-foundation.md): layering, M1 attachments follow joints, M3 limits through the
new Euler/DOF path, M5/G5 imported body, M6 round trip and rename, M7 subtle layers. References are the character core's own
code (the existing behaviour)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx import skeleton as S
from orrunfx.skeleton import body as B
from orrunfx.skeleton import rotation as R

SRC = Path(__file__).resolve().parents[2] / "src" / "orrunfx"



@pytest.fixture(scope="module")
def ch():
    from orrunfx.character.core.full_body import zanatomy_body

    return zanatomy_body(ligaments=True)


@pytest.fixture(scope="module")
def sk(ch):
    return S.from_character(ch)


@pytest.fixture(scope="module")
def mhr_body(sk):
    from orrunfx.character.core.full_body import mhr_neutral

    _, body, _ = mhr_neutral()
    faces = np.asarray(body.face_indices).reshape(-1, 3)
    return B.BodyMesh(body.points, faces, body.joint_indices, body.joint_weights, list(sk.names))


def test_core_modules_never_import_the_character_core():
    """Layering: the skeleton and animation core stay numpy-only (plan D1)."""
    for pkg in ("skeleton", "anim"):
        for f in sorted((SRC / pkg).glob("*.py")):
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                    [n.module or ""] if isinstance(n, ast.ImportFrom) else []  # fmt: skip
                assert not any("character.core" in x for x in names), f"{f.name} imports the character core"


def anatomical(sk, joint, dof, deg):
    d = next(x for x in sk.joint(joint).dofs if x.name == dof)
    return deg - d.rest


def owner_poses(sk) -> dict[str, dict]:
    """The owner's joint test (PLAN.md section 9) in DOF values: elbow 90, knee 60, shoulder 90 (anatomical), fist."""
    fist = {f"l_{f}{i}": {"flexion": 0.9 * sk.joint(f"l_{f}{i}").dofs[0].max}
            for f in ("index", "middle", "ring", "pinky") for i in (1, 2, 3)}  # fmt: skip
    return {
        "elbow_90": {"l_lowarm": {"flexion": anatomical(sk, "l_lowarm", "flexion", 90)}},
        "knee_60": {"l_lowleg": {"flexion": anatomical(sk, "l_lowleg", "flexion", 60)}},
        "shoulder_90": {"l_uparm": {"abduction": anatomical(sk, "l_uparm", "abduction", 90)}},
        "fist": fist,
    }


def random_poses(sk, n, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({j.name: {d.name: float(rng.uniform(d.min, d.max)) for d in j.dofs}
                    for j in sk.joints if j.dofs and rng.random() < 0.6})  # fmt: skip
    return out


def test_adapter_carries_every_bone_muscle_ligament_and_organ(ch, sk):
    kinds = {a.kind for a in sk.attachments}
    assert kinds == {"bone", "muscle", "ligament", "organ"}
    names = {a.name for a in sk.attachments}
    assert {f"muscle:{m.name}" for m in ch.muscles} <= names
    assert {f"organ:{o.name}" for o in ch.organs} <= names
    assert {f"ligament:{lg.name}" for lg in ch.ligaments} <= names
    chains = sum(len(s.bone_chains) for s in ch.joint_specs)
    assert sum(1 for a in sk.attachments if a.name.startswith("bone:")) == chains > 300  # real bone shapes
    for s in ch.joint_specs:  # DOFs and limits copied as they are
        assert [(d.name, d.axis, d.min, d.max, d.rest) for d in sk.joint(s.joint).dofs] == \
            [(d.name, d.axis, d.min_deg, d.max_deg, d.rest_deg) for d in s.dofs]  # fmt: skip
    assert sk.joint("l_uparm").side == "L" and sk.joint("r_uparm").side == "R" and sk.joint("root").side == "C"
    assert sk.partner("l_uparm") == "r_uparm"


def test_m1_attachments_follow_joints_like_the_character_core(ch, sk):
    """M1: world points of every bone chain, muscle origin/via/insertion, ligament and organ equal the rigid joint
    transform of the stored offset, and the character core's own posed results, over 20 poses incl. the owner's set."""
    from orrunfx.character.core.muscles import path_points, pose_world

    poses = [*owner_poses(sk).values(), *random_poses(sk, 16)]
    assert len(poses) == 20
    muscles = {f"muscle:{m.name}": m for m in ch.muscles}
    specs = {s.joint: s for s in ch.joint_specs}
    for pose in poses:
        W = sk.world(sk.local_from_dofs(pose))
        W_ref = pose_world(ch, pose)
        assert np.abs(W - W_ref).max() < 1e-9
        pts = sk.attachment_points(W)
        for a in sk.attachments:
            want = np.concatenate([an.points @ W[sk.index(an.joint)][:3, :3].T + W[sk.index(an.joint)][:3, 3]
                                   for an in a.anchors])  # fmt: skip
            assert np.abs(pts[a.name] - want).max() < 1e-12
            if a.name in muscles:
                assert np.abs(pts[a.name] - path_points(ch.skeleton, muscles[a.name], W_ref)).max() < 1e-6
            elif a.kind == "bone" and a.name.startswith("bone:"):
                j, k = a.anchors[0].joint, a.data["chain"]
                M = W_ref[ch.skeleton.index(j)]
                ref = specs[j].bone_chains[k][0] @ M[:3, :3].T + M[:3, 3]
                assert np.abs(pts[a.name] - ref).max() < 1e-6
        assert not B.limit_violations(sk, pose)


def test_m3_limits_projection_matches_through_new_euler_dof_path(ch, sk):
    """M3: the character core's Euler angles are the schema's own, its joint angles make the rotations asked for, and
    JointLimits.project gives the same for both."""
    from orrunfx.character.core.rig import control
    from orrunfx.character.core.rig.limits import JointLimits

    lim = JointLimits(ch, ligaments=ch.ligaments)
    rng = np.random.default_rng(3)
    olds, news = [], []
    for _ in range(6):
        q = np.array([rng.uniform(lo - 20, hi + 20) for lo, hi in zip(lim.range_lo, lim.range_hi, strict=True)])
        q[rng.random(lim.D) < 0.5] = 0.0
        old_e = control.euler_of(lim, q)
        new_e = {}
        for j in sk.joints:
            ks = [lim._index[(j.name, d.name)] for d in j.dofs if (j.name, d.name) in lim._index]
            if ks and np.any(q[ks]):
                new_e[j.name] = R.euler_of_dofs([d.axis for d in j.dofs], q[ks])
        assert set(old_e) == set(new_e)
        for n in old_e:
            assert np.abs(np.asarray(old_e[n]) - new_e[n]).max() < 1e-9
        q_old, q_new = control.dofs_of(lim, old_e), control.dofs_of(lim, new_e)
        for n, e in new_e.items():  # the angles found make the rotation asked for, whatever the way they are written
            j = sk.joint(n)
            got = R.dof_matrix([d.axis for d in j.dofs], q_new[[lim._index[(n, d.name)] for d in j.dofs]])
            assert np.abs(got - R.euler_matrix(e)).max() < 1e-9, n
        assert np.abs(q_old - q_new).max() < 1e-9
        olds.append(q_old)
        news.append(q_new)
    both = lim.project(np.array(olds + news))  # one batch: the old path's inputs and the new path's
    assert np.abs(both[: len(olds)] - both[len(olds) :]).max() < 1e-7  # degrees: a search, which grows the inputs' last digits
    # the box part of the limits from the schema alone
    p = {"l_lowarm": {"flexion": 500.0, "pronation": -500.0}}
    assert not B.limit_violations(sk, B.clamp_to_limits(sk, p)) and B.limit_violations(sk, p)


def test_euler_matrix_round_trip_and_convention():
    rng = np.random.default_rng(0)
    E = rng.uniform([-179, -89, -179], [179, 89, 179], (200, 3))
    assert np.abs(R.euler_of_matrix(R.euler_matrix(E)) - E).max() < 1e-9
    from orrunfx.character.core.skinning import euler_xyz

    for e in E[:20]:
        assert np.abs(R.euler_matrix(e) - euler_xyz(e)).max() < 1e-12


def test_m6_round_trip_and_rename_rewrites_every_reference(sk):
    d = json.loads(json.dumps(sk.to_dict()))
    back = S.Skeleton.from_dict(d)
    assert back.names == sk.names and [a.name for a in back.attachments] == [a.name for a in sk.attachments]
    for a, b in zip(sk.attachments, back.attachments, strict=True):
        assert a.joints == b.joints and all(np.array_equal(x.points, y.points) for x, y in zip(a.anchors, b.anchors,
                                                                                               strict=True))  # fmt: skip
    s2 = sk.copy()
    s2.correctives.append(S.CorrectiveSet("elbow", [("l_lowarm", "flexion")], "linear", np.ones((1, 4, 3))))
    riding = {a.name for a in s2.attachments if "l_lowarm" in a.joints}
    assert riding
    s2.rename_joint("l_lowarm", "forearm.L")
    assert not s2.has("l_lowarm") and s2.has("forearm.L")
    assert not any("l_lowarm" in a.joints for a in s2.attachments)
    assert {a.name for a in s2.attachments if "forearm.L" in a.joints} == riding
    assert s2.correctives[0].drivers == [("forearm.L", "flexion")]
    s2.validate()
    W = s2.world(s2.local_from_dofs({"forearm.L": {"flexion": 40.0}}))
    W0 = sk.world(sk.local_from_dofs({"l_lowarm": {"flexion": 40.0}}))
    assert np.array_equal(W, W0)
    with pytest.raises(S.SkeletonError):
        s2.rename_joint("forearm.L", "r_lowarm")


def test_rig_spec_and_bvh_adapters():
    spec = {"bodies": {"base": {}, "boom": {}, "arm": {}, "bucket": {}},
            "joints": [{"id": "swing", "kind": "hinge", "parent": "world", "child": "base", "anchor": [0, 0, 0],
                        "axis": [0, 0, 1], "limits": [-90, 90]},
                       {"id": "boom", "kind": "hinge", "parent": "base", "child": "boom", "anchor": [0, 0, 1],
                        "axis": [0, 1, 0], "limits": [-10, 60]},
                       {"id": "arm", "kind": "hinge", "parent": "boom", "child": "arm", "anchor": [2, 0, 2],
                        "axis": [0, 1, 0]},
                       {"id": "tip", "kind": "slider", "parent": "arm", "child": "bucket", "anchor": [3, 0, 1],
                        "axis": [1, 0, 0], "limits": [0, 0.5]},
                       {"id": "ram", "kind": "piston", "a": {"body": "base", "point": [0, 0, 0.5]},
                        "b": {"body": "boom", "point": [1, 0, 1.5]}, "solves": ["boom"]}]}  # fmt: skip
    sk = S.from_rig_spec(spec)
    assert sk.names == ["base", "boom", "arm", "bucket"]
    assert sk.joint("boom").dofs[0].name == "boom" and sk.joint("bucket").dofs[0].kind == "trans"
    assert sk.constraints[0].kind == "piston" and sk.constraints[0].joints == ["base", "boom"]
    W = sk.world(sk.local_from_dofs({"bucket": {"tip": 0.25}}))
    assert np.allclose(W[sk.index("bucket")][:3, 3], [3.25, 0, 1])

    class Clip:
        names = ["Hips", "LeftUpLeg", "RightUpLeg"]
        parents = [-1, 0, 0]
        offsets = [[0, 0, 1], [0.1, 0, -0.1], [-0.1, 0, -0.1]]

    b = S.from_bvh(Clip())
    assert [j.side for j in b.joints] == ["C", "L", "R"] and b.partner("LeftUpLeg") == "RightUpLeg"


def test_m5_imported_body_rest_byte_identical_inside_skin_and_joint_test(sk, mhr_body):
    """M5/G5: our bones, muscles and limits attached to an imported body. CI stands in an MHR body moved and grown
    4 % (a different person in the same layout); licensed bodies are tested privately, never in CI."""
    rng_pts = np.asarray(mhr_body.points, np.float64)
    pelvis = sk.joint("root").bind[:3, 3]
    imported = pelvis + (rng_pts - pelvis) * 1.04 + [0.3, -0.2, 0.0]
    body = B.BodyMesh(imported.astype(np.asarray(mhr_body.points).dtype), mhr_body.faces, mhr_body.joint_indices,
                      mhr_body.joint_weights, list(mhr_body.weight_joints))  # fmt: skip
    before = body.points.tobytes()
    pos = {j.name: pelvis + (j.bind[:3, 3] - pelvis) * 1.04 + [0.3, -0.2, 0.0] for j in sk.joints}
    att = B.attach_to_body(sk, body, pos)
    assert att.body.points.tobytes() == before and att.body.points is body.points  # rest pose untouched
    assert not att.unmatched
    # every bone/muscle/organ came along, with limits
    assert [a.name for a in att.skeleton.attachments] == [a.name for a in sk.attachments]
    assert [[(d.min, d.max) for d in j.dofs] for j in att.skeleton.joints] == \
        [[(d.min, d.max) for d in j.dofs] for j in sk.joints]  # fmt: skip
    # bones and muscles inside the skin at rest: no worse than the reference body (every 3rd point, for speed)
    ref = np.concatenate(list(sk.attachment_points(kinds=("bone", "muscle")).values()))[::3]
    got = np.concatenate(list(att.skeleton.attachment_points(kinds=("bone", "muscle")).values()))[::3]
    ref_in = B.inside(ref, mhr_body.points, mhr_body.faces).mean()
    got_in = B.inside(got, body.points, body.faces).mean()
    assert got_in >= ref_in - 0.005 and ref_in > 0.98
    # the owner's joint test on the imported body: no tears, volume within 2 %
    V0 = B.mesh_volume(body.points, body.faces)
    for name, pose in owner_poses(att.skeleton).items():
        assert not B.limit_violations(att.skeleton, pose), name
        W = att.skeleton.world(att.skeleton.local_from_dofs(pose))
        P = B.skin_points(att.skeleton, body.points, att.joint_indices, att.joint_weights, W)
        assert abs(B.mesh_volume(P, body.faces) / V0 - 1) < B.VOLUME_TOLERANCE, name
        assert B.edge_stretch(body.points, P, body.faces) < 3.0, name
        # M1 on the imported body too: attachments ride their joints rigidly
        pts = att.skeleton.attachment_points(W, kinds=("muscle",))
        a = next(a for a in att.skeleton.attachments if a.kind == "muscle")
        M = W[att.skeleton.index(a.anchors[0].joint)]
        assert np.allclose(pts[a.name][0], a.anchors[0].points[0] @ M[:3, :3].T + M[:3, 3], atol=1e-12)
    assert body.points.tobytes() == before


def test_attach_without_positions_keeps_template_and_refuses_unknown_weights(sk, mhr_body):
    att = B.attach_to_body(sk, mhr_body)
    assert np.array_equal(att.skeleton.bind, sk.bind)
    bad = B.BodyMesh(mhr_body.points, mhr_body.faces, mhr_body.joint_indices, mhr_body.joint_weights,
                     ["cc_" + n for n in mhr_body.weight_joints])  # fmt: skip
    with pytest.raises(S.SkeletonError, match="joint_map"):
        B.attach_to_body(sk, bad)
    ok = B.attach_to_body(sk, bad, joint_map={n: "cc_" + n for n in sk.names})
    assert np.array_equal(ok.joint_indices, np.asarray(mhr_body.joint_indices))


def test_m7_base_mesh_independent_of_layers_and_detail_is_capped(sk, mhr_body):
    """M7: the skinned base mesh does not depend on the bone/muscle layers (byte-identical with them off), and a
    detail layer moves the base by at most the subtle tolerance."""
    pose = owner_poses(sk)["elbow_90"]
    bare = sk.copy()
    bare.attachments = []
    W1 = sk.world(sk.local_from_dofs(pose))
    W2 = bare.world(bare.local_from_dofs(pose))
    P1 = B.skin_points(sk, mhr_body.points, mhr_body.joint_indices, mhr_body.joint_weights, W1)
    P2 = B.skin_points(bare, mhr_body.points, mhr_body.joint_indices, mhr_body.joint_weights, W2)
    assert P1.tobytes() == P2.tobytes()
    off = np.random.default_rng(1).normal(0, 0.01, P1.shape)
    out = B.subtle_layer(P1, off)
    assert np.linalg.norm(out - P1, axis=1).max() <= B.SUBTLE_TOLERANCE + 1e-12


def test_correctives_are_zero_at_rest():
    lin = S.CorrectiveSet("a", [("j", "rx"), ("j", "ry")], "linear", np.random.default_rng(0).normal(size=(2, 5, 3)))
    rbf = S.CorrectiveSet("b", [("j", "rx")], "rbf", np.ones((2, 5, 3)), samples=[[45.0], [90.0]])
    assert not lin.evaluate([0, 0]).any() and not rbf.evaluate([0.0]).any()
    assert np.allclose(rbf.evaluate([90.0]), 1.0, atol=1e-6)
