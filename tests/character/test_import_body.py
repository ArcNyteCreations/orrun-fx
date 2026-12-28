# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported bodies posed with our rig (docs/plans/import-body-rig.md, gates B1-B7).

Bodies: MHR posed and resized by its own rig (true joints known) and MakeHuman bodies, whose layout, skeleton and
artist weights are not ours (tests/data/bodies)."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from orrunfx_testing import fbx
from orrunfx import skeleton as S
from orrunfx.character import import_body as I
from orrunfx.skeleton import body as B
from orrunfx.skeleton import rotation as rot

BODIES = Path(__file__).resolve().parents[1] / "data" / "bodies" / "makehuman.npz"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MAKEHUMAN = {"l_lowarm": "lowerarm01.L", "l_lowleg": "lowerleg01.L", "l_uparm": "upperarm01.L",
             **{f"l_{f}{i}": f"finger{k}-{i}.L" for k, f in enumerate(FINGERS, 1) for i in (1, 2, 3)}}  # fmt: skip


@cache
def template():
    from orrunfx.character.core.full_body import zanatomy_body

    return S.from_character(zanatomy_body(ligaments=False))


@cache
def makehuman(who: str):
    d = np.load(BODIES)
    return d[f"{who}_points"].astype(np.float64), d["faces"].astype(np.int64)


@cache
def mhr_person(arms: str, seed: int):
    """(points, faces, true joints, true turns) of MHR reshaped, resized and posed by its own rig."""
    from orrunfx.character.core.bodyrig.fit import Model
    from orrunfx.character.core.bodyrig.template import template as measuring

    t = measuring()
    m, rng = Model(t), np.random.default_rng(seed)
    s = m.zero()
    s.beta, s.grow = rng.normal(0, 1, len(s.beta)), rng.normal(0, 0.05, len(s.grow))
    s.turn = np.array([rng.normal(0, 0.4) * min(x.sigma, 0.4) for x in t.turns])
    if arms == "T":
        for sd in "lr":
            i = [i for i, x in enumerate(t.turns) if t.names[x.joint] == f"{sd}_uparm"][2]
            s.turn[i] = np.radians(45) * np.sign(t.turns[i].axis[1]) * (-1 if sd == "l" else 1)
    fr = m.frames(s)
    p = m.points(s, fr)
    lift = [0, 0, p[:, 2].min()]
    U, _s, Vt = np.linalg.svd(fr[0])
    return p - lift, t.faces, fr[3] - lift, U @ Vt


@cache
def rigged(kind: str, seed: int = 0):
    v, f = makehuman(kind) if kind in ("woman", "heavy") else mhr_person(kind, seed)[:2]
    before = v.tobytes()
    att, report = I.rig_body(v, f, template())
    assert att.body.points is v and v.tobytes() == before  # B1: the import is never written
    return att, report


def owner_poses(sk, sd="l") -> dict:
    def to(joint, dof, deg):
        return {joint: {dof: deg - next(d.rest for d in sk.joint(joint).dofs if d.name == dof)}}

    fist = {f"{sd}_{f}{i}": {"flexion": 0.9 * sk.joint(f"{sd}_{f}{i}").dofs[0].max}
            for f in FINGERS[1:] for i in (1, 2, 3)}  # fmt: skip
    return {"elbow_90": to(f"{sd}_lowarm", "flexion", 90), "knee_60": to(f"{sd}_lowleg", "flexion", 60),
            "shoulder_90": to(f"{sd}_uparm", "abduction", 90), "fist": fist}  # fmt: skip


def posed(att, pose, ji=None, jw=None):
    sk = att.skeleton
    return B.skin_points(sk, att.body.points, att.joint_indices if ji is None else ji,
                         att.joint_weights if jw is None else jw, sk.world(sk.local_from_dofs(pose)))  # fmt: skip


def artist_posed(who: str, att, pose):
    """The same turns on MakeHuman's own skeleton with its artist weights."""
    d = np.load(BODIES)
    names, par, H = list(d["joints"]), d["parents"], d[f"{who}_heads"].astype(np.float64)
    turn = {}
    for j, e in B.pose_rotations(att.skeleton, pose).items():
        A = att.skeleton.joint(j).bind[:3, :3]
        turn[names.index(MAKEHUMAN[j])] = A @ rot.euler_matrix(e) @ A.T
    G = np.tile(np.eye(4), (len(names), 1, 1))
    for k, p in enumerate(par):
        R = turn.get(k, np.eye(3))
        G[k] = (np.eye(4) if p < 0 else G[p]) @ rot.rigid(R, H[k] - R @ H[k])
    M = np.einsum("vk,vkab->vab", d["joint_weights"].astype(np.float64), G[d["joint_indices"].astype(int)])
    return np.einsum("vab,vb->va", M[:, :3, :3], att.body.points) + M[:, :3, 3]


@pytest.mark.parametrize("arms", ["A", "T"])
def test_joints_land_on_the_true_ones(arms):
    """B2 and B5: known joints, A-pose and T-pose; hinges turn about the body's own axes. The measured joints are judged; the
    shoulders and elbows then move to the real bones inside (tests/flesh: an imported arm bends as it is posed)."""
    from orrunfx.character.core.bodyrig import rig_mesh

    v, f, J, turned = mhr_person(arms, 0)
    att, report = rigged(arms)
    sk = att.skeleton
    err = 1000 * np.linalg.norm(rig_mesh(v, f).bind[:, :3, 3] - J, axis=1)
    moved = 1000 * np.linalg.norm(sk.bind[:, :3, 3] - J, axis=1)
    bones = [sk.index(f"{s}_{n}") for s in "lr" for n in ("uparm", "lowarm")]
    assert 15 < moved[bones].min() and moved[bones].max() < 45
    fingers = [i for i, n in enumerate(sk.names) if any(k in n for k in FINGERS)]
    limbs = [sk.index(f"{s}_{n}") for s in "lr" for n in ("uparm", "lowarm", "wrist", "upleg", "lowleg", "talocrural")]
    assert np.median(err[fingers]) < 1.5 and err[fingers].max() < 5.0
    assert np.median(err[limbs]) < 2.5 and err[limbs].max() < 6.0
    R0 = template().bind[:, :3, :3]
    for name in [f"{s}_{n}" for s in "lr" for n in ("lowarm", "lowleg", "index1", "index2", "middle2", "pinky2")]:
        i = sk.index(name)
        axis = np.array(sk.joint(name).dofs[0].axis)
        a, b = sk.bind[i, :3, :3] @ axis, turned[i] @ R0[i] @ axis
        assert np.degrees(np.arccos(np.clip(a @ b, -1, 1))) < 10.0, name
    assert report["fit_p90_mm"] < 1.0 and report["bones_inside"] > 0.95


def test_t_pose_limits_are_shifted_to_the_rest_pose():
    """B5: 90 degrees of shoulder abduction is the same arm direction whatever pose the body came in."""
    for arms in ("A", "T"):
        att, _ = rigged(arms)
        sk = att.skeleton
        d = next(x for x in sk.joint("l_uparm").dofs if x.name == "abduction")
        assert (d.rest > 75.0) == (arms == "T")
        assert d.max + d.rest == pytest.approx(170.0, abs=0.1) and d.min <= 0.0 <= d.max
        W = sk.world(sk.local_from_dofs(owner_poses(sk)["shoulder_90"]))
        arm = W[sk.index("l_lowarm")][:3, 3] - W[sk.index("l_uparm")][:3, 3]
        assert abs(np.degrees(np.arcsin(arm[2] / np.linalg.norm(arm)))) < 9.0  # between the real joints; 8 between the measured ones


@pytest.mark.parametrize("kind", ["woman", "heavy", "A", "T"])
def test_owner_joint_test_no_tears_and_volume_held(kind):
    """B3 and B6, on both sides of the body."""
    from scipy.spatial import cKDTree
    from orrunfx.character.core.bodyrig.template import template as measuring

    att, _ = rigged(kind)
    v, f, sk = att.body.points, att.body.faces, att.skeleton
    V0 = B.mesh_volume(v, f)
    t = measuring()  # the old copy: weights of the 4 nearest points of the body scaled to the same height
    d, near = cKDTree(t.points * np.ptp(v[:, 2]) / np.ptp(t.points[:, 2])).query(v, k=4)
    w = 1 / np.maximum(d, 1e-6)
    old = np.einsum("nk,nkj->nj", w / w.sum(1, keepdims=True), t.dense_weights()[near])
    old_i = np.argsort(-old, 1)[:, :8]
    old_w = np.take_along_axis(old, old_i, 1)
    for sd in "lr":
        for name, pose in owner_poses(sk, sd).items():
            assert not B.limit_violations(sk, pose), (sd, name)
            p = posed(att, pose)
            assert abs(B.mesh_volume(p, f) / V0 - 1) < 0.01, (sd, name)
            stretch = B.edge_stretch(v, p, f)
            assert stretch < 3.0, (sd, name, stretch)
            if sd == "l" and kind in ("woman", "heavy"):
                assert stretch < 1.25 * B.edge_stretch(v, artist_posed(kind, att, pose), f), name
            if name == "fist" and kind in ("woman", "heavy"):
                assert stretch < 0.2 * B.edge_stretch(v, posed(att, pose, old_i, old_w), f)


def test_a_dense_mesh_makes_a_fist_without_tears():
    """Scans and film bodies have edges well under a millimetre: a jump in the weights shows there first (the web
    between two fingers stretched 3.6x before the weights there were spread)."""
    v, f = makehuman("heavy")
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, i = np.unique(e, axis=0, return_inverse=True)
    a, b, c = (i.ravel() + len(v)).reshape(3, -1)
    v = np.concatenate([v, v[u].mean(1)])
    f = np.concatenate([np.stack(x, 1) for x in ((f[:, 0], a, c), (a, f[:, 1], b), (c, b, f[:, 2]), (a, b, c))])
    att, _ = I.rig_body(v, f, template())
    for sd in "lr":
        assert B.edge_stretch(v, posed(att, owner_poses(att.skeleton, sd)["fist"]), f) < 3.0, sd


@pytest.mark.parametrize("kind", ["woman", "heavy"])
def test_a_finger_leaves_its_neighbours_alone(kind):
    """B4: skin MakeHuman's artist gave to one finger alone stays put when another bends."""
    att, _ = rigged(kind)
    d = np.load(BODIES)
    names = list(d["joints"])
    own = {}
    for k, f in enumerate(FINGERS, 1):
        js = [names.index(f"finger{k}-{i}.L") for i in (2, 3)]
        own[f] = (np.isin(d["joint_indices"], js) * d["joint_weights"]).sum(1) > 0.95
        assert own[f].sum() > 20
    for f in FINGERS:
        q = posed(att, {f"l_{f}{i}": {"flexion": 0.9 * att.skeleton.joint(f"l_{f}{i}").dofs[0].max} for i in (1, 2, 3)})
        moved = np.linalg.norm(q - att.body.points, axis=1)
        assert np.median(moved[own[f]]) > 0.01
        for g in FINGERS:
            if g != f:
                assert moved[own[g]].max() < 0.001, (f, g)


def test_joints_lie_inside_the_skin():
    att, _ = rigged("woman")
    sk = att.skeleton
    names = [f"{s}_{n}" for s in "lr" for n in ("uparm", "lowarm", "wrist", "upleg", "lowleg", "talocrural",
             *(f"{f}{i}" for f in FINGERS for i in (1, 2, 3)))] + ["c_spine1", "c_neck", "c_head"]  # fmt: skip
    assert B.inside(sk.bind[[sk.index(n) for n in names], :3, 3], att.body.points, att.body.faces, chunk=64).all()


def test_same_input_same_rig():
    """B7: nothing depends on the run."""
    v, f = makehuman("woman")
    a, b = rigged("woman")[0], I.rig_body(v.copy(), f, template())[0]
    assert np.array_equal(a.skeleton.bind, b.skeleton.bind) and np.array_equal(a.joint_weights, b.joint_weights)


def test_bad_bodies_are_refused():
    """B7: said, not silently rigged."""
    from orrunfx.character.core.bodyrig import NotABody, rig_mesh

    v, f = makehuman("woman")
    with pytest.raises(NotABody, match="scale"):
        rig_mesh(v * 100, f)
    with pytest.raises(NotABody):  # lying down
        rig_mesh(v[:, [0, 2, 1]], f)
    with pytest.raises(NotABody, match="fingers"):  # a mitten: the left hand's fingers squeezed into one
        w = v.copy()
        tip = v[np.argmax(v[:, 0])]
        hand = np.linalg.norm(v - tip, axis=1) < 0.16
        w[hand] = tip + (v[hand] - tip) * 0.12
        rig_mesh(w, f)
    n = 24  # a ball
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n), indexing="ij")
    ball = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), 1 + np.cos(a)], -1).reshape(-1, 3)
    q = np.arange(n * n).reshape(n, n)
    tri = np.concatenate([np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:]], -1).reshape(-1, 3),
                          np.stack([q[:-1, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 3)])  # fmt: skip
    with pytest.raises(NotABody):
        rig_mesh(ball * 0.85, tri)


def without(v, f, att, joint):
    """The body with the skin of ``joint`` and everything below it cut away."""
    sk = att.skeleton
    below = {sk.index(joint)}
    for i, j in enumerate(sk.joints):
        if j.parent in below:
            below.add(i)
    dom = att.joint_indices[np.arange(len(v)), att.joint_weights.argmax(1)]
    f = f[~np.isin(dom, list(below))[f].any(1)]
    used, g = np.unique(f, return_inverse=True)
    return v[used], g.reshape(-1, 3)


@pytest.mark.parametrize("what", ["fist", "bent fingers", "c_neck", "l_lowleg", "r_talocrural"])
def test_a_closed_hand_or_a_missing_part_is_refused(what):
    """B7: these fit well over the body as a whole, so the whole-body gap does not show them."""
    from orrunfx.character.core.bodyrig import NotABody, rig_mesh

    att, _ = rigged("woman")
    v, f, sk = att.body.points, att.body.faces, att.skeleton
    say = {"fist": "left hand", "bent fingers": "hand", "c_neck": "no head", "l_lowleg": "left lower leg",
           "r_talocrural": "right foot"}[what]  # fmt: skip
    if what == "fist":
        v = posed(att, owner_poses(sk)["fist"])
    elif what == "bent fingers":
        v = posed(att, {f"{s}_{g}{i}": {"flexion": 60.0} for s in "lr" for g in FINGERS[1:] for i in (1, 2, 3)})
    else:
        v, f = without(v, f, att, what)
    with pytest.raises(NotABody, match=say):
        rig_mesh(v, f)


def test_inside_out_triangles_and_stray_points_do_not_matter():
    v, f = makehuman("woman")
    stray = np.concatenate([v, [[0.0, 0.0, -0.5]]])
    up, done = I.upright(stray, f, height_m=float(np.ptp(v[:, 2])))
    assert done["scale"] == 1.0 and np.array_equal(up, stray)
    att, _ = I.rig_body(stray, f[:, ::-1], template())
    assert np.abs(att.skeleton.bind[:, :3, 3] - rigged("woman")[0].skeleton.bind[:, :3, 3]).max() < 0.002


def test_every_visible_mesh_of_a_file_is_read(tmp_path):
    from pxr import Usd, UsdGeom

    v, f = makehuman("woman")
    stage = Usd.Stage.CreateNew(str(tmp_path / "two.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for name, p in (("Eyes", v[:30]), ("Skin", v), ("Hidden", v)):
        m = UsdGeom.Mesh.Define(stage, f"/Body/{name}")
        g = f if len(p) == len(v) else np.array([[0, 1, 2], [3, 4, 5]])
        m.CreatePointsAttr([tuple(map(float, x)) for x in p])
        m.CreateFaceVertexCountsAttr([3] * len(g))
        m.CreateFaceVertexIndicesAttr(g.ravel().tolist())
        if name == "Hidden":
            m.MakeInvisible()
    stage.Save()
    p, g = I.read_body(tmp_path / "two.usda")
    assert len(p) == 30 + len(v) and len(g) == 2 + len(f) and np.allclose(p[30:], v, atol=1e-6)
    with pytest.raises(ValueError):
        I.read_body(tmp_path / "none.usda")


@pytest.mark.parametrize("ext", [fbx(), "abc"])
def test_a_body_in_fbx_or_alembic_keeps_its_points(tmp_path, ext):
    """They go through USD: the same points in the same order, with the body's own unit and axes sorted out."""
    from orrunfx import interchange as X
    from orrunfx.interchange import model as M
    from orrunfx.interchange.props import body_usd

    v, f = makehuman("woman")
    d = M.Doc()
    d.add(M.Node("body", -1, np.eye(4), M.Mesh(v, np.full(len(f), 3), f.ravel())))
    X.write(d, tmp_path / f"b.{ext}")
    p, g = I.read_body(body_usd(tmp_path / f"b.{ext}", tmp_path))
    q, _done = I.upright(p, g)
    assert np.array_equal(g, f) and np.abs(q - v).max() < 1e-5


def test_gltf_is_y_up_whether_said_or_not(tmp_path):
    import base64
    import json

    v, f = makehuman("woman")
    raw = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).astype("<f4").tobytes() + f.astype("<u4").tobytes()
    n = 12 * len(v)
    doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "buffers": [{"byteLength": len(raw),
                        "uri": "data:application/octet-stream;base64," + base64.b64encode(raw).decode()}],
           "bufferViews": [{"buffer": 0, "byteLength": n}, {"buffer": 0, "byteOffset": n, "byteLength": len(raw) - n}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5125, "count": f.size, "type": "SCALAR"}]}  # fmt: skip
    (tmp_path / "b.gltf").write_text(json.dumps(doc))
    for up in ("auto", "y"):
        p, done = I.upright(*I.read_body(tmp_path / "b.gltf"), up)
        assert np.allclose(p, v, atol=1e-6) and done["up"] == "y"


def test_upright_reads_units_axes_and_facing():
    v, _f = makehuman("woman")
    same, done = I.upright(v, _f)
    assert np.array_equal(same, v) and done == {"up": "z", "turned_deg": 0, "scale": 1.0}
    y_up = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) * 100  # centimetres, Y up, facing +Z
    assert np.allclose(I.upright(y_up, _f)[0], v, atol=1e-12)
    for deg, R in ((180, [[-1, 0], [0, -1]]), (90, [[0, -1], [1, 0]]), (270, [[0, 1], [-1, 0]])):
        w = v.copy()
        w[:, :2] = v[:, :2] @ np.array(R, float).T
        back, done = I.upright(w, _f)
        assert np.allclose(back, v, atol=1e-12) and done["turned_deg"] == 360 - deg
    with pytest.raises(ValueError, match="height_m"):
        I.upright(v * 7, _f)
    assert np.ptp(I.upright(v * 7, _f, height_m=1.6)[0][:, 2]) == pytest.approx(1.6)


def test_command_makes_a_posable_character(tmp_path, monkeypatch):
    """A file in, a character out: same shape, full anatomy, poses in the scene like the weights say."""
    from orrunfx.character.core.full_body import zanatomy_body
    from orrunfx.character.core.package import read_character
    from orrunfx.character.core.rig.autoligament import main_children

    from orrunfx.core.commands import CommandError, Engine

    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    v, f = makehuman("woman")
    src = tmp_path / "someone.obj"
    src.write_text("\n".join([*("v %.7f %.7f %.7f" % (p[0], p[2], -p[1]) for p in v),
                              *("f %d %d %d" % tuple(t + 1) for t in f)]))  # fmt: skip
    e = Engine()
    r = e.import_body(str(src), tier="far")
    assert r["name"] == "someone" and r["fit_p90_mm"] < 2.0 and e.get_history()["undo"][-1] == "import body someone"
    ch = read_character(r["package"])
    assert np.abs(ch.body.points - v).max() < 1e-6
    assert len(ch.muscles) > 300 and len(ch.ligaments) > 100 and ch.joint_spec("l_index2").dofs
    sk = S.from_character(ch)
    assert main_children(ch) == main_children(zanatomy_body(ligaments=False))
    for name, pose in owner_poses(sk).items():  # the app's own limits let every pose of the owner's test through
        euler = {k: list(x) for k, x in B.pose_rotations(sk, pose).items()}
        e.set_param("someone", "keys", [{"time": 0.0, "pose": euler}])
        e.build()
        e.step(1)
        got = np.array(e.char_skin("someone", points=True)["points"])
        want = B.skin_points(sk, ch.body.points, ch.body.joint_indices, ch.body.joint_weights,
                             sk.world(sk.local_from_dofs(pose)))  # fmt: skip
        off = np.linalg.norm(got - want, axis=1).max()
        print(name, off)
        assert off < (0.008 if name == "fist" else 0.002), (name, off)
    with pytest.raises(CommandError, match="already exists"):
        e.import_body(str(src))
    while "someone" in e.scene.object_names():
        label = e.get_history()["undo"][-1]
        e.undo()
    assert label == "import body someone"


@pytest.mark.slow
@pytest.mark.parametrize("step", range(1, 8))
def test_an_import_stopped_at_any_step_leaves_nothing_behind(step, tmp_path, monkeypatch):
    """Cancel on the progress card (docs/plans/app-freezes.md): the scene, Undo and the files on disk are as they were."""
    from orrunfx.core import progress
    from orrunfx.core.commands import Engine

    v, f = makehuman("woman")
    obj = tmp_path / "in" / "woman.obj"
    obj.parent.mkdir()
    obj.write_text("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in v) + "".join(f"f {a} {b} {c}\n" for a, b, c in f + 1))
    home = tmp_path / "home"
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(home))
    e = Engine()
    e.add_shape("field_box")
    before, undo = e.scene.to_dict(), len(e._undo)
    seen = []

    def heard(_done, _total, _message) -> None:
        if (at := progress.where()) is not None:
            seen.append(at)

    with progress.reporting(heard, lambda: bool(seen) and seen[-1][0] >= step), pytest.raises(progress.Stopped):
        e.import_body(path=str(obj), name="Ann")
    assert seen[-1][:2] == (step, 7)
    assert e.scene.to_dict() == before and len(e._undo) == undo
    assert not [p for p in home.rglob("*") if p.is_file()]
