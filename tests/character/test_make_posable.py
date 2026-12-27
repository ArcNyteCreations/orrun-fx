# SPDX-License-Identifier: GPL-3.0-or-later
"""Creatures of your own (docs/POSING.md): a skeleton laid in a mesh, its skin shares, and rigged files with their own bones."""

import numpy as np
import pytest

pytest.importorskip("pxr")
from orrunfx.character import creature as CR  # noqa: E402
from orrunfx.character import own_bones as OB  # noqa: E402
from orrunfx.character.creature_commands import KINDS  # noqa: E402
from orrunfx.character.core.body import surface_nets  # noqa: E402
from orrunfx.character.core.rig.limits import JointLimits  # noqa: E402
from orrunfx.character.core.rig.plans import expand_mirrors, skeleton_of, template  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.interchange import write  # noqa: E402
from orrunfx.interchange.model import Doc, Mesh, Node, Skeleton, Skin  # noqa: E402


def sausage(plan, stretch, voxel):
    """A mesh of round sticks along a plan's bones, another build than the plan's, and where its joints truly are."""
    js = expand_mirrors(plan.joints)
    at = {j["name"]: np.array(j["pos"]) * stretch for j in js}
    g = {j["name"]: 0.75 * j["girth"] for j in js}
    sticks = [(at[j["parent"]], at[j["name"]], g[j["parent"]], g[j["name"]] if not j["name"].split(".")[0].endswith("_end") else 0.6 * g[j["parent"]])
              for j in js if j["parent"] and j["parent"] != "root"]  # fmt: skip

    def sdf(p):
        d = np.full(len(p), np.inf)
        for a, b, ra, rb in sticks:
            s = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(p - a - s[:, None] * (b - a), axis=1) - ra - s * (rb - ra))
        return d

    pts = np.array(list(at.values()))
    p, q = surface_nets(sdf, pts.min(0) - 0.2, pts.max(0) + 0.2, voxel)
    return np.asarray(p, float), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int64), at


def skinned(p, who, w, lim, q):
    r0, t0 = lim.world(np.zeros((1, lim.D)))
    r, t = lim.world(q[None])
    R = r[0] @ np.swapaxes(r0[0], 1, 2)
    T = t[0] - np.einsum("jab,jb->ja", R, t0[0])
    return np.einsum("nk,nka->na", w, np.einsum("nkab,nb->nka", R[who], p) + T[who])


def stretches(p, f, x):
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    a, b = (np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) for v in (p, x))
    return b / np.maximum(a, 0.3 * np.median(a))


@pytest.fixture(scope="module")
def animal():
    return sausage(template("wolf"), np.array([1.2, 0.85, 1.1]), 0.016)


def test_a_skeleton_lands_in_another_build_of_the_animal(animal):
    p, f, truth = animal
    room = CR.inside(p, f)
    plan = CR.laid(template("wolf"), p, f, room)
    at = {j["name"]: np.array(j["pos"]) for j in expand_mirrors(plan.joints)}
    size = np.ptp(p, axis=0).max()
    off = {n: np.linalg.norm(at[n] - truth[n]) / size for n in truth if n != "root" and not n.startswith("scapula")}
    assert np.mean(list(off.values())) < 0.03 and max(off.values()) < 0.09, sorted(off.items(), key=lambda x: -x[1])[:4]
    assert all(room.depth(v)[0] > 0 for n, v in at.items() if "_end" not in n)


def test_skin_shares_keep_to_their_limb_and_do_not_tear(animal):
    p, f, _ = animal
    room = CR.inside(p, f)
    sk = skeleton_of(CR.laid(template("wolf"), p, f, room))[0]
    who, w = CR.shares(p, f, sk, room)
    assert np.allclose(w.sum(1), 1) and (w >= 0).all()
    share = np.zeros((len(p), len(sk.joints)))
    np.put_along_axis(share, who, w, 1)
    paw = sk.bind[sk.index("forepaw.L"), :3, 3]
    near = np.linalg.norm(p - paw, axis=1) < 0.05
    right = [i for i, n in enumerate(sk.joints) if n.endswith(".R")]
    assert near.any() and share[np.ix_(near, right)].max() == 0  # the legs stand 10 cm apart; nothing crosses the air between
    ch = CR.made("Wolf", CR.laid(template("wolf"), p, f, room), p, f, room, muscles=False)
    lim = JointLimits(ch)
    rng = np.random.default_rng(1)
    for _ in range(4):
        q = rng.uniform(0.7 * lim.range_lo, 0.7 * lim.range_hi)
        q[:3] = 0
        s = stretches(p, f, skinned(p, ch.body.joint_indices, ch.body.joint_weights, lim, q))
        assert np.percentile(s, 99.9) < 3.0 and s.max() < 8.0


def test_points_split_along_a_seam_move_as_one(animal):
    p, f, _ = animal
    own = p[f].reshape(-1, 3)  # every corner a point of its own
    g = np.arange(len(own)).reshape(-1, 3)
    sk = skeleton_of(CR.laid(template("wolf"), p, f))[0]
    a, b = CR.shares(p, f, sk), CR.shares(own, g, sk)
    dense = [np.zeros((len(x[0]), len(sk.joints))) for x in (a, b)]
    for d, x in zip(dense, (a, b), strict=True):
        np.put_along_axis(d, x[0], x[1], 1)
    assert np.abs(dense[0][f].reshape(-1, len(sk.joints)) - dense[1]).max() < 1e-6


def rigged(path, frames=9):
    """A four-bone worm that crawls: bends, twists, sways and goes somewhere, with its bones turned oddly at rest."""
    from scipy.spatial.transform import Rotation as Ro

    n = 40
    z = np.linspace(0, 1.2, n)
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    p = np.array([[0.1 * np.cos(t), 0.1 * np.sin(t), h] for h in z for t in a])
    f = np.array([[i * 12 + j, i * 12 + (j + 1) % 12, i * 12 + 12 + (j + 1) % 12, i * 12 + 12 + j] for i in range(n - 1) for j in range(12)])
    rest = np.stack([np.eye(4)] * 5)
    for k in range(5):
        rest[k, :3, :3] = Ro.from_euler("xyz", [20 * k, -35, 50 * k], degrees=True).as_matrix()
        rest[k, 2, 3] = 0.3 * k
    parents = [-1, 0, 1, 2, 3]
    local = np.zeros((frames, 5, 4, 4))
    for i in range(frames):
        for k in range(5):
            m = rest[0] if k == 0 else np.linalg.inv(rest[k - 1]) @ rest[k]
            turn = np.eye(4)
            turn[:3, :3] = Ro.from_euler("zxy", [30 * i, 9 * i * (k % 2), 100 * np.sin(i)] if k < 4 else [0, 0, 0], degrees=True).as_matrix()
            local[i, k] = m @ turn
        local[i, 0, :3, 3] += [0.05 * i, -0.1 * i, 0.02 * i]
    s = np.clip(p[:, 2] / 0.3, 0, 3.999)
    who = np.stack([s.astype(int), np.minimum(s.astype(int) + 1, 4)], 1)
    w = np.stack([1 - s % 1, s % 1], 1)
    d = Doc(frames=np.arange(frames, dtype=float), fps=24.0)
    sk = Skeleton(["mix:Hips", "mix:Spine 1", "mix:Spine 2", "mix:Neck", "mix:Neck"], np.array(parents), rest, local)
    d.add(Node("rig", -1, np.eye(4), sk))
    d.add(Node("worm", -1, np.eye(4), Mesh(p, np.full(len(f), 4), f.ravel(), skin=Skin(0, who, w))))
    write(d, path)
    return d.world_points(1)


def test_a_rigged_file_plays_by_its_own_bones(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    truth = rigged(tmp_path / "worm.glb")
    e = Engine()
    e.new_scene()
    got = e.import_rigged("Worm", str(tmp_path / "worm.glb"), look=False)
    assert got["off_mm"] < 0.01 and list(got["motions"].values()) == [9]
    assert [x[0] for x in e._undo][-1] == "import rigged Worm"
    from orrunfx.solvers.character import load_character, rig_limits, root_at, worn_pose_at
    from orrunfx.character.core.rig import control

    c = e._find("Worm")
    b, lim = load_character(c).body, rig_limits(c.package, c.limits)
    assert lim.sk.joints[:3] == ["Hips", "Spine_1", "Spine_2"] and len(set(lim.sk.joints)) == 5
    seen = []
    for i in range(9):
        q = control.dofs_of(lim, {j: list(v) for j, v in worn_pose_at(c, i / 24).items()})
        seen.append(skinned(np.asarray(b.points, float), b.joint_indices, b.joint_weights, lim, q) + root_at(c, i / 24)[:3])
    seen = np.array(seen)
    order = [int(np.argmin(np.linalg.norm(seen[0] - seen[0].mean(0) - (x - truth[0].mean(0)), axis=1))) for x in truth[0][::37]]
    a = seen[:, order] - seen[:1, order]
    assert np.abs(a - (truth[:, ::37] - truth[:1, ::37])).max() < 1e-4
    e.undo()
    assert "Worm" not in e.scene.object_names()


def test_the_side_of_a_bone_is_read_however_its_maker_wrote_it():
    names = ["mixamorig:LeftArm", "rearLeg.L_04", "rearLeg.R_04", "L_hand", "Bip01 R Thigh", "Lower", "foot_left", "l_wrist", "Left", "LeftArm", "Leftover"]
    assert OB.clean(names) == ["Arm.L", "rearLeg_04.L", "rearLeg_04.R", "hand.L", "Bip01_Thigh.R", "Lower", "foot.L", "l_wrist", "Left", "Arm_2.L", "Leftover"]


def test_own_motions_repeat_and_go_on_from_where_they_got_to(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    rigged(tmp_path / "worm.glb")
    e = Engine()
    e.new_scene()
    e.import_rigged("Worm", str(tmp_path / "worm.glb"), look=False, motion="none")
    c = e._find("Worm")
    assert not c.keys
    m = e.own_motions("Worm")["motions"][0]["name"]
    r = e.play_own_motion("Worm", m, start=10, repeat=2)
    assert (r["start"], r["end"]) == (10, 26) and len(c.keys) == 17
    y = [k.root[1] for k in c.keys]
    assert np.allclose(np.diff(y)[:8], -0.1, atol=1e-6) and y[-1] == pytest.approx(y[0] - 1.6, abs=1e-6)
    with pytest.raises(CommandError, match="no motion 'gallop'"):
        e.play_own_motion("Worm", "gallop")
    with pytest.raises(CommandError, match="not made from a ready skeleton"):
        e.creature_joints("Worm")


@pytest.fixture
def lizard(tmp_path, monkeypatch, animal):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    p, f, _ = animal
    obj = tmp_path / "beast.obj"
    obj.write_text("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in p) + "".join(f"f {a} {b} {c}\n" for a, b, c in f + 1))
    e = Engine()
    e.new_scene()
    e.make_creature("Beast", "wolf", str(obj), muscles=False, position=[1.0, 0.0, 0.0])
    return e


def place(e, joint):
    return next(j["position"] for j in e.creature_joints("Beast")["joints"] if j["joint"] == joint)


def test_joints_move_and_the_skin_follows_after_a_fit(lizard):
    e = lizard
    assert [x[0] for x in e._undo][-1] == "creature Beast"
    c = e._find("Beast")
    first = c.package
    x, y, z = place(e, "elbow.L")
    e.move_creature_joint("Beast", "elbow.L", [x, y + 0.03, z])
    assert place(e, "elbow.R") == pytest.approx([-x, y + 0.03, z], abs=1e-4) and e.creature_joints("Beast")["moved"]
    assert c.package == first
    e.move_creature_joint("Beast", "carpus.R", [-0.2, 0.0, 0.1], mirror=False)
    left = place(e, "carpus.L")
    assert left[0] > 0 and left != pytest.approx([0.2, 0.0, 0.1], abs=1e-3)
    e.pose_joint("Beast", "elbow.L", {"flex": 30.0})
    e.fit_creature("Beast")
    c = e._find("Beast")
    assert c.package != first and not e.creature_joints("Beast")["moved"] and c.keys
    from orrunfx.solvers.character import rig_limits

    sk = rig_limits(c.package).sk
    assert sk.bind[sk.index("carpus.R"), :3, 3] == pytest.approx([-0.2, 0.0, 0.1], abs=1e-5)
    assert sk.bind[sk.index("elbow.R"), :3, 3] == pytest.approx([-x, y + 0.03, z], abs=1e-4)
    e.undo()
    assert e._find("Beast").package == first and e.creature_joints("Beast")["moved"]


def test_settings_of_joints_that_are_gone_go_too(lizard):
    e = lizard
    kept = e.add_bone_constraint("Beast", "elbow.L", "copy_rotation", "", "elbow.R")["id"]
    e.set_bone_constraint("Beast", kept, {"influence": 0.5}, frame=3)
    e.set_bone("Beast", "elbow.L", {"segments": 4})
    e.set_bone("Beast", "elbow.L", {"curve_in_x": 0.01}, frame=3)
    e.rig_setup("Beast", groups={"Mine": ["elbow.L"]}, locks={"elbow.L": ["flex"]})
    e.add_driver("Beast", "turn:elbow.R.flex", [{"kind": "turn", "joint": "elbow.L", "dof": "flex"}])
    e.fit_creature("Beast", template="tail")
    c = e._find("Beast")
    assert "elbow" not in str(c.rig) and not c.channels
    assert e.add_bone_constraint("Beast", "tail03", "copy_rotation", "", "tail02")["id"]
    e.undo(), e.undo()
    assert "elbow.L" in e._find("Beast").rig["constraints"]


def test_another_skeleton_and_what_is_refused(lizard):
    e = lizard
    e.pose_joint("Beast", "elbow.L", {"flex": 30.0})
    e.fit_creature("Beast", template="cat")
    assert e.creature_joints("Beast")["template"] == "cat" and "elbow.L" in e._find("Beast").keys[0].pose  # cats have one too
    e.fit_creature("Beast", template="tail")
    assert "elbow.L" not in str(e._find("Beast").keys) + str(e._find("Beast").channels)
    e.pose_joint("Beast", "tail03", {"swing": 20.0})
    with pytest.raises(CommandError, match="template must be one of"):
        e.make_creature("B2", "dragonfly", "x.obj")
    with pytest.raises(CommandError, match="no such file"):
        e.make_creature("B2", "cat", "x.obj")
    with pytest.raises(CommandError, match="already exists"):
        e.make_creature("Beast", "cat", "x.obj")
    with pytest.raises(CommandError, match="no joint"):
        e.move_creature_joint("Beast", "wing.L", [0, 0, 0])
    assert "Beast" in e.scene.object_names() and "B2" not in e.scene.object_names()


def test_every_ready_skeleton_is_whole():
    rows = Engine().list_creatures()["creatures"]
    assert [r["id"] for r in rows] == list(KINDS) and all(r["joints"] > 8 for r in rows)
    for k in KINDS:
        sk, specs, *_ = skeleton_of(template(k))
        assert all(np.isfinite(d.axis).all() and abs(np.linalg.norm(d.axis) - 1) < 1e-6 for s in specs for d in s.dofs), k


@pytest.mark.parametrize("kind", ["wolf", "horse", "cat", "quadruped"])
def test_a_paw_stays_flat_where_it_is_while_the_body_moves(kind, animal):
    from orrunfx.character import rig_settings as RS
    from orrunfx.character import travel as T

    p, f, _ = animal
    lim = JointLimits(CR.made(kind, template(kind), p, f, muscles=False))
    legs = RS.limbs(lim)
    assert [RS.limb_word(k, legs) for k in legs] == ["left back leg", "left front leg", "right back leg", "right front leg"]
    tall = np.ptp(lim.bind[:, 2, 3])
    for js in legs.values():
        E = T.hand_at(lim, np.zeros(lim.D), js)
        for by in ([0, 0, 0.05], [0, 0.06, 0.03], [0, -0.1, 0.08]):
            to = E[:3, 3] + np.array(by) * tall
            G = T.hand_at(lim, T.reach(lim, np.zeros(lim.D), js, to, E[:3, :3]), js)
            assert np.linalg.norm(G[:3, 3] - to) < 1e-3 * tall and np.linalg.norm(G[:3, :3] - E[:3, :3]) < 0.12, (js, by)


def test_legs_of_a_rigged_file_are_found_by_where_they_are():
    from types import SimpleNamespace as NS

    from orrunfx.character import rig_settings as RS

    rows = [("hips", -1, 0, 0.4, 0.8), ("Blade.{}", 0, 0.1, -0.3, 0.85), ("UpA.{}", 1, 0.1, -0.4, 0.73), ("LoA.{}", 2, 0.1, -0.33, 0.37), ("Wr.{}", 3, 0.1, -0.37, 0.06),
            ("Toe.{}", 4, 0.1, -0.4, 0.02), ("UpB.{}", 0, 0.1, 0.37, 0.77), ("LoB.{}", 6, 0.1, 0.32, 0.44), ("Heel.{}", 7, 0.1, 0.43, 0.3), ("Paw.{}", 8, 0.1, 0.44, 0.06)]  # fmt: skip
    names, parents, at = ["hips"], [-1], [rows[0][2:]]
    for s, w in (("L", 1), ("R", -1)):
        base = len(names) - 1
        for n, p, x, y, z in rows[1:]:
            names.append(n.format(s))
            parents.append(p + base if p else 0)
            at.append((w * x, y, z))
    bind = np.tile(np.eye(4), (len(names), 1, 1))
    bind[:, :3, 3] = at
    got = RS.limbs(NS(sk=NS(joints=names), bind=bind, parents=parents, _dof_joint=np.arange(len(names))))
    assert got["l_foreleg"] == ("UpA.L", "LoA.L", "Wr.L") and got["r_leg"] == ("UpB.R", "LoB.R", "Paw.R") and len(got) == 4


BUILDS = {"tail": 0.012, "tentacle": 0.012, "snake": 0.012}


@pytest.mark.parametrize("kind", sorted(set(KINDS) - {"wolf", "human"}))
def test_every_template_in_another_build_does_not_tear(kind):
    p, f, _ = sausage(template(kind), np.array([1.15, 0.9, 1.1]), BUILDS.get(kind, 0.016))
    room = CR.inside(p, f)
    ch = CR.made("Beast", CR.laid(template(kind), p, f, room), p, f, room, muscles=False)
    lim = JointLimits(ch)
    rng = np.random.default_rng(1)
    for _ in range(4):
        q = rng.uniform(0.7 * lim.range_lo, 0.7 * lim.range_hi)
        q[:3] = 0
        s = stretches(p, f, skinned(p, ch.body.joint_indices, ch.body.joint_weights, lim, q))
        assert np.percentile(s, 99.9) < 3.0 and s.max() < 8.0, (round(float(np.percentile(s, 99.9)), 2), round(float(s.max()), 2))


def test_one_undo_takes_a_rigged_file_out_with_a_full_history(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    rigged(tmp_path / "worm.glb")
    e = Engine()
    e.new_scene()
    e.undo_limit = 3
    for k in range(5):
        e.add_empty(f"Mark {k}")
    e.import_rigged("Worm", str(tmp_path / "worm.glb"), look=False)
    assert e._find("Worm").keys
    e.undo()
    assert "Worm" not in e.scene.object_names()


def test_skin_weights_mirror_on_a_creature(lizard):
    from orrunfx.character import weights as W
    from orrunfx.solvers.character import load_character

    assert [W.other(j) for j in ("elbow.L", "elbow.R", "l_wrist", "r_wrist", "c_head", "tail01")] == ["elbow.R", "elbow.L", "r_wrist", "l_wrist", "c_head", "tail01"]
    e = lizard
    e.weight_tool("Beast", "mirror", side="l")
    ch = load_character(e._find("Beast"))
    names = list(ch.skeleton.joints)
    w = W.dense(ch.body, len(names))
    x = np.asarray(ch.body.points, float)[:, 0]
    left = [i for i, n in enumerate(names) if n.endswith(".L")]
    out = np.sign(ch.skeleton.bind[left[0], 0, 3])
    far = x * out < -0.08
    assert far.any() and w[np.ix_(far, left)].max() < 0.1  # the right legs stay with the right bones


def test_weights_painted_while_a_bone_moves_no_skin_keep_its_share(lizard):
    from orrunfx.character import weights as W
    from orrunfx.solvers.character import load_character

    def share(joint):
        ch = load_character(lizard._find("Beast"))
        return W.dense(ch.body, len(ch.skeleton.joints))[:, list(ch.skeleton.joints).index(joint)].sum()

    was = share("elbow.L")
    lizard.set_bone("Beast", "elbow.L", {"deform": False})
    assert was > 1 and share("elbow.L") == 0
    lizard.weight_tool("Beast", "smooth", "tail03")
    lizard.set_bone("Beast", "elbow.L", {"deform": True})
    assert share("elbow.L") == pytest.approx(was, rel=0.02)
