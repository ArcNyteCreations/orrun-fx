# SPDX-License-Identifier: GPL-3.0-or-later
"""Bones and hard bind (hands-on R2a): bones snap to the middle of the volume, a stroke lays a chain, mirror makes
the other side, parts bind to the bone holding most of their volume, and IK chains (with a pole and an FK switch
that keeps the pose) reach their targets. Exit test: the robot with its segmented tentacle rigged by commands
only, and every joint posed alone moves exactly the parts below it: nothing bleeds across a gap."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.rig import bones as BN
from orrunfx.rig import examples as X
from orrunfx.rig import export as EX
from orrunfx.rig import solve as K
from orrunfx.rig import spec as S
from orrunfx.rig.nodes import pose_of

ARM_Z = 1.42


def _l(p) -> list[float]:
    return [float(x) for x in p]


def _rig_robot() -> dict:
    """The robot rigged with commands only: a spine, a head, arms laid by a stroke from the front, legs by points,
    the tentacle as a six-bone chain, IK on the limbs, then auto bind."""
    e = Engine()
    n = X.robot(e)
    a = e.rig_add(n["model"])
    R, P = a["rig"], a["pose"]
    e.rig_bone(R, "spine", [0, 0, 0.9], [0, 0, 1.12])
    e.rig_bone(R, "chest", [0, 0, 1.12], [0, 0, 1.5], parent="spine")
    e.rig_bone(R, "head", [0, 0, 1.5], [0, 0, 1.8], parent="chest")
    rays = [[[float(x), -2.0, ARM_Z + 0.02], [0.0, 1.0, 0.0]] for x in np.linspace(0.3, 0.84, 14)]
    arm = e.rig_chain(R, "arm", rays=rays, count=2, parent="chest", ik=True, pole=[0.56, 0.6, ARM_Z])
    pt = X.robot_points()
    leg = e.rig_chain(R, "leg", points=[_l(pt[k]) for k in ("hip", "knee", "ankle")], parent="spine", kind="ball",
                      ik=True, pole=[0.12, -0.6, 0.52])  # fmt: skip
    tail = e.rig_chain(R, "tail", points=[_l(p) for p in pt["tail"]], parent="spine")
    bound = e.rig_bind_auto(R)
    return {"e": e, "R": R, "P": P, "arm": arm, "leg": leg, "tail": tail, "bound": bound, "parts": n["parts"]}


@pytest.fixture(scope="module")
def bot():
    return _rig_robot()


# -- the middle of the volume ---------------------------------------------------------------------------------
def test_a_click_on_a_limb_lands_on_its_middle_line_from_any_side():
    e = Engine()
    n = X.robot(e)
    f = e.field(n["model"])
    for o, d in (([0.4, -2, ARM_Z + 0.03], [0, 1, 0]), ([0.4, 2, ARM_Z - 0.04], [0, -1, 0]),
                 ([0.42, 0.02, 3.0], [0, 0, -1]), ([0.4, -2, 3.0], [0, 1, -0.8])):  # fmt: skip
        m = BN.medial(f, o, d)
        assert m is not None
        assert m["point"][1] == pytest.approx(0.0, abs=2e-3) and m["point"][2] == pytest.approx(ARM_Z, abs=2e-3), (
            f"clicked from {d}: the bone sits on the upper arm's axis, not where the ray went in"
        )
        assert m["depth"] == pytest.approx(0.055, abs=2e-3), "halfway through the thickness: a radius deep"
    assert BN.medial(f, [3, -2, 3], [0, 1, 0]) is None, "a click past the model lands nowhere"


def test_a_stroke_lays_an_even_chain_down_the_limb(bot):
    pts = np.asarray(bot["arm"]["points"])
    assert len(pts) == 3
    assert np.abs(pts[:, 1]).max() < 2e-3 and np.abs(pts[:, 2] - ARM_Z).max() < 2e-3, "on the arm's axis"
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert seg[0] == pytest.approx(seg[1], rel=1e-3), "bones of even length (along the stroke)"
    assert pts[1][0] == pytest.approx(X.robot_points()["elbow"][0], abs=0.02), "the joint lands at the elbow"


def test_mirror_names_and_the_other_side(bot):
    assert BN.mirror_name("arm.L") == "arm.R" and BN.mirror_name("arm.L.2.ik") == "arm.R.2.ik"
    assert BN.mirror_name("bot_hand_L") == "bot_hand_R" and BN.mirror_name("spine") is None
    assert BN.side_name("arm", 0.3) == "arm.L" and BN.side_name("arm", -0.3) == "arm.R"
    assert BN.side_name("tail", 0.0) == "tail"
    rig = bot["e"].rig_report(bot["R"])
    bones = rig["bones"]
    for b in ("arm.L.1", "arm.L.2", "leg.L.1", "leg.L.2"):
        m = BN.mirror_name(b)
        assert m in bones, "a stroke on one side of a symmetric model rigs both"
        assert np.allclose(bones[m]["head"], BN.mirror_point(bones[b]["head"]))
        assert bones[m]["parent"] == (BN.mirror_name(bones[b]["parent"]) or bones[b]["parent"])
    chains = rig["chains"]
    assert set(chains) == {"arm.L.2.ik", "arm.R.2.ik", "leg.L.2.ik", "leg.R.2.ik"}, "IK chains mirror with them"


def test_auto_bind_rides_each_part_on_the_bone_holding_it(bot):
    got = bot["bound"]["bound"]
    want = {"bot_upper_arm_L": "arm.L.1", "bot_forearm_L": "arm.L.2", "bot_hand_L": "arm.L.2",
            "bot_upper_arm_R": "arm.R.1", "bot_thigh_R": "leg.R.1", "bot_shin_R": "leg.R.2", "bot_head": "head",
            "bot_chest": "chest", **{f"bot_tail{i}": f"tail.{i}" for i in range(1, 7)}}  # fmt: skip
    for part, bone in want.items():
        assert got[part]["bone"] == bone, part
    assert set(got) == set(bot["parts"]), "every part is bound"
    assert bot["bound"]["spans"] == ["bot_pelvis"], "the pelvis spans spine, legs and tail: flagged for soft weights"


def test_the_robot_reads_as_its_story(bot):
    assert bot["e"].rig_report(bot["P"])["story"] == "17 bones, 4 IK chains"


# -- the exit test: no bleed ----------------------------------------------------------------------------------
def _below(rig: dict, bone: str) -> set[str]:
    kids: dict[str, list[str]] = {}
    for j in rig["joints"]:
        if j["kind"] in S.TREE:
            kids.setdefault(j.get("parent", S.WORLD), []).append(j["child"])
    out, todo = set(), [bone]
    while todo:
        b = todo.pop()
        out.add(b)
        todo += kids.get(b, [])
    return out


def test_posing_every_joint_moves_only_the_parts_below_it(bot):
    """Each bone turned alone, FK: the parts bound to it and its children move rigidly with it; every other part,
    across every gap, stays exactly where it was."""
    e, R, P = bot["e"], bot["R"], bot["P"]
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    for ik in S.iks(rig):
        e.rig_ik_fk(P, ik["id"], "fk")
    owner = S.owner_of(rig)
    f0 = e.field(R)
    sv = K.Solver(rig, K.rest_of(rig))
    fks = {S.fk_channel(j["id"]): 1.0 for j in S.iks(rig)}
    for b in S.bones(rig):
        j = next(x for x in rig["joints"] if x["kind"] in S.TREE and x["child"] == b)
        v = [0.0, 0.0, 25.0] if j["kind"] == "ball" else 25.0
        T = sv.pose({**fks, b: v}).T
        moved = {
            p for p, ob in owner.items() if not np.allclose(T[ob][0], np.eye(3)) or np.any(np.abs(T[ob][1]) > 1e-12)
        }
        assert moved == {p for p, ob in owner.items() if ob in _below(rig, b)}, f"turning {b}"
    # and the field agrees: posed through the node, a far part's surface is where it was, a moved one went along
    e.rig_pose_set(P, "arm.L.1", [0.0, 0.0, 40.0])
    fp = e.field(P)
    T = pose_of(fp)["T"]
    for part in ("bot_upper_arm_L", "bot_hand_L", "bot_chest", "bot_upper_arm_R", "bot_tail3"):
        pts = BN.part_samples(f0, part, n=6)
        Rb, tb = T.get(owner[part], K.IDENT)
        assert (fp.distance(pts @ np.asarray(Rb).T + np.asarray(tb)) < 1e-6).all(), part
    e.rig_clear(P, "all")


# -- IK and FK ------------------------------------------------------------------------------------------------
def test_an_ik_chain_reaches_its_target_and_bends_towards_the_pole():
    b = _rig_robot()
    e, P = b["e"], b["P"]
    rep = e.rig_report(P)
    end0 = np.asarray(rep["values"]["leg.L.2.ik"])
    goal = _l(end0 + [0.0, -0.08, 0.22])
    r = e.rig_pose_set(P, "leg.L.2.ik", goal)
    assert next(x for x in r["rows"] if x["id"] == "leg.L.2.ik")["state"] == "ok"
    T = pose_of(e.field(P))["T"]
    rig = S.parse(e.scene.graph["nodes"][b["R"]]["params"]["rig"])
    ik = S.joint(rig, "leg.L.2.ik")
    assert np.allclose(K.apply(T["leg.L.2"], ik["end"]["point"]), goal, atol=1e-5), "the foot reaches the target"
    knee = K.apply(T["leg.L.1"], X.robot_points()["knee"])
    assert knee[1] < -0.02, "the knee bends forward, towards its pole"
    # FK snap keeps the pose, then posing FK moves the end off the target; IK snap puts the target on the end
    e.rig_ik_fk(P, "leg.L.2.ik", "fk")
    T2 = pose_of(e.field(P))["T"]
    assert np.allclose(K.apply(T2["leg.L.2"], ik["end"]["point"]), goal, atol=1e-5)
    assert "leg.L.1" in e.rig_report(P)["free"] and "leg.L.2.ik" not in e.rig_report(P)["free"]
    e.rig_pose_set(P, "leg.L.1", [20.0, 0.0, 0.0])
    T3 = pose_of(e.field(P))["T"]
    end3 = K.apply(T3["leg.L.2"], ik["end"]["point"])
    r = e.rig_ik_fk(P, "leg.L.2.ik", "ik")
    assert r["chains"]["leg.L.2.ik"]["mode"] == "ik"
    T4 = pose_of(e.field(P))["T"]
    assert np.allclose(K.apply(T4["leg.L.2"], ik["end"]["point"]), end3, atol=1e-5), "IK snap keeps the foot"
    with pytest.raises(CommandError, match="set by leg.L.2.ik"):
        e.rig_pose_set(P, "leg.L.1", [0.0, 0.0, 0.0])


def test_the_ik_fk_switch_keys_and_holds_until_the_next_key():
    b = _rig_robot()
    e, P = b["e"], b["P"]
    e.rig_key(P, frame=1)
    e.rig_ik_fk(P, "arm.L.2.ik", "fk", frame=10)
    ch = json.loads(e.scene.graph["nodes"][P]["params"]["channels"])
    keys = ch["arm.L.2.ik.fk"]["keys"]
    assert keys[-1][0] == 10 and keys[-1][1] == 1.0 and keys[-1][2] == "constant"
    assert e.rig_report(P, frame=5)["chains"]["arm.L.2.ik"]["mode"] == "ik"
    assert e.rig_report(P, frame=12)["chains"]["arm.L.2.ik"]["mode"] == "fk"


# -- editing bones --------------------------------------------------------------------------------------------
def test_removing_a_bone_rehangs_its_children_and_takes_its_ik_chain():
    b = _rig_robot()
    e, R = b["e"], b["R"]
    out = e.rig_bone_remove(R, "arm.L.1")
    assert "arm.L.2.ik" in out["removed"]
    rep = e.rig_report(R)
    assert rep["bones"]["arm.L.2"]["parent"] == "chest", "the forearm hangs on the chest now"
    assert "bot_upper_arm_L" not in S.owner_of(S.parse(e.scene.graph["nodes"][R]["params"]["rig"]))
    e.undo()
    assert "arm.L.1" in e.rig_report(R)["bones"]


def test_bind_by_hand_and_unbind():
    b = _rig_robot()
    e, R = b["e"], b["R"]
    e.rig_bind(R, "chest", ["bot_pelvis"])
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    assert S.owner_of(rig)["bot_pelvis"] == "chest"
    e.rig_bind(R, "world", ["bot_pelvis"])
    assert "bot_pelvis" not in S.owner_of(S.parse(e.scene.graph["nodes"][R]["params"]["rig"]))
    with pytest.raises(CommandError, match="no bone"):
        e.rig_bind(R, "nope", ["bot_pelvis"])


def test_bad_bones_say_why():
    with pytest.raises(S.RigError, match="same point"):
        S.parse({"bodies": {"a": {"parts": [], "bone": {"head": [0, 0, 0], "tail": [0, 0, 0]}}}, "joints": []})
    b = _rig_robot()
    with pytest.raises(CommandError, match="no parent bone"):
        b["e"].rig_bone(b["R"], "x", [0, 0, 0], [0, 0, 1], parent="nope")
    with pytest.raises(CommandError, match="missed the model"):
        b["e"].rig_chain(b["R"], "y", rays=[[[5, -2, 5], [0, 1, 0]], [[5.1, -2, 5], [0, 1, 0]]])


def test_bones_export_as_a_skeleton(bot, tmp_path):
    e, P = bot["e"], bot["P"]
    out = e.rig_export(P, str(tmp_path / "bot.bvh"), 1, 3)
    text = (tmp_path / "bot.bvh").read_text()
    assert out["bodies"] == 17 and "JOINT arm.L.2" in text and "JOINT tail.6" in text
    h = EX.hierarchy(S.parse(e.scene.graph["nodes"][bot["R"]]["params"]["rig"]))
    assert h["arm.L.2"]["parent"] == "arm.L.1" and h["spine"]["parent"] == ""


def test_a_mirrored_hinge_bends_the_mirror_way_and_mirrors_only_real_parts():
    rig = S.empty()
    BN.add_bone(rig, "upper.L", [0.3, 0, 1.4], [0.56, 0, 1.4])
    BN.add_bone(rig, "fore.L", [0.56, 0, 1.4], [0.8, 0, 1.4], "upper.L", "hinge", [0.0, 150.0], [0.0, 1.0, 0.0])
    rig["bodies"]["fore.L"]["parts"] = ["fore_L", "glove_L"]
    BN.mirror_bones(rig, ["upper.L", "fore.L"], parts={"fore_L", "fore_R", "glove_L"})
    assert rig["bodies"]["fore.R"]["parts"] == ["fore_R"], "glove_R isn't in the model: not bound"
    sv = K.Solver(rig, K.rest_of(rig))
    T = sv.pose({"fore.L": 90.0, "fore.R": 90.0}).T
    tl = K.apply(T["fore.L"], [0.8, 0, 1.4])
    tr = K.apply(T["fore.R"], [-0.8, 0, 1.4])
    assert np.allclose(tr, [-tl[0], tl[1], tl[2]], atol=1e-9), "the same value bends both sides as mirror images"
    assert S.joint(rig, "fore.R")["limits"] == [0.0, 150.0]


def test_mirroring_part_of_an_ik_limb_skips_its_ik_and_a_bone_with_a_pin_can_go():
    rig = S.empty()
    BN.add_chain(rig, "arm.L", [[0.3, 0, 1.4], [0.56, 0, 1.4], [0.8, 0, 1.4]])
    BN.add_ik(rig, ["arm.L.1", "arm.L.2"])
    made = BN.mirror_bones(rig, ["arm.L.2"])
    S.check(rig)
    assert made == ["arm.R.2"] and [j["id"] for j in S.iks(rig)] == ["arm.L.2.ik"], "no IK over a half-made limb"
    rig["joints"].append({"id": "strap", "kind": "pin", "a": {"body": "arm.L.2", "point": [0.7, 0, 1.4]},
                          "b": {"body": "arm.R.2", "point": [-0.7, 0, 1.4]}})  # fmt: skip
    gone = BN.remove_bone(rig, "arm.L.2")
    S.check(rig)
    assert {"arm.L.2", "arm.L.2.ik", "strap"} <= gone


def test_an_unreachable_target_costs_no_more_than_before():
    """The bent restart is only for a straight chain whose target is within reach."""
    b = _rig_robot()
    rig = S.parse(b["e"].scene.graph["nodes"][b["R"]]["params"]["rig"])
    sv = K.Solver(rig, K.rest_of(rig))
    calls = []
    lm = sv._lm
    sv._lm = lambda *a, **k: (calls.append(1), lm(*a, **k))[1]
    p = sv.pose({"arm.L.2.ik": [3.0, 0.0, 1.42]})
    assert next(r for r in p.rows if r["id"] == "arm.L.2.ik")["state"] == "out of reach"
    assert len(calls) <= 21, "the walk from rest only (1 + 4 + 16 solves)"
