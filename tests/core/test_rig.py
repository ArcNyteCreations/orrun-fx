# SPDX-License-Identifier: GPL-3.0-or-later
"""Mechanical rigs (hands-on modelling R1, docs/RIG_MODE.md): joints, the closed-loop linkage solver, the posed
field, click-a-pin snapping, Physical mode (motors, stall, break, rocks) and skeleton export.

R1's exit tests are here: the excavator arm rigged by commands only, its keyed dig cycle (every loop closed,
every joint inside its limits) and the same rig dropped Physical under falling rocks (same joints, kinematic equals
physical at rest, a motor that stalls and a joint that breaks)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.rig import deform as D
from orrunfx.rig import examples as X
from orrunfx.rig import export as EX
from orrunfx.rig import nodes as RN
from orrunfx.rig import physical as P
from orrunfx.rig import solve as K
from orrunfx.rig import spec as S
from orrunfx.rig.commands import RIG_COMMANDS, story


@pytest.fixture(scope="module")
def exc():
    e = Engine()
    names = X.excavator(e)
    f = e.field(names["rig"])
    assert f is not None, "the excavator's rig cooks"
    return e, names, f


def _hatch() -> Engine:
    """A frame with a hatch on a pin: the smallest hinge."""
    e = Engine()
    e.create_node("field_box", "frame", {"size": [0.6, 0.4, 0.05], "center": [0, 0, 0.025]})
    e.create_node("field_box", "lid", {"size": [0.5, 0.36, 0.02], "center": [0.25, 0, 0.07]})
    e.create_node("field_cylinder", "pin", {"radius": 0.012, "height": 0.38, "center": [0.0, 0, 0.07],
                                            "rotation": [90.0, 0.0, 0.0]})  # fmt: skip
    e.create_node("field_boolean", "hatch", {"mode": "union"})
    e.connect("frame", "field", "hatch", "a")
    for k in ("lid", "pin"):
        e.connect(k, "field", "hatch", "b")
    e.set_node_flag("hatch", "display")
    return e


# -- the rig as data ------------------------------------------------------------------------------------------
def test_a_bad_rig_says_why():
    ok = {"bodies": {"a": {"parts": ["x"]}}, "joints": []}
    S.check(S.parse(ok))
    cases = [
        ({"bodies": {"a": {"parts": ["x"]}, "b": {"parts": ["x"]}}, "joints": []}, "rides two bodies"),
        ({**ok, "joints": [{"id": "h", "kind": "hinge", "child": "zz", "anchor": [0, 0, 0], "axis": [0, 0, 1]}]},
         "no child body"),
        ({**ok, "joints": [{"id": "h", "kind": "hinge", "child": "a", "anchor": [0, 0, 0], "axis": [0, 0, 0]}]},
         "must not be zero"),
        ({**ok, "joints": [{"id": "h", "kind": "hinge", "child": "a", "anchor": [0, 0, 0], "axis": [0, 0, 1]},
                           {"id": "h2", "kind": "slider", "child": "a", "anchor": [0, 0, 0], "axis": [0, 0, 1]}]},
         "already hangs on"),
        ({**ok, "joints": [{"id": "g", "kind": "gear", "driver": "h", "driven": "h"}]}, "give a ratio"),
        ({**ok, "joints": [{"id": "h", "kind": "wobble"}]}, "kind must be one of"),
    ]  # fmt: skip
    for rig, why in cases:
        with pytest.raises(S.RigError, match=why):
            S.parse(rig)


def test_every_rig_command_is_on_the_engine_and_in_the_agent_group():
    from orrunfx.agent import GROUPS
    from orrunfx.core.commands import COMMANDS

    for name in RIG_COMMANDS:
        assert callable(getattr(Engine, name)) and name in COMMANDS
    assert set(GROUPS["rig"]) == set(RIG_COMMANDS)


# -- kinematics ----------------------------------------------------------------------------------------------
def _solver(rig: dict, radii: dict | None = None) -> K.Solver:
    rig = S.parse(rig)
    return K.Solver(rig, K.rest_of(rig, (radii or {}).get))


def test_hinge_slider_screw_and_ball_move_their_child_about_the_anchor():
    rig = {"bodies": {"a": {"parts": []}, "b": {"parts": []}, "c": {"parts": []}, "d": {"parts": []}},
           "joints": [{"id": "h", "kind": "hinge", "child": "a", "anchor": [1, 0, 0], "axis": [0, 0, 1]},
                      {"id": "s", "kind": "slider", "parent": "a", "child": "b", "anchor": [2, 0, 0],
                       "axis": [1, 0, 0], "limits": [0, 0.5]},
                      {"id": "w", "kind": "screw", "child": "c", "anchor": [0, 0, 0], "axis": [0, 0, 1],
                       "lead": 0.01, "limits": [-3600, 3600]},
                      {"id": "ball", "kind": "ball", "child": "d", "anchor": [0, 0, 1]}]}  # fmt: skip
    sv = _solver(rig)
    p = sv.pose({"h": 90.0, "s": 0.3, "w": 720.0, "ball": [0, 0, 90.0]})
    assert np.allclose(K.apply(p.T["a"], [2, 0, 0]), [1, 1, 0]), "a hinge turns about its anchor"
    assert np.allclose(K.apply(p.T["b"], [2, 0, 0]), [1, 1.3, 0]), "a slider on a turned parent slides along it"
    assert np.allclose(K.apply(p.T["c"], [0, 0, 0]), [0, 0, 0.02]), "two turns of a 10 mm lead screw: 20 mm"
    assert np.allclose(K.apply(p.T["d"], [1, 0, 1]), [0, 1, 1])
    p2 = sv.pose({"s": 0.9})
    row = next(r for r in p2.rows if r["id"] == "s")
    assert p2.values["s"] == 0.5 and row["state"] == "at limit", "past a limit the joint holds at it and says so"


def test_gears_belts_racks_and_drivers_turn_one_joint_from_another():
    rig = {"bodies": {k: {"parts": []} for k in ("p", "g", "b", "r", "d")},
           "joints": [{"id": "pin", "kind": "hinge", "child": "p", "anchor": [0, 0, 0], "axis": [0, 0, 1],
                       "limits": [-720, 720]},
                      {"id": "gear", "kind": "hinge", "child": "g", "anchor": [1, 0, 0], "axis": [0, 0, 1]},
                      {"id": "belt", "kind": "hinge", "child": "b", "anchor": [2, 0, 0], "axis": [0, 0, 1]},
                      {"id": "rack", "kind": "slider", "child": "r", "anchor": [0, 1, 0], "axis": [1, 0, 0],
                       "limits": [-1, 1]},
                      {"id": "drv", "kind": "hinge", "child": "d", "anchor": [3, 0, 0], "axis": [0, 0, 1]},
                      {"id": "g1", "kind": "gear", "driver": "pin", "driven": "gear", "driver_shape": "small",
                       "driven_shape": "big"},
                      {"id": "b1", "kind": "belt", "driver": "pin", "driven": "belt", "ratio": 0.5},
                      {"id": "r1", "kind": "rack", "driver": "pin", "driven": "rack", "radius": 0.05},
                      {"id": "d1", "kind": "driver", "driven": "drv", "expr": 'ch("gear") * 2 + 1'}]}  # fmt: skip
    sv = _solver(rig, {"small": 0.1, "big": 0.4})
    v = sv.pose({"pin": 180.0}).values
    assert v["gear"] == pytest.approx(-45.0), "meshing gears turn the other way, by the radius ratio"
    assert v["belt"] == pytest.approx(90.0) and v["rack"] == pytest.approx(np.pi * 0.05)
    assert v["drv"] == pytest.approx(-89.0)
    assert "gear" not in sv.free and "pin" in sv.free


def test_aim_and_ik_turn_their_joints_onto_the_target():
    rig = {"bodies": {"cam": {"parts": []}, "up": {"parts": []}, "low": {"parts": []}},
           "joints": [{"id": "pan", "kind": "ball", "child": "cam", "anchor": [0, 0, 1]},
                      {"id": "look", "kind": "aim", "body": "cam", "axis": [1, 0, 0],
                       "target": {"point": [0, 2, 1]}, "solves": ["pan"]},
                      {"id": "sh", "kind": "hinge", "child": "up", "anchor": [5, 0, 0], "axis": [0, 0, 1]},
                      {"id": "el", "kind": "hinge", "parent": "up", "child": "low", "anchor": [6, 0, 0],
                       "axis": [0, 0, 1]},
                      {"id": "reach", "kind": "ik", "end": {"body": "low", "point": [7, 0, 0]},
                       "chain": ["sh", "el"]}]}  # fmt: skip
    sv = _solver(rig)
    p = sv.pose({"reach": [6.0, 1.2, 0.0]})
    assert np.allclose(p.T["cam"][0] @ [1, 0, 0], [0, 1, 0], atol=1e-6), "the camera looks at the target"
    assert np.allclose(K.apply(p.T["low"], [7, 0, 0]), [6.0, 1.2, 0.0], atol=1e-6), "the chain reaches"
    far = sv.pose({"reach": [9.0, 0.0, 0.0]})
    assert next(r for r in far.rows if r["id"] == "reach")["state"] == "out of reach"


# -- the excavator: R1's exit test ----------------------------------------------------------------------------
def test_the_excavator_rig_reads_as_its_story(exc):
    e, n, _ = exc
    rep = e.rig_report(n["pose"], 1)
    assert rep["story"].startswith("7 hinges, 3 pistons, 1 pin, 1 gear pair")
    assert set(rep["free"]) == {"pinion", "boom_ram", "stick_ram", "bucket_ram"}, "the rams and the slew drive it"


def test_the_dig_cycle_closes_every_loop_inside_every_limit(exc):
    e, n, f = exc
    sv = RN.solver_of(f)
    ch = json.loads(e.scene.graph["nodes"][n["pose"]]["params"]["channels"])
    worst = 0.0
    for fr in range(1, X.DIG + 1, 5):
        info = RN.pose_of(e.field(n["pose"], frame=fr))
        worst = max(worst, info["loop_error"])
        for row in info["rows"]:
            assert row["state"] in ("ok", "near limit"), (fr, row)
            if "limits" in row and not isinstance(row["value"], list):
                assert row["limits"][0] - 1e-9 <= row["value"] <= row["limits"][1] + 1e-9
        # the rams are as long as keyed, and the bucket link's pin meets the bucket
        p = sv.pose(K.values_at(ch, fr))
        for ram in ("boom_ram", "stick_ram", "bucket_ram"):
            j = sv.by_id[ram]
            assert np.linalg.norm(p.point(j["b"]) - p.point(j["a"])) == pytest.approx(
                K.values_at(ch, fr)[ram], abs=1e-6
            )
        pin = sv.by_id["bucket_link"]
        assert np.linalg.norm(p.point(pin["a"]) - p.point(pin["b"])) < 1e-6
    assert worst < 1e-6
    mid = RN.pose_of(e.field(n["pose"], frame=48))["values"]
    assert mid["stick"] < -40 and mid["slew"] == pytest.approx(-60.0), "the stick is out and the turret swung"


def test_the_posed_field_moves_each_part_with_its_body(exc):
    e, n, f = exc
    rest = f.recipe()
    posed = e.field(n["pose"], frame=48)
    info = RN.pose_of(posed)
    pr = posed.recipe()
    R, t = info["T"]["bucket"]
    for shape in ("exc_bucket", "exc_pocket"):  # the pocket (a cutter) rides the bucket it is bound to
        c0 = np.asarray(rest.nodes[shape]["transform"]["translate"])
        assert np.allclose(pr.nodes[shape]["transform"]["translate"], R @ c0 + t, atol=1e-9)
    assert pr.nodes["exc_base"] == rest.nodes["exc_base"], "a part in no body stays put"
    # barrel and rod stay on their ram's line
    sv = RN.solver_of(f)
    ram = sv.by_id["boom_ram"]
    a, b = K.apply(info["T"]["turret"], ram["a"]["point"]), K.apply(info["T"]["boom"], ram["b"]["point"])
    Rb, _ = info["extra"]["boom_barrel"]
    d0 = np.subtract(ram["b"]["point"], ram["a"]["point"])
    assert abs(float(Rb @ d0 @ (b - a)) / np.linalg.norm(d0) / np.linalg.norm(b - a) - 1.0) < 1e-9


# -- click a pin, get a hinge ------------------------------------------------------------------------------------
def test_clicking_a_pin_snaps_a_hinge_to_its_exact_axis(exc):
    e, n, _ = exc
    s = e.rig_snap(n["rig"], "exc_foot_pin.wall")
    assert s["kind"] == "hinge" and np.allclose(s["anchor"], X.FOOT) and np.allclose(np.abs(s["axis"]), [0, 1, 0])
    cap = e.rig_snap(n["rig"], "exc_pinion.+z")
    assert np.allclose(cap["anchor"], [0.9, 0, 0.66]) and np.allclose(cap["axis"], [0, 0, 1])
    flat = e.rig_snap(n["rig"], "exc_turret.+x")
    assert flat["kind"] == "slider" and np.allclose(flat["axis"], [1, 0, 0])


def test_a_hatch_rigged_by_hand_with_commands_and_undo():
    e = _hatch()
    out = e.rig_add("hatch")
    assert out["made"] and e.scene.graph["display"] == out["pose"]
    e.rig_body(out["rig"], "lid", ["lid"])
    j = e.rig_joint(out["rig"], "hinge", parent="world", child="lid", at="pin.wall", limits=[-110, 0])["joint"]
    assert np.allclose(j["anchor"], [0, 0, 0.07]) and np.allclose(j["axis"], [0, 1, 0])
    rep = e.rig_pose_set(out["pose"], "lid", 90.0, frame=1)
    assert rep["values"]["lid"] == pytest.approx(0.0), "a hinge stops at its limit"
    e.rig_pose_set(out["pose"], "lid", -90.0, frame=1, key=True)  # about +y: negative lifts the lid
    e.rig_pose_set(out["pose"], "lid", 0.0, frame=25)  # a keyed channel keys again
    mid = e.rig_report(out["pose"], 13)["values"]["lid"]
    assert -90.0 < mid < 0.0
    lid = e.field(out["pose"], frame=1).recipe()
    R = __import__("orrunfx.fields.core.sdf", fromlist=["x"]).rotation_matrix(lid.nodes["lid"]["transform"]["rotate"])
    assert np.allclose(R @ [1, 0, 0], [0, 0, 1], atol=1e-9), "the lid stands up at 90°"
    e.rig_clear(out["pose"], "rotation")
    assert e.rig_report(out["pose"], 1)["values"]["lid"] == 0.0
    e.undo()
    assert e.rig_report(out["pose"], 1)["values"]["lid"] == pytest.approx(-90.0), "clearing is one undo step"
    with pytest.raises(CommandError, match="not a joint that moves"):
        e.rig_joint(out["rig"], "pin", a={"body": "lid", "point": [0, 0, 0]}, b={"point": [0, 0, 0]},
                    solves=["nope"])  # fmt: skip
    e.rig_key(out["pose"], frame=40)
    assert len(json.loads(e.scene.graph["nodes"][out["pose"]]["params"]["channels"])["lid"]["keys"]) == 3
    with pytest.raises(CommandError):
        e.rig_body(out["rig"], "lid", "lid")


def test_story_counts_and_trouble():
    rig = {"bodies": {}, "joints": [{"kind": "hinge"}, {"kind": "hinge"}, {"kind": "piston"}, {"kind": "gear"}]}
    assert story(rig) == "2 hinges, 1 piston, 1 gear pair"
    assert story({"bodies": {}, "joints": []}).startswith("Not rigged yet")
    assert story(rig, [{"state": "stalled"}]).endswith("(1 needs a look)")


# -- physical mode ----------------------------------------------------------------------------------------------
def _sim(f, rig: dict, values: dict, frames: int, rocks=(), substeps: int = 16) -> P.Sim:
    sv = K.Solver(rig, K.rest_of(rig, D.radius_reader(f)))
    pose = sv.pose(values)
    sim = P.Sim(rig, sv, D.Bodies(f, rig), pose, P.Settings(substeps=substeps, rocks=list(rocks)))
    for _ in range(frames):
        sim.step_frame(pose)
    return sim


def _held(exc):
    L = X.rest_lengths()
    return {"pinion": 200.0, "boom_ram": L["boom_ram"] * 1.1, "stick_ram": L["stick_ram"] * 0.9,
            "bucket_ram": L["bucket_ram"] * 1.1}  # fmt: skip


def test_kinematic_equals_physical_at_rest(exc):
    _, _, f = exc
    rig = RN.rig_of(f)
    sim = _sim(f, rig, _held(exc), 24)
    kin = RN.solver_of(f).pose(_held(exc))
    geo = D.Bodies(f, rig)
    for b, (R, t) in sim.transforms().items():
        R2, t2 = kin.T[b]
        pts = geo.surface[b]
        if len(pts):
            assert np.linalg.norm(pts @ R.T + t - (pts @ R2.T + t2), axis=1).max() < 1e-3, b
    assert all(r["state"] == "ok" for r in sim.rows())


def test_a_weak_motor_stalls_and_a_weak_joint_breaks(exc):
    _, _, f = exc
    rig = json.loads(json.dumps(RN.rig_of(f)))
    S.joint(rig, "boom_ram")["motor"] = {"limit": 20_000.0}
    sim = _sim(f, rig, _held(exc), 12)
    row = next(r for r in sim.rows() if r["id"] == "boom_ram")
    assert row["state"] == "stalled" and row["force"] == pytest.approx(20_000.0, rel=1e-6)
    assert P.measured(sim)["boom_ram"] < _held(exc)["boom_ram"] - 0.05, "the boom sinks on a weak ram"
    rig = json.loads(json.dumps(RN.rig_of(f)))
    S.joint(rig, "bucket_link")["break"] = {"force": 3_000.0}
    sim = _sim(f, rig, _held(exc), 12)
    assert next(r for r in sim.rows() if r["id"] == "bucket_link")["state"] == "broken"
    kin = RN.solver_of(f).pose(_held(exc))
    drop = K.apply(kin.T["bucket"], X.BUCKET)[2] - (sim.bodies["bucket"].world(X.BUCKET))[2]
    assert abs(drop) < 0.02, "the bucket still hangs on its own pin"
    swing = abs(P.measured(sim)["bucket"] - kin.values["bucket"])
    assert swing > 5.0, "with its link broken the bucket swings free on its pin"


def test_the_dig_cycle_under_falling_rocks_keeps_the_same_joints(exc):
    e, n, f = exc
    rig = RN.rig_of(f)
    e.rig_rocks(n["pose"], count=10, over="bucket", radius=0.08, height=0.6, spread=0.2, seed=3, at=2)
    e.rig_mode(n["pose"], "physical")
    phys = json.loads(e.scene.graph["nodes"][n["pose"]]["params"]["physics"])
    assert len(phys["rocks"]) == 10
    geo = D.Bodies(f, rig)
    for fr in (12, 24, 36):
        info = RN.pose_of(e.field(n["pose"], frame=fr))
        assert info["mode"] == "physical"
        assert all(r["state"] in ("ok", "at motor limit") for r in info["rows"]), info["rows"]
        for jid in ("slew", "boom", "stick", "bucket"):
            assert info["values"][jid] == pytest.approx(info["target"][jid], abs=2.0), (fr, jid)
        posed = e.field(n["pose"], frame=fr).recipe()
        rocks = [k for k in posed.nodes if k.startswith("rig_rock_")]
        for k in rocks:  # no rock sinks into a part
            c = np.asarray(posed.nodes[k]["transform"]["translate"])
            rad = posed.nodes[k]["radius"]
            for b, (R, t) in info["T"].items():
                if geo.shapes.get(b):
                    assert geo.distance(b, (R.T @ (c - t))[None])[0] > rad - 0.03, (fr, k, b)
    e.undo()
    e.undo()


# -- skeleton export ----------------------------------------------------------------------------------------
def test_zxy_round_trips():
    for z, x, y in ((10, 20, 30), (-80, 45, 170), (0, -60, 5)):
        assert np.allclose(EX.zxy(EX.zxy_matrix(z, x, y)), [z, x, y], atol=1e-9)


def test_bvh_and_json_export_rebuild_the_pose(exc, tmp_path):
    e, n, f = exc
    out = e.rig_export(n["pose"], str(tmp_path / "dig.bvh"), 40, 42)
    assert out["frames"] == 3
    text = (tmp_path / "dig.bvh").read_text()
    assert text.startswith("HIERARCHY") and "JOINT bucket" in text and "Frames: 3" in text
    # rebuild frame 42 from the BVH channels and compare with the pose
    rig = RN.rig_of(f)
    h = EX.hierarchy(rig)
    order = [ln.split()[1] for ln in text.splitlines() if ln.strip().startswith("JOINT")]
    vals = [float(v) for v in text.strip().splitlines()[-1].split()][6:]
    T: dict = {}
    for i, b in enumerate(order):
        x, y, z, rz, rx, ry = vals[6 * i : 6 * i + 6]
        par = h[b]["parent"]
        Rp, tp = T[par] if par else K.IDENT
        piv = np.asarray(h[b]["pivot"])
        ppiv = np.asarray(h[par]["pivot"]) if par else np.zeros(3)
        R = Rp @ EX.zxy_matrix(rz, rx, ry)
        world = Rp @ ppiv + tp + Rp @ (piv - ppiv + np.array([x, y, z]))
        T[b] = (R, world - R @ piv)
    info = RN.pose_of(e.field(n["pose"], frame=42))
    for b in ("boom", "stick", "bucket", "link"):
        assert np.allclose(T[b][0], info["T"][b][0], atol=1e-5) and np.allclose(T[b][1], info["T"][b][1], atol=1e-5)
    js = e.rig_export(n["pose"], str(tmp_path / "dig.json"), 40, 41)
    data = json.loads((tmp_path / "dig.json").read_text())
    assert js["frames"] == 2 and data["format"] == "orrunfx.skeleton/1" and "bucket" in data["frames"][0]
    with pytest.raises(CommandError, match="bvh or a .json"):
        e.rig_export(n["pose"], str(tmp_path / "dig.txt"))


def test_a_hinge_with_only_a_torque_limit_breaks(exc):
    _, _, f = exc
    for limit, state in ((1.0, "broken"), (1e9, "ok")):
        rig = json.loads(json.dumps(RN.rig_of(f)))
        S.joint(rig, "stick")["break"] = {"torque": limit}
        sim = _sim(f, rig, _held(exc), 6)
        assert next(r for r in sim.rows() if r["id"] == "stick")["state"] == state, limit


def test_a_ram_barrel_cannot_be_held_by_another_joint(exc):
    _, _, f = exc
    rig = json.loads(json.dumps(RN.rig_of(f)))
    rig["joints"].append({"kind": "hinge", "id": "oops", "parent": "boom", "child": "boom_barrel",
                          "anchor": [0, 0, 0], "axis": [0, 1, 0]})  # fmt: skip
    with pytest.raises(S.RigError, match="barrel or rod"):
        S.check(rig)


def test_rigging_again_reuses_the_rig_and_a_bare_rig_gets_its_pose():
    e = _hatch()
    out = e.rig_add("hatch")
    e.set_node_flag("hatch", "display")
    again = e.rig_add("hatch")
    assert again == {"rig": out["rig"], "pose": out["pose"], "made": False}
    assert e.scene.graph["display"] == out["pose"]
    assert sum(n["type"] == "rig" for n in e.scene.graph["nodes"].values()) == 1
    e.delete_node(out["pose"])
    bare = e.rig_add(out["rig"])
    assert bare["made"] and bare["pose"] and e.scene.graph["display"] == bare["pose"]


def test_removing_a_body_takes_the_loops_that_move_it(exc):
    e, n, _ = exc
    before = e.rig_report(n["pose"])
    rig = json.loads(e.scene.graph["nodes"][n["rig"]]["params"]["rig"])
    e.rig_body(n["rig"], "boom", [])
    after = json.loads(e.scene.graph["nodes"][n["rig"]]["params"]["rig"])
    ids = {j["id"] for j in after["joints"]}
    assert "boom" not in ids and "boom_ram" not in ids, "the ram that solved the boom goes with it"
    e.undo()
    assert json.loads(e.scene.graph["nodes"][n["rig"]]["params"]["rig"]) == rig
    assert e.rig_report(n["pose"])["values"] == before["values"]


def test_a_driver_on_the_frame_animates_without_keys():
    e = _hatch()
    out = e.rig_add("hatch")
    e.rig_body(out["rig"], "lid", ["lid"])
    e.rig_joint(out["rig"], "hinge", child="lid", at="pin.wall", limits=[-110, 0])
    e.rig_joint(out["rig"], "driver", driven="lid", expr="-F")
    assert e.rig_report(out["pose"], 10)["values"]["lid"] == pytest.approx(-10.0)
    assert e.rig_report(out["pose"], 30)["values"]["lid"] == pytest.approx(-30.0)


def test_physical_starts_cleanly_from_a_half_frame_and_export_stops_at_end(tmp_path):
    e = _hatch()
    out = e.rig_add("hatch")
    e.rig_body(out["rig"], "lid", ["lid"])
    e.rig_joint(out["rig"], "hinge", child="lid", at="pin.wall", limits=[-110, 0])
    e.set_node_param(out["pose"], "physics", json.dumps({"start": 0.5, "substeps": 4}))
    e.rig_mode(out["pose"], "physical")
    assert "lid" in e.rig_report(out["pose"], 1)["values"]
    e.set_node_param(out["pose"], "physics", "{substeps: 8}")
    bad = e.rig_report(out["pose"], 2)
    assert "values" not in bad and "does not cook" in bad["error"], "a typo in Physics is a node error, not a crash"
    e.rig_mode(out["pose"], "kinematic")
    assert e.rig_export(out["pose"], str(tmp_path / "a.json"), start=1, end=2.6)["frames"] == 2


def _hanging(stiffness: float, damping: float, preload: float = 0.0):
    """A steel block on a vertical spring under a fixed frame: the smallest spring."""
    e = Engine()
    e.create_node("field_box", "frame", {"size": [0.4, 0.4, 0.05], "center": [0, 0, 1.0]})
    e.create_node("field_box", "block", {"size": [0.1, 0.1, 0.1], "center": [0, 0, 0.6]})
    e.create_node("field_boolean", "rigg", {"mode": "union"})
    e.connect("frame", "field", "rigg", "a")
    e.connect("block", "field", "rigg", "b")
    e.set_node_flag("rigg", "display")
    out = e.rig_add("rigg")
    e.rig_body(out["rig"], "block", ["block"])
    e.rig_joint(out["rig"], "spring", id="coil", child="block", anchor=[0, 0, 0.6], axis=[0, 0, 1],
                limits=[-0.5, 0.3], stiffness=stiffness, damping=damping, preload=preload)  # fmt: skip
    f = e.field(out["rig"])
    rig = RN.rig_of(f)
    return e, out, f, rig, D.Bodies(f, rig).mass["block"]


def test_a_spring_holds_its_load_with_the_right_tension_and_stretch():
    k = 40_000.0
    _, _, f, rig, m = _hanging(k, damping=400.0)
    sim = _sim(f, rig, {}, 72)
    mg = m * 9.81
    travel = P.measured(sim)["coil"]
    assert travel == pytest.approx(-mg / k, rel=0.03), "it stretches m g / k under its block"
    row = next(r for r in sim.rows() if r["id"] == "coil")
    assert row["tension"] == pytest.approx(-mg, rel=0.03), "it carries the block's weight (pulled down: negative)"


def test_a_spring_bounces_less_with_damping_and_preload_shifts_where_it_rests():
    def swing(damping):
        _, _, f, rig, _ = _hanging(20_000.0, damping)
        sim, xs = _sim(f, rig, {}, 0), []
        sv = RN.solver_of(f)
        for _ in range(24):
            sim.step_frame(sv.pose({}))
            xs.append(P.measured(sim)["coil"])
        return max(xs[12:]) - min(xs[12:])

    assert swing(2_000.0) < 0.2 * swing(0.0), "damping takes the bounce out"
    _, _, f, rig, m = _hanging(40_000.0, 400.0, preload=-200.0)
    sim = _sim(f, rig, {}, 72)
    assert P.measured(sim)["coil"] == pytest.approx(-(m * 9.81 - 200.0) / 40_000.0, rel=0.05)


def test_kinematic_springs_read_their_static_tension():
    e, out, _, _, _ = _hanging(10_000.0, 0.0, preload=50.0)
    e.rig_pose_set(out["pose"], "coil", -0.02, frame=1)
    row = next(r for r in e.rig_report(out["pose"], 1)["rows"] if r["id"] == "coil")
    assert row["tension"] == pytest.approx(50.0 - 200.0)
    with pytest.raises(CommandError, match="preload needs a stiffness"):
        e.rig_joint_set(out["rig"], "coil", {"stiffness": 0.0})


def moved_arm(turn: float = 0.0, scale: float = 1.0):
    """Three boxes on top of each other, each copied and moved as an object, made one model and rigged."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    a = e.add_shape("field_box", name="Base", params={"size": [1, 1, 1], "center": [0, 0, 0.5]})["id"]
    b = e.duplicate_object(a, move=[0, 0, 1.05])["id"]
    c = e.duplicate_object(b, move=[0, 0, 1.05])["id"]
    if turn or scale != 1.0:
        e.place_object(b, rotation=[0, 0, turn], scale=scale)
    got = e.join_objects([a, b, c])
    r = e.rig_add(got["node"])
    return e, r["rig"], r["pose"]


@pytest.mark.parametrize("turn, scale", [(0.0, 1.0), (30.0, 0.8)])
def test_a_part_that_was_moved_as_an_object_can_be_picked_and_bent(turn, scale):
    from orrunfx.fields import select as SEL

    e, rig, pose = moved_arm(turn, scale)
    plain = next(k["from"] for k in e.scene.graph["links"] if k["to"] == rig)
    P = np.random.default_rng(0).uniform([-1, -1, -0.2], [1, 1, 3.4], (4000, 3))
    assert np.allclose(e.field(plain).recipe().evaluate(P)[0], e.field(rig).recipe().evaluate(P)[0], atol=1e-6), "the same model"
    parts = [SEL.pick(e.field(pose), np.array([3.0, 0.1, z]), np.array([-1.0, 0, 0]), "part").name for z in (0.5, 1.55, 2.6)]
    assert len(set(parts)) == 3
    got = e.rig_chain(rig, "arm", points=[[0, 0, 0.02], [0, 0, 1.02], [0, 0, 2.07], [0, 0, 3.05]], bind=True)
    assert [got["bound"][p]["bone"] for p in parts] == ["arm.1", "arm.2", "arm.3"]
    e.rig_pose_set(pose, "arm.3", [0.0, 90.0, 0.0])
    lo, hi = e.field(pose).bounds()
    assert hi[0] == pytest.approx(1.03, abs=0.06) and hi[2] == pytest.approx(2.57, abs=0.06), "only the top box lies over"


def test_a_bone_takes_only_the_parts_it_runs_through():
    e, rig, _pose = moved_arm()
    got = e.rig_bone(rig, "top", [0, 0, 2.2], [0, 0, 3.0], bind=True)
    assert len(got["bound"]) == 1
    assert e.rig_bone(rig, "low", [0, 0, 0.1], [0, 0, 0.9])["bound"] == {}


def test_the_keys_of_a_joint_are_replaced_as_the_timeline_does():
    from orrunfx.core.commands import CommandError

    e, rig, pose = moved_arm()
    e.rig_chain(rig, "arm", points=[[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], bind=True)
    e.rig_pose_set(pose, "arm.2", [0.0, 40.0, 0.0])
    e.rig_key(pose, ["arm.2"], 0)
    e.rig_set_keys(pose, {"arm.2": [[12, [0.0, 40.0, 0.0], "linear"], [24, [0.0, 0.0, 0.0], "smooth"]]})
    assert e.rig_report(pose, 24)["rows"] and [k[0] for k in e._channels(pose)["arm.2"]["keys"]] == [12, 24]
    e.rig_set_keys(pose, {"arm.2": []})
    assert e._channels(pose)["arm.2"] == {"value": [0.0, 40.0, 0.0]}
    with pytest.raises(CommandError, match="no keys"):
        e.rig_set_keys(pose, {"arm.1": []})


@pytest.mark.parametrize("first", ["low", "top"])
def test_an_arm_of_hinges_hangs_together_whichever_is_made_first(first):
    """Bots, 2026-12-25: a hinge on the seam of two boxes hung the upper one on the base, and it stayed in the air."""
    e, rig, pose = moved_arm()
    low, top = "field_box2", "field_box3"
    at = {low: [0.5, 0, 1.025], top: [0.5, 0, 2.075]}
    for b in (low, top) if first == "low" else (top, low):
        e.rig_body(rig, b, [b])
        got = e.rig_joint(rig, "hinge", parent="auto", child=b, id=b, anchor=at[b], axis=[0, 1, 0])
    assert got.get("rehung", []) == ([] if first == "low" else [top])
    parents = {j["child"]: j["parent"] for j in e._rig(rig)["joints"]}
    assert parents == {low: "world", top: low}
    e.rig_joint_remove(rig, top)
    e.rig_joint_remove(rig, low)
    made = e.rig_chain(rig, "arm", points=[[0, 0, 0], [0, 0, 1.02], [0, 0, 2.07], [0, 0, 3.05]], bind=True)
    assert len(made["bound"]) == 3, "a body left without its joint is free for the bones"


def test_a_mast_drawn_a_little_askew_gets_no_twin():
    e, rig, _pose = moved_arm()
    assert e.rig_chain(rig, "mast", points=[[0.1, 0, 0], [0.04, 0, 1], [0.0, 0, 2]])["bones"] == ["mast.1", "mast.2"]


def test_a_part_is_parented_to_another_and_goes_where_it_goes():
    e = _hatch()
    r = e.rig_add("hatch")
    e.rig_body(r["rig"], "lid", ["lid"])
    e.rig_joint(r["rig"], "hinge", id="lid", child="lid", anchor=[0, 0, 0.07], axis=[0, 1, 0])
    got = e.rig_parent(r["rig"], ["pin"], "lid")
    assert got["parent"] == "lid" and got["children"] == ["pin"]
    e.rig_pose_set(r["pose"], "lid", -90.0)
    T = RN.solver_of(e.field(r["rig"])).pose({"lid": -90.0}).T
    assert np.allclose(K.apply(T["pin"], [0.2, 0, 0.07]), K.apply(T["lid"], [0.2, 0, 0.07]))
    assert np.allclose(K.apply(T["pin"], [0.2, 0, 0.07]), [0, 0, 0.27])
    with pytest.raises(CommandError, match="hang on each other"):
        e.rig_parent(r["rig"], ["lid"], "pin")
    with pytest.raises(CommandError, match="already moves"):
        e.rig_parent(r["rig"], ["lid"], "lid")
    e.rig_parent(r["rig"], ["lid"], "frame")  # it keeps its hinge
    j = S.joint(e._rig(r["rig"]), "lid")
    assert j["kind"] == "hinge" and j["parent"] == "frame"
    e.rig_parent(r["rig"], ["pin"], "world")
    assert [x["id"] for x in e._rig(r["rig"])["joints"]] == ["lid"]
    e.undo()
    assert len(e._rig(r["rig"])["joints"]) == 2


def test_bones_go_before_the_steps_that_place_the_object():
    """Bones on an animated cube stayed at the origin while the cube went away (judges, 2026-12-28)."""
    from orrunfx.core import attach as AT
    from orrunfx.core import scene_objects as SO
    from orrunfx.core.commands import Engine

    e = Engine()
    key = e.add_shape("field_box", "Cube")["id"]
    e.key_object(key, 0.0)
    e.place_object(key, location=[3.0, 0.0, 0.5], frame=40.0)
    end = SO.end_of(e.scene.graph, key)
    got = e.rig_add(end)
    assert e.scene.graph["display"] == end and AT.chain(e.scene.graph, end)[:3] == [end, got["pose"], got["rig"]]
    assert e.rig_add(end)["made"] is False
    assert AT.moved_after(e.scene.graph, got["pose"], end, 40.0, 24.0)[:3, 3] == pytest.approx([3.0, 0.0, 0.5])
    lo, hi = e.field(end, frame=40.0).bounds()
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(3.0, abs=1e-6)
