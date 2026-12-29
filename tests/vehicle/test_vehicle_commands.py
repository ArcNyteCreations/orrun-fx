"""vehicle_* and rig_part_* commands."""

import json

import numpy as np
import pytest
from carts import field_at, scene
from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine
from orrunfx.rig import nodes as RN
from orrunfx.rig import part as PT


@pytest.fixture(autouse=True)
def own_library(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))


def model(e, name="toy", s=1.0, xs=(1.3, -1.3), at=(0.0, 0.0), names=("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")):
    e.create_node("field_box", f"{name}_body", {"size": [4 * s, 1.4 * s, 0.8 * s], "center": [at[0], at[1], 0.9 * s]})
    e.create_node("field_boolean", name, {"mode": "union"})
    e.connect(f"{name}_body", "field", name, "a")
    for n, (x, y) in zip(names, ((x, y) for x in xs for y in (0.8, -0.8)), strict=True):
        n = f"{name}_{n}"
        e.create_node("field_cylinder", n, {"radius": 0.35 * s, "height": 0.22 * s, "center": [at[0] + x * s, at[1] + y * s, 0.35 * s], "rotation": [90, 0, 0]})
        e.connect(n, "field", name, "b")
    return name


def test_one_command_makes_a_vehicle_that_drives_and_undo_takes_it_back():
    e = Engine()
    model(e)
    before = json.dumps(e.scene.graph, sort_keys=True)
    r = e.vehicle_add("toy", settings={"speed": 6.0, "anti_roll": 0.5})
    assert len(r["wheels"]) == 4 and e.scene.graph["display"] == r["drive"]
    a, b = (e.vehicle_report(r["drive"], f) for f in (1, 25))
    assert b["metres"] - a["metres"] == pytest.approx(6.0, rel=0.01) and b["speed"] == pytest.approx(6.0, rel=0.02)
    rows = e.vehicle_report("toy_vehicle", 1, end=49, step=12)
    assert len(rows["rows"]) == 5 and rows["worst"]["off"] < 1e-6 and not rows["worst"]["body_on_ground"]
    e.undo()
    assert json.dumps(e.scene.graph, sort_keys=True) == before


def test_a_model_without_wheels_changes_nothing():
    e = Engine()
    e.create_node("field_box", "crate", {})
    before = json.dumps(e.scene.graph, sort_keys=True)
    with pytest.raises(CommandError, match="wheel"):
        e.vehicle_add("crate")
    with pytest.raises(CommandError, match="no setting"):
        e.vehicle_add("crate", settings={"spede": 2})
    assert json.dumps(e.scene.graph, sort_keys=True) == before


def test_picked_objects_become_the_wheels_of_the_body():
    e = Engine()
    spots = [(1.3, 0.8), (1.3, -0.8), (-1.3, 0.8), (-1.3, -0.8)]
    discs = []
    for x, y in spots:  # (nothing in their names says wheel)
        discs.append(e.add_shape("field_cylinder", params={"radius": 0.35, "height": 0.2, "rotation": [90, 0, 0]})["id"])
        e.place_object(discs[-1], location=[x, y, 0.35])
    crate = e.add_shape("field_box", params={"size": [4, 1.4, 0.8]})["id"]
    e.place_object(crate, location=[0, 0, 0.9])
    body = SO.end_of(e.scene.graph, crate)
    before = json.dumps(e.scene.graph, sort_keys=True)
    for wrong, why in ((discs[:1], "two wheels"), ([crate, discs[0]], "own wheels")):
        with pytest.raises(CommandError, match=why):
            e.vehicle_add(body, wheels=wrong)
    assert json.dumps(e.scene.graph, sort_keys=True) == before
    r = e.vehicle_add(body, wheels=discs)
    assert len(r["wheels"]) == 4 and SO.of_node(e.scene.graph, r["drive"]) == crate
    got = e.vehicle_wheels(r["vehicle"])["wheels"]
    assert np.allclose([w["middle"][:2] for w in got], spots) and all(w["radius"] == pytest.approx(0.35, rel=1e-3) for w in got)
    a, b = (e.vehicle_report(r["drive"], f)["metres"] for f in (1, 25))
    assert b > a + 1
    e.undo()
    assert json.dumps(e.scene.graph, sort_keys=True) == before


def test_wheels_by_hand_and_the_hitch():
    e = scene(trailer=False)
    w = [f"veh_wheel{i}" for i in range(4)]
    got = e.vehicle_wheels("veh", [{"part": w[0], "steer": 1.0}, {"part": w[1], "steer": 0.5}, *w[2:]])["wheels"]
    assert [x["steer"] for x in got[:2]] == [1.0, 0.5] and got[0]["radius"] == pytest.approx(0.35, rel=1e-3)
    with pytest.raises(CommandError):
        e.vehicle_wheels("veh", ["nothing"])
    model(e, "van", 0.7)
    t = e.vehicle_add("van")
    r = e.vehicle_hitch("veh", t["drive"], hitch=[-2.4, 0, 0.5])
    assert r["train"] == ["veh", t["vehicle"]]
    assert len(e.vehicle_report("go", 12)["vehicles"]) == 2
    assert t["drive"] not in SO.shown(e.scene.graph) and t["drive"] not in SO.shown(e.scene.graph, "render")  # no second van
    assert e.vehicle_hitch("veh")["train"] == ["veh"]


def test_it_saves_and_comes_back_the_same(tmp_path):
    e = scene(trailer=True)
    a = e.vehicle_report("go", 20)
    e.save_scene(str(tmp_path / "v.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "v.orrun"))
    assert f.vehicle_report("go", 20) == a


def test_the_ready_wheel_set_rolls_springs_and_steers():
    e = Engine()
    model(e)
    r = e.rig_part_add("toy")
    assert len(r["rolling"]) == 4 and len(r["steering"]) == 2 and len(r["springs"]) == 4
    pose = e.rig_add("toy")["pose"]
    e.rig_pose_set(pose, r["rolling"][0], 90.0)
    e.rig_pose_set(pose, r["springs"][1], 0.05)
    T = RN.pose_of(field_at(e, 0, pose))["T"]
    assert T["toy_wheel_fl"][0] is not None
    f = field_at(e, 0, pose)
    assert f.distance(np.array([[1.3, 0.8, 0.35]]))[0] == pytest.approx(-0.11, abs=1e-3)
    assert abs(f.distance(np.array([[1.3, -0.8, 0.05]]))[0]) < 2e-3  # that wheel went up 5 cm


@pytest.mark.parametrize("mirror", ["", "y"])
def test_a_saved_part_fits_a_model_twice_the_size(mirror):
    e = Engine()
    model(e)
    r = e.rig_part_add("toy")
    n = e.rig_part_save(r["rig"], "My axles")
    assert "My axles" in [p["name"] for p in e.rig_part_list()["parts"]]
    model(e, "lorry", 2.0, xs=(1.3, -1.3), at=(20.0, 3.0))
    g = e.rig_part_add("lorry", n["ref"], mirror=mirror)
    rig = e.rig_report(g["rig"])
    got = {j["id"]: j for j in json.loads(e.scene.graph["nodes"][g["rig"]]["params"]["rig"])["joints"]}
    old = {j["id"]: j for j in json.loads(e.scene.graph["nodes"][r["rig"]]["params"]["rig"])["joints"]}
    flip = np.array([1, -1 if mirror else 1, 1])
    for k, j in old.items():
        assert np.allclose(got[k]["anchor"], np.array(j["anchor"]) * flip * 2 + [20, 3, 0], atol=1e-6), k
    spring = next(k for k in got if k.endswith("fl_spring"))
    assert got[spring]["limits"][1] == pytest.approx(2 * old[spring]["limits"][1])
    # the same angle turns it the same way (mirrored: the mirrored way)
    pa, pb = e.rig_add("toy")["pose"], e.rig_add("lorry")["pose"]
    steer = next(k for k in got if k.endswith("fl_steer"))
    for p in (pa, pb):
        e.rig_pose_set(p, steer, 30.0)
    p = np.array([[1.6, 0.8, 0.35], [1.5, 0.95, 0.4], [1.3, 0.8, 0.6]])
    a = field_at(e, 0, pa).distance(p)
    b = field_at(e, 0, pb).distance(p * flip * 2 + [20, 3, 0])
    assert np.allclose(2 * a, b, atol=1e-6) and rig


def test_part_names_versions_and_drivers_hold_up():
    e = Engine()
    model(e)
    r = e.rig_part_add("toy")["rig"]
    rig = json.loads(e.scene.graph["nodes"][r]["params"]["rig"])
    ref = e.rig_part_save(r, "Axles")["ref"]
    for j in rig["joints"]:
        if j["kind"] == "spring":
            j["limits"] = [-0.01, 0.01]
    e._set_rig(r, rig, "change")
    assert e.rig_part_save(r, "Axles")["version"] == 2
    model(e, "van", at=(20.0, 0.0))
    got = {}
    for v in (1, 2):
        a = e.library_place(f"{ref}@{v}", target="van")
        got[v] = [j["limits"][1] for j in json.loads(e.scene.graph["nodes"][a["nodes"][0]]["params"]["rig"])["joints"] if j["kind"] == "spring"][0]
        e.undo()
    assert got[2] == pytest.approx(0.01) and got[1] > 0.05


def test_a_part_hangs_on_a_body_of_the_same_name_and_renames_in_one_go():
    hinge = {"kind": "hinge", "anchor": [0, 0, 0], "axis": [0, 0, 1]}
    part = {"version": PT.VERSION, "mounts": ["j"], "bodies": {"arm": {"box": [[0, 0, 0], [1, 1, 1]]}, "hand": {"box": [[1, 0, 0], [2, 1, 1]]}},
            "joints": [{**hinge, "id": "j", "parent": "world", "child": "arm"}, {**hinge, "id": "j2", "parent": "arm", "child": "hand"},
                       {"id": "d", "kind": "driver", "driven": "j2", "expr": 'ch("j") * 0.5'}]}  # fmt: skip
    boxes = {b: tuple(np.array(x, float) for x in s["box"]) for b, s in part["bodies"].items()}
    new = PT.fit(part, boxes, "arm")
    rig = {"bodies": {"arm": {"parts": ["a"]}}, "joints": [{**hinge, "id": "j", "parent": "world", "child": "arm"}]}
    names = PT.join(rig, new)
    by = {j["id"]: j for j in rig["joints"]}
    assert by[names["j"]]["parent"] == "arm" and by[names["j"]]["child"] == names["arm"] != "arm"
    assert by[names["j2"]]["parent"] == names["arm"] and by["d"]["expr"] == f'ch("{names["j"]}") * 0.5'
    assert PT._refs(by["d"]) == {names["j"], names["j2"]}


def test_a_sample_drives_and_its_suspension_can_be_changed_in_one_step():
    e = Engine()
    before = json.dumps(e.scene.graph, sort_keys=True)
    r = e.vehicle_sample("double wishbone")
    rep = [e.vehicle_report(r["drive"], f)["vehicles"][0] for f in (1, 30, 60)]
    assert rep[2]["place"][0] - rep[0]["place"][0] == pytest.approx(59 / 24 * 3.0, abs=0.3)
    assert max(abs(u) for x in rep for u in x["up"]) > 0.01  # its springs work over the humps
    was = json.dumps(e.scene.graph, sort_keys=True)
    got = e.vehicle_suspension(r["vehicle"], axle="rear", settings={"stiffness": 9000.0})
    assert [a["type"] for a in got["axles"]] == ["double wishbone"] * 4 and got["suspension"] != r["suspension"]
    assert sorted(s["stiffness"] == 9000.0 for a in got["axles"] for s in a["springs"]) == [False, False, True, True]
    again = e.vehicle_suspension(r["drive"], axle="rear", settings={"stiffness": 7000.0})
    assert again["suspension"] == got["suspension"]
    e.undo()
    e.undo()
    assert json.dumps(e.scene.graph, sort_keys=True) == was
    with pytest.raises(CommandError, match="solid axle|side|axle"):
        e.vehicle_suspension(r["vehicle"], parts={"shoes": []})
    with pytest.raises(CommandError, match="no part"):
        e.vehicle_suspension(r["vehicle"], parts={"arms": ["nope"]})
    assert json.dumps(e.scene.graph, sort_keys=True) == was
    e.undo()
    assert json.dumps(e.scene.graph, sort_keys=True) == before


@pytest.mark.parametrize("kind", ["solid axle", "leaf springs", "trailing arm", "strut", "motorcycle", "wagon"])
def test_every_sample_cooks_and_drives(kind):
    e = Engine()
    r = e.vehicle_sample(kind)
    a, b = (e.vehicle_report(r["drive"], f) for f in (1, 25))
    assert b["metres"] - a["metres"] == pytest.approx(3.0, rel=0.05) and not b["vehicles"][0]["body_on_ground"]


def test_a_suspension_keeps_what_was_set_before():
    e = Engine()
    v = e.vehicle_sample("double wishbone", drive=False)["vehicle"]
    e.vehicle_suspension(v, type="straight")
    assert {a["type"] for a in e.vehicle_suspension(v, settings={"stiffness": 9000.0})["axles"]} == {"straight"}
    e = Engine()
    r = e.vehicle_sample("double wishbone", drive=False)
    v = r["vehicle"]
    e.set_node_param(r["suspension"], "axle", "front")
    e.vehicle_suspension(v, axle="rear", settings={"stiffness": 9000.0})
    got = e.vehicle_suspension(v)  # one for all goes before them
    assert got["suspension"] != r["suspension"] and sum(s["stiffness"] == 9000.0 for a in got["axles"] for s in a["springs"]) == 2


def test_a_suspension_that_does_not_reach_its_vehicle_says_so():
    e = Engine()
    r = e.vehicle_sample("strut", drive=False)
    e.disconnect(r["suspension"], "field", r["vehicle"], "field")
    e.create_node("field_transform", "moved", {})
    e.connect(r["suspension"], "field", "moved", "field")
    e.connect("moved", "field", r["vehicle"], "field")
    with pytest.raises(CommandError, match="right before the Vehicle"):
        e._cooks(r["vehicle"])
