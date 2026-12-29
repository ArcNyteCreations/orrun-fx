# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on fields (M1): feature names, the Edit Shape op list, red and blocked rows, repairs, selection and
measuring (docs/EDIT_MODE.md, docs/FIELD_MODELING.md "Feature names").

The exit tests of the brief are here too: 100 random upstream changes re-apply the op list, every feature
resolves to the golden name and the red-op counts match tests/data/edit_mode/upstream_golden.json; and after an
upstream hull-size change the op list re-applies with exactly one red row while the wall readout updates.
Re-make the golden file with ``ORRUNFX_UPDATE_GOLDEN=1 pytest tests/core/test_field_edit.py``."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import edit as ED
from orrunfx.fields import features as F
from orrunfx.fields import select as S
from orrunfx.fields.edit_commands import EDIT_COMMANDS

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "edit_mode" / "upstream_golden.json"


def _hull(e: Engine | None = None, size=(0.1, 0.06, 0.01)) -> Engine:
    e = e or Engine()
    e.create_node("field_box", "hull", {"size": list(size), "center": [0, 0, size[2] / 2]})
    e.set_node_flag("hull", "display")
    return e


def _ops(e: Engine, node: str = "hull_edit") -> dict:
    return e.field_edit_ops(node)


# -- names: one spelling, owner + role -------------------------------------------------------------------------
def test_feature_names_have_one_spelling():
    e = _hull()
    r = e.field("hull").recipe()
    assert F.edge_name("hull.+z", "hull.+x") == F.edge_name("hull.+x", "hull.+z") == "hull.+x|hull.+z"
    assert F.kind_of("hull.+z") == "face" and F.kind_of("hull.+x|hull.+z") == "edge"
    assert F.kind_of("hull.+x+y+z") == "corner" and F.kind_of("hull") == "part"
    face = F.resolve(r, "hull.+z")
    assert np.allclose(face.normal, [0, 0, 1]) and np.isclose(face.point[2], 0.01)
    edge = F.resolve(r, "hull.+x|hull.+z")
    assert np.allclose(edge.point, [0.05, 0, 0.01]) and np.isclose(edge.info["length"], 0.06)
    corner = F.resolve(r, "hull.+x+y+z")
    assert np.allclose(corner.point, [0.05, 0.03, 0.01])
    names = {f.name for f in F.all_features(r)}
    assert len([n for n in names if F.kind_of(n) == "face"]) == 6
    assert len([n for n in names if F.kind_of(n) == "edge"]) == 12
    assert len([n for n in names if F.kind_of(n) == "corner"]) == 8


def test_a_missing_name_says_why():
    r = _hull().field("hull").recipe()
    with pytest.raises(F.FeatureError, match="no shape 'pin'"):
        F.resolve(r, "pin.+z")


def test_curved_faces_and_rims_are_named():
    e = Engine()
    e.create_node("field_cylinder", "pin", {"radius": 0.01, "height": 0.04})
    r = e.field("pin").recipe()
    names = {f.name for f in F.all_features(r)}
    assert {"pin.+z", "pin.-z", "pin.wall"} <= names
    rim = F.resolve(r, "pin.+z|pin.wall")
    assert rim.kind == "edge" and np.isclose(rim.info["radius"], 0.01)


# -- ops ------------------------------------------------------------------------------------------------------------
def test_inset_extrude_bevel_loopcut_apply_in_order():
    e = _hull()
    o = e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.01)
    n = o["node"]
    assert n == "hull_edit" and e.scene.graph["display"] == n, "the first op makes the node and shows it"
    hi0 = e.field(n).bounds()[1][2]
    e.field_edit_op(n, "extrude", f"{n}:1.+z", 0.005)
    assert np.isclose(e.field(n).bounds()[1][2], hi0 + 0.005, atol=2e-4)
    e.field_edit_op(n, "bevel", "hull.+x|hull.+y", 0.003, segments=4)
    e.field_edit_op(n, "bevel", "hull.-x|hull.+y", 0.002, profile="chamfer")
    e.field_edit_op(n, "loopcut", "hull.+y|hull.+z", count=2)
    rep = _ops(e, n)["report"]
    assert [r["status"] for r in rep] == ["ok"] * 5
    assert _ops(e, n)["story"].endswith("(5 edits)")


def test_moving_the_face_an_inset_made_deepens_that_op():
    e = _hull()
    n = e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.01)["node"]
    out = e.field_edit_op(n, "move", f"{n}:1.+z", 0.02)
    ops = _ops(e, n)["ops"]
    assert len(ops) == 1 and np.isclose(ops[0]["value"], 0.02) and out["ids"] == [f"{n}:1"]


def test_many_targets_are_one_undo_step():
    e = _hull()
    o = e.field_edit_op("hull", "extrude", ["hull.+x", "hull.-x"], 0.002)
    assert o["ids"] == ["hull_edit:1", "hull_edit:2"] and [r["status"] for r in o["rows"]] == ["ok", "ok"]
    e.undo()
    assert "hull_edit" not in e.scene.graph["nodes"]


def test_impossible_ops_are_refused_with_a_reason():
    e = _hull()  # (moving a corner, refused in M1, now turns the box into a poly cage: tests/core/test_field_cage.py)
    with pytest.raises(CommandError, match="wider"):
        e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.5)
    assert "hull_edit" not in e.scene.graph["nodes"], "a refused op leaves nothing behind"


def test_lineage_follows_a_loop_cut():
    e = _hull()
    n = e.field_edit_op("hull", "loopcut", "hull.+y|hull.+z", count=2)["node"]
    x0 = e.field(n).bounds()[1][0]
    e.field_edit_op(n, "move", "hull.+x", 0.01)
    row = _ops(e, n)["report"][1]
    assert row["status"] == "ok" and row["resolved"] != "hull.+x", "hull.+x now lives on the last piece"
    assert np.isclose(e.field(n).bounds()[1][0], x0 + 0.01, atol=2e-4)


# -- red, blocked, moved, repair ------------------------------------------------------------------------------------
def _graph_with_ops(ops: list[dict], size=(0.1, 0.06, 0.01)) -> Engine:
    e = _hull(size=size)
    e.create_node("field_edit", "hull_edit", {"ops": json.dumps(ops)})
    e.connect("hull", "field", "hull_edit", "field")
    e.set_node_flag("hull_edit", "display")
    return e


def test_red_op_blocks_what_it_made():
    e = _graph_with_ops([
        {"id": "hull_edit:1", "op": "inset", "target": "hull.+z", "value": 0.0, "thickness": 0.01},
        {"id": "hull_edit:2", "op": "extrude", "target": "hull_edit:1.+z", "value": 0.004},
        {"id": "hull_edit:3", "op": "bevel", "target": "hull.+x|hull.+y", "value": 0.002},
    ])
    assert [r["status"] for r in _ops(e)["report"]] == ["ok", "ok", "ok"]
    e.set_node_param("hull", "size", [0.015, 0.06, 0.01])  # the top is now narrower than the inset
    st = [(r["status"], r["reason"]) for r in _ops(e)["report"]]
    assert st[0][0] == "red" and "wider" in st[0][1]
    assert st[1] == ("blocked", "blocked by op 1 (red)")
    assert st[2][0] == "ok", "an op on another feature keeps working"


def test_anchor_finds_the_same_place_when_a_name_is_gone():
    e = _graph_with_ops([
        {"id": "hull_edit:1", "op": "bevel", "target": "old.+x|old.+y", "value": 0.002,
         "anchor": {"p": [0.05, 0.03, 0.005]}},
    ])
    row = _ops(e)["report"][0]
    assert row["status"] == "moved" and row["resolved"] == "hull.+x|hull.+y"


def test_repairs_rebind_disable_move_remove_and_rollback():
    e = _graph_with_ops([
        {"id": "hull_edit:1", "op": "bevel", "target": "gone.+x|gone.+y", "value": 0.002},
        {"id": "hull_edit:2", "op": "extrude", "target": "hull.+z", "value": 0.003},
    ])
    assert _ops(e)["report"][0]["status"] == "red"
    e.field_edit_repair("hull_edit", 0, "disable")
    assert _ops(e)["report"][0]["status"] == "off"
    e.field_edit_repair("hull_edit", 0, "enable")
    e.field_edit_repair("hull_edit", 1, "rollback")
    assert _ops(e)["report"][1]["status"] == "rolled back" and _ops(e)["rollback"] == 1
    e.field_edit_repair("hull_edit", 1, "clear_rollback")
    e.field_edit_repair("hull_edit", 1, "move", to=0)
    assert _ops(e)["ops"][0]["op"] == "extrude"
    e.field_edit_repair("hull_edit", 1, "remove")
    assert [o["op"] for o in _ops(e)["ops"]] == ["extrude"]
    e.undo()
    assert len(_ops(e)["ops"]) == 2, "each repair is one undo step"


def test_rebind_picks_the_nearest_feature():
    e = _graph_with_ops([
        {"id": "hull_edit:1", "op": "extrude", "target": "lid.+z", "value": 0.003,
         "anchor": {"p": [0.0, 0.0, 0.03], "n": [0, 0, 1]}},
    ])
    assert _ops(e)["report"][0]["status"] == "red", "too far for the cook's own fallback"
    e.field_edit_repair("hull_edit", 0, "rebind")
    rep = _ops(e)["report"][0]
    assert rep["status"] == "ok" and _ops(e)["ops"][0]["target"] == "hull.+z"


# -- expand, collapse, keys ---------------------------------------------------------------------------------------
def test_expand_and_collapse_round_trip():
    e = _hull()
    n = e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.01)["node"]
    e.field_edit_op(n, "bevel", "hull.+x|hull.+y", 0.002)
    before = e.field(n).recipe().evaluate(np.array([[0.049, 0.029, 0.005]]))
    made = e.field_edit_expand(n)["nodes"]
    assert len(made) == 2
    tail = made[-1]
    assert np.allclose(e.field(tail).recipe().evaluate(np.array([[0.049, 0.029, 0.005]])), before)
    e.field_edit_collapse(made[0])
    assert len(_ops(e, n)["ops"]) == 2


def test_keyed_values_make_the_node_time_dependent():
    e = _hull()
    n = e.field_edit_op("hull", "extrude", "hull.+z", 0.0)["node"]
    e.field_edit_key(n, 0, 1, 0.0)
    e.field_edit_key(n, 0, 25, 0.02)
    z1 = e.field(n, frame=1).bounds()[1][2]
    z13 = e.field(n, frame=13).bounds()[1][2]
    assert z13 > z1 + 0.005
    from orrunfx.core import nodegraph as G

    assert G.Graph(e.scene.graph).time_dependent(n)


# -- selection and measuring --------------------------------------------------------------------------------------
def test_pick_ring_grow_similar():
    e = _hull()
    assert e.field_pick("hull", [0.01, 0.01, 1], [0, 0, -1], "face")["name"] == "hull.+z"
    assert e.field_pick("hull", [0.049, 0.01, 1], [0, 0, -1], "edge")["name"] == "hull.+x|hull.+z"
    assert e.field_pick("hull", [0.049, 0.029, 1], [0, 0, -1], "vertex")["name"] == "hull.+x+y+z"
    r = e.field("hull").recipe()
    ring = S.ring(r, "hull.+x|hull.+z")
    assert set(ring) == {F.edge_name(a, b) for a in ("hull.+x", "hull.-x") for b in ("hull.+z", "hull.-z")}
    grown = S.grow(r, ["hull.+z"])
    assert "hull.+x" in grown and "hull.-z" not in grown
    assert set(S.similar(r, ["hull.+x"], by="normal")) >= {"hull.+x"}


def test_measure_wall_and_inside_corner_stress():
    e = _hull()
    rows = e.field_measure("hull", ["hull.+z"])["readouts"]
    assert np.isclose(rows[0]["wall"], 0.01, atol=5e-4)
    assert ED.stress_factor(0.01, 0.0) == 6.0 and ED.stress_factor(0.01, 0.01) < 4.0


# -- exit test: one red row after an upstream size change, and the wall updates -------------------------------------
def test_upstream_size_change_gives_exactly_one_red_row_and_a_new_wall():
    e = _hull(size=(0.1, 0.06, 0.01))
    n = e.field_edit_op("hull", "bevel", "hull.+x|hull.+z", 0.002)["node"]
    e.field_edit_op(n, "extrude", "hull.-z", -0.003)  # a pocket from below: the top's wall is 7 mm
    e.field_edit_op(n, "inset", "hull.-y", 0.0, thickness=0.004)
    e.field_edit_op(n, "move", "hull.+x", 0.005)
    wall = e.field_measure(n, ["hull.+z"])["readouts"][0]["wall"]
    assert np.isclose(wall, 0.007, atol=5e-4)
    e.set_node_param("hull", "size", [0.1, 0.06, 0.006])  # thinner: the 4 mm inset no longer fits the -y side
    rep = _ops(e, n)["report"]
    assert sum(r["status"] == "red" for r in rep) == 1, rep
    assert [r["status"] for r in rep].index("red") == 2
    wall2 = e.field_measure(n, ["hull.+z"])["readouts"][0]["wall"]
    assert np.isclose(wall2, 0.003, atol=5e-4), "the wall readout follows the upstream change"


# -- exit test: 100 random upstream changes against the golden names and red counts --------------------------------
OPS = [
    {"id": "E:1", "op": "inset", "target": "hull.+z", "value": -0.002, "thickness": 0.006},
    {"id": "E:2", "op": "bevel", "target": "hull.+x|hull.+y", "value": 0.003},
    {"id": "E:3", "op": "loopcut", "target": "hull.+y|hull.+z", "count": 1, "slide": 0.3},
    {"id": "E:4", "op": "move", "target": "hull.+x", "value": 0.01},
    {"id": "E:5", "op": "extrude", "target": "pin.+z", "value": 0.004},
    {"id": "E:6", "op": "bevel", "target": "pin.+z|pin.wall", "value": 0.001, "profile": "chamfer"},
    {"id": "E:7", "op": "move", "target": "E:1.+z", "value": -0.001},
]


def _upstream(r: random.Random) -> dict:
    return {
        "hull": {"size": [round(r.uniform(0.008, 0.15), 4), round(r.uniform(0.008, 0.1), 4),
                          round(r.uniform(0.004, 0.05), 4)]},
        "pin": {"radius": round(r.uniform(0.002, 0.02), 4), "height": round(r.uniform(0.005, 0.06), 4),
                "center": [round(r.uniform(-0.04, 0.04), 4), 0.0, 0.0]},
        "pin_on": r.random() > 0.15,  # sometimes the pin is unplugged upstream: its ops go red, the rest keep going
    }


def _run_upstream(e: Engine, up: dict) -> dict:
    e.set_node_param("hull", "size", up["hull"]["size"])
    e.set_node_param("hull", "center", [0, 0, up["hull"]["size"][2] / 2])
    for k in ("radius", "height", "center"):
        e.set_node_param("pin", k, up["pin"][k])
    linked = any(lk["from"] == "pin" for lk in e.scene.graph["links"])
    if linked and not up["pin_on"]:
        e.disconnect("pin", "field", "body", "b")
    elif not linked and up["pin_on"]:
        e.connect("pin", "field", "body", "b")
    rep = e.field_edit_ops("hull_edit")["report"]
    f = e.field("hull_edit")
    lo, hi = f.bounds()
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    return {"status": [r["status"] for r in rep], "resolved": [r.get("resolved") for r in rep],
            "red": sum(r["status"] == "red" for r in rep), "blocked": sum(r["status"] == "blocked" for r in rep)}


def test_100_random_upstream_changes_match_the_golden_file():
    e = Engine()
    e.create_node("field_box", "hull", {"size": [0.1, 0.06, 0.02], "center": [0, 0, 0.01]})
    e.create_node("field_cylinder", "pin", {"radius": 0.008, "height": 0.03})
    e.create_node("field_boolean", "body", {"mode": "union"})
    e.connect("hull", "field", "body", "a")
    e.connect("pin", "field", "body", "b")
    e.create_node("field_edit", "hull_edit", {"ops": json.dumps(OPS)})
    e.connect("body", "field", "hull_edit", "field")
    r = random.Random(2026_12_14)
    got = [_run_upstream(e, _upstream(r)) for _ in range(100)]
    if os.environ.get("ORRUNFX_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(got, indent=1) + "\n")
    want = json.loads(GOLDEN.read_text())
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        assert a == b, f"upstream change {i}: {a} != golden {b}"
    assert any(g["red"] for g in got) and any(not g["red"] for g in got), "the run covers both cases"
    assert any(g["blocked"] for g in got)


def test_agents_reach_every_edit_command():
    from orrunfx.agent import GROUPS

    assert set(EDIT_COMMANDS) <= set(GROUPS["edit"])


# -- review round: the rollback bar, expand after a loop cut, keys typed by hand -----------------------------------
def test_new_ops_go_in_before_the_rollback_bar():
    e = _hull()
    n = e.field_edit_op("hull", "extrude", "hull.+z", 0.002)["node"]
    e.field_edit_op(n, "bevel", "hull.+x|hull.+y", 0.002)
    e.field_edit_repair(n, 1, "rollback")
    o = e.field_edit_op(n, "bevel", "hull.-x|hull.+y", 0.002)
    assert o["index"] == 1 and _ops(e, n)["rollback"] == 2, "the new op applies now; the barred one still waits"
    assert [r["status"] for r in _ops(e, n)["report"]] == ["ok", "ok", "rolled back"]
    e.field_edit_repair(n, 0, "remove")
    assert _ops(e, n)["rollback"] == 1, "removing an op before the bar keeps the bar between the same ops"


def test_expand_keeps_names_a_loop_cut_moved():
    e = _hull()
    n = e.field_edit_op("hull", "loopcut", "hull.+y|hull.+z", count=1)["node"]
    e.field_edit_op(n, "move", "hull.+x", 0.01)
    x = e.field(n).bounds()[1][0]
    tail = e.field_edit_expand(n)["nodes"][-1]
    assert np.isclose(e.field(tail).bounds()[1][0], x, atol=1e-6), "the move still lands on the far face"
    with pytest.raises(CommandError, match="rollback"):
        e.field_edit_repair(n, 0, "rollback")
        e.field_edit_collapse(n)


def test_keys_in_compact_json_still_recook_per_frame_and_bad_keys_are_refused():
    e = _graph_with_ops([])
    e.set_node_param("hull_edit", "ops", '[{"id":"hull_edit:1","op":"extrude","target":"hull.+z","value":0.0,'
                                         '"keys":{"value":[[1,0.0],[25,0.02]]}}]')
    assert e.field("hull_edit", frame=13).bounds()[1][2] > e.field("hull_edit", frame=1).bounds()[1][2] + 0.005
    with pytest.raises(CommandError, match="key's value"):
        e.field_edit_key("hull_edit", 0, 10, [1, 2, 3])


def test_field_knife_cuts_a_region_whose_cap_pushes_insets_and_bevels():
    import time

    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.fields import features as Fe

    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.4, 0.3, 0.3], "center": [0, 0, 0.15]})
    loop = [[-0.15, 0.15, 0.05], [0.15, 0.15, 0.05], [0.15, 0.15, 0.25], [-0.15, 0.15, 0.25], [-0.15, 0.15, 0.05]]
    t0 = time.perf_counter()
    o = e.field_edit_op("crate", "knife", "crate.+y", path=loop)
    n, kid = o["node"], o["row"]["id"]
    assert o["row"]["status"] == "ok" and e.field(n).recipe().nodes["crate"]["kind"] == "box", "no cage"
    r = e.field(n).recipe()
    cap = next(c for c in (f"{kid}.+z", f"{kid}.-z") if Fe.resolve(r, c).normal[1] > 0.99)
    assert np.isclose(Fe.resolve(r, cap).info["area"], 0.3 * 0.2)
    assert e.field(n).distance(np.array([[0.0, 0.15, 0.15]]))[0] == pytest.approx(0, abs=1e-9), "flush until pushed"
    e.field_edit_op(n, "move", cap, -0.02)
    assert e.field(n).distance(np.array([[0.0, 0.13, 0.15]]))[0] == pytest.approx(0, abs=1e-9), "a 20 mm pocket"
    # under the floor, just inside the outline, the part is solid to its real surface: 2 mm deep, not a seam of
    # near-zero values along the hole's walls (which traces as specks along the pocket's edges)
    assert e.field(n).distance(np.array([[0.1499, 0.128, 0.15]]))[0] == pytest.approx(-0.002, abs=1e-6)
    assert e.field_edit_op(n, "inset", cap, 0.005, thickness=0.02)["row"]["status"] == "ok"
    # an open line from edge to edge splits off the smaller side, which can stand proud
    o = e.field_edit_op(n, "knife", "crate.+z", path=[[-0.1, -0.15, 0.3], [-0.1, 0.15, 0.3]])
    k2 = o["row"]["id"]
    pts = np.asarray(e.field(n).recipe().nodes[k2]["points"])
    assert np.isclose(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]), 0.1 * 0.3)
    e.field_edit_op(n, "move", f"{k2}.+z", 0.03)
    edge = next(x.name for x in Fe.shape_features(e.field(n).recipe(), k2) if x.kind == "edge")
    assert e.field_edit_op(n, "bevel", edge, 0.005)["row"]["status"] == "ok"
    assert_fast(time.perf_counter() - t0, 5.0, "two knife cuts, a push, an inset and a bevel")
    with pytest.raises(CommandError, match="crosses itself"):
        e.field_edit_op(n, "knife", "crate.-x", path=[[-0.2, -0.1, 0.1], [-0.2, 0.1, 0.2], [-0.2, 0.1, 0.1],
                                                       [-0.2, -0.1, 0.25], [-0.2, -0.1, 0.1]])  # fmt: skip


def test_a_knife_region_survives_the_far_face_growing_and_the_cage_distance_is_exact():
    from orrunfx.core.commands import Engine
    from orrunfx.fields.core.cage import Cage, MeshField, closest_point_triangle

    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.4, 0.3, 0.3], "center": [0, 0, 0.15]})
    loop = [[-0.1, 0.15, 0.1], [0.1, 0.15, 0.1], [0.1, 0.15, 0.2], [-0.1, 0.15, 0.2], [-0.1, 0.15, 0.1]]
    n = e.field_edit_op("crate", "knife", "crate.+y", path=loop)["node"]
    e.field_edit_op(n, "move", "crate.-y", 0.005)
    assert e.field(n).distance(np.array([[0.0, -0.152, 0.15]]))[0] < 0, "no pocket opens on the far face"
    # the cage's distance is exact (the nearest-centroid search widens until nothing closer can hide)
    c = Cage.from_dict(e.field_edit_op("crate", "cage", "crate") and e.field(n).recipe().nodes["crate"]["cage"])
    P, T = c.subdivide(2).triangles()
    q = np.random.default_rng(3).uniform(P.min(0) - 0.05, P.max(0) + 0.05, (300, 3))
    best = np.full(len(q), np.inf)
    for t in T:
        cp, _, _ = closest_point_triangle(q, *(np.broadcast_to(P[t[i]], q.shape) for i in range(3)))
        best = np.minimum(best, np.linalg.norm(q - cp, axis=1))
    assert np.abs(np.abs(MeshField(P, T)(q)) - best).max() < 1e-12


def test_a_bevel_leaves_nothing_of_the_old_corner_and_goes_with_its_box():
    e = Engine()
    e.create_node("field_box", name="hull", params={"size": [1, 1, 1], "center": [0, 0, 0]})
    n = e.field_edit_op("hull", "bevel", "hull.+x|hull.+z", 0.3)["node"]

    def at(*p):
        return float(e.field(n, frame=0.0).distance(np.array([p], np.float64))[0])

    arc = 0.2 + 0.3 / np.sqrt(2)
    assert abs(at(arc, 0, arc)) < 1e-9 and abs(at(0.5, 0, 0)) < 1e-9
    assert at(0.5, 0, 0.4) == pytest.approx(np.hypot(0.3, 0.2) - 0.3, abs=1e-6)  # where the old face was there is only air
    e.field_edit_op(n, "move", "hull.+z", 0.1)
    assert abs(at(arc, 0, arc + 0.1)) < 1e-9
    e.field_edit_op(n, "rotate", "hull", [0, 0, 90], pivot=[0, 0, 0])
    assert abs(at(0, arc, arc + 0.1)) < 1e-9
    e.field_edit_op(n, "scale", "hull", [2, 2, 2], pivot=[0, 0, 0])
    e.field_edit_op(n, "move", "hull", [1, 0, 0])
    assert abs(at(1, 2 * arc, 2 * (arc + 0.1))) < 1e-9


@pytest.mark.parametrize("profile", ["round", "curve"])
def test_a_bevel_in_segments_leaves_only_air_where_the_old_faces_were(profile):
    """The cut's sides lay in the two faces, and the leftover of no thickness drew as teeth on a turned cube (judges, 2026-12-28)."""
    e = Engine()
    e.create_node("field_box", name="hull", params={"size": [1, 1, 1], "center": [0, 0, 0]})
    n = e.field_edit_op("hull", "bevel", "hull.+x|hull.+z", 0.3, profile=profile, segments=3)["node"]

    def at(*p):
        return float(e.field(n, frame=0.0).distance(np.array([p], np.float64))[0])

    def rim(k, up=0.0):
        a = np.pi / 6 * k
        return 0.2 + 0.3 * np.cos(a), 0.0, 0.2 + 0.3 * np.sin(a) + up

    assert all(abs(at(*rim(k))) < 1e-6 for k in range(4))
    assert at(0.5, 0, 0.35) > 0.02 and at(0.35, 0, 0.5) > 0.02
    e.field_edit_op(n, "move", "hull.+z", 0.1)
    assert all(abs(at(*rim(k, 0.1))) < 1e-6 for k in range(4))
    e.field_edit_op(n, "rotate", "hull", [0, 0, 90], pivot=[0, 0, 0])
    assert all(abs(at(0.0, x, z)) < 1e-6 for x, _, z in (rim(k, 0.1) for k in range(4)))


@pytest.mark.parametrize("profile,segments", [("round", 1), ("curve", 3)])
def test_deleting_a_part_takes_the_bevels_on_its_edges_along(profile, segments):
    """Alone, a bevel's walls have no end: they filled the scene."""
    e = Engine()
    e.create_node("field_box", name="hull", params={"size": [1, 1, 1], "center": [0, 0, 0]})
    e.create_node("field_box", name="fin", params={"size": [0.4, 0.4, 0.4], "center": [3, 0, 0]})
    e.create_node("field_boolean", name="both", params={"mode": "union"})
    e.connect("hull", "field", "both", "a")
    e.connect("fin", "field", "both", "b")
    n = e.field_edit_op("both", "bevel", "fin.+x|fin.+z", 0.1, profile=profile, segments=segments)["node"]
    n = e.field_edit_op(n, "bevel", "fin.-x|fin.+z", 0.1, profile=profile, segments=segments)["node"]
    e.field_edit_op(n, "delete", "fin", 0.0)
    p = np.random.default_rng(0).uniform(-5, 5, (400, 3))
    np.testing.assert_allclose(e.field(n, frame=0.0).distance(p), e.field("hull", frame=0.0).distance(p), atol=1e-9)
