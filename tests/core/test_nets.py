# SPDX-License-Identifier: GPL-3.0-or-later
"""Subnets, assets edited in place and help cards (node networks N3, core/nets.py, core/net_commands.py)."""

import json

import numpy as np
import pytest

from orrunfx.core import nets as N
from orrunfx.core import node_help
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.scene import fileformat


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "lib"))
    monkeypatch.setenv("ORRUNFX_CHECK_FORKS", "1")
    before = set(G.NODE_VERSIONS)
    yield tmp_path / "lib"
    for t in set(G.NODE_VERSIONS) - before:
        G.NODE_VERSIONS.pop(t, None)
        G.NODE_TYPES.pop(t, None)


def scene():
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 3, "columns": 3})
    e.create_node("scatter", "sc", {"count": 50, "seed": 3})
    e.connect("g", "geometry", "sc", "geometry")
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 0.5]})
    e.connect("sc", "geometry", "lift", "geometry")
    e.create_node("blast", "after", {"element": "point", "group": "0-9"})
    e.connect("lift", "geometry", "after", "geometry")
    e.set_node_flag("lift", "display")
    return e


def test_commands_are_tools():
    from orrunfx.agent import GROUPS
    from orrunfx.core.net_commands import NET_COMMANDS

    grouped = {n for v in GROUPS.values() for n in v}
    for c in NET_COMMANDS:
        assert c in COMMANDS and c in grouped


def test_collapse_changes_nothing_that_cooks():
    e = scene()
    before = e.geometry("after").P.copy()
    keys = {k: v.get("key") for k, v in e.get_node_status()["nodes"].items()}
    out = e.create_subnet(["sc", "lift"], "Lifted points")
    sid = out["net"]
    assert sid == "lifted_points" and out["holds"] == ["lift", "sc"]
    assert [p["label"] for p in out["path"]] == ["Scene", "Lifted points"]
    g = e.scene.graph
    assert g["nodes"]["sc"]["net"] == sid and "net" not in g["nodes"]["g"]
    assert np.allclose(e.geometry("after").P, before)
    assert {k: v.get("key") for k, v in e.get_node_status()["nodes"].items()} == keys  # same cache keys
    e.undo()
    assert "nets" not in e.scene.graph and "net" not in e.scene.graph["nodes"]["sc"]


def test_an_output_of_a_subnet_can_come_from_another_node_in_it():
    e = scene()
    sid = e.create_subnet(["sc", "lift"], "Lifted points")["net"]
    e.set_subnet_output(sid, "lift.geometry", "sc", "geometry")
    wires = {(x["from"], x["to"]) for x in e.scene.graph["links"]}
    assert ("sc", "after") in wires and ("lift", "after") not in wires
    assert e.describe_subnet()["edges"][-1]["out"] == "sc.geometry"
    with pytest.raises(CommandError, match="is not an output"):
        e.set_subnet_output(sid, "lift.geometry", "sc", "geometry")
    with pytest.raises(CommandError, match="is not in this subnet"):
        e.set_subnet_output(sid, "sc.geometry", "g", "geometry")


def test_view_of_each_level():
    e = scene()
    sid = e.create_subnet(["sc", "lift"], "Lifted points")["net"]
    top = e.describe_subnet()
    ids = {n["id"] for n in top["nodes"]}
    assert ids == {"g", "after", sid}
    sub = next(n for n in top["nodes"] if n["id"] == sid)
    assert sub["kind"] == "subnet" and sub["inputs"] == ["sc.geometry"] and sub["outputs"] == ["lift.geometry"]
    assert sub["ports"]["sc.geometry"] == ["sc", "geometry"] and sub["socket_labels"]["sc.geometry"] == "geometry"
    assert {(x["from"], x["out"], x["to"], x["in"]) for x in top["edges"]} == {
        ("g", "geometry", sid, "sc.geometry"), (sid, "lift.geometry", "after", "geometry")}
    inside = e.describe_subnet(sid)
    ids = {n["id"] for n in inside["nodes"]}
    assert ids == {"sc", "lift", N.IN, N.OUT}
    edges = {(x["from"], x["out"], x["to"], x["in"]) for x in inside["edges"]}
    assert ("sc", "geometry", "lift", "geometry") in edges
    assert (N.IN, "g.geometry", "sc", "geometry") in edges and ("lift", "geometry", N.OUT, "lift.geometry") in edges


def test_nested_subnets_and_unpack():
    e = scene()
    inner = e.create_subnet(["lift"], "Lift")["net"]
    outer = e.create_subnet(["sc", inner], "Outer")["net"]
    assert N.chain(e.scene.graph, inner) == [outer, inner]
    assert N.inside(e.scene.graph, outer) == {"sc", "lift"}
    assert {n["id"] for n in e.describe_subnet()["nodes"]} == {"g", "after", outer}
    assert {n["id"] for n in e.describe_subnet(outer)["nodes"]} >= {"sc", inner}
    with pytest.raises(CommandError, match="inside itself"):
        e.move_to_subnet([outer], inner)
    with pytest.raises(CommandError, match="different levels"):
        e.create_subnet(["g", "lift"], "Mixed")
    e.explode_subnet(outer)
    assert N.level_of(e.scene.graph, inner) is None and "net" not in e.scene.graph["nodes"]["sc"]
    e.delete_node(inner)  # a subnet goes with what is inside
    assert "lift" not in e.scene.graph["nodes"] and "nets" not in e.scene.graph


def test_new_nodes_land_where_the_artist_looks():
    e = scene()
    sid = e.create_subnet(["sc"], "S")["net"]
    e.view_net = sid
    e.create_node("grid", "g2")
    assert e.scene.graph["nodes"]["g2"]["net"] == sid
    e.actor = "Agent"  # agents name the level themselves
    e.create_node("grid", "g3")
    assert "net" not in e.scene.graph["nodes"]["g3"]
    e.actor = ""
    e.view_net = "gone"
    e.create_node("grid", "g4")
    assert "net" not in e.scene.graph["nodes"]["g4"]


def test_promoted_settings_and_groups():
    e = scene()
    sid = e.create_subnet(["sc", "lift"], "Lifted points")["net"]
    e.promote_param(sid, "sc.count", group="Points")
    e.promote_param(sid, "lift.translate", name="height", label="Lift by")
    with pytest.raises(CommandError, match="already"):
        e.promote_param(sid, "sc.count")
    with pytest.raises(CommandError, match="not inside"):
        e.promote_param(sid, "g.rows")
    out = e.set_promoted(sid, "height", group="Placement", index=0)
    assert [p["name"] for p in out["params"]] == ["height", "count"]
    sub = next(n for n in e.describe_subnet()["nodes"] if n["id"] == sid)
    assert sub["params"] == {"count": 50, "height": [0.0, 0.0, 0.5]}
    e.delete_node("sc")  # a promotion whose node is gone drops on the next check
    G.Graph(json.loads(json.dumps(e.scene.graph))).validate()
    e.unpromote_param(sid, "height")
    assert N.nets(e.scene.graph)[sid]["params"] == [{"name": "count", "target": "sc.count", "label": "Count",
                                                     "group": "Points"}]


def test_subnets_save_and_load(tmp_path):
    e = scene()
    sid = e.create_subnet(["sc", "lift"], "Lifted points")["net"]
    e.promote_param(sid, "sc.count")
    e.save_scene(str(tmp_path / "s.orrun"))
    raw = json.loads((tmp_path / "s.orrun").read_text())
    assert raw["format"]["version"] == fileformat.FORMAT_VERSION >= 7
    e2 = Engine()
    e2.load_scene(str(tmp_path / "s.orrun"))
    assert N.nets(e2.scene.graph)[sid]["label"] == "Lifted points"


def test_edit_an_asset_in_place_and_save_the_next_version(library):
    e = scene()
    a = e.create_asset(["sc", "lift"], "Lifted scatter")["node"]
    e.create_node(e.scene.graph["nodes"][a]["type"], "other")  # a second user of v1
    e.set_node_param(a, "count", 30)
    look = e.look_inside_asset(a)
    assert look["version"] == 1 and {n["id"] for n in look["nodes"]} == {"sc", "lift"}
    assert next(n for n in look["nodes"] if n["id"] == "sc")["params"]["count"] == 30
    want = e.geometry("after").P.copy()
    out = e.edit_asset(a)
    sid = out["net"]
    assert sid == a and N.nets(e.scene.graph)[sid]["asset"]["version"] == 1
    assert np.allclose(e.geometry("after").P, want)  # opening changes nothing that cooks
    inner = out["nodes"]["lift"]
    e.set_node_param(inner, "translate", [0, 0, 2])
    done = e.finish_asset_edit(sid)
    assert done["version"] == 2 and done["node"] == a
    nodes = e.scene.graph["nodes"]
    assert nodes[a]["version"] == 2 and nodes["other"]["version"] == 1  # old shots keep theirs
    assert nodes[a]["params"]["count"] == 30
    assert e.geometry("after").P[:, 2].max() == pytest.approx(2)
    assert (library / "lifted_scatter-v2.orrunasset").is_file()
    assert "nets" not in e.scene.graph


def test_put_an_asset_back(library):
    e = scene()
    a = e.create_asset(["sc", "lift"], "Lifted scatter")["node"]
    before = json.dumps(e.scene.graph, sort_keys=True)
    sid = e.edit_asset(a)["net"]
    e.create_node("grid", "extra")
    e.move_to_subnet(["extra"], sid)
    with pytest.raises(CommandError, match="finish_asset_edit"):
        e.explode_subnet(sid)
    e.finish_asset_edit(sid, save=False)
    after = json.loads(json.dumps(e.scene.graph))
    assert "extra" not in after["nodes"] and "nets" not in after
    assert json.dumps({**after}, sort_keys=True) == before


def test_asset_of_a_subnet_keeps_the_level(library):
    e = scene()
    outer = e.create_subnet(["sc", "lift", "after"], "Outer")["net"]
    inner = e.create_subnet(["lift"], "Inner")["net"]
    e.move_to_subnet([inner], outer)
    e.move_to_subnet(["lift"], inner)
    out = e.create_asset([inner, "sc"], "Packed")
    assert e.scene.graph["nodes"][out["node"]]["net"] == outer
    assert inner not in N.nets(e.scene.graph)


def test_help_cards_for_every_node_type():
    for t in G.NODE_TYPES:
        if t.startswith("asset."):
            continue
        c = node_help.card(t)
        assert c["label"] and c["help"], t
        ex = c["example"]
        g = G.Graph()
        for k, tp, params in ex["nodes"]:
            g.add_node(tp, k, params)
        for a, out, b, inp in ex["links"]:
            g.connect(a, out, b, inp)
        g.validate()
        assert t in {tp for _k, tp, _p in ex["nodes"]}
    c = node_help.card("scatter")
    assert c["sentence"] == "100 points scattered over the surface" and c["example"]["reads"] == "Grid → Distribute Points on Faces"
    e = Engine()
    assert e.node_help("scatter")["type"] == "scatter"
    made = e.add_node_example("scatter", [10, 20])["nodes"]
    assert len(made) == 2 and len(e.get_history()["undo"]) == 1


def test_boxes_and_notes_follow_subnets():
    """N2's boxes and notes carry a ``net``: a box whose nodes all go into a subnet goes with them, unpacking
    brings boxes and notes back out (shifted like the nodes), and deleting the subnet drops what was inside."""
    e = Engine()
    e.load_scene("tests/data/scenes/boxes-notes.orrun")
    assert e.scene.graph["boxes"] and e.scene.graph["notes"]
    e.set_network_box(title="Pair", nodes=["spots", "stones"])
    net = e.create_subnet(nodes=["spots", "stones"], label="S")["net"]
    nets_of = {b["title"]: b.get("net") for b in e.scene.graph["boxes"]}
    assert nets_of == {"Wall": None, "Pair": net}  # Wall also holds ground, which stays outside
    e.set_sticky_note(text="inside", rect=[0, 0, 100, 50], net=net)
    e.explode_subnet(net)
    assert all("net" not in x for key in ("boxes", "notes") for x in e.scene.graph[key])
    e.undo()
    e.delete_node(net)
    assert [b["title"] for b in e.scene.graph["boxes"]] == ["Wall"]
    assert [n["text"] for n in e.scene.graph["notes"]] == ["keep < 400 pieces"]


@pytest.mark.parametrize("nodes", [[["spots"]], [{"a": 1}], 5, "spots"])
def test_network_box_with_malformed_nodes_says_so(nodes):
    """Fuzz (PR 562 CI): a list inside nodes crashed set_box with an unhashable-type error."""
    e = Engine()
    e.load_scene("tests/data/scenes/boxes-notes.orrun")
    with pytest.raises(CommandError) as got:
        e.set_network_box(title="Bad", nodes=nodes)
    assert "internal error" not in str(got.value)


def test_paste_into_a_subnet_that_was_deleted_is_refused():
    """The artist pastes in the subnet they look at while its delete still waits (ui-stress seed 48914, 2026-12-30)."""
    e = scene()
    net = e.create_subnet(["sc"], "Points")["net"]
    clip = e.copy_nodes(["g"])
    e.delete_node(net)
    before = json.dumps(e.scene.graph, sort_keys=True)
    for ask in (lambda: e.paste_nodes(clip, net=net), lambda: e.set_network_box(nodes=["g"], net=net),
                lambda: e.set_sticky_note(text="here", rect=[0, 0, 50, 50], net=net)):  # fmt: skip
        with pytest.raises(CommandError, match="no subnet"):
            ask()
    assert json.dumps(e.scene.graph, sort_keys=True) == before


def test_paste_into_a_subnet_stays_there():
    e = scene()
    net = e.create_subnet(["sc"], "Points")["net"]
    new = e.paste_nodes(e.copy_nodes(["g"]), net=net)["pasted"]["g"]
    assert e.scene.graph["nodes"][new]["net"] == net


@pytest.mark.parametrize("others", [False, True])
def test_a_scene_with_a_node_in_a_missing_subnet_opens(tmp_path, others):
    e = scene()
    if others:
        e.create_subnet(["sc"], "Points")
    e.save_scene(str(tmp_path / "a.orrun"))
    data = json.loads((tmp_path / "a.orrun").read_text())
    data["graph"]["nodes"]["g"]["net"] = "gone"
    (tmp_path / "b.orrun").write_text(json.dumps(data))
    other = Engine()
    other.load_scene(str(tmp_path / "b.orrun"))
    assert "net" not in other.scene.graph["nodes"]["g"]
    assert set(other.scene.graph["nodes"]) == set(e.scene.graph["nodes"])
