"""Node networks N2: copy and paste, insert on a wire, wired adds, swap, reroute dots, network boxes, sticky notes
and edits kept when they break a node (core/network_edit.py, core/network_commands.py)."""

import json

import pytest

from orrunfx.core import network_edit as NE
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import fileformat as F

SCENES = "tests/data/scenes"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECK_FORKS", "1")  # every edit proves it wrote nothing into shared nodes
    monkeypatch.setenv("ORRUNFX_NODE_CACHE", "0")


@pytest.fixture
def e():
    eng = Engine()
    eng.load_scene(f"{SCENES}/grid-and-spheres.orrun")
    return eng


def _links(e):
    return {(x["from"], x["out"], x["to"], x["in"]) for x in e.scene.graph["links"]}


def test_copy_paste_keeps_wires_settings_and_is_one_undo_step(e):
    e.set_node_param("t", "translate", [0.5, 0.0, 0.0])
    clip = e.copy_nodes(["g", "t"])
    assert json.loads(json.dumps(clip)) == clip  # plain JSON for the system clipboard
    steps = len(e.get_history()["undo"])
    out = e.paste_nodes(clip, at=[600.0, 300.0])
    new = out["pasted"]
    assert set(new) == {"g", "t"} and new["g"] not in ("g", "t") and new["t"] not in ("g", "t")
    nodes = e.scene.graph["nodes"]
    assert nodes[new["t"]]["params"]["translate"] == [0.5, 0.0, 0.0]
    assert (new["g"], "geometry", new["t"], "geometry") in _links(e)
    xs = [nodes[k]["pos"] for k in new.values()]
    assert min(p[0] for p in xs) == 600.0 and min(p[1] for p in xs) == 300.0
    assert len(e.get_history()["undo"]) == steps + 1
    e.undo()
    assert new["g"] not in e.scene.graph["nodes"]


def test_paste_names_count_on_and_wires_to_outside_nodes_are_left(e):
    clip = e.copy_nodes(["t"])  # its input wire comes from g, which is not copied
    new = e.paste_nodes(clip)["pasted"]["t"]
    assert new == "t1"
    assert not [x for x in _links(e) if new in (x[0], x[2])]
    assert e.paste_nodes(clip)["pasted"]["t"] == "t2"


def test_paste_refuses_what_is_not_a_clipboard_and_bad_nodes(e):
    with pytest.raises(CommandError, match="clipboard"):
        e.paste_nodes({"nodes": {}})
    bad = e.copy_nodes(["t"])
    bad["nodes"]["t"]["params"]["translate"] = "far"
    with pytest.raises(CommandError, match="cannot paste"):
        e.paste_nodes(bad)
    out = e.copy_nodes(["output"])
    with pytest.raises(CommandError, match="Output"):
        e.paste_nodes(out)


def test_delete_nodes_is_one_step_and_leaves_boxes(e):
    e.set_network_box(title="Model", nodes=["g", "t"])
    e.delete_nodes(["g", "t"])
    assert "g" not in e.scene.graph["nodes"]
    assert e.scene.graph["boxes"][0]["nodes"] == []
    e.undo()
    assert e.scene.graph["boxes"][0]["nodes"] == ["g", "t"]


def test_insert_on_wire_and_wired_add(e):
    e.create_node("attribute_delete", "ad")
    e.insert_node("ad", "g", "geometry", "t", "geometry")
    links = _links(e)
    assert ("g", "geometry", "ad", "geometry") in links and ("ad", "geometry", "t", "geometry") in links
    assert ("g", "geometry", "t", "geometry") not in links
    # a new node on a wire, and a new node hanging off an output, each one step
    steps = len(e.get_history()["undo"])
    r = e.create_wired_node("blast", source="ad", output="geometry", target="t", input="geometry")
    b = r["node"]["id"]
    assert ("ad", "geometry", b, "geometry") in _links(e) and (b, "geometry", "t", "geometry") in _links(e)
    r = e.create_wired_node("transform_geometry", pos=[0, 900], source="t", output="geometry")
    assert ("t", "geometry", r["node"]["id"], "geometry") in _links(e)
    assert len(e.get_history()["undo"]) == steps + 2
    with pytest.raises(CommandError, match="no geometry input"):
        e.insert_node("light", "ad", "geometry", b, "geometry")


def test_swap_keeps_name_wires_and_shared_settings(e):
    e.create_node("blast", "bl", params={"group": "top"})
    e.connect("g", "geometry", "bl", "geometry")
    e.connect("bl", "geometry", "t", "geometry")
    r = e.swap_node("bl", "attribute_delete")
    n = e.scene.graph["nodes"]["bl"]
    assert n["type"] == "attribute_delete" and n["params"]["element"] == "point"
    assert ("g", "geometry", "bl", "geometry") in _links(e) and ("bl", "geometry", "t", "geometry") in _links(e)
    assert r["dropped_wires"] == []
    r = e.swap_node("bl", "grid")  # a grid takes no input: that wire has no place and is listed
    assert r["dropped_wires"] == ["g.geometry → bl.geometry"]


@pytest.mark.usefixtures("vulkan")
def test_wire_dots_boxes_notes_and_layout_keep_the_simulation(e):
    e.build()
    sim = e.sim
    e.set_wire_dots("g", "geometry", "t", "geometry", [[50, 80], [90, 80]])
    link = next(x for x in e.scene.graph["links"] if x["from"] == "g")
    assert link["via"] == [[50.0, 80.0], [90.0, 80.0]]
    box = e.set_network_box(title="Wall", nodes=["g", "t"], colour="geometry")
    assert box["id"] == "box1" and box["rect"][2] > 0
    note = e.set_sticky_note(text="Wave side is +X", rect=[0, -100, 120, 40])
    e.set_sticky_note(note["id"], colour="amber")
    e.move_network_items(positions={"g": [10, 10]}, boxes={"box1": {"rect": [0, 0, 400, 300], "nodes": ["g"]}},
                         notes={note["id"]: [5, 5, 120, 40]}, dots=[["g", "geometry", "t", "geometry", []]])
    gr = e.scene.graph
    assert gr["boxes"][0]["nodes"] == ["g"] and gr["boxes"][0]["rect"] == [0.0, 0.0, 400.0, 300.0]
    assert gr["notes"][0]["colour"] == "amber" and "via" not in gr["links"][[x["from"] for x in gr["links"]].index("g")]
    assert e.sim is sim  # drawing aids never cook
    d = e.describe_graph()
    assert d["boxes"][0]["title"] == "Wall" and d["notes"][0]["text"] == "Wave side is +X"
    e.delete_network_box("box1")
    e.delete_sticky_note(note["id"])
    assert not e.scene.graph["boxes"] and not e.scene.graph["notes"]
    with pytest.raises(CommandError, match="colour"):
        e.set_network_box(nodes=["g"], colour="pink")


def test_boxes_notes_and_dots_survive_save_and_load(e, tmp_path):
    e.set_network_box(title="Wall", nodes=["g", "t"])
    e.set_sticky_note(text="hello", rect=[0, 0, 100, 40])
    e.set_wire_dots("g", "geometry", "t", "geometry", [[1, 2]])
    p = tmp_path / "n.orrun"
    e.save_scene(str(p))
    data = json.loads(p.read_text())
    assert data["format"]["version"] == F.FORMAT_VERSION
    e2 = Engine()
    e2.load_scene(str(p))
    g = e2.scene.graph
    assert g["boxes"][0]["nodes"] == ["g", "t"] and g["notes"][0]["text"] == "hello"
    assert next(x for x in g["links"] if x["from"] == "g")["via"] == [[1.0, 2.0]]


def test_hand_edited_decor_is_checked():
    for bad, why in (({"boxes": [{"id": "b", "rect": [0, 0, -1, 1]}]}, "positive"),
                     ({"notes": [{"id": "n", "rect": [0, 0, 1, 1], "text": 3}]}, "text"),
                     ({"boxes": [{"id": "b", "rect": [0, 0, 1, 1]}, {"id": "b", "rect": [0, 0, 1, 1]}]}, "unique")):
        g = G.Graph({"nodes": {}, "links": [], **bad})
        with pytest.raises(G.GraphError, match=why):
            g.validate()
    g = G.Graph({"nodes": {}, "links": [], "boxes": [{"id": "b", "rect": [0, 0, 5, 5], "nodes": ["gone"]}]})
    g.validate()  # a node that is gone simply leaves the box
    assert g.data["boxes"][0]["nodes"] == []
    assert NE.visible([{"id": "a"}, {"id": "b", "net": "wall"}], "wall") == [{"id": "b", "net": "wall"}]


def test_an_edit_that_breaks_a_node_is_kept_when_asked(e):
    e.create_node("copy_to_points", "ctp")
    with pytest.raises(CommandError, match="nothing is wired"):  # agents on their own engine: refused as before
        e.connect("ctp", "objects", "rigid_solver", "objects")
    e.keep_broken_edits = True
    objects = list(e.scene.rigid_boxes)
    r = e.connect("ctp", "objects", "rigid_solver", "objects")
    assert r["broken"] == {"node": "ctp", "error": "node 'ctp': nothing is wired into 'geometry'"}
    assert e.graph_status()["broken"]["node"] == "ctp"
    assert e.get_node_status()["nodes"]["ctp"]["error"]
    assert [b.name for b in e.scene.rigid_boxes] == [b.name for b in objects]  # the last good cook stays
    with pytest.raises(CommandError, match="cannot wire"):  # an edit that cannot be made is still refused
        e.connect("g", "geometry", "rigid_solver", "objects")
    e.connect("g", "geometry", "ctp", "geometry")  # mending it cooks again
    assert "broken" not in e.graph_status()
    e.undo()
    e.undo()  # back past the broken step and forward again: undo opens broken graphs too
    e.redo()
    assert e.graph_status()["broken"]["node"] == "ctp"


def test_a_scene_saved_broken_opens_red(e, tmp_path):
    e.keep_broken_edits = True
    e.create_node("copy_to_points", "ctp")
    e.connect("ctp", "objects", "rigid_solver", "objects")
    p = tmp_path / "broken.orrun"
    e.save_scene(str(p))
    e2 = Engine()  # an agent's engine: the file still opens and says what is broken
    out = e2.load_scene(str(p))
    assert out["broken"]["node"] == "ctp"


def test_swap_keeps_box_membership_and_insert_refuses_a_wired_input(e):
    e.create_node("blast", "bl")
    e.set_network_box(title="Model", nodes=["g", "bl"])
    e.swap_node("bl", "attribute_delete")
    assert "bl" in e.scene.graph["boxes"][0]["nodes"]
    e.connect("g", "geometry", "bl", "geometry")
    e.create_node("transform_geometry", "t9")
    e.connect("t", "geometry", "t9", "geometry")
    with pytest.raises(CommandError, match="already wired"):
        e.insert_node("bl", "t", "geometry", "t9", "geometry")
    e.create_node("blast", "free")
    steps = len(e.get_history()["undo"])
    e.insert_node("free", "t", "geometry", "t9", "geometry", pos=[5, 6])
    assert e.scene.graph["nodes"]["free"]["pos"] == [5.0, 6.0] and len(e.get_history()["undo"]) == steps + 1


def test_undo_onto_a_broken_graph_says_so(e):
    e.keep_broken_edits = True
    e.create_node("copy_to_points", "ctp")
    e.connect("ctp", "objects", "rigid_solver", "objects")
    e.connect("g", "geometry", "ctp", "geometry")
    assert e.undo().get("broken", {}).get("node") == "ctp"
