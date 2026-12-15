# SPDX-License-Identifier: GPL-3.0-or-later
"""The node editor at scale (node-editor-scale brief): what the fast paths must keep the same.

- an edit updates items in place (same items as a fresh build would make, only the changed ones touched)
- statuses touch only the nodes whose status changed
- the near level's room below each node matches the all-pairs scan it replaced; nodes off screen are laid out
  when they come into view or when something reads their layout
- a press records only the selection; selected_nodes keeps graph order
- card pictures: reused while panning, scaled while the wheel turns, drawn sharp once it rests; far out
  (under 40 %) a card is a family-coloured block

Speed at 50k nodes is checked in tests/huge/test_node_editor_scale.py.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import orrunfx.app.node_editor as NE  # noqa: E402
from orrunfx.render import node_look as L  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "huge"))
import node_editor_bench as B  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def tpl(app):
    return B.template()


def make_view(tpl, graph, status, size=(1200, 700), show=True):
    v = NE.NodeView()
    v.node_types = tpl[3]
    v.resize(*size)
    if show:
        v.show()
    v.user_view = True
    v.set_graph(graph)
    v.set_status(status)
    return v


def fresh(graph, status):
    return json.loads(json.dumps(graph)), json.loads(json.dumps(status))


def snapshot(v) -> dict:
    """What the scene shows, item by item, for comparing an updated view with a fresh one."""
    nodes = {}
    for k, it in v.items_by_id.items():
        lay = it.lay
        nodes[k] = (round(it.x(), 3), round(it.y(), 3), lay.w, lay.h, it.node, it.status, it.toolTip())
    wires = {(e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"]): (e.type, len(e.dots),
             [round(c, 2) for c in (e.path().pointAtPercent(0).x(), e.path().pointAtPercent(1).y())]) for e in v.edges}
    boxes = {b: sorted(m.node["id"] for m in box.members) for b, box in v.boxes.items()}
    in_scene = sum(isinstance(i, NE.NodeItem) for i in v.scene().items())
    return {"nodes": nodes, "wires": wires, "boxes": boxes, "notes": sorted(v.notes), "in_scene": in_scene,
            "order": list(v.items_by_id)}


def test_an_edit_updates_items_in_place_and_matches_a_fresh_build(app, tpl):
    g, st = B.build(200, tpl)
    v = make_view(tpl, g, st)
    keep = dict(v.items_by_id)
    g2, st2 = fresh(g, st)
    changed = g2["nodes"][17]
    changed["params"]["seed"] = 99
    st2[changed["id"]] = dict(st2[changed["id"]], cook_ms=12.5, summary_parts=[["Changed ", False], ["seed", True]])
    gone = g2["nodes"].pop(40)["id"]  # a node removed: its item and wires go
    g2["edges"] = [e for e in g2["edges"] if gone not in (e["from"], e["to"])]
    added = json.loads(json.dumps(g2["nodes"][0]))
    added.update(id="added", title="added", pos=[-900.0, -400.0])
    g2["nodes"].append(added)
    g2["edges"].append({**g2["edges"][0], "from": "added", "to": g2["nodes"][1]["id"]})
    moved = g2["nodes"][3]
    moved["pos"] = [moved["pos"][0] + 30.0, moved["pos"][1] + 12.0]
    retyped = g2["nodes"][5]  # another type: its item is made again, the rest are kept
    retyped["type"] = "sphere_mesh"
    st2.pop(gone)
    st2["added"] = dict(st2[g2["nodes"][0]["id"]])
    v.set_graph(g2)
    v.set_status(st2)
    assert gone not in v.items_by_id and not any(gone in (e.a.node["id"], e.b.node["id"]) for e in v.edges)
    same = [k for k in keep if k in v.items_by_id and v.items_by_id[k] is keep[k]]
    assert len(same) == len(g2["nodes"]) - 2, "only the new and the retyped node get new items"
    assert v.items_by_id[retyped["id"]] is not keep[retyped["id"]]
    assert v.items_by_id[changed["id"]] is keep[changed["id"]] and "Changed seed" in v.items_by_id[
        changed["id"]].toolTip()
    ref = make_view(tpl, g2, st2)
    a, b = snapshot(v), snapshot(ref)
    assert a["nodes"].keys() == b["nodes"].keys()
    for k in a["nodes"]:
        assert a["nodes"][k] == b["nodes"][k], k
    assert a["wires"] == b["wires"] and a["in_scene"] == b["in_scene"] == len(g2["nodes"])
    assert a["order"] == b["order"]
    for w in (v, ref):
        w.close()


def test_boxes_notes_and_dots_follow_an_edit(app, tpl):
    g, st = B.build(40, tpl)
    ids = [n["id"] for n in g["nodes"]]
    g["boxes"] = [{"id": "b1", "title": "Front", "rect": [-20, -20, 400, 200], "nodes": ids[:3], "folded": False}]
    g["notes"] = [{"id": "n1", "text": "hello", "rect": [0, 400, 160, 80], "colour": "paper"}]
    v = make_view(tpl, g, st)
    assert sorted(m.node["id"] for m in v.boxes["b1"].members) == sorted(ids[:3])
    g2, st2 = fresh(g, st)
    g2["boxes"][0]["nodes"] = ids[:2]  # a node left the box
    g2["notes"] = []
    e = g2["edges"][2]
    e["via"] = [[50.0, 50.0]]  # a reroute dot on a wire
    v.set_graph(g2)
    assert sorted(m.node["id"] for m in v.boxes["b1"].members) == sorted(ids[:2])
    assert v.items_by_id[ids[2]].box is None and not v.notes
    wire = next(x for x in v.edges if (x.edge["from"], x.edge["to"]) == (e["from"], e["to"]))
    assert len(wire.dots) == 1 and wire.dots[0].scene() is v.scene()
    assert snapshot(v)["wires"] == snapshot(make_view(tpl, g2, st2))["wires"]
    v.close()


def test_statuses_touch_only_what_changed(app, tpl, monkeypatch):
    g, st = B.build(300, tpl)
    v = make_view(tpl, g, st)
    calls = []
    real = NE.NodeItem.set_status
    monkeypatch.setattr(NE.NodeItem, "set_status", lambda self, s: (calls.append(self.node["id"]), real(self, s)))
    _g2, st2 = fresh(g, st)
    v.set_status(st2)
    assert calls == [], "equal statuses (fresh records) touch no node"
    k = g["nodes"][10]["id"]
    st2[k] = dict(st2[k], error="node 'x': broken")
    v.set_status(st2)
    assert calls == [k] and "broken" in v.items_by_id[k].toolTip()
    v.close()


def _rooms_all_pairs(v) -> dict:
    """The near level's room below each node as the editor worked it out before the scene index: every pair."""
    items = list(v.items_by_id.values())
    out = {}
    for it in items:
        if it.isSelected():
            continue
        base = L.layout(it.node, it.status, "near", NE._tokens(), it.ntype, room=0.0).h
        x0, x1, top = it.x() - 12, it.x() + L.W["near"] + 12, it.y() + base
        below = [o.y() for o in items if o is not it and o.y() >= it.y() + 1
                 and o.x() < x1 and o.x() + L.W["near"] > x0]
        out[it.node["id"]] = max(0.0, min(below) - top - 16) if below else math.inf
    return out


def test_near_rooms_match_the_all_pairs_scan_and_off_screen_nodes_lay_out_lazily(app, tpl):
    g, st = B.build(600, tpl)
    rnd = random.Random(7)
    for n in g["nodes"]:  # jittered: rooms of every size, overlaps in x
        n["pos"] = [n["pos"][0] + rnd.uniform(-90, 90), n["pos"][1] + rnd.uniform(-60, 60)]
    v = make_view(tpl, g, st)
    v.resetTransform()
    v.scale(1.5, 1.5)
    v._update_lod()
    assert v.lod == "near"
    stale = [it for it in v.items_by_id.values() if it.stale]
    assert len(stale) > len(v.items_by_id) // 2, "nodes off screen wait"
    want = _rooms_all_pairs(v)
    for k, it in v.items_by_id.items():
        lay = it.lay  # reading the layout lays a stale node out
        assert not it.stale and lay.lod == "near"
        assert it.room == want[k], k
    v.close()


def test_hidden_view_lays_everything_out(app, tpl):
    g, st = B.build(120, tpl)
    v = make_view(tpl, g, st, show=False)
    v.scale(1.5, 1.5)
    v._update_lod()
    assert v.lod == "near" and not any(it.stale for it in v.items_by_id.values())


def _mouse(v, kind, pos, button, buttons):
    B.mouse(v, kind, pos, button, buttons)


def test_press_records_only_the_selection_and_selected_nodes_keep_graph_order(app, tpl):
    g, st = B.build(500, tpl)
    v = make_view(tpl, g, st)
    picked = [g["nodes"][i]["id"] for i in (30, 4, 17)]
    v._syncing = True
    for k in picked:
        v.items_by_id[k].setSelected(True)
    v._syncing = False
    assert v.selected_nodes() == [g["nodes"][i]["id"] for i in (4, 17, 30)]
    it = v.items_by_id[picked[1]]
    v.centerOn(it)
    at = QPointF(v.mapFromScene(it.sceneBoundingRect().center() + QPointF(0, -it.lay.h / 2 + 8)))
    _mouse(v, QEvent.Type.MouseButtonPress, at, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    assert set(v._press_pos) == set(picked), "a press on a selected node keeps the selection, and only it moves"
    _mouse(v, QEvent.Type.MouseMove, at + QPointF(40, 0), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    got = []
    v.nodesMoved.connect(got.append)
    _mouse(v, QEvent.Type.MouseButtonRelease, at + QPointF(40, 0), Qt.MouseButton.LeftButton,
           Qt.MouseButton.NoButton)
    assert got and set(got[0]) == set(picked)
    v.close()


def _paint(v, item, scale: float, *, zooming: bool = False) -> None:
    img = QImage(400, 300, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.scale(scale, scale)
    v._zooming = zooming
    item.paint(p, None, v.viewport())
    p.end()


def test_card_pictures_reused_scaled_while_zooming_and_sharp_after(app, tpl, monkeypatch):
    g, st = B.build(20, tpl)
    v = make_view(tpl, g, st)
    item = next(iter(v.items_by_id.values()))
    drawn = []
    real = NE.NodeItem.paint_card
    monkeypatch.setattr(NE.NodeItem, "paint_card", lambda self, p, ov: (drawn.append(ov), real(self, p, ov)))
    NE.CARDS.drop(item)
    _paint(v, item, 1.0)
    _paint(v, item, 1.0)
    assert drawn == [False], "panning reuses the picture"
    _paint(v, item, 1.1, zooming=True)
    assert drawn == [False], "while the wheel turns the last picture is scaled"
    _paint(v, item, 1.1)
    assert drawn == [False, False], "once it rests the card is drawn sharp"
    _paint(v, item, 3.0, zooming=True)
    assert len(drawn) == 3, "a picture from much further out is drawn again, not blown up"
    item.update()
    _paint(v, item, 3.0)
    assert len(drawn) == 4, "a changed card is drawn again"
    _paint(v, item, NE.OVERVIEW * 0.9)
    assert drawn[-1] is True, "far out the card is the overview block"
    v.close()


def test_overview_block_has_no_words(app):
    node = {"id": "a", "title": "Some long title", "kind": "geometry", "inputs": ["geometry"], "outputs": ["geometry"],
            "flags": {"display": True}}
    lay = L.layout(node, {}, "far", L.NODE_TOKENS)
    img = QImage(int(lay.w) + 40, int(lay.h) + 40, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    p.translate(20, 20)
    texts = []
    real = p.drawText
    p.drawText = lambda *a: (texts.append(a), real(*a))  # noqa: B023 - not called: the block draws no text
    L.paint_overview(p, node, {"error": "x"}, lay, L.NODE_TOKENS, L.State(selected=True))
    p.end()
    assert not texts
    fam = L.colour(L.NODE_TOKENS, f"family.{L.family(node)}")
    c = img.pixelColor(20 + 60, 20 + 12)  # the header band
    assert abs(c.hue() - fam.hue()) <= 12 or fam.saturation() < 40


def test_equal_cards_share_one_layout(app, tpl):
    g, st = B.build(64, tpl)
    v = make_view(tpl, g, st)
    lays = {id(it.lay) for it in v.items_by_id.values()}
    assert len(lays) < 16, "mid cards with the same ports share a layout"
    v.close()


def test_selecting_a_node_keeps_a_selected_wire_and_a_dropped_folded_box_shows_its_wires(app, tpl):
    g, st = B.build(24, tpl)
    ids = [n["id"] for n in g["nodes"]]
    g["boxes"] = [{"id": "b1", "title": "", "rect": [-20, -20, 400, 200], "nodes": ids[:3], "folded": True}]
    v = make_view(tpl, g, st)
    inside = [e for e in v.edges if e.a.node["id"] in ids[:3] and e.b.node["id"] in ids[:3]]
    assert inside and not any(e.isVisible() for e in inside), "wires inside a folded box are hidden"
    wire = next(e for e in v.edges if e not in inside)
    wire.setSelected(True)
    v.select_node(ids[5])
    assert wire.isSelected() and v.selected_nodes() == [ids[5]]
    g2, _st2 = fresh(g, st)
    g2["boxes"] = []  # the box went (deleted, or undone): its wires show again
    v.set_graph(g2)
    assert all(e.isVisible() for e in v.edges if e.a.node["id"] in ids[:3] and e.b.node["id"] in ids[:3])
    v.close()


def test_new_node_types_remake_the_items(app, tpl):
    g, st = B.build(16, tpl)
    v = make_view(tpl, g, st)
    before = dict(v.items_by_id)
    v.node_types = dict(v.node_types)  # an asset made or loaded: a new set of definitions
    v.set_graph(g)
    assert all(v.items_by_id[k] is not before[k] for k in before)
    v.close()
