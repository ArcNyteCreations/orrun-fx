# SPDX-License-Identifier: GPL-3.0-or-later
"""The node look (node networks N1): zoom levels, sockets, wires, states, scrub fields, info card, preview."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import check_speed, wait_until  # noqa: E402
from orrunfx.app.node_editor import NodeView, to_graph, to_view  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.render import node_look as L  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    e.create_node("grid", "g", {}, pos=[0.0, 400.0])
    e.create_node("transform_geometry", "t", {}, pos=[300.0, 400.0])
    e.connect("g", "geometry", "t", "geometry")
    return e


@pytest.fixture
def view(app, engine):
    v = NodeView()
    v.node_types = engine.describe_node_types()
    v.info_provider = engine.node_info
    v.preview_provider = engine.geometry
    v.resize(1200, 700)
    v.show()
    v.set_graph(engine.describe_graph())
    v.set_status(engine.node_status()["nodes"])
    app.processEvents()
    yield v
    v.close()


def zoom(v, k):
    v.resetTransform()
    v.scale(k, k)
    v._update_lod()


def test_three_zoom_levels_with_a_little_slack(view):
    zoom(view, 1.0)
    assert view.lod == "mid"
    zoom(view, 0.6)
    assert view.lod == "far" and all(i.lod == "far" for i in view.items_by_id.values())
    zoom(view, 0.82)  # inside the slack: stays far
    assert view.lod == "far"
    zoom(view, 1.4)
    assert view.lod == "near"
    zoom(view, 1.27)
    assert view.lod == "near"
    zoom(view, 1.0)
    view.set_lod_lock("far")  # a drawer shows the whole network far, whatever the zoom
    assert view.lod == "far"
    zoom(view, 2.0)
    assert view.lod == "far"
    view.set_lod_lock(None)
    assert view.lod == "near"
    far, mid = L.layout(view.items_by_id["g"].node, {}, "far", L.NODE_TOKENS), view.items_by_id["g"].lay
    assert far.h < mid.h and far.w < mid.w and not far.flags and not far.story_lines


def test_node_says_what_it_does_and_what_came_out(view):
    it = view.items_by_id["g"]
    # Gamma reskin (glass-look judges, 2026-12-15): the card shows its title only at mid; the sentence is the first
    # line of the hover tip, and the near level still writes it on the card
    assert it.toolTip().startswith("10 × 10 points")
    near = L.layout(it.node, it.status, "near", L.NODE_TOKENS)
    assert "".join(t for line in near.story_lines for t, _ in line).startswith("10 × 10 points")
    if it.lod == "mid":
        assert not it.lay.story_lines
    assert L.main_counts(it.status, it.node) == [("points", 100), ("faces", 81)]
    assert it.status["kept"] == "memory" and it.status["cook_ms"] >= 0


def test_text_never_goes_below_the_floor():
    assert min(L.SIZES.values()) >= 12  # Gamma: 12 px at 100 %, so at 1366x768 too


def test_socket_shapes_tell_the_kind():
    shapes = {k: tuple((round(p.x(), 1), round(p.y(), 1)) for p in L.socket_path(k, QPointF(0, 0)).toFillPolygon())
              for k in L.SOCKET_SHAPE if k != "coupling"}
    assert len(set(shapes.values())) == len(shapes)  # circle, square, diamond and hexagon all differ
    assert L.SOCKET_SHAPE["coupling"] == "ring"


def test_wires_carry_their_count(view, engine):
    w = [L.wire_width(n) for n in (0, 3, 384, 92_000, 5_000_000)]
    assert w == sorted(w) and w[0] == 1.6 and w[-1] == 5.0
    edge = next(e for e in view.edges if e.edge["from"] == "g")
    assert edge.carried() == (100, "points") and not edge.faint
    engine.set_node_flag("g", "bypass", True)
    view.set_graph(engine.describe_graph())
    view.set_status(engine.node_status()["nodes"])
    edge = next(e for e in view.edges if e.edge["from"] == "g")
    assert edge.faint  # nothing flows out of a bypassed node with no input


def test_a_dot_runs_only_while_cooking(view, app):
    assert not view._dot_timer.isActive()
    view.set_cooking(view.downstream("g"))
    assert view._cooking == {"g", "t"} and view._dot_timer.isActive()
    wait_until(lambda: any(e.dot is not None for e in view.edges), 2, pump=app.processEvents)
    view.set_cooking(())
    assert not view._dot_timer.isActive() and all(e.dot is None for e in view.edges)


def test_broken_node_says_why_on_the_node(view, engine):
    engine.create_node("copy_to_points", "c", {})
    view.set_graph(engine.describe_graph())
    view.set_status(engine.node_status()["nodes"])
    it = view.items_by_id["c"]
    words = "".join(t for line in it.lay.story_lines for t, _ in line)
    assert words and "c'" not in words  # the reason, without the node's own name again
    img = QImage(400, 300, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    it.paint(p)
    p.end()


def test_scrub_a_key_setting_on_a_near_node(view, app):
    zoom(view, 1.5)
    it = view.items_by_id["water"]
    it.setSelected(True)  # a selected near node shows all its settings
    assert it.lay.params, "a fluid block has numbers to scrub"
    name, _label, _row, fr = it.lay.params[0]
    view.centerOn(it.mapToScene(fr.center()))
    app.processEvents()
    got = []
    view.paramChanged.connect(lambda k, prm, v: got.append((k, prm, v)))
    at = view.mapFromScene(it.mapToScene(fr.center()))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=at)
    QTest.mouseMove(view.viewport(), at + QPoint(40, 0))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=at + QPoint(40, 0))
    spec = view.node_types["fluid_block"]["params"][name]
    assert got and got[0][:2] == ("water", name)
    assert got[0][2] == pytest.approx(it.node["params"][name] + 10 * spec["step"])
    # a click without a drag types; Return keeps it, inside the limits
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=at)
    assert view._typing is not None
    view._typing.setText("-1e9")
    view._end_typing(commit=True)
    assert got[-1] == ("water", name, float(spec["min"]))


def test_near_nodes_never_cover_a_neighbour(view, engine):
    zoom(view, 1.5)
    items = list(view.items_by_id.values())
    for a in items:
        for b in items:
            if a is not b and not a.isSelected() and not b.isSelected():
                ra, rb = (QPointF(x.pos()) for x in (a, b))
                box_a = a.mapRectToScene(0, 0, a.w, a.h)
                box_b = b.mapRectToScene(0, 0, b.w, b.h)
                assert not box_a.intersects(box_b) or ra == rb, (a.node["id"], b.node["id"])


def test_hold_i_shows_the_info_card(view, app):
    info = view.show_info("g")
    assert info["counts"]["geometry"]["points"] == 100 and view._info is not None
    rows = L.info_rows(info)
    assert ("head", "ATTRIBUTES") in rows and any(r[0] == "row" and r[1] == "Kept" for r in rows)
    view.viewport().repaint()
    view.show_info(None)
    assert view._info is None


def test_p_toggles_the_preview_drawn_off_the_ui_thread(view, app):
    zoom(view, 1.5)
    it = view.items_by_id["g"]
    it.setSelected(True)
    if not it.preview:
        view.toggle_preview("g")
    assert it.preview and it.lay.preview is not None
    wait_until(lambda: it.look.preview_image is not None, 10, pump=app.processEvents)
    view.toggle_preview("g")
    assert not it.preview and it.lay.preview is None
    solver = view.items_by_id["rigid_solver"]
    assert solver.heavy and not solver.preview  # off by default on heavy nodes


def test_zooming_out_of_near_stops_the_preview(view):
    zoom(view, 1.5)
    it = view.items_by_id["g"]
    if not it.preview:
        view.toggle_preview("g")
    assert it.preview
    zoom(view, 1.0)  # near -> mid: the item's own level is read, so it must change first
    assert view.lod == "mid" and not it.preview


def test_positions_are_spread_for_the_bigger_nodes(view, engine):
    pos = next(n["pos"] for n in engine.describe_graph()["nodes"] if n["id"] == "t")
    assert view.items_by_id["t"].pos() == to_view(pos) and to_graph(to_view(pos)) == pos


def test_200_node_network_pans_smoothly(app):
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    nodes = {f"n{i}": {"type": "transform_geometry", "params": {}, "pos": [130.0 * (i % 20), 70.0 * (i // 20)]}
             for i in range(200)}
    links = [{"from": f"n{i}", "out": "geometry", "to": f"n{i + 1}", "in": "geometry"} for i in range(199)
             if (i + 1) % 20]
    g = e.describe_graph()
    for k, n in nodes.items():
        g["nodes"].append({"id": k, "type": n["type"], "title": k, "kind": "attribute", "class": "attribute",
                           "type_label": "Transform Geometry", "inputs": ["geometry"], "outputs": ["geometry"],
                           "socket_types": {"geometry": "geometry"}, "params": {}, "pos": n["pos"],
                           "flags": {}, "summary_parts": [["Moves by ", False], ["(0, 0, 0) m", True]]})
    g["edges"] += [{**ln, "fixed": False} for ln in links]
    v = NodeView()
    v.resize(1366, 400)
    v.show()
    v.set_graph(g)
    v.set_status({k: {"counts": {"geometry": {"points": 1000 * i}}, "cook_ms": 0.4, "kept": "memory"}
                  for i, k in enumerate(nodes)})
    v.resetTransform()
    v.viewport().repaint()
    app.processEvents()
    start = time.perf_counter()
    frames = 30
    for i in range(frames):
        v.horizontalScrollBar().setValue(v.horizontalScrollBar().value() + (25 if i < frames // 2 else -25))
        v.viewport().repaint()
    per = (time.perf_counter() - start) / frames
    check_speed(per < 1 / 30, f"panning 200 nodes took {per * 1000:.1f} ms a frame (limit 33 ms)")
    v.close()


def test_graph_image_draws_the_new_look(engine, tmp_path):
    out = engine.graph_image(width=900, path=str(tmp_path / "g.png"))
    assert "nodes" in out["caption"]
    img = QImage(str(tmp_path / "g.png"))
    assert img.width() == 900
    # the canvas is the dark node bed, not the old grey
    assert QImage(img).pixelColor(2, img.height() - 2).lightness() < 30


def test_scrub_keeps_whole_numbers_whole():
    """An integer setting refuses 5.0, so a scrub or a typed value must send 5 (code review, N1)."""
    from orrunfx.app.node_editor import scrub_value

    v = scrub_value(4.6, {"integer": True, "min": 1, "max": 9})
    assert v == 5 and isinstance(v, int)
    assert scrub_value(12.0, {"integer": True, "max": 9}) == 9
    assert isinstance(scrub_value(0.123456, {"decimals": 2}), float)


# --- the 2026-12-15 card look (owner's pick: Rafe's card, Theo's solver slab + zone brackets, Vael's crests) ---

def _kinds():
    from orrunfx.core.nodegraph import NODE_TYPES
    return {"collider" if t.name == "tank" else {"source": "object"}.get(t.category, t.category)
            for t in NODE_TYPES.values()} | {"subnet", "asset"}


def test_every_kind_has_a_family_with_its_own_shapes():
    for kind in _kinds():
        assert kind in L.FAMILY, kind
    fams = set(L.FAMILY.values())
    assert 6 <= len(fams) <= 9  # the panel: few enough to learn, enough to tell apart
    for f in fams:
        assert f"family.{f}" in L.NODE_TOKENS and f in L.MEDAL and f in L.CREST and f in L.FAMILY_WORD
    assert len({L.MEDAL[f] for f in fams}) == len(fams) and len({L.CREST[f] for f in fams}) == len(fams)
    for f in fams:  # each shape is a real, non-empty outline
        assert not L.medal_path(L.MEDAL[f], QPointF(0, 0), 20).isEmpty()
        r = L.crest_path(L.CREST[f], 0, 100, 7).boundingRect()
        assert r.top() >= -7.01 and r.bottom() <= 0.01 and r.width() > 50


def test_family_colours_stay_clear_of_the_state_colours():
    def dist(a, b):
        ca, cb = L.colour(L.NODE_TOKENS, a), L.colour(L.NODE_TOKENS, b)
        return sum((x - y) ** 2 for x, y in zip(ca.getRgbF()[:3], cb.getRgbF()[:3])) ** 0.5
    states = [k for k in ("nodecard.signal", "nodecard.error", "nodecard.flag.mark") if k in L.NODE_TOKENS]
    assert states
    fams = sorted(f"family.{f}" for f in set(L.FAMILY.values()))
    for f in fams:
        for s in states:
            assert dist(f, s) > 0.12, (f, s)
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            assert dist(a, b) > 0.12, (a, b)


def _card(app, kind, outputs=("out",), sockets=None, lod="mid"):
    node = {"id": "n", "type": "x", "kind": kind, "title": "Node", "type_label": "Some Type", "inputs": [],
            "outputs": list(outputs), "socket_types": sockets or {o: "geometry" for o in outputs}, "params": {}}
    lay = L.layout(node, {}, lod, L.NODE_TOKENS)
    img = QImage(int(lay.w) + 40, int(lay.h) + 40, QImage.Format.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    p.translate(20, 20)
    L.paint_node(p, node, {}, lay, L.NODE_TOKENS)
    p.end()
    return node, lay, img


def test_the_crest_rides_above_the_card_in_family_colour(app):
    node, lay, img = _card(app, "field")
    fam = L.colour(L.NODE_TOKENS, "family.fld")
    above = [img.pixelColor(x, 20 - 3) for x in range(20 + int(L.CUT) + 14, 20 + int(lay.w) - 12)]
    hits = [c for c in above if c.alpha() > 200 and abs(c.hueF() - fam.hueF()) < 0.06]
    assert len(hits) > len(above) // 4  # the crest's teeth/scallops show above the top edge
    assert img.pixelColor(20 + int(lay.w) // 2, 20 - 12).alpha() == 0  # and nothing further up


def test_a_solver_header_is_a_solid_slab_with_dark_ink(app):
    _, lay, img = _card(app, "simulation", outputs=("state",), sockets={"state": "solver"})
    _, lay2, plain = _card(app, "simulation")
    y = 20 + 6
    slab = img.pixelColor(20 + int(lay.w) - 30, y)
    wash = plain.pixelColor(20 + int(lay2.w) - 30, y)
    assert slab.lightness() > wash.lightness() + 40  # the slab is the bright family colour, the wash is dark
    assert L.is_solver({"kind": "simulation", "outputs": ["state"], "socket_types": {"state": "solver"}})
    assert not L.is_solver({"kind": "simulation", "outputs": ["out"], "socket_types": {"out": "geometry"}})


def test_mid_cards_name_the_type_under_the_title(app):
    node, lay, _ = _card(app, "geometry")
    h = L.header(node, {}, lay, L.NODE_TOKENS)
    assert h.type_text == "SOME TYPE" and h.type_rect.top() >= h.title.bottom() - 2
    node["type_label"] = "Node"  # the type says nothing new: the family word stands in
    assert L.header(node, {}, lay, L.NODE_TOKENS).type_text == "GEOMETRY"
    far = L.layout(node, {}, "far", L.NODE_TOKENS)
    assert not L.header(node, {}, far, L.NODE_TOKENS).type_text  # far: the name alone


def test_overview_block_keeps_the_family_shape(app):
    node = {"id": "a", "title": "T", "kind": "hair", "inputs": [], "outputs": ["out"], "socket_types": {}}
    lay = L.layout(node, {}, "far", L.NODE_TOKENS)
    img = QImage(int(lay.w) + 40, int(lay.h) + 40, QImage.Format.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    p.translate(20, 20)
    L.paint_overview(p, node, {}, lay, L.NODE_TOKENS)
    p.end()
    cut = img.pixelColor(20 + int(lay.w * 0.3), 20 + int(lay.h / 2))
    body = img.pixelColor(20 + int(lay.w * 0.6), 20 + int(lay.h / 2))
    assert cut.lightness() < 30 < body.lightness()  # the medallion is cut out of the bright block
    row = [img.pixelColor(x, 20 - 4).alpha() for x in range(20 + int(L.CUT) + 12, 20 + int(lay.w) - 10)]
    assert sum(a > 150 for a in row) > len(row) // 4  # and the crest stands on top
