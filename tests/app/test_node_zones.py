# SPDX-License-Identifier: GPL-3.0-or-later
"""Zones in the Graph (node networks N4, app/node_zones.py): drawn as regions, not wires; the Add menu adds a
start and end together; a Bake node's Lens bakes and deletes the bake."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import node_zones as NZ  # noqa: E402
from orrunfx.app.node_editor import NodeView  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def zone_scene() -> Engine:
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    e.create_node("sphere_mesh", "ball", pos=[0.0, 400.0])
    z = e.create_zone("foreach", pos=[150.0, 400.0])
    e.set_node_param(z["start"], "over", "primitive")
    e.create_node("transform_geometry", "shrink", {"scale": [0.9, 0.9, 0.9]}, pos=[330.0, 400.0])
    e.connect("ball", "geometry", z["start"], "geometry")
    e.connect(z["start"], "piece", "shrink", "geometry")
    e.connect("shrink", "geometry", z["end"], "piece")
    return e


@pytest.mark.usefixtures("vulkan")
def test_zone_is_a_region_with_its_runs(app):
    e = zone_scene()
    v = NodeView()
    v.node_types = e.describe_node_types()
    v.resize(1200, 700)
    v.show()
    v.set_graph(e.describe_graph())
    v.set_status(e.node_status()["nodes"])
    app.processEvents()
    assert [(z["kind"], z["begin"], z["end"], z["body"]) for z in v.zones] == [
        ("foreach", "for_each1", "for_each1_end", {"shrink"})]
    # the pairing wire is not drawn; the data wires are
    assert all(ed.edge["in"] != "zone" for ed in v.edges)
    # the start's card has no zone socket row
    assert "zone" not in v.items_by_id["for_each1"].lay.outputs
    img = QImage(v.viewport().size(), QImage.Format.Format_ARGB32)
    p = QPainter(img)
    v.render(p)
    p.end()
    assert v._zone_hits and v._zone_hits[0][1]["end"] == "for_each1_end"
    head = v._zone_hits[0][0]
    for k in ("for_each1", "shrink", "for_each1_end"):  # the region holds its start, body and end
        assert head.left() < v.items_by_id[k].sceneBoundingRect().left()
    st = e.node_status()["nodes"]["for_each1_end"]
    faces = st["counts"]["geometry"]["faces"]
    assert faces > 1 and st["zone"]["passes"] == faces  # one pass per face of the ball
    v.close()


def test_title_and_note():
    assert NZ.title({"kind": "foreach", "over": "piece"}) == "FOR EACH PIECE"
    assert NZ.title({"kind": "repeat", "over": ""}, {"params": {"iterations": 5}}) == "REPEAT ×5"
    assert NZ.title({"kind": "simulation", "over": ""}, {"params": {"start": 1}}) == "SIMULATION · from frame 1"


def test_add_menu_lists_zones(app):
    e = Engine()
    v = NodeView()
    v.node_types = e.describe_node_types()
    m = v.add_menu()
    labels = [a.text() for a in m.actions()]
    sub = next(a.menu() for a in m.actions() if a.text().startswith("Loops and simulation"))
    names = [a.text() for a in sub.actions()]
    assert names[:3] == ["For-Each Zone", "Repeat Zone", "Simulation Zone"] and "Bake" in names
    assert not any(t.startswith("For Each End") for t in labels + names)  # starts and ends come in pairs
