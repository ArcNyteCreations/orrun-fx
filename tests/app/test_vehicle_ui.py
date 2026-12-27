# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate > Make Vehicle, and Rig Parts in Rig mode."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx.app.stage import dialogs
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.widgets import PropPanel  # noqa: E402
from orrunfx.core import scene_objects as SO  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=48)
    w.show()
    w.autocook_btn.setChecked(False)

    def rest():
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        app.processEvents()

    w.rest = rest
    w.send("create_node", type="field_box", name="hull", params={"size": [4.0, 1.4, 0.8], "center": [0.0, 0.0, 0.9]})
    w.send("create_node", type="field_boolean", name="toy", params={"mode": "union"})
    w.send_args("connect", {"source": "hull", "output": "field", "target": "toy", "input": "a"})
    for i, (x, y) in enumerate((x, y) for x in (1.3, -1.3) for y in (0.8, -0.8)):
        w.send("create_node", type="field_cylinder", name=f"wheel_{i}", params={"radius": 0.35, "height": 0.22, "center": [x, y, 0.35], "rotation": [90.0, 0.0, 0.0]})
        w.send_args("connect", {"source": f"wheel_{i}", "output": "field", "target": "toy", "input": "b"})
    w.send("create_node", type="field_box", name="street", params={"size": [60.0, 20.0, 1.0], "center": [20.0, 0.0, -0.5]})
    w.send("set_node_flag", node="toy", flag="display")
    rest()
    yield w
    w.close()


def test_make_vehicle_from_the_menu(win):
    w = win
    w.slider.setValue(5)
    w.node_view.select_node("toy")
    w._on_graph_node("toy")
    w.act_vehicle.trigger()
    w.rest()
    g = w.engine.scene.graph
    d = next(k for k, n in g["nodes"].items() if n["type"] == "vehicle_drive")
    assert g["display"] == d and g["nodes"][d]["params"]["start"] == w.slider.value() and w.selected_node == d
    # its road is an object of its own that renders leave out, and so is the ground it stands on
    road = next(k for k, n in g["nodes"].items() if n["type"] == "field_spline")
    w.engine.show_object("street", True)
    w.engine.connect("street", "field", d, "ground")
    g = w.engine.scene.graph
    assert SO.of_node(g, road) == road and not SO.records(g)[road].get("render", True)
    assert SO.of_node(g, "wheel_0") == SO.of_node(g, d) != SO.of_node(g, "street") and "street" in SO.shown(g)
    w._on_graph_node(d)
    w.rest()
    panels = [p.toggle.text() for p in w.findChildren(PropPanel)]
    assert "Parameters" in panels and "Vehicle" in panels  # the drive's settings and the vehicle's, not the hull's box
    copy = w.engine.duplicate_object(SO.of_node(g, d))
    assert w.engine.vehicle_report(copy["node"], 9)["speed"] > 1


def test_rig_parts_fit_and_save(win, monkeypatch):
    w = win
    w.node_view.select_node("toy")
    w._on_graph_node("toy")
    w.stage.mode_actions["rig"].trigger()
    w.rest()
    chosen = []

    def popup(fill):
        m = QMenu()
        fill(m)
        chosen.append([a.text() for a in m.actions()])
        next(a for a in m.actions() if a.text() == want).trigger()

    monkeypatch.setattr(w.ops, "popup", popup)
    want = "Wheel set"
    w.rig_panel.parts_btn.click()
    w.rest()
    assert len(w.rig_mode.info["joints"]) >= 10
    monkeypatch.setattr(dialogs, "ask_name", lambda *a, **k: "My axles")
    want = "Save Joints to Library…"
    w.rig_panel.parts_btn.click()
    w.rest()
    assert "My axles" in [p["name"] for p in w.engine.rig_part_list()["parts"]]


def test_a_suspension_sample_shows_its_settings(win):
    w = win
    next(a for a in w.suspension_menu.actions() if a.text() == "Trailing Arm").trigger()
    w.rest()
    assert w.engine.get_node(w.selected_node)["type"] == "vehicle_drive"
    assert "Suspension" in [p.toggle.text() for p in w.findChildren(PropPanel)]
    w.act_suspension.trigger()  # it has one: found again, not doubled
    w.rest()
    assert sum(n["type"] == "suspension" for n in w.engine.scene.graph["nodes"].values()) == 1
    w._on_done("vehicle_sample", {k: v for k, v in w.engine.vehicle_sample("strut", drive=False).items()})  # as an agent adds one
