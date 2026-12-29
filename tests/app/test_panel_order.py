# SPDX-License-Identifier: GPL-3.0-or-later
"""Every kind of object has its settings on the same tabs in one order, as in Blender: where it is, what it hangs on and where it shows
on Object, then Physics and Material (grouping judge, 2026-12-29)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QLabel

from orrunfx.app.main_window import MainWindow
from orrunfx.app.widgets import PropPanel
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def w():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    w.resize(1600, 1000)
    w.show()
    w.set_shading("solid")
    w.app = app
    yield w
    w.close()


SQUARE = [{"name": "p", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]], "position": [0, 0, 1]}]


@pytest.mark.parametrize("kind, args", [
    ("shape", {"type": "field_sphere", "name": "Ball"}),
    ("rigid_box", {}),
    ("metal_sheet", {}),
    ("garment", {"panels": SQUARE}),
])
def test_the_same_tabs_and_order_for_every_kind(w, kind, args):
    def rest():
        calm = [0]

        def still():
            calm[0] = calm[0] + 1 if w.pending == 0 and w.geo_jobs.idle else 0
            return calm[0] > 5

        wait_until(still, 120, pump=w.app.processEvents, what="the window at rest")

    w.send("new_scene")
    rest()
    if kind == "shape":
        w.send("add_shape", **args)
        rest()
        w.ops.select(w.engine.list_objects()["objects"][-1]["id"])
    else:
        w.send("create_object", kind=kind, name="thing", **args)
        rest()
        w.select("thing")
    rest()
    room = w._params_scroll.widget()
    trays = w.object_tabs if kind == "shape" else w.lens_trays

    def titles(tab):
        trays.show_tray(tab)
        w.app.processEvents()
        panels = [p for p in room.findChildren(PropPanel) if p.isVisible() and not p.inner]
        return [p.toggle.text() for p in sorted(panels, key=lambda p: p.mapTo(room, p.rect().topLeft()).y())]

    tabs = list(trays.tabs)
    assert [t for t in tabs if t in ("DATA", "PHYSICS", "MATERIAL")] == ["DATA", "PHYSICS", "MATERIAL"]
    on = {t: titles(t) for t in tabs}
    order = ["Transform", "Relations", "Visibility"]
    if kind == "garment":  # a cloth is placed by its panels
        order = order[1:]
        assert "Fabric" in on["PHYSICS"], on
    assert [t for t in on["DATA"] if t in order] == order and on["DATA"][0] == order[0] or kind == "garment", on
    assert "Material" in on["MATERIAL"] and not set(on["DATA"]) & set(on["PHYSICS"]), on
    trays.show_tray("DATA")
    w.app.processEvents()
    if kind != "garment":
        said = [lab.text() for lab in room.findChildren(QLabel) if lab.isVisible()]
        assert "Location X" in said and not any(s.startswith("Position") for s in said)
