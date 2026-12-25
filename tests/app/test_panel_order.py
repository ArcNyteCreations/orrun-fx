# SPDX-License-Identifier: GPL-3.0-or-later
"""Every kind of object has its settings in one order: where it is, what it looks like, then its own (judges, 2026-12-24).
A shape's size is part of where it is: it comes right under Transform (round 3, docs/plans/six-fixes.md)."""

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
def test_place_then_look_then_the_rest(w, kind, args):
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
    panels = [p for p in room.findChildren(PropPanel) if p.isVisible()]
    titles = [p.toggle.text().capitalize() for p in sorted(panels, key=lambda p: p.mapTo(room, p.rect().topLeft()).y())]
    if kind == "garment":  # a cloth is placed by its panels
        assert titles[:2] == ["Material", "Fabric"], titles
    else:
        first = ["Transform", "Sphere", "Material"] if kind == "shape" else ["Transform", "Material"]
        assert titles[: len(first)] == first, titles
        said = [lab.text() for lab in room.findChildren(QLabel) if lab.isVisible()]
        assert "Location X" in said and not any(s.startswith("Position") for s in said)
