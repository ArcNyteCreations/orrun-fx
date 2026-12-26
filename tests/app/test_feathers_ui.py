# SPDX-License-Identifier: GPL-3.0-or-later
"""Feathers from the Add menu, and painting where they grow with the Groom tool (docs/FEATHERS.md)."""

import json

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.names import FEATHERS
from orrunfx_testing import wait_until


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    yield app, w
    w.close()
    T.use_theme("classic")


def test_feathers_from_the_menu_and_painted(window, monkeypatch):
    app, w = window

    def settle():
        wait_until(lambda: not w.pending, 120, pump=app.processEvents)

    def nodes(kind):
        return [k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == kind]

    def pick(key):
        next(a for a in w.add_feather_menu.actions() if a.text() == FEATHERS[key]).trigger()
        settle()

    send = w.send  # a thin coat: this is about the menu and the brush (tests/hair has the full coats)
    monkeypatch.setattr(w, "send", lambda cmd, **k: send(cmd, **({"count": 60, **k} if cmd == "add_feathers" else k)))
    w.send("add_shape", type="sphere_mesh", name="Ball", params={"radius": 1.0, "rows": 8, "columns": 12})
    settle()
    pick("cover")
    paint = nodes("feather_paint")[0]
    assert w.groom_target() == paint
    w._on_groom_brush(0.05, -0.5)  # a hair brush's negative strength means nothing here
    w._on_groom([[1.0, 0.0, 0.0], [1.0, 0.1, 0.0]])
    w._on_groom([[1.0, 0.0, 0.2], [1.0, 0.1, 0.2]], invert=True)
    w._on_groom([[1.0, 0.0, 0.4], [1.0, 0.1, 0.4]], smooth=True)
    settle()
    got = json.loads(w.engine.scene.graph["nodes"][paint]["params"]["strokes"])
    assert [s["brush"] for s in got] == ["contour", "none", "contour"] and {s["strength"] for s in got} == {0.5}
    w.set_groom_brush("comb")  # a hair brush goes into strokes of its own, never into the feathers' types
    settle()
    assert len(nodes("groom_strokes")) == 1 and w.engine.scene.graph["nodes"][paint]["params"]["brush"] == "contour"
    pick("wing")
    pick("other_wing")
    assert len(nodes("main_feathers")) == 2
    assert [o["name"] for o in w.engine.list_objects()["objects"]] == ["Ball", "Wing", "Wing.001"]
