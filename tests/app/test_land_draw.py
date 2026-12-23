# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawing on the land (docs/PLANTS.md): no map until one is added in the settings; the map card and the shot share one pen;
lines, strokes, spots, moved points and erasing each make one undo step."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app):
    from PySide6.QtCore import QSettings

    from orrunfx.app import theme as T
    from orrunfx.app.main_window import MainWindow

    QSettings().remove("stage/bench/Terrain")
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1920, 1080)
    wait_until(lambda: not w.busy, 30, pump=app.processEvents)
    w._stage_verb("Terrain")
    w._graph_edit("create_node", type="terrain_macro", name="land", params={"size": 64, "steps": 10})
    wait_until(lambda: not w.busy and w.terrain_watch.current() is not None, 60, pump=app.processEvents)
    w.map_card.refresh(force=True)
    yield w
    w.close()
    T.use_theme("classic")


def done(app, win):
    wait_until(lambda: not win.busy, 30, pump=app.processEvents)
    for _ in range(4):
        app.processEvents()


def marks(win, i=0):
    return win.engine.own_maps()["maps"][i]["marks"]


def drag(app, w, points):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, points[0])
    for q in points[1:]:
        QApplication.sendEvent(w, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(w.mapToGlobal(q)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, points[-1])
    app.processEvents()


def test_a_map_is_added_in_the_settings_and_drawn_on_the_card(app, win):
    panel, card = win.terrain_panel.maps, win.map_card
    assert win.engine.own_maps()["maps"] == []
    assert not card.land_bar.isVisible()
    panel.add("Old roads")
    done(app, win)
    assert [m["name"] for m in win.engine.own_maps()["maps"]] == ["Old roads"]
    node = win.engine.own_maps()["maps"][0]["node"]
    win.land_pen.set_target(node)
    app.processEvents()
    assert card.land_bar.isVisible()
    c, m = card.canvas, card.canvas.rect().center()
    win.land_pen.set_tool("brush")
    win.land_pen.set_numbers(300.0, 1.0, 0.5)
    drag(app, c, [m - QPoint(30, 0), m, m + QPoint(30, 5)])
    done(app, win)
    assert [k["kind"] for k in marks(win)] == ["brush"]
    win.land_pen.set_tool("line")
    for q in (m - QPoint(40, 30), m, m + QPoint(40, 30)):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
        QTest.qWait(5)
    win.land_pen.end_line()
    done(app, win)
    assert len(marks(win)[1]["points"]) == 3
    # move its middle point, then make that point alone wider
    win.land_pen.set_tool("move")
    was = marks(win)[1]["points"][1]
    drag(app, c, [m, m + QPoint(10, -10), m + QPoint(20, -20)])
    done(app, win)
    now = marks(win)[1]["points"][1]
    assert now[0] > was[0] and now[1] > was[1]
    card.land_bar.boxes["size"].setValue(777.0)
    done(app, win)
    assert marks(win)[1]["points"][1][2] == 777.0 and len(marks(win)[1]["points"][0]) == 2
    c.repaint()
    win.land_look.wait()
    c.repaint()
    assert win.land_look.picture is not None and win.land_look.picture[0].max() > 0.9, win.land_look.error
    assert c.tool.points == 3


def test_the_same_pen_draws_in_the_shot(app, win):
    n = len(marks(win))
    assert win.edit_mode.set_mode("land")
    app.processEvents()
    vp = win.viewport
    win.land_look.ask(win.land_pen.target, 0.0)
    win.land_look.wait()
    win.land_look.ask(win.land_pen.target, 0.0)
    win.land_look.wait()
    x0, y0, x1, y1 = win.terrain_watch.terrain.extent()
    z = float(win.land_look.height((x0 + x1) / 2, (y0 + y1) / 2))
    vp.camera.target = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z])
    vp.camera.distance = (x1 - x0) * 0.8
    vp.camera.pitch = 50.0 if abs(vp.camera.pitch) > 3.2 else 0.9
    at = win.land_look.hit(*vp._ray(vp.rect().center().toPointF()))
    assert at is not None and abs(at[2] - float(win.land_look.height(at[0], at[1]))) < 1.0
    QTest.keyClick(vp, Qt.Key_O)
    assert win.land_pen.tool == "spot"
    c = vp.rect().center()
    drag(app, vp, [c, c + QPoint(20, 0), c + QPoint(60, 0)])
    done(app, win)
    m = marks(win)
    assert len(m) == n + 1 and m[-1]["kind"] == "spot" and m[-1]["size"] > 1.0
    vp.repaint()
    QTest.keyClick(vp, Qt.Key_V)
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, c)
    QTest.keyClick(vp, Qt.Key_X)
    done(app, win)
    assert len(marks(win)) == n
    win._graph_edit("undo")
    done(app, win)
    assert len(marks(win)) == n + 1
    assert win.edit_mode.set_mode("object")


def test_terrain_masks_and_splines_can_be_drawn_too(app, win):
    win._graph_edit("create_node", type="terrain_spline", name="river", params={})
    win._graph_edit("create_node", type="terrain_mask", name="soft_rock", params={"source": "paint"})
    done(app, win)
    pen, c, m = win.land_pen, win.map_card.canvas, win.map_card.canvas.rect().center()
    pen.set_target("river")
    assert pen.tools() == ("line", "move")
    pen.set_tool("line")
    for q in (m - QPoint(30, 0), m + QPoint(30, 10)):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
    pen.end_line()
    done(app, win)
    assert win.engine.scene.graph["nodes"]["river"]["params"]["points"].count(";") == 1
    pen.set_target("soft_rock")
    pen.set_tool("brush")
    drag(app, c, [m, m + QPoint(20, 0)])
    done(app, win)
    assert win.engine.scene.graph["nodes"]["soft_rock"]["params"]["strokes"]
    pen.set_target(None)
    n = len(win.engine.own_maps()["maps"])
    drag(app, c, [m, m + QPoint(20, 0)])  # nothing picked to draw on: the map pans
    done(app, win)
    assert len(win.engine.own_maps()["maps"]) == n


def test_every_setting_of_a_plant_is_in_the_lens(app, win):
    from orrunfx.core.plant_nodes import SETTINGS

    win._graph_edit("create_node", type="plant", name="tree", params={"species": "oak"})
    done(app, win)
    win.pick_node("tree")
    done(app, win)
    pp = win.plant_panel
    assert pp.node == "tree"
    pp.parts["wood"].toggle.setChecked(True)
    assert {k for k in SETTINGS if k.startswith("wood.")} <= set(pp.rows)
    pp.rows["leaf.outline"].put("heart")
    done(app, win)
    pp = win.plant_panel
    assert win.engine.scene.graph["nodes"]["tree"]["params"]["settings"] == '{"leaf.outline": "heart"}'
    assert pp.now == {"leaf.outline": "heart"} and pp.parts["wood"].is_open  # made again, still open
    pp.rows["leaf.outline"].back.click()
    done(app, win)
    assert win.engine.scene.graph["nodes"]["tree"]["params"]["settings"] == ""
    win.plant_panel.find_edit.setText("gnarl")
    assert "branching.gnarl" in win.plant_panel.rows
    win.plant_panel.find_edit.setText("")
