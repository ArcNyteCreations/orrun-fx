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


def a_map(app, win):
    """The scene's first own map, picked to draw on; made here when no earlier test did (CI spreads tests over workers)."""
    if not win.engine.own_maps()["maps"]:
        win.terrain_panel.maps.add("Old roads")
        done(app, win)
    win.land_pen.set_target(win.engine.own_maps()["maps"][0]["node"])
    app.processEvents()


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
    n = len(win.engine.own_maps()["maps"])
    panel.add("Cart tracks")
    done(app, win)
    maps = win.engine.own_maps()["maps"]
    assert len(maps) == n + 1 and maps[-1]["name"].startswith("Cart tracks")
    node = maps[-1]["node"]
    win.land_pen.set_target(node)
    app.processEvents()
    assert card.land_bar.isVisible()
    c, m = card.canvas, card.canvas.rect().center()
    win.land_pen.set_tool("brush")
    win.land_pen.set_numbers(300.0, 1.0, 0.5)
    drag(app, c, [m - QPoint(30, 0), m, m + QPoint(30, 5)])
    done(app, win)
    assert [k["kind"] for k in marks(win, -1)] == ["brush"]
    win.land_pen.set_tool("line")
    for q in (m - QPoint(40, 30), m, m + QPoint(40, 30)):
        QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)
        QTest.qWait(5)
    win.land_pen.end_line()
    done(app, win)
    assert len(marks(win, -1)[1]["points"]) == 3
    # move its middle point, then make that point alone wider
    win.land_pen.set_tool("move")
    was = marks(win, -1)[1]["points"][1]
    drag(app, c, [m, m + QPoint(10, -10), m + QPoint(20, -20)])
    done(app, win)
    now = marks(win, -1)[1]["points"][1]
    assert now[0] > was[0] and now[1] > was[1]
    card.land_bar.boxes["size"].setValue(777.0)
    done(app, win)
    assert marks(win, -1)[1]["points"][1][2] == 777.0 and len(marks(win, -1)[1]["points"][0]) == 2
    c.repaint()
    win.land_look.wait()
    c.repaint()
    assert win.land_look.picture is not None and win.land_look.picture[0].max() > 0.9, win.land_look.error
    assert c.tool.points == 3


def test_the_same_pen_draws_in_the_shot(app, win):
    a_map(app, win)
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
    wait_until(lambda: win.plant_panel.now, 30, pump=app.processEvents)
    pp = win.plant_panel
    assert win.engine.scene.graph["nodes"]["tree"]["params"]["settings"] == '{"leaf.outline": "heart"}'
    assert pp.now == {"leaf.outline": "heart"} and pp.parts["wood"].is_open  # made again, still open
    pp.rows["leaf.outline"].back.click()
    done(app, win)
    assert win.engine.scene.graph["nodes"]["tree"]["params"]["settings"] == ""
    win.plant_panel.find_edit.setText("gnarl")
    assert "branching.gnarl" in win.plant_panel.rows
    win.plant_panel.find_edit.setText("")


def test_scattered_things_are_moved_painted_erased_and_pinned_by_hand(app, win):
    e, pen = win.engine, win.land_pen
    win.edit_mode.set_mode("object")
    for cmd, a in (("create_node", {"type": "box_mesh", "name": "crate"}), ("create_node", {"type": "scatter_things", "name": "crates", "params": {"density": 0.0005, "size": 300.0, "seed": 3}}),
                   ("connect", {"source": "land", "output": "terrain", "target": "crates", "input": "terrain"}), ("connect", {"source": "crate", "output": "geometry", "target": "crates", "input": "things"}),
                   ("set_node_flag", {"node": "crates", "flag": "display"})):  # fmt: skip
        win._graph_edit(cmd, **a)
    done(app, win)
    pen.set_target("crates")
    app.processEvents()
    assert pen.kind() == "things" and pen.tools() == ("move", "brush", "spot")
    wait_until(lambda: pen.things_of("crates") is not None, 30, pump=app.processEvents)
    P, ids, layers = pen.things_of("crates")
    assert len(P) == e.geometry("crates").count("point") and layers is None
    pen.set_tool("move")
    x, y = P[0, :2]
    assert pen.press(x + 0.1, y, 1.0) and pen.thing["id"] == ids[0]
    pen.drag(x + 5.1, y + 2.0)
    pen.release(x + 5.1, y + 2.0)
    done(app, win)

    def now():
        g = e.geometry("crates")
        return dict(zip(np.asarray(g.read("point", "id")).tolist(), np.asarray(g.P), strict=True))

    assert np.allclose(now()[ids[0]][:2], [x + 5, y + 2], atol=2e-3)
    pen.set_numbers(2.0, 1.0, 0.5)  # Size: the picked thing's
    pen.turn(15.0)
    done(app, win)
    import json

    held = json.loads(e.scene.graph["nodes"]["crates"]["params"]["by_hand"])["move"][str(ids[0])]
    assert held["scale"] == 2.0 and held["turn"] == 15.0
    pen.pin()
    done(app, win)
    assert ids[0] not in now() and pen.thing is None
    assert any(np.allclose(p[:2], [x + 5, y + 2], atol=5e-3) for i, p in now().items() if i < 0)
    pen.set_tool("spot")
    pen.press(37.0, 8.0, 1.0)
    pen.release(37.0, 8.0)
    done(app, win)
    assert any(np.allclose(p[:2], [37, 8]) for p in now().values())
    pen.set_tool("brush")
    pen.set_numbers(20.0, 5.0, 0.0)
    n = len(now())
    pen.press(-50.0, 0.0, 1.0)
    pen.drag(-10.0, 0.0)
    pen.release(-10.0, 0.0)
    done(app, win)
    assert len(now()) > n
    pen.erase = True
    pen.press(-50.0, 0.0, 1.0)
    pen.drag(-10.0, 0.0)
    pen.release(-10.0, 0.0)
    done(app, win)
    assert not any(-50 < p[0] < -10 and abs(p[1]) < 19 for p in now().values())
    pen.erase = False
    wait_until(lambda: len(pen.things_of("crates")[0]) == len(now()), 30, pump=app.processEvents)
    pen.set_tool("move")
    assert pen.press(37.0, 8.0, 1.0)
    pen.release(37.0, 8.0)
    pen.delete()
    done(app, win)
    assert not any(np.allclose(p[:2], [37, 8]) for p in now().values())
    pen.clear()
    done(app, win)
    assert now().keys() == set(ids.tolist())


def test_two_scatters_of_one_name_each_show_their_own(app, win):
    e = win.engine
    for k, x in (("a", 0.0), ("b", 100.0)):
        e.create_node("grid", f"floor_{k}", {"size": [20.0, 20.0, 0.0], "center": [x, 0.0, 3.0]})
        e.create_node("box_mesh", f"crate_{k}")
        e.create_node("scatter_things", k, {"density": 0.1})
        e.connect(f"floor_{k}", "geometry", k, "surface")
        e.connect(f"crate_{k}", "geometry", k, "things")
    for k, x in (("a", 0.0), ("b", 100.0)):
        P, _ids, _layers = win._things_of(k)
        assert len(P) == e.geometry(k).count("point") and np.abs(P[:, 0] - x).max() <= 10.0


def test_snow_is_laid_down_and_drawn_round_with_the_lasso(app, win):
    n = len(win.engine.own_maps()["maps"])
    win._graph_edit("terrain_lay", what="snow", settings={"type": "old"})
    done(app, win)
    win.land_pen.set_target(win.engine.own_maps()["maps"][-1]["node"])
    win.land_pen.set_tool("area")
    maps = win.engine.own_maps()["maps"]
    assert len(maps) == n + 1 and maps[-1]["name"].startswith("Snow")
    pen, c, m = win.land_pen, win.map_card.canvas, win.map_card.canvas.rect().center()
    assert pen.target == maps[-1]["node"] and pen.tool == "area"  # ready to draw
    drag(app, c, [m, m + QPoint(40, 0), m + QPoint(60, 25), m + QPoint(40, 50), m + QPoint(0, 50), m + QPoint(-10, 20)])
    done(app, win)
    got = marks(win, -1)
    assert [k["kind"] for k in got] == ["area"] and len(got[0]["rings"][0]) >= 5 and got[0]["soft"] == 0.0
    pen.set_tool("move")
    from orrunfx.app.land_draw import middle

    at = middle(got[0])
    assert pen.press(*at, 1.0)
    assert not win.map_card.land_bar.boxes["size"].isEnabled()
    pen.drag(at[0] + 5.0, at[1])
    pen.release(at[0] + 5.0, at[1])
    done(app, win)
    np.testing.assert_allclose(middle(marks(win, -1)[0]) - at, [5.0, 0.0], atol=2e-3)
    win.map_card.land_bar.boxes["soft"].setValue(3.0)  # metres, for an area
    done(app, win)
    assert marks(win, -1)[0]["soft"] == 3.0
    c.repaint()
    pen.delete()
    done(app, win)
    assert marks(win, -1) == []
