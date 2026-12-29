# SPDX-License-Identifier: GPL-3.0-or-later
"""The Terrain bench (bible v3 section 7, plan B7): Terrain verb in WORLD, big shot (>= 60 % of the height), the
map as a lit inset card top right with PLAN / SIDE / HEIGHT / FLOW (HEIGHT and FLOW off, saying why, until a
terrain exists), and one bottom frame right of the rail with the Graph and the Lens + Build panel. With a terrain
the card draws it (PLAN lit materials, SIDE silhouette, HEIGHT, FLOW) and Build bakes a tile into a field."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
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
    yield w
    w.close()
    T.use_theme("classic")


def _settle(app):
    for _ in range(8):
        app.processEvents()


def test_terrain_bench_big_shot_map_card_and_bottom_frame(app, win):
    from orrunfx.app.stage.window import VERBS

    assert next(v for v in VERBS if v.name == "Terrain").group == "Terrain"
    win._stage_verb("Terrain")
    _settle(app)
    st, card = win.stage, win.map_card
    assert st.bench.edge == "bottom" and st.bench.map_card
    shot = st.shot_rect()
    assert shot.height() >= 0.60 * st.host.height()
    lay = st.pin_lay()
    assert lay is not None and lay.frame.left() == st.low_x()  # flush with the bottom arm it grows out of
    assert set(st.pinned_names()) == {"Graph", "Spreadsheet"}  # Build is a page of the sidebar
    assert card.isVisible() and shot.contains(card.geometry())
    assert card.geometry().right() == st.right_x() and card.y() == st.top_y()  # top right of the shot
    assert card.width() >= 232 and card.height() >= 168
    modes = card.mode_buttons
    assert [b.text() for b in modes.values()] == ["PLAN", "SIDE", "HEIGHT", "FLOW"]
    assert modes["plan"].isChecked() and modes["side"].isEnabled()
    for k in ("height", "flow"):
        assert not modes[k].isEnabled() and "terrain" in modes[k].toolTip().lower()
    card.set_mode("side")
    assert card.canvas.cam.view == "side" and modes["side"].isChecked()
    card.set_mode("height")  # off: nothing changes
    assert card.mode == "side"


def test_map_card_goes_with_the_bench(app, win):
    win._stage_verb("Terrain")
    _settle(app)
    assert win.map_card.isVisible()
    win._stage_verb("Model")
    _settle(app)
    assert not win.map_card.isVisible()
    win._stage_verb("Terrain")
    _settle(app)
    win.resize(1366, 768)  # too narrow to pin: the card stays, inside the shot
    _settle(app)
    assert win.map_card.isVisible() and win.stage.shot_rect().contains(win.map_card.geometry())


def _small(win, app, name="hills"):
    """A landform small enough for a test, picked by its picture as a person does."""
    from orrunfx.app.widgets import choice_name
    from orrunfx.terrain import presets as TP

    kept = TP.PRESETS[name]
    TP.PRESETS[name] = {**kept, "world": {**kept["world"], "size": 97, "cell": 60.0}}
    try:
        g = next(g for group, g in win.terrain_panel.galleries.items() if name in TP.GROUPS[group])
        at = next(g.item(i) for i in range(g.count()) if g.item(i).text() == choice_name(kept["label"]))
        g.itemClicked.emit(at)
        wait_until(lambda: not win.busy and win.terrain_watch.terrain is not None, 60, pump=app.processEvents)
        win._graph_edit("set_node_param", name="terrain_build", param="cell", value=60.0)  # and built coarsely: software drawing is slow
    finally:
        TP.PRESETS[name] = kept


def _rest(win, app):
    wait_until(lambda: not win.busy and not win.pending and win.geo_jobs.idle and not win.terrain_watch.busy(), 120, pump=app.processEvents)
    _settle(app)


def test_the_land_is_shaped_with_the_mouse_and_every_stroke_undoes(app, win):
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest

    win.set_shading("solid")
    win._stage_verb("Terrain")
    _settle(app)
    _small(win, app)
    _rest(win, app)
    panel, v = win.terrain_panel, win.viewport
    kinds = lambda: [n["type"] for n in win.engine.scene.graph["nodes"].values()]  # noqa: E731
    mid = v.mapFrom(win.stage.host, win.stage.shot_rect().center())
    way = [mid + QPoint(-90, -30), mid + QPoint(0, -10), mid + QPoint(90, -30)]
    assert all(win.land_mode.ground(q) is not None for q in way)
    for hand, made in (("raise", "terrain_sculpt"), ("river", "terrain_river"), ("snow", "terrain_cover")):
        had, key = kinds(), win.terrain_watch.terrain.key()
        panel.hand_btns[hand].click()
        _settle(app)
        assert panel.hand_btns[hand].isChecked() and panel.brush_box.isVisible(), hand
        if hand == "river":  # a line: point after point, Enter ends it
            for q in way:
                QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, q)
            QTest.keyClick(v, Qt.Key_Return)
        else:
            QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, way[0])
            for q in way[1:]:
                QApplication.sendEvent(v, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(v.mapToGlobal(q)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
            QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, way[-1])
        wait_until(lambda key=key: not win.busy and win.terrain_watch.terrain.key() != key, 20, pump=app.processEvents, what=hand)
        assert any(k == made or k == "terrain_snow" for k in kinds()[len(had):]), (hand, kinds())
        win.act_undo.trigger()
        wait_until(lambda key=key: not win.busy and win.terrain_watch.terrain.key() == key, 60, pump=app.processEvents)
        assert sorted(kinds()) == sorted(had), hand
    panel.edit("terrain_draw", tool="river", points=[[1e5, 0.0], [1e5, 90.0]], size=30.0)  # refused, and says why
    wait_until(lambda: "beside the land" in win.notice_label.text(), 20, pump=app.processEvents)


def test_a_landform_with_a_sea_shows_too(app, win):
    """It has something to simulate, and its first look is not left to a rebuild that fails."""
    win._stage_verb("Terrain")
    _settle(app)
    _small(win, app, "sea_cliffs")
    _rest(win, app)
    assert win.viewport.overlay_field is not None and win.viewport.shows_land()


def test_each_tool_keeps_its_own_numbers(app, win):
    from orrunfx.app.land_draw import LAND

    win._stage_verb("Terrain")
    _settle(app)
    _small(win, app)
    pen = win.land_pen
    pen.target, others = "somewhere else", (3.0, 0.4, 0.2)
    pen.size, pen.strength, pen.soft = others
    pen.take("raise")
    pen.size = 333.0
    pen.take("river")
    assert pen.target == LAND and pen.size != 333.0
    pen.take("raise")
    assert pen.size == 333.0
    pen.set_target("somewhere else")
    assert (pen.size, pen.strength, pen.soft) == others


def test_the_first_look_fills_the_shot_beside_the_map_card(app, win):
    import itertools

    import numpy as np

    win._stage_verb("Terrain")
    _settle(app)
    v = win.viewport
    v.glide_ms = 60  # Smooth View on, as in the app: the fit after it was lost, and the view stayed under the land (judges, 2026-12-28)
    win.engine.terrain_start("dune_sea")
    win._frame_when_seen = win.engine.scene.graph["display"]
    win._refresh_scene()
    wait_until(lambda: win._frame_when_seen is None, 60, pump=app.processEvents)
    wait_until(lambda: v._glide_anim is None, 60, pump=app.processEvents)
    xy, _ = v.camera.project(np.array(list(itertools.product(*np.stack(v.scene_bounds(), 1)))), v.width(), v.view_height())
    card = v.mapFromGlobal(win.map_card.mapToGlobal(win.map_card.rect().topLeft())).x()
    assert xy[:, 0].min() > 0 and xy[:, 0].max() <= card + 2 and np.ptp(xy[:, 0]) > 0.6 * card


def test_a_new_land_is_selected_and_its_page_stays_open(app, win):
    win.add_terrain("dune_sea")
    wait_until(lambda: win.selected_node == "terrain_build", 60, pump=app.processEvents)
    _settle(app)
    assert win.stage.selection_text == "Terrain" and win.selected_node == "terrain_build"
    assert win.terrain_panel.isVisibleTo(win)


def test_settings_show_the_land_and_change_it(app, win):
    win._stage_verb("Terrain")
    _settle(app)
    _small(win, app)
    _rest(win, app)
    assert win.viewport.shows_land()  # no floor or grid at height zero over the land's low parts
    panel = win.terrain_panel
    panel.refresh()
    (node, _), row = next((k, w) for k, w in panel.rows.items() if k[1] == "uplift")
    was = win.engine.scene.graph["nodes"][node]["params"].get("uplift")
    row.slider.setValue(row.slider.maximum())
    wait_until(lambda: not win.busy and win.engine.scene.graph["nodes"][node]["params"]["uplift"] != was, 30, pump=app.processEvents)
    assert win.engine.scene.graph["nodes"][node]["params"]["uplift"] == pytest.approx(row.hi)
    next(a for a in panel.add_menu.actions() if a.text().startswith("Sea")).trigger()
    wait_until(lambda: any(n["type"] == "terrain_sea" for n in win.engine.scene.graph["nodes"].values()), 30, pump=app.processEvents)
    panel.refresh()
    assert any(k[1] == "level" for k in panel.rows)


def test_cancel_stops_the_work_and_the_next_change_starts_it_again(app, win):
    win._stage_verb("Terrain")
    _settle(app)
    win.geo_jobs.sync = False  # worked out beside the window, as in the app
    failed = []
    win.worker.failed.connect(failed.append)
    panel = win.terrain_panel
    g = panel.galleries["Mountains"]
    g.itemClicked.emit(g.item(0))  # at full size
    wait_until(lambda: panel.cancel_btn.isVisible() and win.terrain_watch.terrain is not None, 60, pump=app.processEvents)
    panel.cancel_btn.click()
    wait_until(lambda: win.geo_jobs.idle and not panel.cancel_btn.isVisible(), 60, pump=app.processEvents)
    node = panel._chain()[0][0]
    panel.set_param(node, "seed", 5)
    wait_until(lambda: panel.cancel_btn.isVisible(), 60, pump=app.processEvents)
    panel.cancel_btn.click()
    wait_until(lambda: win.geo_jobs.idle, 60, pump=app.processEvents)
    win._refresh_scene()  # drawing the shot again doesn't start it again
    wait_until(lambda: win.geo_jobs.idle, 20, pump=app.processEvents)
    assert not panel.cancel_btn.isVisible() and not win.terrain_watch.busy()
    assert not [m for m in failed if "scene is empty" not in m]  # (an empty scene has nothing to simulate)


def test_picking_another_land_stops_the_work_on_the_one_before(app, win, monkeypatch):
    import threading
    import time

    from orrunfx.core import progress
    from orrunfx.core.commands import CommandError

    win._stage_verb("Terrain")
    _settle(app)
    win.geo_jobs.sync = False
    panel = win.terrain_panel
    g = panel.galleries["Mountains"]
    at_work, over = threading.Event(), threading.Event()
    status = win.engine.node_status

    def endless(*args, **kw):  # land that is never done, however fast the PC is and whatever it still knows from before
        while threading.current_thread().name == "orrunfx-geo" and not over.is_set():
            at_work.set()
            progress.check()
            time.sleep(0.01)
        return status(*args, **kw)

    monkeypatch.setattr(win.engine, "node_status", endless)
    node = win.engine.scene.graph.get("display")
    g.itemClicked.emit(g.item(0))
    wait_until(lambda: win.engine.scene.graph.get("display") != node and at_work.is_set(), 60, pump=app.processEvents)
    let = threading.Event()

    def held_up(**_args):
        let.wait(60)
        raise CommandError("that land can't be had")

    monkeypatch.setattr(win.engine, "terrain_start", held_up)
    g.itemClicked.emit(g.item(3))
    wait_until(lambda: win.geo_jobs.idle and not win.terrain_watch.busy(), 60, pump=app.processEvents)  # the new one has the PC to itself
    at_work.clear()
    let.set()
    wait_until(at_work.is_set, 60, pump=app.processEvents)  # there is no other land after all: this one goes on
    over.set()
    panel.cancel_btn.click()
    wait_until(lambda: win.geo_jobs.idle, 60, pump=app.processEvents)


def test_a_new_copy_of_the_same_scene_does_not_keep_the_map_waiting(app, win):
    win._stage_verb("Terrain")
    _settle(app)
    win.geo_jobs.sync = False
    win.engine.create_node("terrain_preset", "land", {"preset": "hills"})
    win.engine.terrain_build(size=512.0, cell=8.0)
    win._refresh_scene()
    win._refresh_flags()
    wait_until(lambda: win.geo_jobs.idle and win._land_done_of is not None, 60, pump=app.processEvents)
    before = win.engine.scene.graph
    win.engine.scene.graph = dict(before)  # as delete_object does for a cloth
    assert not win._map_waits(True) and not win._map_waits(False)


def test_cancel_just_after_the_land_is_laid_leaves_its_quick_look(app, win, monkeypatch):
    import threading

    win._stage_verb("Terrain")
    _settle(app)
    win.geo_jobs.sync = False
    panel, start, laid, let = win.terrain_panel, win.engine.terrain_start, threading.Event(), threading.Event()

    def late(**args):
        out = start(**args)
        laid.set()
        let.wait(60)
        return out

    monkeypatch.setattr(win.engine, "terrain_start", late)
    panel.galleries["Mountains"].itemClicked.emit(panel.galleries["Mountains"].item(0))
    wait_until(laid.is_set, 60, pump=app.processEvents)
    win._on_progress("terrain_start", 1, 2, "")  # (land it still knows from before comes without a word)
    panel.cancel_btn.click()
    let.set()
    wait_until(lambda: not win._new_lands and win.geo_jobs.idle, 60, pump=app.processEvents)
    assert win._land_held is win.engine.scene.graph and not panel.cancel_btn.isVisible() and not win.terrain_watch.busy()
    assert win.viewport.overlay_field.node == win.engine.scene.graph["display"]


def test_with_a_terrain_the_card_draws_it_and_build_bakes_a_tile(app, win):
    from orrunfx.core.terrain_commands import BUILD_NODE

    win._stage_verb("Terrain")
    _settle(app)
    card, panel = win.map_card, win.terrain_panel
    assert not panel.build_btn.isEnabled() and "no terrain" in panel.status.text().lower() and panel.start_box.isVisible()
    _small(win, app)
    wait_until(lambda: not win.busy and win.terrain_watch.terrain is not None, 30, pump=app.processEvents)
    wait_until(lambda: win.terrain_watch.current() is not None, 60, pump=app.processEvents)  # made off the UI thread
    _settle(app)
    card.refresh()
    modes = card.mode_buttons
    assert modes["height"].isEnabled() and modes["flow"].isEnabled()
    for mode, drawn in (("plan", "plan"), ("height", "height"), ("flow", "flow"), ("side", "side")):
        card.set_mode(mode)
        card.canvas.repaint()
        app.processEvents()
        assert card.canvas.last_stats.get("terrain") == drawn, mode
    panel.refresh()
    assert panel.build_btn.isEnabled() and "m high" in panel.status.text() and not panel.start_box.isVisible()
    panel.tile_box.setCurrentIndex(panel.tile_box.findData(128.0))
    panel.detail_box.setCurrentIndex(panel.detail_box.findData(8.0))
    panel.fine_box.setCurrentIndex(panel.fine_box.findData(0.1))
    panel.follow_box.setChecked(True)
    panel.build_btn.click()
    wait_until(lambda: not win.busy and BUILD_NODE in win.engine.scene.graph["nodes"], 60, pump=app.processEvents)
    g = win.engine.scene.graph
    assert g.get("display") == BUILD_NODE and g["nodes"][BUILD_NODE]["params"]["size"] == 128.0
    assert g["nodes"][BUILD_NODE]["params"]["near"] == 0.1 and "terrain_follow_camera" in g["nodes"]


def test_a_place_on_its_way_says_how_far_it_is_and_can_be_cancelled(app, win, monkeypatch):
    import time

    from orrunfx.core import progress
    from orrunfx.terrain import places

    def slow(lat, lon, wide=8000.0, opener=None):
        for k in range(3000):
            progress.report(k, 3000, "Reading the survey")
            progress.check()
            time.sleep(0.01)
        raise AssertionError("nobody stopped it")

    monkeypatch.setattr(places, "fetch", slow)
    win._stage_verb("Terrain")
    _settle(app)
    panel, before = win.terrain_panel, win.engine.scene.to_dict()["graph"]
    panel.place_box.setEditText("44.60, -110.50")
    panel.place_btn.click()
    wait_until(lambda: panel.cancel_btn.isVisibleTo(panel) and panel.bar.value() > 3, 30, pump=app.processEvents)
    assert "survey" in panel.bar.toolTip()
    panel.cancel_btn.click()
    wait_until(lambda: not win.busy and not panel.cancel_btn.isVisibleTo(panel), 20, pump=app.processEvents)
    assert win.engine.scene.to_dict()["graph"] == before


def test_landform_pictures_stand_side_by_side(win, app):
    """The picker uses the panel's whole width, and in the app's own look each cell holds the picture with its name."""
    g = win.terrain_panel.galleries["Mountains"]
    win.terrain_panel.setParent(None)
    win.terrain_panel.setStyleSheet(app.styleSheet() or win.styleSheet())
    win.terrain_panel.show()
    for wide, least in ((280, 2), (310, 2), (500, 3)):
        win.terrain_panel.resize(wide, 700)
        _settle(app)
        tops = [g.visualItemRect(g.item(i)).top() for i in range(g.count())]
        assert tops.count(tops[0]) >= least
        room, cell = g.visualItemRect(g.item(0)), g.gridSize()
        assert g.iconSize().width() <= room.width() <= cell.width()
        assert g.iconSize().height() + g.fontMetrics().height() <= room.height() <= cell.height()
    win.terrain_panel.close()
