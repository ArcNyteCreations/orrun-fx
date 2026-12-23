# SPDX-License-Identifier: GPL-3.0-or-later
"""The Terrain bench (bible v3 section 7, plan B7): Terrain verb in WORLD, big shot (>= 60 % of the height), the
map as a lit inset card top right with PLAN / SIDE / HEIGHT / FLOW (HEIGHT and FLOW off, saying why, until a
terrain exists), and one bottom frame right of the rail with the Graph and the Lens + Build panel. With a terrain
the card draws it (PLAN lit materials, SIDE silhouette, HEIGHT, FLOW) and Build bakes a tile into a field."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QRect  # noqa: E402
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

    assert next(v for v in VERBS if v.name == "Terrain").group == "WORLD"
    win._stage_verb("Terrain")
    _settle(app)
    st, card = win.stage, win.map_card
    assert st.bench.edge == "bottom" and st.bench.map_card
    shot = st.shot_rect()
    assert shot.height() >= 0.60 * st.host.height()
    lay = st.pin_lay()
    assert lay is not None and lay.frame.left() > st.rail_right()  # the frame starts right of the rail
    assert set(st.pinned_names()) >= {"Graph", "Lens", "Build"}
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
    # the edit box keeps clear of the card
    assert any(QRect(r).intersects(card.geometry()) for r in win._floating_parts())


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


def test_with_a_terrain_the_card_draws_it_and_build_bakes_a_tile(app, win):
    from orrunfx.core.terrain_commands import BUILD_NODE

    win._stage_verb("Terrain")
    _settle(app)
    card, panel = win.map_card, win.terrain_panel
    assert not panel.build_btn.isEnabled() and "no terrain" in panel.status.text().lower()
    panel.preset_box.setCurrentIndex(panel.preset_box.findData("hills"))
    panel.preset_btn.click()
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
    assert panel.build_btn.isEnabled() and "height" in panel.status.text()
    panel.tile_box.setCurrentIndex(panel.tile_box.findData(128.0))
    panel.detail_box.setCurrentIndex(panel.detail_box.findData(8.0))
    panel.fine_box.setCurrentIndex(panel.fine_box.findData(0.1))
    panel.follow_box.setChecked(True)
    panel.build_btn.click()
    wait_until(lambda: not win.busy and BUILD_NODE in win.engine.scene.graph["nodes"], 60, pump=app.processEvents)
    g = win.engine.scene.graph
    assert g.get("display") == BUILD_NODE and g["nodes"][BUILD_NODE]["params"]["size"] == 128.0
    assert g["nodes"][BUILD_NODE]["params"]["near"] == 0.1 and "terrain_follow_camera" in g["nodes"]
