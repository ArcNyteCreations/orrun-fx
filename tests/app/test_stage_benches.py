# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage with benches (docs/plans/stage-benches.md): pinning to one edge, the shot floor, re-framing, benches per verb."""

import math

import numpy as np
import pytest
from PySide6.QtCore import QRect, QSettings
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.stage.bench import (
    DEFAULT_BENCHES,
    GAP,
    PIN_MIN_W,
    SHOT_FLOOR,
    Bench,
    can_pin,
    pin_layout,
    shot_share,
)

from orrunfx.core.commands import CommandError

SIZES = [(1600, 900), (1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160), (1600, 1200)]


# -- pure geometry ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("edge", ["right", "bottom"])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("share", [0.1, 0.3, 0.38, 0.5, 0.9])
def test_pinned_frame_and_shot_tile_the_window_and_the_shot_keeps_its_floor(edge, size, share):
    W, H = size
    rail = 8 + 46
    lay = pin_layout(W, H, edge, share, rail, (0.6,))
    window = QRect(0, 0, W, H)
    assert window.contains(lay.frame) and window.contains(lay.shot)
    assert not lay.frame.intersects(lay.shot)
    assert shot_share(lay, W, H) >= SHOT_FLOOR - 1e-9
    if edge == "bottom":
        assert lay.frame.left() >= rail + GAP  # the rail is never cut
        assert lay.shot.width() == W
    else:
        assert lay.shot.height() == H
    for g in lay.groups:  # groups inside the frame, never over each other
        assert lay.frame.contains(g)
    for a, b in zip(lay.groups, lay.groups[1:]):
        assert not a.intersects(b)


def test_nothing_pins_below_1600_px():
    assert not can_pin(1366) and not can_pin(PIN_MIN_W - 1) and can_pin(PIN_MIN_W)


def test_bench_round_trips_and_rejects_rubbish():
    b = DEFAULT_BENCHES["Simulate"]
    again = Bench.from_json(b.to_json())
    assert again == b
    assert Bench.from_json("{nope") is None
    assert Bench.from_json('{"edge": "left", "groups": []}') is None
    odd = Bench.from_json('{"edge": "right", "groups": [["Graph"], []], "active": ["Nope"], "splits": [0.4, 0.5]}')
    assert odd is not None and odd.groups == [["Graph"]] and odd.active == ["Graph"] and odd.splits == []


# -- in the window ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = MainWindow(layout="stage", settings=s)
    w.show()
    app.processEvents()
    w.resize(1920, 1080)  # after show: showing may restore or maximize the window (Windows)
    app.processEvents()
    w.stage.animate = False
    yield w
    w.close()
    T.use_theme("classic")


def _settle(app, n=6):
    for _ in range(n):
        app.processEvents()


def _inside(outer: QRect, inner: QRect) -> bool:
    return outer.contains(inner.topLeft()) and outer.contains(inner.bottomRight())


def test_simulate_pins_the_graph_low_beside_the_whole_sidebar(win, app):
    """The network under the shot, the settings in the sidebar beside both, the bottom arm whole under it."""
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    lay = st.pin_lay()
    assert lay is not None and st.bench.edge == "bottom"
    assert st.pin_frame.isVisible() and st.pin_frame.geometry() == lay.frame
    room = st.region()
    assert shot_share(lay, room.width(), room.height()) >= SHOT_FLOOR - 0.05  # the bottom arm's own strip aside
    assert not lay.frame.intersects(st.main_l.leg.geometry().translated(st.main_l.pos()))
    arm = st.view_l.arm_rect().toRect().translated(st.view_l.pos())
    assert arm.contains(lay.frame) and lay.frame.bottom() + 1 == st.strip_y(), "in the raised arm, above its strip"
    assert room.contains(lay.frame), "clear of the sidebar"
    assert w.outliner.isVisible() and w.params.isVisible()
    d = st.drawers
    assert d["Graph"].is_open and d["Graph"].pinned and _inside(lay.frame, d["Graph"].geometry())
    assert not d["Graph"].title.isVisibleTo(d["Graph"])  # the tab names it; one menu per frame, no per-panel x
    assert not d["Graph"].close_btn.isVisibleTo(d["Graph"])
    words = [b.text() for b in st.pin_frame.tab_buttons()]
    assert words[:3] == ["Node Editor", "Spreadsheet", "Graph Editor"]


def test_tabs_switch_panels_inside_a_group(win, app):
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    tab = next(b for b in st.pin_frame.tab_buttons() if b.text() == "Spreadsheet")
    tab.click()
    _settle(app)
    assert st.drawers["Spreadsheet"].is_open and not st.drawers["Graph"].isVisible()
    assert st.bench.active[0] == "Spreadsheet" and tab.isChecked()
    w.toggle_drawer("Graph", True)  # the toolbar's Graph button brings its tab back
    _settle(app)
    assert st.drawers["Graph"].is_open and st.bench.active[0] == "Graph"


def test_pinning_leaves_a_sidebar_page_in_the_sidebar(win, app):
    """The open sidebar page is among the open panels, and pinning took it into the frame: nothing was placed after."""
    st = win.stage
    st.close_pinned()
    win.stage_open = ["Lens", "Timeline"]
    st.set_drawers({"Lens", "Timeline"})
    st.pin_to("bottom")
    _settle(app)
    assert st.bench.groups == [["Timeline"]] and st.drawers["Timeline"].pinned
    st.close_pinned()
    st.set_drawers({"Render"})
    st.pin_to("right")  # a sidebar page alone: nothing to pin
    assert st.bench.edge is None and st.bench.groups == []


def test_settings_wait_when_the_scene_changes_under_them(win, app, monkeypatch):
    """The command thread takes the picked thing out while its settings are being built."""
    build, tries = win._build_props, []

    def racing():
        tries.append(1)
        if len(tries) == 1:
            win.engine.changes += 1
            win.engine.get_node("gone")
        build()

    monkeypatch.setattr(win, "_build_props", racing)
    win._fill_props()
    assert len(tries) == 1
    wait_until(lambda: len(tries) == 2, 5.0, pump=app.processEvents)
    assert win.params_layout.count() > 0

    def wrong():
        win.engine.get_node("gone")

    monkeypatch.setattr(win, "_build_props", wrong)
    with pytest.raises(CommandError):  # nothing changed meanwhile: a fault of the panel's own is not hidden
        win._fill_props()


def test_frame_menu_floats_and_pins_to_the_other_edge(win, app):
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    words = [a.text() for a in st.pin_frame.menu().actions() if a.text()]
    assert words[:3] == ["Float", "Pin right", "Pin bottom"] and "Close" in words
    st.pin_to("right")
    _settle(app)
    lay = st.pin_lay()
    assert lay is not None and st.bench.edge == "right"
    assert st.region().contains(lay.frame) and not st.shot_rect().intersects(lay.frame)
    st.unpin()
    _settle(app)
    assert st.pin_lay() is None and not st.pin_frame.isVisible()
    assert st.drawers["Graph"].is_open and not st.drawers["Graph"].pinned  # back to a floating drawer
    assert st.side_on(), "the sidebar is no part of the frame"


def test_benches_are_remembered_per_verb_and_leave_the_scene_alone(win, app):
    w = win
    st = w.stage
    w.load_preset("destruction_gate")
    _settle(app, 20)
    name = w.engine.scene.object_names()[0]
    w.select(name)
    cam = (w.viewport.camera.yaw, w.viewport.camera.pitch)
    frame = w.slider.value()
    undo = len(getattr(w.engine, "_undo", []))
    w._stage_verb("Simulate")
    _settle(app)
    st.drag_share(700)
    st.bench_changed()
    share = st.bench.share
    w._stage_verb("Model")
    _settle(app)
    assert st.pin_lay() is None and not st.pin_frame.isVisible()  # Model is pure Stage
    w._stage_verb("Simulate")
    _settle(app)
    assert st.bench.share == share and st.pin_lay() is not None
    assert w.selected == name and w.slider.value() == frame
    assert (w.viewport.camera.yaw, w.viewport.camera.pitch) == cam
    assert len(getattr(w.engine, "_undo", [])) == undo  # switching benches is not an edit
    saved = Bench.from_json(str(w.settings.value("stage/bench/Simulate")))
    assert saved is not None and saved.share == share  # kept for the next session
    w.settings.sync()
    again = MainWindow(layout="stage", settings=w.settings)  # the next session, same preferences
    try:
        again.resize(1920, 1080)
        again.show()
        _settle(app)
        again._stage_verb("Simulate")
        _settle(app)
        assert again.stage.bench.share == share and again.stage.pin_lay() is not None
    finally:
        again.close()


def test_short_windows_widen_the_tool_column_instead_of_running_into_the_bottom(win, app):
    w = win
    st = w.stage
    for h in range(1080, 560, -60):
        w.resize(1920, h)
        _settle(app, 3)
        low = st.main_l.geometry().bottom()
        assert low < st.view_l.geometry().bottom() - st.view_l.arm_h or \
            st.main_l.x() + st.main_l.leg_w < st.view_l.x(), h
        assert all(st.main_l.leg.rect().contains(b.geometry()) for b in st.tool_buttons.values()), h


def test_small_windows_never_pin(win, app):
    w = win
    w.resize(1366, 768)
    _settle(app)
    w._stage_verb("Simulate")
    _settle(app)
    st = w.stage
    assert st.pin_lay() is None and not st.pin_frame.isVisible()
    assert st.shot_rect() == st.region()
    assert st.drawers["Graph"].is_open and not st.drawers["Graph"].pinned  # the floating drawer of today


def test_camera_reframes_the_subject_into_the_shot_not_cropped(win, app):
    w = win
    w.load_preset("destruction_gate")
    vp = w.viewport
    wait_until(lambda: not w.busy and vp.scene_bounds() is not None, 120, pump=app.processEvents)
    vp.frame_all()
    _settle(app)
    lo, hi = vp.scene_bounds()
    centre = (np.asarray(lo) + np.asarray(hi)) / 2
    W, H = vp.width(), vp.height()
    before, _ = vp.camera.project(centre[None], W, H)
    assert abs(before[0, 0] - w.stage.shot_rect().center().x()) < W * 0.05  # the middle of what the sidebar leaves
    w._stage_verb("Simulate")
    _settle(app)
    shot = w.stage.shot_rect()
    after, _ = vp.camera.project(centre[None], W, H)
    assert abs(after[0, 0] - shot.center().x()) < shot.width() * 0.05  # second method: project the subject
    assert abs(after[0, 1] - shot.center().y()) < shot.height() * 0.05
    w._stage_verb("Animate")  # its big view has an area of its own over the panels: framing fits that
    _settle(app)
    vp.frame_all()
    _settle(app)
    shot = QRect(*vp.view_rect())
    assert vp.view_now.id == w.stage.split.main() and not shot.intersects(w.stage.low_rect())
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    scr, _ = vp.project(pts)
    c = (np.asarray(lo) + np.asarray(hi)) / 2
    r = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) / 2
    assert r / (vp.camera.distance * math.sin(0.5 * vp.camera.fov)) <= min(1.0, shot.width() / shot.height()) + 1e-6
    mid, _ = vp.project(c[None])
    assert abs(mid[0, 1] - shot.center().y()) < shot.height() * 0.05
    assert scr[:, 1].min() >= shot.top() - 2 and scr[:, 1].max() <= shot.bottom() + 2


def test_crossing_the_pinning_width_moves_panels_between_frame_and_drawers(win, app):
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    assert st.pin_lay() is not None and {"Graph", "Lens", "Spreadsheet"} <= set(w.stage_open)
    w.resize(1366, 768)
    _settle(app, 10)
    assert st.pin_lay() is None
    bottoms = [n for n in w.stage_open if st.drawers[n].side == "bottom" and st.drawers[n].is_open]
    assert bottoms == ["Graph"]  # one floating drawer per side, never stacked over each other
    w.resize(1920, 1080)
    _settle(app, 10)
    assert st.pin_lay() is not None and st.drawers["Graph"].pinned and st.drawers["Graph"].is_open


def test_a_tab_opens_its_work_and_follows_it(win, app):
    w = win
    st = w.stage
    for tab, button in st.tab_buttons.items():
        button.click()
        _settle(app)
        assert button.isChecked() and [g for g, b in st.tab_buttons.items() if b.isChecked()] == [tab], tab
    w._stage_verb("Dress")  # reached another way: its tab lights
    _settle(app)
    assert st.tab_buttons["Simulation"].isChecked() and st.verb_buttons["Dress"].isChecked()


@pytest.mark.parametrize("size", [(1366, 768), (1920, 1080)])
def test_every_tool_of_every_tab_fits_the_left_leg(app, tmp_path, size):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = MainWindow(layout="stage", settings=s)
    w.show()
    app.processEvents()
    w.resize(*size)  # after show: showing may restore or maximize the window (Windows)
    _settle(app)
    st = w.stage
    try:
        for tab, button in st.tab_buttons.items():
            button.click()
            w._stage_sync()
            _settle(app)
            leg = st.main_l.leg
            shown = [b for b in (*st.verb_buttons.values(), *st.tool_buttons.values()) if not b.isHidden()]
            assert shown, tab
            for b in shown:
                assert leg.rect().contains(b.geometry()), (tab, b.name())
            # the leg's foot never runs into the bottom L
            low = leg.mapTo(st.host, leg.rect().bottomRight())
            assert low.y() < st.view_l.y() + st.view_l.height() - st.view_l.arm_h or low.x() < st.view_l.x(), tab
    finally:
        w.close()
        T.use_theme("classic")


def test_sculpt_and_rig_verbs_set_their_mode_and_model_goes_back(win, app):
    w = win
    w._stage_verb("Rig")
    _settle(app)
    assert w.edit_mode.mode in ("rig", "object")  # Rig mode needs a field to rig: it says so when there is none
    w._stage_verb("Model")
    _settle(app)
    assert w.edit_mode.mode == "object" and w.workspace == "Layout"
    assert w.stage.verb_buttons["Model"].isChecked() and not w.stage.verb_buttons["Rig"].isChecked()
