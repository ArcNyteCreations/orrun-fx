# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage with benches (docs/plans/stage-benches.md): pinning to one edge, the shot floor, re-framing, benches per verb."""

import math

import numpy as np
import pytest
from PySide6.QtCore import QRect, QSettings
from PySide6.QtWidgets import QApplication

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


def test_simulate_pins_graph_and_lens_right_and_the_ls_stay_whole_in_the_shot(win, app):
    w = win
    st = w.stage
    model_l = (st.main_l.size(), st.view_l.size())
    w._stage_verb("Simulate")
    _settle(app)
    lay = st.pin_lay()
    assert lay is not None and st.bench.edge == "right"
    assert st.pin_frame.isVisible() and st.pin_frame.geometry() == lay.frame
    assert shot_share(lay, st.host.width(), st.host.height()) >= SHOT_FLOOR
    shot = st.shot_rect()
    for part in (st.main_l, st.view_l):  # both Ls inside what the shot keeps, never under the frame
        assert _inside(shot, part.geometry()) and not part.geometry().intersects(lay.frame)
    # whole: every view mode still on the leg (nothing pushed into its More menu), the arm as tall as before
    assert st.view_more.isHidden() and st.view_l.arm.height() > 0
    assert st.main_l.width() > 0 and model_l[0].width() > 0
    assert {"Graph", "Lens"} <= set(w.stage_open)
    d = st.drawers
    assert d["Graph"].is_open and d["Graph"].pinned and _inside(lay.frame, d["Graph"].geometry())
    assert d["Lens"].is_open and _inside(lay.frame, d["Lens"].geometry())
    assert not d["Graph"].geometry().intersects(d["Lens"].geometry())
    assert not d["Graph"].title.isVisibleTo(d["Graph"])  # the tab names it; one menu per frame, no per-panel x
    assert not d["Graph"].close_btn.isVisibleTo(d["Graph"])
    words = [b.text() for b in st.pin_frame.tab_buttons()]
    assert words[:3] == ["Graph", "Spreadsheet", "Curves"]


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


def test_frame_menu_floats_and_pins_to_the_other_edge(win, app):
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    words = [a.text() for a in st.pin_frame.menu().actions() if a.text()]
    assert words[:3] == ["Float", "Pin right", "Pin bottom"] and "Close" in words
    st.pin_to("bottom")
    _settle(app)
    lay = st.pin_lay()
    assert lay is not None and st.bench.edge == "bottom"
    assert lay.frame.left() >= st.main_l.x() + st.leg_width()  # right of the rail
    assert _inside(st.shot_rect(), st.view_l.geometry())
    st.unpin()
    _settle(app)
    assert st.pin_lay() is None and not st.pin_frame.isVisible()
    assert st.drawers["Graph"].is_open and not st.drawers["Graph"].pinned  # back to a floating drawer
    assert st.drawers["Lens"].is_open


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


def test_short_windows_fold_the_verb_words_to_icons(win, app):
    """Wide but short (or wide system fonts): the verb leg folds to icons rather than run into the view L."""
    w = win
    st = w.stage
    w.resize(1920, 620)
    _settle(app)
    assert st.compact
    view_arm_top = st.view_l.geometry().bottom() - T.TOKENS["l.arm"]
    assert st.main_l.geometry().bottom() < view_arm_top  # the verb leg ends above the view L's arm
    # from tall to short, whatever the font: words, then the folded groups as icons, then all icons, never the
    # other way round, and the verb leg always ends above the view L's arm
    seen = []
    for h in range(1080, 600, -20):
        w.resize(1920, h)
        _settle(app, 3)
        state = "icons" if st.compact else "short" if st.groups_short else "words"
        if not seen or seen[-1] != state:
            seen.append(state)
        assert st.main_l.geometry().bottom() < st.view_l.geometry().bottom() - T.TOKENS["l.arm"], h
        if state == "short":
            open_verbs = [b for b in st.verb_buttons.values() if b.isVisible()]
            assert open_verbs and all(b.vertical and b.text() for b in open_verbs)
            folded = [b for b in st.group_buttons.values() if b.isVisible()]
            assert folded and all(not b.text() and not b.icon().isNull() for b in folded)
    assert seen in (["words", "short", "icons"], ["short", "icons"]), seen
    w.resize(1920, 1080)
    _settle(app)
    assert not st.compact


def test_small_windows_never_pin(win, app):
    w = win
    w.resize(1366, 768)
    _settle(app)
    w._stage_verb("Simulate")
    _settle(app)
    st = w.stage
    assert st.pin_lay() is None and not st.pin_frame.isVisible()
    assert st.compact  # legs as icons
    assert st.shot_rect() == QRect(0, 0, st.host.width(), st.host.height())
    assert st.drawers["Graph"].is_open and not st.drawers["Graph"].pinned  # the floating drawer of today


def test_camera_reframes_the_subject_into_the_shot_not_cropped(win, app):
    w = win
    w.load_preset("destruction_gate")
    _settle(app, 20)
    vp = w.viewport
    vp.frame_all()
    _settle(app)
    lo, hi = vp.scene_bounds()
    centre = (np.asarray(lo) + np.asarray(hi)) / 2
    W, H = vp.width(), vp.height()
    before, _ = vp.camera.project(centre[None], W, H)
    assert abs(before[0, 0] - W / 2) < W * 0.05
    w._stage_verb("Simulate")
    _settle(app)
    shot = w.stage.shot_rect()
    after, _ = vp.camera.project(centre[None], W, H)
    assert abs(after[0, 0] - shot.center().x()) < shot.width() * 0.05  # second method: project the subject
    assert abs(after[0, 1] - shot.center().y()) < shot.height() * 0.05
    w._stage_verb("Animate")  # bottom pin: framing fits the shorter shot
    _settle(app)
    vp.frame_all()
    _settle(app)
    shot = w.stage.shot_rect()
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    scr, _ = vp.camera.project(pts, W, H)
    c = (np.asarray(lo) + np.asarray(hi)) / 2
    r = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) / 2
    assert r / (vp.camera.distance * math.sin(0.5 * vp.camera.fov)) <= shot.height() / H + 1e-6
    mid, _ = vp.camera.project(c[None], W, H)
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


def test_rail_groups_open_one_at_a_time_and_follow_the_lit_verb(win, app):
    w = win
    st = w.stage
    from orrunfx.app.stage.window import GROUPS, VERBS

    assert list(st.group_buttons) == list(GROUPS)
    assert st.open_group == "BUILD" and st.verb_buttons["Model"].isVisible()
    assert not st.group_buttons["BUILD"].isVisible() and st.group_buttons["MOTION"].isVisible()
    st.group_buttons["MOTION"].click()  # a folded group opens; the open one folds to its button
    _settle(app)
    assert st.verb_buttons["Simulate"].isVisible() and not st.verb_buttons["Model"].isVisible()
    assert st.group_buttons["BUILD"].isVisible()
    w._stage_verb("Dress")  # the lit verb's group opens
    _settle(app)
    assert st.open_group == "CHARACTER" and st.verb_buttons["Dress"].isChecked()
    for v in VERBS:  # rail state matches what is built: Sculpt and Rig are live modes now
        assert st.verb_buttons[v.name].ready == (v.workspace is not None)
    assert st.verb_buttons["Sculpt"].ready and st.verb_buttons["Rig"].ready


def test_every_verb_fits_the_rail_at_768_high(app, tmp_path):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = MainWindow(layout="stage", settings=s)
    w.show()
    app.processEvents()
    w.resize(1366, 768)  # after show: showing may restore or maximize the window (Windows)
    _settle(app)
    st = w.stage
    try:
        for g in st.group_buttons:
            st.set_open_group(g)
            st.show_soon(True)
            _settle(app)
            assert st.main_l.geometry().bottom() < st.view_l.y(), g  # the rail ends above the bottom L
            shown = [b for b in st.verb_buttons.values() if b.isVisible()]
            assert shown and all(st.main_l.geometry().contains(b.mapTo(st.host, b.rect().center())) for b in shown)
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
