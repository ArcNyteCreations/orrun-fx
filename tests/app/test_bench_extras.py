# SPDX-License-Identifier: GPL-3.0-or-later
"""Benches B8 (docs/plans/stage-benches.md): the right stack's Render tab, the Jobs chip and a bench's own window."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, QSettings
from PySide6.QtWidgets import QApplication

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.stage.bench import DEFAULT_BENCHES, SIDE, Bench
from orrunfx.app.stage.bench_window import keep_on_screen
from orrunfx.app.stage.jobs import Job, chip_text, jobs_now


# -- pure -----------------------------------------------------------------------------------------------------------
def test_verbs_open_their_page_of_the_sidebar():
    assert {n: DEFAULT_BENCHES[n].page for n in ("Render", "Light", "Terrain", "Muscles")} == {
        "Render": "Render", "Light": "Lighting", "Terrain": "Terrain", "Muscles": "Muscles"}
    for b in DEFAULT_BENCHES.values():  # the settings pages live in the sidebar, never in a frame over the shot
        assert not set(b.pinned() + b.floating) & set(SIDE)


def test_a_bench_saved_before_the_sidebar_loses_nothing_but_its_side_panels():
    old = '{"edge": "right", "groups": [["Graph", "Spreadsheet"], ["Lens", "Render", "Agent"]], "active": ["Graph", "Lens"], ' \
          '"splits": [0.5], "floating": ["Find", "Timeline"]}'
    b = Bench.from_json(old)
    assert b.groups == [["Graph", "Spreadsheet"]] and b.edge == "right" and b.floating == ["Timeline"] and b.page == "Lens"


def test_bench_window_fields_round_trip_and_reject_rubbish():
    b = Bench("right", 0.3, [["Graph"]], ["Graph"], [], window=[["Spreadsheet", "Curves"]], window_edge="bottom",
              window_geom=[10, 20, 640, 480])
    assert Bench.from_json(b.to_json()) == b
    odd = Bench.from_json('{"edge": null, "window": [["Curves"], [], 3], "window_edge": "left", "window_geom": [1, 2]}')
    assert odd is not None and odd.window == [["Curves"]] and odd.window_edge is None and odd.window_geom == []


def test_a_window_off_every_screen_comes_back_to_the_primary_one():
    primary = QRect(0, 0, 1920, 1040)
    second = QRect(1920, 0, 2560, 1400)
    on_second = QRect(2200, 100, 700, 800)
    assert keep_on_screen(on_second, [primary, second], primary) == on_second
    back = keep_on_screen(on_second, [primary], primary)  # the second monitor was unplugged
    assert primary.contains(back) and back.size() == on_second.size()
    huge = keep_on_screen(QRect(5000, 5000, 4000, 3000), [primary], primary)
    assert primary.contains(huge)


def test_jobs_list_what_runs_and_how_to_stop_it():
    stopped = []
    fr = SimpleNamespace(busy=lambda: True, jobs=[1, 2, 3], stop=lambda: stopped.append("render"))
    win = SimpleNamespace(_baking=None, cooking={"target": 120}, cancel_cook=lambda: stopped.append("cook"),
                          _final_render=fr, wedge_run=None, _playblast=None, agent_panel=None)
    jobs = jobs_now(win)
    assert [j.kind for j in jobs] == ["cook", "render"]
    assert chip_text(jobs) == "2 jobs" and chip_text(jobs[:1]) == "Cooking to frame 120" and chip_text([]) == ""
    for j in jobs:
        j.stop()
    assert stopped == ["cook", "render"]
    idle = SimpleNamespace(_baking=None, cooking=None, _final_render=None, wedge_run=None, _playblast=None,
                           agent_panel=None)
    assert jobs_now(idle) == []


# -- in the window ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = MainWindow(layout="stage", settings=s)
    w.resize(1920, 1080)
    w.show()
    app.processEvents()
    w.stage.animate = False
    yield w
    bw = getattr(w, "bench_window", None)
    if bw is not None:
        bw.close()
    w.close()
    T.use_theme("classic")


def _settle(app, n=6):
    for _ in range(n):
        app.processEvents()


def test_render_tab_edits_the_scene_render_settings_in_one_undo_step(win, app):
    w = win
    w._stage_verb("Render")
    _settle(app)
    st = w.stage
    assert st.sidebar.page == "Render" and st.drawers["Render"].is_open
    panel = w.render_panel
    body = st.drawers["Render"].body
    assert (body is panel or body.isAncestorOf(panel)) and panel.isVisible()
    before = w.engine.scene.render.spp
    panel.spp_box.setValue(before + 7)
    panel.apply_btn.click()
    _settle(app)
    assert w.engine.scene.render.spp == before + 7 and panel.isVisible()  # Apply keeps the panel open
    w.undo()
    _settle(app, 10)
    assert w.engine.scene.render.spp == before and panel.spp_box.value() == before  # the panel follows the undo
    panel.spp_box.setValue(before + 3)
    panel.revert_btn.click()
    assert panel.spp_box.value() == before


def test_jobs_chip_hides_when_idle_and_lists_a_cook(win, app):
    st = win.stage
    win._jobs_timer.stop()  # the chip's once-a-second refresh would replace the jobs this test sets
    win._sync_jobs()  # the window's first cook may still run: the chip then says so
    assert st.jobs_btn.isHidden() == (win.cooking is None and win._baking is None)
    st.set_jobs([])
    assert st.jobs_btn.isHidden()
    st.set_jobs([Job("cook", "Cooking to frame 40", lambda: None), Job("agent", "Agent is running x  (1 / 3)")])
    _settle(app)
    assert not st.jobs_btn.isHidden() and st.jobs_btn.text() == "2 jobs"
    words = [a.text() for a in st.jobs_menu().actions()]
    assert "Cooking to frame 40" in words and any(t.strip() == "Stop cook" for t in words)
    assert not any(t.strip() == "Stop agent" for t in words)  # the agent's script stops from the Agent panel
    st.set_jobs([])
    assert st.jobs_btn.isHidden()


def test_send_to_a_window_and_back(win, app):
    w = win
    st = w.stage
    w._stage_verb("Simulate")
    _settle(app)
    groups = [list(g) for g in st.bench.groups]
    assert st.pin_lay() is not None
    words = [a.text() for a in st.pin_frame.menu().actions()]
    assert "Send to a Window" in words
    w._send_to_window()
    _settle(app)
    bw = w.bench_window
    assert bw is not None and bw.isVisible() and st.pin_lay() is None
    assert set(bw.bodies) == {st.drawer_of(n) for g in groups for n in g}
    assert st.drawers["Graph"].body is None and not st.drawers["Graph"].is_open  # (it may still be sliding out)
    assert bw.bodies["Graph"] is w.node_view or bw.bodies["Graph"].isAncestorOf(w.node_view)
    # asking for a panel that lives there brings the window forward, never an empty drawer
    w.toggle_drawer("Curves", True)
    _settle(app)
    assert bw.current() == "Curves" and not st.drawers["Curves"].is_open
    assert st.side_on() and w.params.isVisible(), "the sidebar stays with the shot"
    img = bw.grab().toImage()
    assert not img.isNull() and img.width() == bw.width()
    # another verb: the window goes away quietly and comes back with its bench, where it was
    bw.setGeometry(QRect(200, 150, 700, 760))
    _settle(app)
    w._stage_verb("Model")
    _settle(app, 10)
    assert w.bench_window is None and st.drawers["Graph"].body is not None
    w._stage_verb("Simulate")
    _settle(app, 10)
    bw = w.bench_window
    assert bw is not None and bw.isVisible() and bw.size().width() == 700
    # closing it puts the panels back into the pinned frame
    bw.close()
    _settle(app, 10)
    assert w.bench_window is None and st.bench.window == [] and st.bench.groups == groups
    assert st.pin_lay() is not None and st.drawers["Graph"].body is not None and st.drawers["Graph"].pinned
