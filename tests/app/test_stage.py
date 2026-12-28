# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage layout, phase S0: the frame over the shot, the drawers and the Stage tokens (design system doc)."""

import pytest
from PySide6.QtCore import QPropertyAnimation, QRectF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx.app import theme as T
from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.quick_menus import leaves
from orrunfx.app.main_window import MainWindow, layout_from
from orrunfx.app.stage.components import STATES, StageButton
from orrunfx.app.stage.glass import chamfer_path, colour
from orrunfx.app.stage.window import GROUPS, Drawer, DRAWERS, VERBS


def _lum(c: str) -> float:
    r, g, b = (int(c.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
    f = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in (r, g, b)]
    return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage(app):
    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    yield w
    w.close()
    T.use_theme("classic")


def test_stage_is_the_only_layout(tmp_path):
    """Tora, Dec 13: Classic is gone. A "classic" saved by an older build opens Stage."""
    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    s.setValue("ui/layout", "classic")
    assert layout_from(s) == "stage" and layout_from(None) == "stage"


def test_quiet_frame_at_rest(stage):
    """The two Ls, the object list and the settings; no panel over the shot, nothing floating with a background."""
    w, st = stage, stage.stage
    assert w.layout_mode == "stage" and st is not None
    assert not w.menuWidget().isVisible() and not w.viewport_area.header.isVisible()
    assert not any(d.isVisible() for d in w.docks()), "no dock is open at rest"
    assert w.stage_open == ["Lens"] and st.side_on(), "the sidebar is always there"
    assert w.outliner.isVisible() and w.params.isVisible()
    assert not w.timeline.isVisible() and not w.shelf.isVisible()
    for part in st.parts:
        assert part.isVisible() and part.parent() is w.viewport
    assert st.main_l.y() >= 0 and st.view_l.geometry().bottom() <= w.viewport.height()


def test_tabs_run_in_blenders_order_and_every_verb_has_one(stage, app):
    st = stage.stage
    assert list(st.tab_buttons) == list(GROUPS)
    assert GROUPS == ("Layout", "Modeling", "Parts", "Sculpting", "Texturing", "Rigging", "Animation", "Simulation", "World",
                      "Rendering")
    assert {v.group for v in VERBS} == set(GROUPS), "a tab with nothing behind it, or a verb with no tab"
    for v in VERBS:
        b = st.verb_buttons[v.name]
        assert b.isEnabled() and b.toolTip() and b.accessibleName(), v.name
        assert v.workspace is not None and set(v.drawers) <= set(DRAWERS)
    st.tab_buttons["Simulation"].click()
    QTest.qWait(300)
    assert stage.workspace == "FX" and "Graph" in stage.stage_open
    assert [g for g, b in st.tab_buttons.items() if b.isChecked()] == ["Simulation"]
    shown = {n for n, b in st.verb_buttons.items() if b.isVisible()}
    assert shown == {"Dress", "Groom", "Simulate"}, "a tab with several kinds of work lists them on the left leg"
    QTest.mousePress(st.verb_buttons["Dress"], Qt.LeftButton)
    QTest.qWait(300)
    assert stage.workspace == "Cloth" and st.drawers["Pattern"].is_open
    assert st.drawers["Pattern"].body.isAncestorOf(stage.pattern)
    st.tab_buttons["Rendering"].click()
    QTest.mousePress(st.verb_buttons["Light"], Qt.LeftButton)
    QTest.qWait(300)
    assert st.sidebar.page == "Lighting" and stage.lighting_panel.isVisible()


def test_a_click_opens_nothing_over_the_shot(stage, app):
    """Owner, 2026-12-23: no floating pop-up on a click; the sidebar holds that information."""
    w = stage
    w.load_preset("destruction_gate")
    for _ in range(40):
        app.processEvents()
    before = {id(c) for c in w.viewport.children() if isinstance(c, QWidget) and c.isVisible()}
    name = w.engine.scene.object_names()[0]
    w.select(name)
    QTest.qWait(100)
    new = [c.objectName() for c in w.viewport.children()
           if isinstance(c, QWidget) and c.isVisible() and id(c) not in before]
    assert set(new) <= {"stageSelectionMarks", "handleBar"}, new
    if w.handle_bar.isVisible():  # which handle to show: a bare word in the row of the view's own controls
        assert w.handle_bar.y() < w.stage.top_y() + w.stage.hud_left.height()
    assert w.stage.sidebar.page == "Lens" and w.params.isVisible()
    assert name in w.stage.view_text.text(), "the view's text names the selection, as in Blender"


def test_n_hides_the_sidebar_and_brings_it_back(stage, app):
    w, st = stage, stage.stage
    st.animate = False
    wide = st.shot_rect().width()
    QTest.keyClick(w.viewport, Qt.Key_N)
    app.processEvents()
    assert not st.side_on() and not w.outliner.isVisible() and st.shot_rect().width() > wide
    st.side_btn.click()  # the button at the L's corner stays
    app.processEvents()
    assert st.side_on() and w.outliner.isVisible() and w.params.isVisible() and st.shot_rect().width() == wide


def test_the_status_is_whole_somewhere(stage):
    """A long status shortens under the sidebar; the view then says it in full."""
    st = stage.stage
    long = "Paused · finishing frame 1240 of the splash"
    st.set_status("stale", long, 3, 100)
    assert st.status_text == long and st.cook_label.accessibleName() == long
    assert long in st.view_text.text()
    st.set_status("cooked", "Ready", 3, 100)
    assert "Ready" in st.cook_label.text() and "Ready" not in st.view_text.text()


def test_add_menu_and_messages_in_stage(stage, app):
    w = stage
    assert w.add_menu in [b.menu() for b in w.stage.view_menus.values()], "Add is a menu in the view, as in Blender"
    words = [a.text() for a, _under in leaves(w.add_menu)] + [a.text() for a in w.add_menu.actions()]
    assert {"Rigid Box", "Water", "Metal Sheet", "Breakable Wall", "Smoke and Fire"} <= set(words)
    w.set_tool("add")  # Shift+A: Stage has no status bar, the hint line says what the tool wants
    assert w.stage.hint.isVisible() and "box" in w.stage.hint_label.text()


def _settle(w, timeout_ms=5000):
    """Wait until every drawer's slide has finished, however slow the machine."""
    QTest.qWait(50)
    for _ in range(timeout_ms // 20):
        if all(dr._anim.state() != QPropertyAnimation.Running for dr in w.stage.drawers.values()
               if isinstance(dr, Drawer)) and w.stage._rise == w.stage.low_rise():  # and the bottom arm's edge
            return
        QTest.qWait(20)
    raise AssertionError("a drawer kept sliding")


def test_drawers_are_glass_slots_on_fixed_sides_one_per_side(stage, app):
    w = stage
    d = w.stage.drawers
    w.toggle_drawer("Pattern")
    w.toggle_drawer("Find")  # the object list's search, at the top of the sidebar
    _settle(w)  # the slide-in finishes (a fixed wait was too short on a loaded PC runner, #379)
    vw = w.viewport.width()
    assert d["Pattern"].is_open and d["Pattern"].parent() is w.viewport  # over the shot, at its side
    leg = w.stage.main_l.leg.geometry().translated(w.stage.main_l.pos())
    assert not d["Pattern"].geometry().intersects(leg) and d["Pattern"].geometry().top() > w.stage.main_l.arm_h
    side = w.stage.sidebar
    assert side.objects.isAncestorOf(w.outliner) and w.outliner.isVisible()
    assert d["Lens"].isAncestorOf(w.params) and side.isAncestorOf(d["Lens"])
    assert side.mapTo(w.viewport, side.rect().bottomRight()).x() < vw
    assert not any(dock.isVisible() for dock in w.docks()), "Classic docks stay closed"
    before = d["Pattern"].geometry()
    w._stage_sync()
    _settle(w)
    assert d["Pattern"].geometry() == before, "nothing moves at rest"
    w.toggle_drawer("Timeline")
    w.toggle_drawer("Graph")  # same side as Timeline: replaces it
    _settle(w)
    assert (
        d["Graph"].is_open
        and not d["Timeline"].is_open
        and d["Graph"].body.isAncestorOf(w.node_view)
    )
    pat, graph = d["Pattern"].geometry(), d["Graph"].geometry()
    assert not pat.intersects(graph) and pat.bottom() == graph.bottom(), "side by side on the bottom arm"
    assert d["Graph"].geometry().bottom() + 1 == w.stage.strip_y()
    assert set(w.stage_open) == {"Pattern", "Lens", "Graph"}
    assert {n for n, b in w.stage.drawer_buttons.items() if b.isChecked()} == set(w.stage_open) - {"Lens"}
    assert w.close_last_drawer() and "Graph" not in w.stage_open
    for _ in range(60):  # the slide out finishes (slow software GL may starve the animation timer)
        if not d["Graph"].isVisible():
            break
        QTest.qWait(50)
    assert not d["Graph"].isVisible()
    # Map: the scene map (its button is on the bottom arm); Spreadsheet, Curves, Agent: tabs of a pinned frame (benches)
    assert set(DRAWERS) == {"Find", "Pattern", "Lens", "Timeline", "Graph", "Map", "Spreadsheet", "Curves", "Agent", "Render",
                            "Terrain", "Lighting", "Cameras", "Library", "Muscles", "Person", "Pose"}


def test_frame_parts_never_move_when_the_selection_changes(stage, app):
    w = stage
    w.load_preset("destruction_gate")
    for _ in range(40):
        app.processEvents()
    QTest.qWait(300)
    w._stage_sync()  # at rest: the frame shows the loaded scene
    before = [p.geometry() for p in (w.stage.main_l, w.stage.view_l)]
    name = w.engine.scene.object_names()[0]
    w.select(name)
    w._stage_sync()
    assert w.stage.selection_text == name
    w.deselect()
    w._stage_sync()
    assert w.stage.selection_text == "" and name not in w.stage.view_text.text()
    assert [
        p.geometry() for p in (w.stage.main_l, w.stage.view_l)
    ] == before
    assert w.stage.scene_label.toolTip() == w.scene_label.text()  # one name, everywhere


def test_saved_state_comes_from_the_scene(stage, app, tmp_path):
    w = stage
    w._stage_sync()
    was = w.stage.saved_label.accessibleName()
    assert was == ("not saved" if w.unsaved() else ""), "a new scene has nothing to lose"
    w._save_to(str(tmp_path / "shot.orrun"))
    QTest.qWait(500)
    app.processEvents()
    w._stage_sync()
    assert w.stage.saved_label.accessibleName() == "saved"
    word = lambda: (w._stage_sync(), w.stage.saved_label.accessibleName())[1]  # noqa: E731
    w.engine.set_settings(gravity=[0.0, 0.0, -1.0])
    assert word() == "not saved"
    w.engine.undo()
    assert word() == "saved", "undone back to what the file holds"
    w.engine.redo()
    assert word() == "not saved"
    w.engine.save_scene(w.scene_path)
    w._saved_top = w.engine.saved_step
    w.engine.undo()
    assert word() == "not saved"
    w.engine.redo()
    assert word() == "saved"


def test_stage_button_and_chamfer(app):  # a QWidget needs the QApplication (first test on an xdist worker)
    path = chamfer_path(QRectF(0, 0, 100, 40), 10)
    assert not path.contains(QRectF(0, 0, 3, 3).center())  # top-left cut
    assert not path.contains(QRectF(97, 37, 3, 3).center())  # bottom-right cut
    assert path.contains(QRectF(97, 0, 3, 3).center()) and path.contains(
        QRectF(0, 37, 3, 3).center()
    )
    assert colour("rgba(10, 15, 22, 0.42)").alphaF() == pytest.approx(0.42, abs=0.01)
    assert StageButton("Model").sizeHint().height() == max(T.TOKENS["size.row"], T.MIN_TARGET)


def test_states_have_colour_and_shape():
    glyphs = [g for _c, g in STATES.values()]
    assert len(set(glyphs)) == len(glyphs), "no two states share a shape"


def test_stage_tokens_pass_contrast():
    try:
        T.use_theme("stage")
        for fg, bg, minimum, *_ in T.CONTRAST_PAIRS:
            ratio = contrast(T.TOKENS[fg], T.TOKENS[bg])
            assert ratio >= minimum, (
                f"Stage: {fg} on {bg}: {ratio:.2f}:1, needs {minimum}:1"
            )
        # the spec's stricter bar: 12 px body text 7:1 on the panels it sits on
        for bg in ("bg.panel", "bg.raised", "bg.app"):
            assert contrast(T.TOKENS["text"], T.TOKENS[bg]) >= 7.0
        assert T.TOKENS["radius"] == 0, "Stage has chamfers, not rounded corners"
        assert "QLabel#stageScene" in T.stylesheet()
    finally:
        T.use_theme("classic")
    assert T.TOKENS == T.CLASSIC and T.THEME["name"] == "classic"


def test_start_screen_works_from_the_keyboard(stage, app):
    w = stage
    s = w.show_start_screen()
    QTest.qWait(100)
    assert s.focusWidget() is s.new_buttons["empty"], "keyboard users start on Empty scene"
    QTest.keyClick(s.focusWidget(), Qt.Key_Tab)
    f = s.focusWidget()
    assert f is not s.new_buttons["empty"] and "focus" in s.styleSheet()
    if f.hasFocus():  # a visible ring on the focused item (Qt draws :focus only in the active window)
        img = f.grab().toImage()
        assert img.pixelColor(1, f.height() // 2).lightness() > 200
    s.new_buttons["empty"].setFocus()
    QTest.keyClick(s.new_buttons["empty"], Qt.Key_Return)
    assert not s.isVisible(), "Return opens the focused item"


def test_undo_redo_on_the_title_pill(stage, app):
    w = stage
    assert not w.stage.undo_btn.isEnabled()  # nothing to undo in a new window
    assert w.stage.redo_btn.toolTip()


def test_frost_thickens_over_a_bright_shot(app):
    from PySide6.QtGui import QImage

    from orrunfx.app.stage.glass import TEXT_BED_LUMINANCE, frost_alpha, luminance

    tint = colour(T.THEMES["stage"].get("frost.drawer", "rgba(12, 18, 26, 0.40)"))
    dark, bright = QImage(32, 32, QImage.Format_ARGB32), QImage(32, 32, QImage.Format_ARGB32)
    dark.fill(0xFF101418)
    bright.fill(0xFFF0F0F0)
    src = QRectF(0, 0, 32, 32)
    assert frost_alpha(dark, src, tint) == pytest.approx(tint.alphaF())  # thin frost: the shot shows through
    a = frost_alpha(bright, src, tint)
    assert a > 0.8
    mixed = a * luminance(tint) + (1 - a) * luminance(colour("#f0f0f0"))
    assert mixed <= TEXT_BED_LUMINANCE + 1e-6, "labels on glass keep 4.5:1 over a bright shot"


def test_first_box_in_open_space_is_seen(stage, app):
    w = stage
    w.send("new_scene")
    for _ in range(100):
        if not w.busy:
            break
        QTest.qWait(50)
    assert w.engine.scene.tank is None and not w.engine.scene.object_names()
    w.add_object("rigid_box")
    for _ in range(200):
        if not w.busy and w.selected:
            break
        QTest.qWait(50)
    box = w.engine.scene.rigid_boxes[0]
    assert box.half_extents[0] >= 0.2, "a box in open space is big enough to see"
    cam = w.viewport.camera
    assert cam.distance < 3.0 and abs(cam.target[2] - box.position[2]) < 0.05, "the view comes to the new box"


def test_round4_fixes(stage, app):
    """Judge round 4: Ctrl+K is Stage glass, templates sit at the top of the ☰ menu, Stage type is a step up, and
    the graph drawer lets the shot through."""
    w = stage
    st = w.stage
    assert w.palette.backdrop is st.backdrop and w.palette in st.backdrop.panels
    w.stage_menu.aboutToShow.emit()
    texts = [a.text() for a in w.stage_menu.actions()]
    assert texts[0] == "New from template" and "Floating boxes" in texts[1:7], texts[:7]
    assert T.TOKENS["size.xs"] >= 12 and T.TOKENS["size.sm"] >= 13
    assert st.drawers["Graph"].adapt is False


def test_round5_fixes(stage, app):
    """Judge round 5: an empty Model says where to start, and an add shows the new object's settings."""
    w = stage
    st = w.stage
    w._stage_verb("Model")
    w.toggle_drawer("Find", False)
    w.toggle_drawer("Lens", False)
    assert st._note.startswith("Empty scene") and "Add" in st._note
    w.add_object("rigid_box")
    for _ in range(200):
        if not w.busy and w.selected and "Lens" in w.stage_open:
            break
        QTest.qWait(50)
    assert "Lens" in w.stage_open, "an add shows the new object's settings"
    w._stage_sync()
    assert st._note == "" and st.selection_text == w.ops.label(w.selected) == "Box"


def test_the_view_text_names_a_selected_node_and_an_add_on_its_way(stage):
    w = stage
    w.engine.create_node("box_mesh", "boxy", {})
    w._refresh_scene()
    w._on_graph_node("boxy")
    w._stage_sync()
    assert w.stage.selection_text == "boxy"
    w._select_after = "box9"
    w.selected = w.selected_node = None
    w._stage_sync()
    assert w.stage.selection_text == "Adding box9…"  # under load, never as if nothing happened
    w._select_after = None


def test_render_says_what_it_shows_and_the_status_names_the_job(stage, app):
    w, st = stage, stage.stage
    st.animate = False
    w.toggle_drawer("Graph", True)
    st.drawers["Graph"].close_btn.click()
    assert "Graph" not in w.stage_open, "the drawer's own close button closes it"
    w._stage_verb("Render")
    assert st.hint.isVisible() and st._note == "Render preview · film look"
    w.notice("Saved", 50)  # a passing message returns to the standing Render line
    # (where the renderer can't start, the window's own 12 s notice about it may land in between)
    wait_until(lambda: st.hint.isVisible() and "Render preview" in st.hint_label.text(), 20.0, pump=app.processEvents)
    w._stage_verb("Model")
    w.send("create_object", kind="rigid_box", name="boxz", position=[0, 0, 1], half_extents=[0.1] * 3)
    assert "Adding boxz" in st.status_text, "the status names the job, never a bare Working"


def test_window_menu_opens_a_drawer_panel_as_its_drawer(stage, app):
    """Stage only: Window > Outliner (a panel that lives in the Find drawer) opens the drawer, never an
    empty dock; panels with no drawer still open beside the shot."""
    w = stage
    w.outliner_dock.toggleViewAction().trigger()
    app.processEvents()
    app.processEvents()
    assert "Lens" in w.stage_open and w.outliner.isVisible() and not w.outliner_dock.isVisible()
    w.spreadsheet_dock.toggleViewAction().trigger()  # benches: the Spreadsheet is a drawer now (a tab when pinned)
    app.processEvents()
    app.processEvents()
    assert "Spreadsheet" in w.stage_open and not w.spreadsheet_dock.isVisible()
    w.log_dock.toggleViewAction().trigger()
    app.processEvents()
    assert w.log_dock.isVisible()


def test_render_verb_film_look_stays_with_render(stage):
    """Judges, round 7: the Render verb's Lit look carried over into Simulate."""
    w = stage
    w.set_shading("solid")
    w.set_workspace("Review")
    lit = w.viewport.shading  # Lit, or Solid where the GPU can't
    w.set_workspace("FX")
    assert w.viewport.shading == "solid", f"left Render in {w.viewport.shading} (Render showed {lit})"


def test_lens_with_nothing_selected_says_how_to_fill_it(stage):
    """Judges, rounds 7-8: the Lens opened as an empty slab."""
    w = stage
    w.selected = w.selected_node = None
    w.toggle_drawer("Lens", True)
    texts = [w.params_layout.itemAt(i).widget().text() for i in range(w.params_layout.count())
             if w.params_layout.itemAt(i).widget() is not None and hasattr(w.params_layout.itemAt(i).widget(), "text")]
    assert any(t.startswith("Nothing selected") for t in texts)


def test_help_menu_has_the_quick_start(stage):
    """Judges, rounds 7-9 (Sam): Help had no quick start or shortcuts."""
    texts = [a.text() for a in stage.help_actions]
    assert "Quick start" in texts and "Interface and shortcuts" in texts


def test_window_menu_names_drawers_and_checks_the_open_ones(stage):
    """Judges, r11: Window > Outliner opened a drawer called Find, and nothing showed which were open."""
    w = stage
    acts = w.drawer_actions
    assert acts["Find"].text() == "Find  (Search Objects)" and acts["Lens"].text() == "Lens  (Properties)"
    was = "Lens" in w.stage_open  # the sidebar is open from the start
    for now in (not was, was):
        acts["Lens"].trigger()
        assert ("Lens" in w.stage_open) == now == acts["Lens"].isChecked()


def test_ctrl_space_folds_the_drawers_and_back(stage):
    w = stage
    w.stage_open = ["Lens", "Timeline"]
    w._stage_apply()
    w.toggle_maximize()
    assert w.stage_open == []
    w.toggle_maximize()
    assert w.stage_open == ["Lens", "Timeline"]


def test_past_the_cache_the_status_says_not_cooked(stage):
    w = stage
    w.frames = {0: None, 1: None, 2: None}
    w.slider.setValue(40)
    w._stage_sync()
    assert "Not simulated" in w.stage.status_text and "frame 2" in w.stage.status_text
    w.frames = {}


def test_the_title_pill_keeps_its_width_while_frames_cook(stage):
    w = stage
    w.stage.set_scene("untitled", "not saved", None)
    a = (w.stage.main_l.width(), w.stage.view_l.width())
    w.stage.set_scene("untitled", "not saved", 120)
    assert (w.stage.main_l.width(), w.stage.view_l.width()) == a


def test_the_tabs_stay_put_as_the_saved_word_changes(stage, app):
    tab, at = stage.stage.tab_buttons["Modeling"], set()
    for word in ("", "not saved", "saving…", "saved"):
        stage.stage.set_scene("untitled", word, None)
        app.processEvents()
        at.add(tab.x())
    assert len(at) == 1


def test_lens_fields_show_focus(stage):
    from orrunfx.app.theme import TOKENS

    # the Gamma style paints fields and their focus ring (tests/app/test_gamma_reskin.py checks the pixels); the
    # stylesheet must not take the painting back with a background or a border
    assert QApplication.instance().property("orrunfx_gamma")
    sheet = stage.styleSheet()
    assert "QDoubleSpinBox:focus { background" not in sheet and "QDoubleSpinBox:focus {background" not in sheet
    assert TOKENS["focus.ring"]


def test_the_menu_button_lists_templates_at_the_top(stage):
    w = stage
    w._fill_stage_menu()
    texts = [a.text() for a in w.stage.menu_btn.menu().actions()]
    assert "Floating boxes" in texts[:8], texts[:8]




def test_dump_ui_gives_click_points(stage):
    out = stage.dump_ui(400, True)["text"]
    assert "'Add'" in out and "@" in out.split("'Add'")[1].splitlines()[0]


def test_the_ruler_shows_the_selected_objects_keys(stage):
    w = stage
    w.engine.create_node("box_mesh", "boxy", {})
    for f in (3, 9):
        w.engine.set_keyframe("boxy", "center.x", f, 0.1 * f)
    w._refresh_scene()
    w._on_graph_node("boxy")
    w._stage_sync()
    assert w._key_frames() == [3, 9] and list(w.stage.ruler.keys) == [3, 9]


def test_the_timeline_header_folds_only_what_does_not_fit(stage, app):
    """Its words went missing or were squashed to letters: with room every group shows, in a narrow panel the rest is in "more"."""
    w = stage
    w.resize(1920, 1080)
    w.stage.on_drawer("Timeline", True)
    wait_until(lambda: w.timeline.header.width() > 1050, 20, pump=app.processEvents)
    w.timeline.header.setFixedWidth(2400)  # room for all of it in any font (Windows CI's is far wider); a plain resize is undone
    app.processEvents()                    # by the window's layout, at once when a folded group is shown again
    assert not any(x.isHidden() for x in (*w.timeline_menus, w.rate_label, w.time_label)), w.timeline.header.width()
    assert w.timeline_more.isHidden()
    w.timeline.header.setFixedWidth(300)  # the play buttons are in the bottom arm, so 420 px has room for the menus
    app.processEvents()
    assert all(b.isHidden() for b in w.timeline_menus) and not w.timeline_more.isHidden()
    assert w.timeline.header.lay.sizeHint().width() < 700
