# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage layout, phase S0: the frame over the shot, the drawers and the Stage tokens (design system doc)."""

import pytest
from PySide6.QtCore import QPropertyAnimation, QRectF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app import main_window
from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow, layout_from
from orrunfx.app.stage.components import STATES, StageButton
from orrunfx.app.stage import window as stage_window
from orrunfx.app.stage.glass import chamfer_path, colour
from orrunfx.app.stage.window import DRAWERS, VERBS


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


@pytest.fixture
def soon_stage(app, monkeypatch):
    """A Stage with one verb that is not built yet ("Later"): every shipped verb is ready since Paint landed, so
    the rail's honest "not ready" folding is tested with a stand-in."""
    verbs = (*VERBS, stage_window.Verb("Later", None, "Later is not ready yet"))
    monkeypatch.setattr(stage_window, "VERBS", verbs)
    monkeypatch.setattr(main_window, "STAGE_VERBS", verbs)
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
    w = stage
    assert w.layout_mode == "stage" and w.stage is not None
    assert not w.menuWidget().isVisible() and not w.viewport_area.header.isVisible()
    assert not any(d.isVisible() for d in w.docks()), "no drawer is open at rest"
    assert not w.timeline.isVisible() and not w.shelf.isVisible()
    for part in w.stage.parts:
        assert part.isVisible()
        assert part.parent() is w.viewport  # over the shot, not beside it
    assert (
        w.stage.main_l.geometry().top() >= 0
        and w.stage.view_l.geometry().bottom() <= w.viewport.height()
    )


def test_rail_has_ten_verbs_in_fixed_order_and_tells_the_truth(stage):
    # bible v3 (Stage with benches): twelve verbs in five groups; Terrain and Layout join WORLD; Flesh came later
    names = list(stage.stage.verb_buttons)
    assert names == ["Model", "Sculpt", "Paint", "Dress", "Groom", "Rig", "Flesh", "Animate", "Simulate",
                     "Terrain", "Layout", "Light", "Render"]
    assert [v.group for v in VERBS] == ["BUILD"] * 3 + ["CHARACTER"] * 4 + ["MOTION"] * 2 + ["WORLD"] * 2 + ["SHOT"] * 2
    assert [v.name for v in VERBS] == names
    for v in VERBS:
        b = stage.stage.verb_buttons[v.name]
        assert b.isEnabled(), "never a dead control: a verb still being built says so when pressed"
        assert b.ready == (v.workspace is not None)
        assert b.toolTip(), "every verb says what it opens, or that it is not ready yet"
        assert set(v.drawers) <= set(DRAWERS)
    assert stage.stage.verb_buttons["Model"].isChecked()  # Layout workspace = Model


def test_verb_acts_on_press_and_opens_its_tools(soon_stage, app):
    w = soon_stage
    w.toggle_drawer("Find", True)
    sim = w.stage.verb_buttons["Simulate"]
    QTest.mousePress(sim, Qt.LeftButton)  # acts on press, before release
    assert w.workspace == "FX"
    assert sim._flash, "a press answers at once"
    QTest.mouseRelease(sim, Qt.LeftButton)
    app.processEvents()
    assert sim.isChecked() and not w.stage.verb_buttons["Model"].isChecked()
    assert w.stage_open == ["Graph", "Lens"], "Simulate opens the node network; the Lens (Find) stays as it was"
    assert not any(d.isVisible() for d in w.docks()), (
        "a workspace never reopens Classic areas"
    )
    QTest.qWait(300)
    assert w.stage.drawers["Graph"].is_open and "Find" not in w.stage.drawers  # Find: the Lens card's page
    QTest.mousePress(w.stage.verb_buttons["Dress"], Qt.LeftButton)
    QTest.qWait(300)
    assert w.workspace == "Cloth" and w.stage.drawers["Pattern"].is_open
    assert w.stage.drawers["Pattern"].body.isAncestorOf(w.pattern)
    w.stage.set_open_group("BUILD")
    w.stage.show_soon(True)
    app.processEvents()
    QTest.mousePress(w.stage.verb_buttons["Later"], Qt.LeftButton)  # not ready: says so, changes nothing
    assert w.workspace == "Cloth" and w.stage.hint.isVisible()
    assert "not ready" in w.stage.hint_label.text()
    assert not w.stage.verb_buttons["Later"].isChecked()
    QTest.mousePress(w.stage.verb_buttons["Light"], Qt.LeftButton)  # the Light verb: its Lighting card opens
    QTest.qWait(300)
    assert w.stage.verb_buttons["Light"].isChecked() and "Lighting" in w.stage_open
    assert w.lighting_panel.isVisible()


def test_add_button_and_messages_in_stage(stage, app):
    w = stage
    assert w.stage.add_btn.menu() is w.add_menu
    w.set_tool("add")  # Shift+A: Stage has no status bar, the hint line says what the tool wants
    assert w.stage.hint.isVisible() and "box" in w.stage.hint_label.text()


def _settle(w, timeout_ms=5000):
    """Wait until every drawer's slide has finished, however slow the machine."""
    QTest.qWait(50)
    for _ in range(timeout_ms // 20):
        if all(dr._anim.state() != QPropertyAnimation.Running for dr in w.stage.drawers.values()):
            return
        QTest.qWait(20)
    raise AssertionError("a drawer kept sliding")


def test_drawers_are_glass_slots_on_fixed_sides_one_per_side(stage, app):
    w = stage
    d = w.stage.drawers
    w.toggle_drawer("Pattern")
    w.toggle_drawer("Find")  # the Lens card's Find page (panels round: no Find card of its own)
    _settle(w)  # the slide-in finishes (a fixed wait was too short on a loaded PC runner, #379)
    vw = w.viewport.width()
    assert d["Pattern"].is_open and d["Pattern"].parent() is w.viewport  # over the shot, at its side
    leg_right = w.stage.main_l.x() + w.stage.main_l.leg_w
    assert d["Pattern"].geometry().left() > leg_right and d["Pattern"].geometry().top() > w.stage.main_l.arm_h
    assert d["Lens"].is_open and d["Lens"].geometry().right() < vw
    assert d["Lens"].body.isAncestorOf(w.outliner) and w.outliner.isVisible()
    assert d["Lens"].body.isAncestorOf(w.params)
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
    assert d["Pattern"].geometry().bottom() < d["Graph"].geometry().top(), (
        "side drawers end above the bottom one"
    )
    assert d["Graph"].geometry().bottom() < w.stage.view_l.y() + w.stage.view_l.height() - w.stage.view_l.arm_h
    assert set(w.stage_open) == {"Pattern", "Lens", "Graph"}
    assert {n for n, b in w.stage.drawer_buttons.items() if b.isChecked()} == set(w.stage_open) | {"Find"}
    w._stage_sync()
    assert d["Lens"].caption.text().startswith("LENS · FIND ·")
    assert w.close_last_drawer() and "Graph" not in w.stage_open
    for _ in range(60):  # the slide out finishes (slow software GL may starve the animation timer)
        if not d["Graph"].isVisible():
            break
        QTest.qWait(50)
    assert not d["Graph"].isVisible()
    # Map: the scene map (its button is on the bottom arm); Spreadsheet, Curves, Agent: tabs of a pinned frame (benches)
    assert set(DRAWERS) == {"Find", "Pattern", "Lens", "Timeline", "Graph", "Map", "Spreadsheet", "Curves", "Agent", "Render",
                            "Build", "Lighting", "Cameras", "Library", "Flesh"}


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
    assert w.stage.chip.text().startswith(name + " · 1 of ")  # where it is in the scene (panels round)
    w.deselect()
    w._stage_sync()
    assert w.stage.chip.text() == "Nothing selected"
    assert [
        p.geometry() for p in (w.stage.main_l, w.stage.view_l)
    ] == before
    assert w.stage.scene_label.text() == w.scene_label.text()  # one name, everywhere


def test_saved_state_comes_from_the_scene(stage, app, tmp_path):
    w = stage
    w._stage_sync()
    assert "not saved" in w.stage.saved_label.text()
    w._save_to(str(tmp_path / "shot.orrun"))
    QTest.qWait(500)
    app.processEvents()
    w._stage_sync()
    assert (
        "not saved" not in w.stage.saved_label.text()
        and "saved" in w.stage.saved_label.text()
    )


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


def test_round3_fixes(soon_stage, app):
    """Judge round 3: soon verbs fold away, the drawer X closes, Render says what the grey look is, the
    status names the running job, and the Add menu holds every object kind."""
    w = soon_stage
    st = w.stage
    soon = [n for n, b in st.verb_buttons.items() if not b.ready]
    assert soon and all(not st.verb_buttons[n].isVisible() for n in soon), "unbuilt verbs fold away at rest"
    assert st.more_btn.isVisible() and st.word(st.more_btn) == f"{len(soon)} more"
    st.more_btn.click()  # they come back in the open rail group (Later in BUILD)
    assert st.verb_buttons["Later"].isVisible() and st.word(st.more_btn) == "fewer"
    st.more_btn.click()
    assert not st.verb_buttons["Later"].isVisible()
    st.animate = False
    w.toggle_drawer("Graph", True)
    st.drawers["Graph"].close_btn.click()
    assert "Graph" not in w.stage_open, "the drawer's own close button closes it"
    w._stage_verb("Render")
    assert st.hint.isVisible() and st._note == "Render preview · film look"  # its settings are the Render tab now
    w.notice("Saved", 50)  # a passing message returns to the standing Render line
    QTest.qWait(150)
    assert st.hint.isVisible() and "Render preview" in st.hint_label.text()
    w._stage_verb("Model")
    # the Render line goes; for a moment the hint says what the verb changed (judges 12-13, Vael)
    assert not st.hint.isVisible() or st.hint_label.text().startswith("Model:")
    words = [a.text() for a in w.add_menu.actions()]
    assert {"Rigid Box", "Fluid Block", "Metal Sheet", "Breakable Wall", "Smoke and Fire"} <= set(words)
    w.send("create_object", kind="rigid_box", name="boxz", position=[0, 0, 1], half_extents=[0.1] * 3)
    assert "Adding boxz" in st.cook_label.text(), "the status names the job, never a bare Working"
    for _ in range(100):
        if not w.busy:
            break
        QTest.qWait(50)
    assert st.play_btn.text() == "Play"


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
    """Judge round 4: Ctrl+K is Stage glass, templates sit at the top of the ☰ menu, the unfolded rail says
    "fewer" without "soon", Stage type is a step up, and the graph drawer lets the shot through."""
    w = stage
    st = w.stage
    assert w.palette.backdrop is st.backdrop and w.palette in st.backdrop.panels
    w.stage_menu.aboutToShow.emit()
    texts = [a.text() for a in w.stage_menu.actions()]
    assert texts[0] == "New from template" and "Floating boxes" in texts[1:7], texts[:7]
    st.more_btn.click()
    assert st.word(st.more_btn) == "fewer" and st.more_btn.hint == ""
    st.more_btn.click()
    assert st.word(st.more_btn).endswith("more")
    assert T.TOKENS["size.xs"] >= 12 and T.TOKENS["size.sm"] >= 13
    assert st.drawers["Graph"].adapt is False and st.drawers["Lens"].adapt is True


def test_round5_fixes(stage, app):
    """Judge round 5: Add is the bar's one filled action, groups are divided, an empty Model says where to
    start, and an add opens the Lens on the new object."""
    w = stage
    st = w.stage
    assert st.add_btn.property("primary") is True
    assert len(st.main_l.findChildren(type(st.main_l), "stageDivider")) == 0  # dividers are plain widgets
    from PySide6.QtWidgets import QWidget

    assert len([c for c in st.main_l.findChildren(QWidget) if c.objectName() == "stageDivider"]) == 3  # file | modes (M1) | verbs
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
    assert st._note == ""


def test_folded_soon_verbs_are_named(soon_stage, app):
    """Judge round 6: the folded "6 more" row says which verbs are coming, without opening it. At 1366 the leg is
    icons and the names are the button's tooltip; at 1920 they run sideways under it."""
    soon_stage.resize(1920, 1080)
    QApplication.processEvents()
    chrome = soon_stage.stage
    soon = [n for n, b in chrome.verb_buttons.items() if not b.ready]
    assert all(n in chrome.more_btn.toolTip() for n in soon)
    assert soon and all(n in chrome.soon_label.text() for n in soon)
    assert not chrome.soon_label.isHidden()
    chrome.show_soon(True)
    assert chrome.soon_label.isHidden()
    chrome.show_soon(False)
    assert not chrome.soon_label.isHidden()


def test_window_menu_opens_a_drawer_panel_as_its_drawer(stage, app):
    """Stage only: Window > Outliner (a panel that lives in the Find drawer) opens the drawer, never an
    empty dock; panels with no drawer still open beside the shot."""
    w = stage
    w.outliner_dock.toggleViewAction().trigger()
    app.processEvents()
    app.processEvents()
    assert "Lens" in w.stage_open and w.prop_tab == "find" and not w.outliner_dock.isVisible()
    w.spreadsheet_dock.toggleViewAction().trigger()  # benches: the Spreadsheet is a drawer now (a tab when pinned)
    app.processEvents()
    app.processEvents()
    assert "Spreadsheet" in w.stage_open and not w.spreadsheet_dock.isVisible()
    w.log_dock.toggleViewAction().trigger()
    app.processEvents()
    assert w.log_dock.isVisible()


def test_chip_names_a_selected_node(stage, app):
    """A selected node (a field surface click picks the node that made it) shows on the chip and the Lens."""
    w = stage
    w.engine.create_node("box_mesh", "boxy", {})
    w._refresh_scene()
    w._on_graph_node("boxy")
    w._stage_sync()
    assert w.stage.chip.text() == "boxy"
    assert w.stage.drawers["Lens"].caption.text().lower().endswith("boxy")


def test_chip_says_adding_while_an_add_is_on_its_way(stage):
    """Judges, round 7: under load the chip said "Nothing selected" while the new box was arriving."""
    w = stage
    w._select_after = "box9"
    w._stage_sync()
    assert w.stage.chip.text() == "Adding box9…"
    w._select_after = None
    w._stage_sync()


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
    assert acts["Find"].text() == "Find  (Outliner)" and acts["Lens"].text() == "Lens  (Properties)"
    acts["Lens"].trigger()
    assert "Lens" in w.stage_open and acts["Lens"].isChecked()
    acts["Lens"].trigger()
    assert "Lens" not in w.stage_open and not acts["Lens"].isChecked()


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
    assert "Not cooked yet" in w.stage.cook_label.text() and "frame 2" in w.stage.cook_label.text()
    w.frames = {}


def test_the_title_pill_keeps_its_width_while_frames_cook(stage):
    w = stage
    w.stage.set_scene("untitled", False, None)
    a = (w.stage.main_l.width(), w.stage.view_l.width())
    w.stage.set_scene("untitled", False, 120)
    assert (w.stage.main_l.width(), w.stage.view_l.width()) == a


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
    assert "button 'Add'" in out and "@" in out.split("button 'Add'")[1].splitlines()[0]
