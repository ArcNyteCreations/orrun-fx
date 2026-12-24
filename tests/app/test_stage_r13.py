# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage judge fixes after round 12 (handoff ui-stage-2026-12-13): status, bake, stale text, graph, find, keys."""

import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow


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


def test_pause_outranks_the_step_still_cooking(stage):
    w = stage
    w.pending = 1
    w._work = ("Step", 0.0)  # a long-running step, as the judges saw ("Step… 40 s" after Pause)
    w.play_timer.start()
    w.stop()
    w._stage_sync()
    text = w.stage.status_text
    assert "Paused · finishing frame" in text and "Step" not in text  # no step timer counting on
    w.pending = 0
    w._stage_sync()
    assert "Paused" not in w.stage.status_text


def test_one_cancel_stops_a_bake_even_before_it_starts(stage, monkeypatch):
    w = stage
    calls = []
    monkeypatch.setattr(w.engine, "cancel_bake", lambda: calls.append(1) or False)  # process not started yet
    w._baking = {"end": 24, "done": 0}
    w.cancel_cook()
    assert "Stopping the bake" in w.notice_label.text()
    w.cancel_cook()  # a second press says nothing new and sends nothing new
    assert len(calls) == 1
    w._on_progress("bake", 1, 24, "")  # the process is up now: the earlier press stops it
    assert len(calls) == 2
    w._baking = None


def test_the_pill_names_baked_frames_apart_from_cooked_ones(stage):
    w = stage
    w.frames = {0: None, 1: None}
    w._bake_finished({"status": "cancelled", "frames": 21, "checkpoint": 20})
    text = w.stage.cache_text
    assert "baked 21" in text and "cached to 1" in text
    assert "21 frames are baked" in w.notice_label.text()
    w._clear_cache()
    w._stage_sync()
    assert "baked" not in w.stage.cache_text


def test_a_new_scene_drops_the_old_selection(stage):
    w = stage
    w.selected_node = "merge1"
    w._on_done("new_scene", {})
    w._stage_sync()
    assert "merge1" not in w.stage.view_text.text() and w.stage.selection_text == ""
    assert w.selected_node is None and w.selected is None


def test_counts_in_drawer_captions_use_plain_grammar():
    from orrunfx.app.main_window import _count

    assert _count(1, "graph", "node") == "graph · 1 node"
    assert _count(3, "find", "object") == "find · 3 objects"


def test_long_node_titles_stay_inside_the_header(app):
    from PySide6.QtGui import QFontMetrics, QImage, QPainter

    from orrunfx.app.node_editor import FLAG_LETTER, FLAG_W, NODE_W, NodeItem

    long = "Attribute Promote From Points To Primitives And Back"
    it = NodeItem({"id": "n", "title": long, "pos": [0, 0], "inputs": [], "outputs": ["geometry"],
                   "flags": {"display": True}, "class": "geometry"})
    from orrunfx.render import node_look as L

    r, title = it.title_layout()
    fm = QFontMetrics(L.font(L.NODE_TOKENS, L.SIZES["title"], bold=True))
    assert title.endswith("…") and r.right() <= min(f.left() for f in it.lay.flags.values())
    assert fm.horizontalAdvance(title) <= r.width() + 1
    assert FLAG_W >= 14 and set(FLAG_LETTER.values()) == {"B", "T", "D"} and NODE_W >= 2 * FLAG_W
    img = QImage(200, int(it.h) + 4, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    it.paint(p)  # paints without error with a letter on the on flag
    p.end()


def test_graph_refits_when_a_resize_cuts_nodes_off(stage, app):
    w = stage
    for i in range(4):
        w.engine.create_node("grid", f"g{i}", {"size": [2, 2, 0], "rows": 4, "columns": 4})
    w._refresh_scene()
    v = w.node_view
    if not v.isVisible():
        w.toggle_drawer("Graph")
        app.processEvents()
    v.resize(900, 500)
    app.processEvents()
    v.frame_all()
    v.user_view = True  # the user panned once
    items = v.scene().itemsBoundingRect()
    assert not items.isEmpty()
    v.resize(120, 80)
    app.processEvents()
    shown = v.mapToScene(v.viewport().rect()).boundingRect()
    assert v.transform().m11() <= 1.2 and (shown.contains(items) or v.transform().m11() <= v.MIN_FRAME + 1e-6)


def test_empty_find_says_what_to_do_and_dump_lists_rows(stage):
    w = stage
    w._refresh_scene()
    if w.engine.scene.object_names():
        pytest.skip("scene not empty")
    assert "Shift+A" in w.outliner.topLevelItem(0).text(0)
    from orrunfx.app.ui_dump import _row_lines

    text = "\n".join(_row_lines(w.outliner, None, 0))
    assert "row 'Empty scene" in text and "[heading]" in text


def test_ctrl_k_toggles_the_palette_closed(stage, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = stage
    w.open_palette()
    app.processEvents()
    assert w.palette.isVisible()
    QTest.keyClick(w.palette.input, Qt.Key_K, Qt.ControlModifier)
    assert not w.palette.isVisible()
    w.open_palette()
    w.open_palette()
    assert not w.palette.isVisible()


def test_play_after_pause_drops_the_paused_word(stage):
    w = stage
    w.pending, w._work = 1, ("Step", 0.0)
    w.play_timer.start()
    w.stop()
    w.toggle_play()
    w._stage_sync()
    assert "Paused" not in w.stage.status_text
    w.stop()
    w.pending = 0


def test_glass_greys_and_dims_a_bright_sim_behind_it(app):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.app.stage.glass import MUTE_CEILING, mute

    img = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor("#33a0ff"))  # bright sim water
    c = QColor(mute(img).pixel(3, 3))
    assert max(c.redF(), c.greenF(), c.blueF()) <= MUTE_CEILING + 0.01
    assert c.blueF() - c.redF() < 0.2  # mostly grey: no blue glow


def test_g_arrow_keys_nudge_and_lens_follows_live(stage):
    import numpy as np
    from PySide6.QtCore import Qt

    import math

    from PySide6.QtTest import QTest

    w = stage
    vp = w.viewport
    seen = []
    vp.on_grab_move = lambda n, off: seen.append((n, np.array(off)))
    vp.camera.yaw = math.radians(90.0)  # looking along +Y: Up moves +Y, Right moves +X
    w.add_object("rigid_box")
    for _ in range(400):
        QTest.qWait(5)
        if w.selected and w.pending == 0:
            break
    w.grab_selected()
    assert w.ops.moving
    w.ops.press = w.ops.at  # the arrows alone, wherever the mouse is
    base = w.ops.amounts()[0]
    QTest.keyClick(vp, Qt.Key_Right)
    QTest.keyClick(vp, Qt.Key_Up, Qt.ShiftModifier)
    assert np.allclose(seen[-1][1] - base, [0.1, 0.01, 0.0])
    vp.camera.yaw = 0.0  # looking along +X: Up moves +X
    QTest.keyClick(vp, Qt.Key_Up)
    assert np.allclose(seen[-1][1] - base, [0.2, 0.01, 0.0])
    w.ops.cancel()
    vp.on_grab_move = w._grab_moved
    from orrunfx.app.main_window import ScrubSpinBox

    spins = {a: ScrubSpinBox() for a in "xyz"}
    for s in spins.values():
        s.setRange(-100, 100)
        s.setValue(1.0)
    w._lens_spins = {("box", "position", a): s for a, s in spins.items()}
    w._grab_base = None
    w._grab_moved("box", [0.5, 0.0, -0.25])
    assert spins["x"].value() == 1.5 and spins["z"].value() == 0.75
    w._grab_ended("box", False)  # cancelled: the fields go back
    assert spins["x"].value() == 1.0


def test_f6_cycles_areas_and_f10_opens_the_menus(stage, app):
    w = stage
    w.toggle_drawer("Find", True)
    app.processEvents()
    w.viewport.setFocus()
    assert w.cycle_area() == "Lens"  # the sidebar
    assert w.stage.drawers["Lens"].focused
    nxt = w.cycle_area()
    assert nxt in w.stage_open or nxt == "viewport"
    from orrunfx.app.keymap import KEYMAP

    assert {"F6", "Shift+F6", "F10"} <= {k.keys for k in KEYMAP}


def test_quick_start_stays_in_the_app(stage):
    w = stage
    w.show_quick_start()
    assert w.quick_start.isVisible() and "Keys to know" in w.quick_start.text.toHtml()
    assert "Ctrl+K" in w.quick_start.text.toPlainText()
    w.quick_start.close()


def test_rig_tab_only_where_posing_belongs(stage):
    from orrunfx.app import names, rig_controls
    from orrunfx.app.shelf import TABS

    w = stage
    assert rig_controls.NAMES is names.RIG
    i = TABS.index("Rig")
    w.set_workspace("FX")
    assert not w.shelf.tabs.isTabVisible(i)
    w.set_workspace("Character")
    assert w.shelf.tabs.isTabVisible(i) == bool(w.characters())
    w.set_workspace("Animate")  # the posing workspace always has it
    assert w.shelf.tabs.isTabVisible(i)
