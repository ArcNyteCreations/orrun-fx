# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage fixes from the deep judge round of 2026-12-13 (backlog B20-B31): start card, graph, undo, fields, rows,
drawers, polish. Each test names the backlog item it covers."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from orrunfx.app import start_screen as SS  # noqa: E402
from orrunfx.app.main_window import MainWindow, ScrubSpinBox, _clear_spot  # noqa: E402
from orrunfx.app.node_editor import NODE_W, NodeView  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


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


def _graph_view(app, w=1400, h=400):
    e = Engine()
    e.new_scene()
    e.create_node("box_mesh", "box1", {})
    e.create_node("transform", "transform1", {})
    e.create_node("transform_geometry", "tgeo1", {})
    e.set_node_layout({"box1": [0.0, 0.0], "transform1": [300.0, 0.0], "tgeo1": [300.0, 120.0]})
    v = NodeView()
    v.resize(w, h)
    v.set_graph(e.describe_graph())
    v.show()
    app.processEvents()
    return e, v


# -- B20, B26, B27: the start card
def test_learn_links_are_buttons_and_quick_start_opens(stage, app):
    s = stage.show_start_screen()
    link = s.learn_links["Quick Start"]
    assert isinstance(link, QPushButton)
    assert link.width() < 160, "as wide as its words, so a click on it always lands"
    fired = []
    s.quickStart.connect(lambda: fired.append(1))
    QTest.mouseClick(link, Qt.LeftButton, pos=link.rect().center())
    assert fired


def test_only_the_focused_start_item_looks_active():
    css = SS.stylesheet()
    unfocused = css.split("QPushButton#startPrimary:!focus {")[1].split("}")[0]
    assert "border: none" in unfocused and "transparent" in unfocused


def test_start_warnings_say_you_can_carry_on(stage):
    texts = [c.text for c in stage.pc_checks() if c.state == "warn"]
    assert all("carry on" in t or "works now" in t or "Could not check" in t for t in texts)


# -- B21, B22: the graph
def test_tab_add_does_not_slide_the_other_nodes(app):
    e, v = _graph_view(app)
    before = v.mapFromScene(v.items_by_id["box1"].pos())
    e.create_node("transform", "transform2", {})
    e.set_node_layout({"transform2": [280.0, 0.0]})  # graph units: the editor spreads them (node_look.SPREAD)
    v.set_graph(e.describe_graph())
    app.processEvents()
    assert v.mapFromScene(v.items_by_id["box1"].pos()) == before


def test_a_refused_wire_says_why_and_a_drop_on_a_label_connects(app):
    _e, v = _graph_view(app)
    msgs, added = [], []
    v.message.connect(msgs.append)
    v.linkAdded.connect(lambda *a: added.append(a))
    box = v.items_by_id["box1"]
    a = box.socket_pos("geometry", False)
    for node, target, ok in (("transform1", "objects", False), ("tgeo1", None, True)):
        it = v.items_by_id[node]
        target = target or next(n for n in it.node["inputs"] if it.socket_type(n) == "geometry")
        b = it.socket_pos(target, True) + QPointF(NODE_W / 4, 0)  # on the input's name, not its dot
        QTest.mousePress(v.viewport(), Qt.LeftButton, pos=v.mapFromScene(a))
        QTest.mouseMove(v.viewport(), v.mapFromScene(b))
        QTest.mouseRelease(v.viewport(), Qt.LeftButton, pos=v.mapFromScene(b))
        if ok:
            assert added and added[-1] == ("box1", "geometry", "tgeo1", target)
        else:
            assert not added and msgs[-1].startswith("Not connected") and "geometry" in msgs[-1]


def test_a_press_on_an_output_name_starts_a_wire_not_a_flag(app):
    _e, v = _graph_view(app)
    flags = []
    v.flagToggled.connect(lambda *a: flags.append(a))
    box = v.items_by_id["box1"]
    p = box.socket_pos(box.node["outputs"][0], False) - QPointF(20, 0)  # on the name, over the display strip
    QTest.mousePress(v.viewport(), Qt.LeftButton, pos=v.mapFromScene(p))
    assert v._wire is not None and not flags
    assert any(it.wire_kind for it in v.items_by_id.values()), "inputs that take it glow while dragging"
    QTest.mouseRelease(v.viewport(), Qt.LeftButton, pos=v.mapFromScene(p + QPointF(0, 200)))
    assert not any(it.wire_kind for it in v.items_by_id.values())


def test_a_and_h_frame_all_and_cut_off_graphs_show_cues(app):
    _e, v = _graph_view(app, 300, 120)
    v.resetTransform()
    v.scale(2.0, 2.0)
    v.user_view = True
    assert any(v.overflow().values())
    QTest.keyClick(v, Qt.Key_A)
    assert not v.user_view and v.transform().m11() <= 1.2


def test_the_graph_drawer_has_a_frame_all_button(stage):
    assert stage.graph_frame_btn.text() == "Frame All"
    stage.node_view.user_view = True
    stage.graph_frame_btn.click()
    assert not stage.node_view.user_view


# -- B24, B31: undo
def test_undo_says_which_step_at_once_and_counts_queued_presses(stage, monkeypatch):
    w = stage
    sent, said = [], []
    monkeypatch.setattr(w, "send", lambda c, **a: sent.append(c))
    monkeypatch.setattr(w, "notice", lambda t, ms=0: said.append(t))
    monkeypatch.setattr(w.engine, "get_history", lambda: {"undo": ["set box1.mass", "add box1"], "redo": []})
    w.undo()
    w.undo()
    w.undo()  # a third press has nothing left: it says so and sends nothing
    assert sent == ["undo", "undo"]
    assert "add Box" in said[0] and "Box: mass" in said[1] and "queued" in said[1]
    assert said[2].startswith("Nothing more to undo")


def test_redo_names_the_step_it_will_redo(stage, monkeypatch):
    w = stage
    said = []
    monkeypatch.setattr(w, "send", lambda c, **a: None)
    monkeypatch.setattr(w, "notice", lambda t, ms=0: said.append(t))
    monkeypatch.setattr(w.engine, "get_history", lambda: {"undo": [], "redo": ["add box2", "add box3"]})
    w.redo()
    assert "add Box 2" in said[0]


def test_a_box_stays_inside_the_tank():
    p = _clear_spot([0.9, 0.5, 0.1], 0.06, [([0.9, 0.5, 0.1], [0.06] * 3)], ([0, 0, 0], [1, 1, 1]))
    assert 0.06 <= p[0] <= 0.94 and p != [0.9, 0.5, 0.1]


def test_undo_is_off_after_the_first_scene_on_a_fresh_start(stage, app):
    w = stage
    w.new_scene()
    for _ in range(400):
        app.processEvents()
        if not w.busy:
            break
        QTest.qWait(25)
    assert w.engine.get_history()["undo"], "the engine keeps its step"
    assert not w.stage.undo_btn.isEnabled(), "but there is nothing the user would see undone"


# -- B28, B29
def test_double_click_selects_the_whole_number(app):
    s = ScrubSpinBox()
    s.setDecimals(3)
    s.setValue(0.0)
    s.show()
    QTest.mouseDClick(s.lineEdit(), Qt.LeftButton, pos=s.lineEdit().rect().center())
    assert s.lineEdit().selectedText() == s.lineEdit().text()


def test_search_rows_have_accessible_text(stage):
    from orrunfx.app.ui_dump import _row_lines

    w = stage
    w.open_palette()
    w.palette.input.setText("undo")
    w.palette.refresh()
    item = w.palette.list.item(0)
    assert "Undo" in str(item.data(Qt.AccessibleTextRole))
    assert "row ''" not in "\n".join(_row_lines(w.palette.list, None, 0))


# -- B23, B25, B30, B31
def test_the_pattern_window_resizes_from_its_top_edge(stage):
    st = stage.stage
    stage.toggle_drawer("Pattern", True)
    d = st.drawers["Pattern"]
    usual = d.target.height()
    st.resize_drawer("Pattern", usual + 60)
    assert d.target.height() == usual + 60
    st.resize_drawer("Pattern", None)
    assert d.target.height() == usual and d.on_grip(40, 2)
    stage.toggle_drawer("Pattern", False)


def test_pattern_bar_names_an_empty_garment_field(stage):
    combo = stage.pattern_garment
    assert combo.count() == 0 and combo.placeholderText() and not combo.isEnabled()
    assert stage.pattern_layer.specialValueText() == "Layer auto"


def test_a_second_box_lands_beside_the_first():
    first = ([0.0, 0.0, 1.0], [0.2, 0.2, 0.2])
    p = _clear_spot([0.0, 0.0, 1.0], 0.2, [first])
    assert p[0] >= 0.4 and p[1:] == [0.0, 1.0]
    assert _clear_spot([3.0, 0.0, 1.0], 0.2, [first]) == [3.0, 0.0, 1.0]


def test_templates_are_in_the_file_menu(stage):
    w = stage
    w._fill_stage_menu()
    assert w.stage_menu.actions()[0].text() == "File"
    subs = [a.menu() for a in w.stage_menu.actions()[0].menu().actions() if a.menu()]
    assert w.presets_menu in subs and w.presets_menu.title() == "New from Template" and w.presets_menu.actions()


# -- B55, B56 (Vael)
def test_search_takes_plain_words(stage):
    from orrunfx.app.palette import rank

    for q in ("garment", "sew a shirt"):
        titles = [e.title for e in rank(q, stage.palette_entries())]
        assert "Pattern" in titles and "Dress" in titles, (q, titles)
    assert [e.title for e in rank("undo", stage.palette_entries())][0] == "Undo"  # exact words still lead


def test_a_workspace_changes_without_a_message(stage, monkeypatch):
    w = stage
    said = []
    w._stage_verb("Animate")
    monkeypatch.setattr(w, "notice", lambda t, ms=0: said.append(t))
    w._stage_verb("Simulate")
    assert not [t for t in said if "closed" in t or "opened" in t]  # as Blender: the tabs show it
