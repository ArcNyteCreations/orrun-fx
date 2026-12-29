# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's pages show what counts for the thing picked, in Blender's groups, and follow what was just added (judges, 2026-12-27)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import main_window as MW
from orrunfx.app.widgets import PropPanel
from orrunfx.core import params as P

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app):
    w = MW.MainWindow(end_frame=20, layout="stage")
    w.resize(1500, 900)
    w.show()
    yield w
    w.close()


def settle(app, w):
    wait_until(lambda: not w.busy and w.pending == 0, 60, pump=app.processEvents, step=0.01)
    for _ in range(3):
        app.processEvents()


def boxes(w) -> list[str]:
    return [p.toggle.text() for p in w.params.findChildren(PropPanel)]


def picked_rows(w) -> list[str]:
    return [it.text(0) for it in w.outliner.selectedItems()]


@pytest.mark.parametrize("kind", list(MW.ONLY_FOR))
def test_every_setting_shows_for_some_choice(kind):
    by, only = MW.ONLY_FOR[kind]
    keys = [k for _, ks in MW.PANELS[kind] for k in ks]
    choices = P.SPECS[kind][by].choices
    assert set(only) <= set(keys) and {c for cs in only.values() for c in cs} <= set(choices)
    assert set().union(*(MW.settings_for(kind, {by: c}, keys) for c in choices)) == set(keys)


def test_a_new_force_is_picked_and_shows_its_own_settings(app, win):
    w = win
    w.add_shape("field_box")
    settle(app, w)
    w.add_force("wind")
    settle(app, w)
    assert picked_rows(w) == ["Wind"] and w.selected_node is None
    assert "Air" in boxes(w) and not {"Vortex", "Magnetic", "Force"} & set(boxes(w))
    w._edit(w.selected, "type", None, "magnet")
    settle(app, w)
    assert "Magnetic" in boxes(w) and not {"Vortex", "Air"} & set(boxes(w))


def test_a_new_light_is_picked(app, win):
    w = win
    w.add_lamp("area")
    settle(app, w)
    lamp = w.loose.lamps()[-1]["name"]
    assert w.loose.picked() == f"light:{lamp}" and w.lighting_panel.light_name == lamp


def test_what_was_done_to_an_object_has_a_box_of_its_own(app, win):
    w = win
    for kind, name in (("grid", "ground"), ("scatter", "dots")):
        w._graph_edit("create_node", type=kind, name=name)
        settle(app, w)
    assert {"ground", "dots"} <= set(w.engine.scene.graph["nodes"]), w.notice_label.text()
    w._graph_edit("connect", source="ground", output="geometry", target="dots", input="geometry")
    settle(app, w)
    w._graph_edit("set_node_flag", node="dots", flag="display")
    settle(app, w)
    w.node_view.select_node("dots")
    w._on_graph_node("dots")
    settle(app, w)
    assert (MW.NODE_OWNER + "dots", "count", None) in w._lens_spins, boxes(w)
    w._graph_edit("create_node", type="point_noise", name="bumps")
    settle(app, w)
    w._graph_edit("connect", source="dots", output="geometry", target="bumps", input="geometry")
    settle(app, w)
    w._graph_edit("set_node_flag", node="bumps", flag="display")
    settle(app, w)
    w.node_view.select_node("bumps")
    w._on_graph_node("bumps")
    settle(app, w)
    owners = {k[0] for k in w._lens_spins}
    assert {MW.NODE_OWNER + "dots", MW.NODE_OWNER + "bumps"} <= owners, (owners, w.notice_label.text())


def test_return_in_a_nodes_number_only_takes_the_number(app, win):
    w = win
    w._graph_edit("create_node", type="grid", name="ground")
    settle(app, w)
    v = w.node_view
    said: list[str] = []
    v.message.connect(said.append)
    item = v.items_by_id["ground"]
    param = item.lay.params[0][0]
    ed = v.start_typing(item, param)
    ed.setText("3")
    QTest.keyClick(ed, Qt.Key.Key_Return)
    settle(app, w)
    assert w.engine.get_node("ground")["params"][param] == 3 and not said
    w.send("set_node_param", name="ground", param=param, value=7)  # from the panel: the node shows it too
    settle(app, w)
    assert not v.items_by_id["ground"].look.scrub and v.items_by_id["ground"].node["params"][param] == 7


def test_the_file_format_sets_the_ending_and_what_is_shown(app, win):
    w = win
    w._side_page("Output")
    settle(app, w)
    page = w.render_panel
    rows = page.output_form.rows
    assert not rows["exr_codec"].isHidden() and rows["video_codec"].isHidden() and rows["quality"].isHidden()
    page._set_format(".mp4")
    settle(app, w)
    assert w.engine.scene.render.output == "renders/shot.mp4" and page.format.currentText() == "MPEG-4"
    assert rows["exr_codec"].isHidden() and not rows["video_codec"].isHidden()
    page._set_format(".png")
    settle(app, w)
    assert w.engine.scene.render.output == "renders/shot_####.png"
    page.exposure.setValue(1.5)
    page.exposure.editingFinished.emit()
    page.fps.setValue(30.0)
    page.fps.editingFinished.emit()
    settle(app, w)
    assert w.engine.get_lighting()["exposure"] == 1.5 and w.engine.scene.settings.fps == 30.0
    w.undo()  # the frame rate: its field follows and does not send its old number again
    settle(app, w)
    assert page.fps.value() == 24.0
    page.fps.editingFinished.emit()
    page.exposure.setValue(0.0)  # back to what it was when the page came up
    page.exposure.editingFinished.emit()
    settle(app, w)
    assert w.engine.scene.settings.fps == 24.0 and w.engine.get_lighting()["exposure"] == 0.0
    page.exposure.setFocus()
    page.exposure.lineEdit().setText("2")
    assert page.commit() and w.engine.get_lighting()["exposure"] == 2.0, "typed and rendered at once"


def test_rain_is_in_millimeters_an_hour(app, win):
    w = win
    w.send("create_object", kind="liquid_body", name="sky", lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.0], flow="rain", flow_rate=50.0)
    settle(app, w)
    w.select("sky")
    settle(app, w)
    assert w._lens_spins[("sky", "flow_rate", None)].suffix() == " mm/h", w.notice_label.text()


def test_boxed_rows_keep_their_share_of_the_height(app):
    from PySide6.QtWidgets import QListWidget, QVBoxLayout, QWidget

    from orrunfx.app.widgets import box_up, section_head

    page = QWidget()
    lay = QVBoxLayout(page)
    lay.addWidget(section_head("Points"))
    lay.addWidget(QListWidget(), 1)
    lay.addWidget(QWidget())
    box_up(lay)
    assert lay.count() == 1 and lay.stretch(0) == 1 and [lay.itemAt(0).widget().body_layout.stretch(i) for i in range(2)] == [1, 0]
