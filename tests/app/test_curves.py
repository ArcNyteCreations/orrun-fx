# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframe buttons in Properties, the Curves editor and timeline keys."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.curve_editor import CurveEditor, _nice  # noqa: E402
from orrunfx.app.main_window import KeyButton, MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=500):  # the first frame compiles the water's shaders: minutes on some of GitHub's Windows machines
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app, undrawn_water):
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.08)
    wait(app, lambda: w.engine.sim is not None and not w.busy)
    yield w
    w.close()


def box(w):
    return next(k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == "rigid_box")


def key_buttons(w):
    return [b for b in w.params.findChildren(KeyButton) if b.isVisible()]


def test_key_button_keys_and_unkeys_the_current_frame(app, window):
    w, b = window, box(window)
    w.select(b)
    w.toggle_drawer("Lens", True)  # the selected thing's settings
    app.processEvents()
    assert key_buttons(w), "number fields of an object get keyframe buttons"
    w.go_to(10)
    w.toggle_key(b, "position.z")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"]["position.z"]["keys"][0][0] == 10
    assert w._chan_state(b, "position.z") == "keyed" and w.slider.keyframes == [10.0]
    assert "position.z" in w.curves.channels
    w.toggle_key(b, "position.z")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"] == {}


def test_editing_an_animated_field_keys_it(app, window):
    w, b = window, box(window)
    w.select(b)
    w._anim_edit("set_keyframe", b, "density", frame=0.0, value=500.0)
    wait(app, lambda: not w.busy)
    w.go_to(20)
    app.processEvents()
    w._edit(b, "density", None, 900.0)
    wait(app, lambda: not w.busy)
    keys = w.engine.get_animation(b)["channels"]["density"]["keys"]
    assert [k[:2] for k in keys] == [[0.0, 500.0], [20.0, 900.0]]
    assert w.engine.get_node(b)["params"]["density"] != 900.0, "the plain value is untouched"


def test_scrubbing_an_animated_setting_on_a_node_keys_it(app, window):
    """A near node's scrub field acts like the Properties field: an animated setting is keyed at this frame."""
    w, b = window, box(window)
    w._anim_edit("set_keyframe", b, "density", frame=0.0, value=500.0)
    wait(app, lambda: not w.busy)
    w.go_to(20)
    app.processEvents()
    base = w.engine.get_node(b)["params"]["density"]
    w.node_view.paramChanged.emit(b, "density", 900.0)
    wait(app, lambda: not w.busy)
    keys = w.engine.get_animation(b)["channels"]["density"]["keys"]
    assert [k[:2] for k in keys] == [[0.0, 500.0], [20.0, 900.0]]
    assert w.engine.get_node(b)["params"]["density"] == base


def test_expression_field_is_read_only_and_follows_the_frame(app, window):
    w, b = window, box(window)
    w.select(b)
    w.edit_expression(b, "density", "500 + F * 10")
    wait(app, lambda: not w.busy)
    assert w._chan_state(b, "density") == "expression"
    w.go_to(12)
    wait(app, lambda: not w.busy)
    app.processEvents()
    assert w.engine.evaluate_param(b, "density", 12) == 620.0
    w._edit(b, "density", None, 1.0)  # refused: driven by the expression
    assert w.engine.get_animation(b)["channels"]["density"]["expression"] == "500 + F * 10"
    w.edit_expression(b, "density", "")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"] == {}


def test_bad_expression_is_refused_with_a_message(app, window):
    w, b = window, box(window)
    w.failures = []
    w.worker.failed.connect(w.failures.append)
    w.edit_expression(b, "density", "wind * 2")
    wait(app, lambda: not w.busy)
    assert any("unknown name" in m for m in w.failures)
    assert w.engine.get_animation(b)["channels"] == {}


def test_anim_menu_lists_actions(app, window):
    w, b = window, box(window)
    m = w.anim_menu(b, "density")
    texts = [a.text() for a in m.actions()]
    assert any("Insert Keyframe" in t for t in texts) and any("Expression" in t for t in texts)


def test_curve_editor_drag_add_delete(app):
    ed = CurveEditor()
    ed.resize(600, 300)
    ed.show()
    keys = [[0.0, 0.0, "linear"], [10.0, 1.0, "linear"]]
    samples = [(f, f / 10) for f in range(11)]
    ed.set_channels("n", {"density": {"keys": keys, "expression": None, "samples": samples}}, (0, 10))
    got = []
    ed.keysEdited.connect(lambda n, c, k: got.append(("edit", c, k)))
    ed.keyAdded.connect(lambda n, c, f, v: got.append(("add", c, f)))
    ed.keyDeleted.connect(lambda n, c, f: got.append(("del", c, f)))
    p = ed.to_px(10.0, 1.0, "density").toPoint()
    QTest.mousePress(ed, Qt.LeftButton, pos=p)
    QTest.mouseMove(ed, p + QPoint(0, 40))
    QTest.mouseRelease(ed, Qt.LeftButton, pos=p + QPoint(0, 40))
    assert got and got[-1][0] == "edit" and got[-1][2][1][1] < 1.0 and got[-1][2][1][0] == 10.0
    q = ed.to_px(5.0, dict(ed.channels["density"]["samples"])[5.0], "density").toPoint()  # the curve moved with its key
    QTest.mouseDClick(ed, Qt.LeftButton, pos=q)
    assert got[-1][:2] == ("add", "density") and got[-1][2] == 5.0
    ed.selected = ("density", 0)
    QTest.keyClick(ed, Qt.Key_X)
    assert got[-1] == ("del", "density", 0.0)
    assert ed.key_at(QPointF(-100, -100)) is None


def test_curve_editor_drag_keeps_handles_and_easing(app):
    from orrunfx.anim import keys as K

    ed = CurveEditor()
    ed.resize(600, 300)
    ed.show()
    keys = [K.make(0.0, 0.0, "bezier", hr=[3.0, 0.5], ht="free"), K.make(10.0, 1.0, "back", e="in_out")]
    ed.set_channels("n", {"density": {"keys": keys, "expression": None, "samples": [(f, f / 10) for f in range(11)]}},
                    (0, 10))  # fmt: skip
    got = []
    ed.keysEdited.connect(lambda n, c, k: got.append(k))
    for i, (f, v) in enumerate(((10.0, 1.0), (0.0, 0.0))):
        p = ed.to_px(f, v, "density").toPoint()
        QTest.mousePress(ed, Qt.LeftButton, pos=p)
        QTest.mouseMove(ed, p + QPoint(0, 30))
        QTest.mouseRelease(ed, Qt.LeftButton, pos=p + QPoint(0, 30))
        assert got, i
    moved = {K.frame(k): k for k in got[-1]}
    assert K.extras(moved[0.0]) == {"hr": [3.0, 0.5], "ht": "free"} and K.interp(moved[0.0]) == "bezier"


def test_curve_editor_normalizes_several_channels(app):
    ed = CurveEditor()
    ed.resize(600, 300)
    chans = {"density": {"keys": [[0, 500.0, "linear"], [10, 1500.0, "linear"]], "samples": [(0, 500.0), (10, 1500.0)]},
             "position.z": {"keys": [[0, 0.1, "linear"], [10, 0.2, "linear"]], "samples": [(0, 0.1), (10, 0.2)]}}
    ed.set_channels("n", chans, (0, 10))
    assert not ed.normalized  # the values as they are, as in Blender, until N
    ed.set_normalize(True)
    a, b = ed.to_px(10, 1500.0, "density"), ed.to_px(10, 0.2, "position.z")
    assert abs(a.y() - b.y()) < 1.0, "each channel spans the same height"
    ed.set_normalize(False)
    assert not ed.normalized
    ed.grab()  # paints without errors in both modes


def test_nice_steps():
    assert [_nice(x) for x in (0.3, 3, 7, 40)] == [0.5, 5, 10, 50]


def test_expression_dialog_never_blocks(app, window):
    w, b = window, box(window)
    w.edit_expression(b, "density", "500")
    wait(app, lambda: not w.busy)
    w.toggle_key(b, "density")  # an expression channel: opens the editor without stopping the event loop
    dlg = w.expression_dialog
    assert dlg is not None and dlg.isVisible() and dlg.edit.text() == "500"
    dlg.edit.setText("600 + F")
    dlg.accept()
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"]["density"]["expression"] == "600 + F"


def test_the_list_of_channels_picks_and_hides_curves(app):
    """Where curves lie on each other a click took one that wasn't seen, and nothing said which (judges, 2026-12-28)."""
    ed = CurveEditor()
    ed.resize(700, 300)
    ed.show()
    one = {"keys": [[0.0, 0.0, "linear"], [10.0, 1.0, "linear"]], "expression": None, "samples": [(f, f / 10) for f in range(11)]}
    ed.set_channels("n", {f"translate.{a}": dict(one) for a in "xyz"}, (0, 10))
    row = lambda i, x=60: QPoint(x, 20 + 20 * i + 10)  # noqa: E731
    QTest.mouseClick(ed, Qt.LeftButton, pos=row(1))
    assert ed.rows() == {"translate.y": [0, 1]}
    at = ed.to_px(0.0, 0.0)
    assert ed.key_at(at) == ("translate.y", 0)  # the active curve's key, though Z is drawn over it
    QTest.mouseClick(ed, Qt.LeftButton, pos=row(1, 10))
    assert ed.rows() == {} and ed.key_at(at) == ("translate.z", 0) and list(ed.seen) == ["translate.x", "translate.z"]
    ed.select_all()
    assert set(ed.rows()) == {"translate.x", "translate.z"}
    ed.resize(400, 300)  # too narrow for a list
    assert ed._plot().left() < 80


def test_the_menus_over_the_graph(app):
    """View, Select, Channel and Key: what the keys do could only be found by key (testers, round ten)."""
    from PySide6.QtWidgets import QPushButton

    ed = CurveEditor()
    one = {"keys": [[0.0, 0.0, "ease"], [10.0, 1.0, "ease"]], "expression": None, "samples": [(f, f / 10) for f in range(11)]}
    ed.set_channels("n", {f"translate.{a}": dict(one) for a in "xyz"}, (0, 10))
    bar = ed.menu_row()
    menus = {b.text(): b.menu() for b in bar.findChildren(QPushButton)}
    assert list(menus) == ["View", "Select", "Channel", "Key"]

    def rows(word):
        menus[word].aboutToShow.emit()
        return {a.text().split("\t")[0]: a for a in menus[word].actions() if a.text()}

    assert not rows("Key")["Delete"].isEnabled() and rows("Key")["Delete"].toolTip()
    rows("Select")["All"].trigger()
    assert len(ed.picked) == 6
    ed.choose({"translate.y": [0]})
    rows("Channel")["Hide Unselected Curves"].trigger()
    assert list(ed.seen) == ["translate.y"] and rows("Key")["Delete"].isEnabled()
    rows("Channel")["Reveal Curves"].trigger()
    assert len(ed.seen) == 3
