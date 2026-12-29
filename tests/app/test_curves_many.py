# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Many keys at once in Curves, its Clean Up menu and Modifiers panel (docs/plans/motion-cleanup.md M5, A9): real Qt events."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMenu  # noqa: E402
from test_object_ops import add, app, settle, w  # noqa: E402, F401 - the fixtures too

from orrunfx.anim import curve as C  # noqa: E402
from orrunfx.anim import keys as K  # noqa: E402
from orrunfx.anim import many as M  # noqa: E402
from orrunfx.app.curve_editor import CurveEditor  # noqa: E402

LEFT = Qt.MouseButton.LeftButton
NONE = Qt.KeyboardModifier.NoModifier


def three() -> dict:
    out = {}
    for n, axis in enumerate("xyz"):
        keys = [K.make(float(f), v * (n + 1), "bezier" if f == 10 else "linear") for f, v in ((0, 0.0), (10, 2.0), (20, 1.0), (30, 3.0))]
        out[f"position.{axis}"] = {"keys": keys, "expression": None, "samples": [(f, C.value_at(keys, f)) for f in range(31)]}
    return out


@pytest.fixture
def ed(app):
    w = CurveEditor()
    w.resize(700, 320)
    w.show()
    w.set_normalize(True)  # each channel scaled to fit
    w.set_channels("n", three(), (0, 30))
    w.sent = []
    w.manyEdited.connect(lambda _n, new: w.sent.append(new))
    w.keysEdited.connect(lambda _n, c, ks: w.sent.append({c: ks}))
    yield w
    w.deleteLater()


def at(ed, chan, i) -> QPoint:
    k = ed.channels[chan]["keys"][i]
    return ed.to_px(k[0], k[1], chan).toPoint()


def drag(ed, a: QPoint, b: QPoint, mods=NONE) -> None:
    QTest.mousePress(ed, LEFT, mods, a)
    QTest.mouseMove(ed, (a + b) / 2)
    QTest.mouseMove(ed, b)
    QTest.mouseRelease(ed, LEFT, mods, b)


def frames(ks) -> list[float]:
    return [K.frame(k) for k in ks]


def boxed(ed) -> None:
    """A box round the two middle keys of all three channels (each is scaled to fit, so they lie on each other)."""
    a, b = ed.to_px(6, 0).toPoint(), ed.to_px(24, 0).toPoint()
    drag(ed, QPoint(a.x(), 22), QPoint(b.x(), ed.height() - 15))


def test_box_then_one_drag_moves_every_channel_in_one_edit(ed):
    boxed(ed)
    assert ed.rows() == {f"position.{a}": [1, 2] for a in "xyz"}
    a = at(ed, "position.x", 1)
    drag(ed, a, a + QPoint(round(3 * ed._plot().width() / 30), 0), Qt.KeyboardModifier.ControlModifier)
    assert len(ed.sent) == 1 and set(ed.sent[0]) == {"position.x", "position.y", "position.z"}
    for c, ks in ed.sent[0].items():
        assert frames(ks) == [0, 13, 23, 30] and [K.value(k) for k in ks] == [K.value(k) for k in three()[c]["keys"]]
    assert ed.rows() == {f"position.{a}": [1, 2] for a in "xyz"}, "they stay chosen"


def test_values_move_by_the_same_height_on_screen(ed):
    boxed(ed)
    a = at(ed, "position.x", 1)
    drag(ed, a, a + QPoint(40, 30), Qt.KeyboardModifier.ShiftModifier)
    new = ed.sent[0]
    d = [K.value(new[f"position.{x}"][1]) - 2.0 * (n + 1) for n, x in enumerate("xyz")]
    assert d[0] < 0 and d[1] == pytest.approx(2 * d[0]) and d[2] == pytest.approx(3 * d[0])
    assert frames(new["position.x"]) == [0, 10, 20, 30], "Shift keeps the frames"


def test_click_shift_click_and_click_on_nothing(ed):
    ed.set_channels("n", {"position.x": three()["position.x"]}, (0, 30))
    QTest.mouseClick(ed, LEFT, NONE, at(ed, "position.x", 1))
    assert ed.selected == ("position.x", 1) and len(ed.picked) == 1
    QTest.mouseClick(ed, LEFT, Qt.KeyboardModifier.ShiftModifier, at(ed, "position.x", 2))
    assert ed.rows() == {"position.x": [1, 2]}
    QTest.mouseClick(ed, LEFT, Qt.KeyboardModifier.ShiftModifier, at(ed, "position.x", 1))
    assert ed.rows() == {"position.x": [2]}
    QTest.mouseClick(ed, LEFT, NONE, ed.to_px(3, 2.9, "position.x").toPoint())
    assert not ed.picked and not ed.sent


def test_g_s_and_numbers_follow_blender(ed):
    QTest.keyClick(ed, Qt.Key.Key_A)
    assert len(ed.picked) == 12
    QTest.keyClick(ed, Qt.Key.Key_G)
    QTest.keyClicks(ed, "5")
    QTest.keyClick(ed, Qt.Key.Key_Return)
    assert len(ed.sent) == 1 and all(frames(ks) == [5, 15, 25, 35] for ks in ed.sent[0].values())
    QTest.keyClick(ed, Qt.Key.Key_S)
    QTest.keyClick(ed, Qt.Key.Key_Y)
    QTest.keyClicks(ed, "2")
    QTest.keyClick(ed, Qt.Key.Key_Return)
    ks = ed.sent[1]["position.x"]  # twice as high round the middle of 0 and 3
    assert [K.value(k) for k in ks] == pytest.approx([-1.5, 2.5, 0.5, 4.5]) and frames(ks) == [5, 15, 25, 35]
    ed.set_frame(5)
    QTest.keyClick(ed, Qt.Key.Key_S)
    QTest.keyClick(ed, Qt.Key.Key_X)
    QTest.keyClicks(ed, "0.5")
    was = [K.value(k) for k in ks]
    QTest.keyClick(ed, Qt.Key.Key_Return)
    ks = ed.sent[2]["position.x"]
    assert frames(ks) == [5, 10, 15, 20] and [K.value(k) for k in ks] == was
    QTest.keyClick(ed, Qt.Key.Key_G)
    QTest.keyClicks(ed, "9")
    QTest.keyClick(ed, Qt.Key.Key_Escape)
    assert len(ed.sent) == 3 and frames(ed.channels["position.x"]["keys"]) == [5, 10, 15, 20], "Escape puts them back"


def test_keys_never_land_on_each_other(ed):
    ed.choose({"position.x": [1]})
    QTest.keyClick(ed, Qt.Key.Key_G)
    QTest.keyClicks(ed, "10")
    QTest.keyClick(ed, Qt.Key.Key_Return)
    assert not ed.sent and frames(ed.channels["position.x"]["keys"]) == [0, 10, 20, 30]


def test_delete_copy_paste_and_duplicate(ed):
    ed.choose({"position.x": [1, 2], "position.y": [1]})
    QTest.keyClick(ed, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    ed.set_frame(40)
    QTest.keyClick(ed, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    new = ed.sent.pop()
    assert frames(new["position.x"]) == [0, 10, 20, 30, 40, 50] and frames(new["position.y"]) == [0, 10, 20, 30, 40]
    assert ed.rows() == {"position.x": [4, 5], "position.y": [4]}, "what was pasted is chosen"
    QTest.keyClick(ed, Qt.Key.Key_X)
    new = ed.sent.pop()
    assert frames(new["position.x"]) == [0, 10, 20, 30] == frames(new["position.y"])
    ed.choose({"position.z": [3]})
    QTest.keyClick(ed, Qt.Key.Key_D, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(ed, "6")
    QTest.keyClick(ed, Qt.Key.Key_Return)
    assert frames(ed.sent.pop()["position.z"]) == [0, 10, 20, 30, 36]


def test_the_menu_changes_every_chosen_key(ed):
    ed.choose({"position.x": [0, 1], "position.y": [1]})
    menu = ed.key_menu("position.x", 1)
    acts = {a.text(): a for a in menu.actions()}
    assert "Delete 3 Keys" in acts
    acts["Constant"].trigger()
    new = ed.sent.pop()
    assert [K.interp(k) for k in new["position.x"]] == ["constant", "constant", "linear", "linear"] and K.interp(new["position.y"][1]) == "constant"
    kinds = {a.text(): a for a in acts["Handle Type"].menu().actions()}
    kinds["Vector"].trigger()
    assert all(K.extras(ed.channels["position.x"]["keys"][i])["ht"] == "vector" for i in (0, 1))


def test_slider_tools():
    ks = [K.make(f, v, "linear") for f, v in ((0.0, 0.0), (10.0, 4.0), (20.0, 8.0), (30.0, 6.0))]
    cur, rows = {"a": ks}, {"a": [1, 2]}

    def values(name, x):
        return [K.value(k) for k in M.slide(cur, rows, name, x)[0]["a"]]

    for name, (_l, _t, none, *_r) in M.SLIDERS.items():
        assert values(name, none) == pytest.approx([0, 4, 8, 6]), name
    assert values("scale_average", 0.0) == pytest.approx([0, 6, 6, 6]) and values("scale_average", 2.0) == pytest.approx([0, 2, 10, 6])
    assert values("push_pull", 0.0) == pytest.approx([0, 2, 4, 6]) and values("push_pull", 2.0) == pytest.approx([0, 6, 12, 6])
    assert values("blend_to_neighbor", -1.0) == pytest.approx([0, 0, 0, 6]) and values("blend_to_neighbor", 0.5) == pytest.approx([0, 5, 7, 6])
    assert values("shear_left", 0.5) == pytest.approx([0, 4 + 4 / 3, 8 + 8 / 3, 6]) and values("shear_right", 0.5) == pytest.approx([0, 4 + 8 / 3, 8 + 4 / 3, 6])
    assert values("time_offset", 5.0) == pytest.approx([0, 2, 6, 6])


@pytest.mark.parametrize("kind", K.HANDLE_TYPES)
def test_handle_types_leave_the_rest_of_the_curve(kind):
    ks = [K.make(f, v, i) for f, v, i in ((0.0, 0.0, "smooth"), (10.0, 5.0, "linear"), (20.0, -3.0, "ease"), (30.0, 2.0, "smooth"))]
    new = M.handles({"a": ks}, {"a": [1]}, kind)[0]["a"]
    far = [abs(C.value_at(ks, f / 4) - C.value_at(new, f / 4)) for f in range(121)]
    assert max(far[80:]) < 1e-9 and K.extras(new[1])["ht"] == kind
    assert kind != "free" or max(far) < 1e-9, "Free starts from the curve as it is"


# -- in the app ----------------------------------------------------------------------------------------------------------------
def _entry(menu: QMenu, *words: str):
    for word in words:
        a = next(x for x in menu.actions() if x.text().rstrip("…") == word)
        menu = a.menu() or menu
    return a


def test_window_one_step_clean_up_and_modifiers(app, w):
    b = add(app, w, "field_box")
    pkey = next(p for p, v in w.engine.scene.graph["nodes"][b]["params"].items() if isinstance(v, (list, tuple)) and len(v) == 3)
    shaky = [[float(f), 1 + f / 24 + (0.05 if f % 2 else -0.05), "linear"] for f in range(25)]
    w._graph_edit("set_keyframes_many", edits=[{"node": b, "param": pkey, "component": a, "keys": shaky} for a in "xyz"])
    settle(app, w)
    w._on_graph_node(b)
    w.curves_dock.show()
    w._refresh_anim()
    ed = w.curves
    assert set(ed.channels) == {f"{pkey}.{a}" for a in "xyz"}
    ed.select_all()
    steps = len(w.engine._undo)
    ed._take("move")
    ed._grab["typed"] = "4"
    ed._follow()
    ed._drop(True)
    settle(app, w)
    anim = w.engine.scene.graph["nodes"][b]["anim"]
    assert len(w.engine._undo) == steps + 1 and all(K.frame(anim[f"{pkey}.{a}"][0]) == 4 for a in "xyz")

    menu = ed.key_menu(f"{pkey}.x", 3)
    _entry(menu, "Decimate", "Smooth (Gaussian)").trigger()
    from orrunfx.app.clean_panel import SettingsDialog

    dlg = w.findChild(SettingsDialog)
    assert dlg is not None and dlg.isVisible()
    dlg.accept()
    settle(app, w)
    ks = w.engine.scene.graph["nodes"][b]["anim"][f"{pkey}.y"]
    assert len(ks) == 25 and abs(K.value(ks[12]) - 1.5) < 0.01, "the shake is out"
    ed.select_all()
    _entry(ed.key_menu(f"{pkey}.x", 3), "Decimate", "Decimate (Allowed Change)").trigger()
    next(d for d in w.findChildren(SettingsDialog) if d.isVisible()).accept()
    settle(app, w)
    assert len(w.engine.scene.graph["nodes"][b]["anim"][f"{pkey}.y"]) < 6

    w.modifiers_btn.click()
    panel = w.curve_modifiers
    assert panel.isVisibleTo(w.curves_dock)
    next(a for a in panel.add_menu.actions() if a.text() == "Spring").trigger()
    settle(app, w)
    w._refresh_anim()
    chan = panel.channel()
    assert [m["type"] for m in w.engine.scene.graph["nodes"][b]["curves"][chan]["modifiers"]] == ["spring"]
    from orrunfx.app.lens_trays import PropRow

    row = next(r for r in panel.widget().findChildren(PropRow) if r.p.key == "damping")
    row.editor.setValue(0.5)
    row.editor.editingFinished.emit()
    settle(app, w)
    assert w.engine.scene.graph["nodes"][b]["curves"][chan]["modifiers"][0]["damping"] == 0.5


def test_an_objects_constraint_shows_in_curves(app, w):
    b = add(app, w, "field_box")
    w._graph_edit("add_constraint", objects=[b], type="lag")
    settle(app, w)
    c = w.engine.object_constraints(b)["constraints"][0]["id"]
    for f, v in ((0, 0.0), (20, 1.0)):
        w._graph_edit("anim_set_key", path=f"constraint:{b}/{c}.influence", frame=float(f), value=v)
    settle(app, w)
    w._on_graph_node(b)
    w._refresh_anim()
    chan = f"constraint:{c}.influence"
    assert chan in w.curves.channels
    w.curves.choose({chan: [1]})
    w.curves._take("move")
    w.curves._grab["typed"] = "5"
    w.curves._follow()
    w.curves._drop(True)
    settle(app, w)
    from orrunfx.anim.curve import channel_parts

    ks = channel_parts(w.engine.scene.anim["channels"][f"constraint:{b}/{c}.influence"])[0]
    assert [K.frame(k) for k in ks] == [0, 25]


def test_a_setting_changed_there_and_back_is_sent_as_it_shows(app):
    from PySide6.QtWidgets import QWidget

    from orrunfx.app import clean_panel as CLEAN
    from orrunfx.app.lens_trays import PropRow

    sent, home = [], QWidget()
    dlg = CLEAN.SettingsDialog(home, "Smooth", "", [(CLEAN.number("sigma", "Sigma", "", 2.0, 0.0, 9.0), 2.0)], sent.append)
    box = dlg.findChild(PropRow).editor
    for v in (5.0, 2.0):
        box.setValue(v)
        box.editingFinished.emit()
    dlg.accept()
    assert sent == [{"sigma": 2.0}]


def test_a_muscles_modifiers_are_known_to_curves():
    from types import SimpleNamespace

    from orrunfx.app.main_window import MainWindow
    from orrunfx.scene.scene import Character

    mods = [{"type": "limits", "max": 0.5}]
    c = Character("hero", "none", channels={"muscle:biceps.L": {"keys": [[0, 0.0, "linear"], [24, 1.0, "linear"]], "modifiers": mods}})
    scene = SimpleNamespace(find=lambda _n: c, settings=SimpleNamespace(fps=24.0))
    got, _ = MainWindow._muscle_channels(SimpleNamespace(engine=SimpleNamespace(scene=scene)), "hero", 0.0, 24.0)
    ch = got["muscle:biceps.L"]
    assert ch["how"]["modifiers"] == mods and ch["samples"][-1] == (24.0, 0.5)


def test_find_hides_a_character_that_does_not_match(app, w):
    from PySide6.QtWidgets import QTreeWidgetItem

    head, hero = QTreeWidgetItem(["Characters", ""]), QTreeWidgetItem(["hero", ""])
    hero.setData(0, Qt.ItemDataRole.UserRole, "hero")
    for p in ("Render", "Simulation"):
        out = QTreeWidgetItem([p, ""])
        out.setData(0, Qt.ItemDataRole.UserRole + 1, p)
        hero.addChild(out)
    w.outliner.addTopLevelItem(head)
    head.addChild(hero)
    w.map_source.query[0] = "lantern"
    w._apply_find_filter()
    assert hero.isHidden() and head.isHidden()
    w.map_source.query[0] = ""
    w._apply_find_filter()
    assert not hero.isHidden() and not head.isHidden()
