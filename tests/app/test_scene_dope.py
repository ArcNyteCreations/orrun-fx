# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene Dope Sheet (bible v3 section 5, plan B5): rows, key types, hold bars, box select, move, scale, snap,
interpolation and delete as one undo step, and the speed gate (500 channels x 2,000 keys at 60 fps)."""

import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import assert_fast, wait_until  # noqa: E402
from orrunfx.app.scene_dope import Body, DopeModel, SceneDopePanel, chan_colour  # noqa: E402
from orrunfx.app.timeline import TimelineWidget  # noqa: E402

NODES = {
    "box": {"anim": {"position.z": [[0, 0.0, "smooth"], [10, 1.0, "constant"], [20, 2.0, "linear"]],
                     "mass": [[5, 1.0, "ease"], [15, 1.0, "smooth"]]}},
    "ball": {"anim": {"radius": [[10, 0.2, "smooth"], [30, 0.4, "smooth"]]}},
    "still": {"params": {}},
}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _model():
    m = DopeModel()
    m.set_graph(NODES)
    return m


def test_rows_summary_nodes_and_open_channels():
    m = _model()
    assert m.rows() == [("summary", "", ""), ("node", "ball", ""), ("node", "box", "")]
    m.open.add("box")
    assert m.rows()[-2:] == [("chan", "box", "mass"), ("chan", "box", "position.z")]
    m.only = "ball"
    assert m.rows() == [("summary", "", ""), ("node", "ball", "")]


def test_summary_merges_keys_on_one_frame_and_channels_keep_their_type():
    m = _model()
    frames = [k[0] for k in m.keys_in(("summary", "", ""), -1e9, 1e9)]
    assert frames == [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]  # frame 10 holds two keys, shown once
    assert [k[1] for k in m.keys_in(("chan", "box", "position.z"), 0, 100)] == ["smooth", "constant", "linear"]


def test_hold_bars_for_constant_keys_and_unchanged_values():
    m = _model()
    assert m.holds(m.channels[("box", "position.z")], 0, 100) == [(10.0, 20.0)]  # constant key to the next
    assert m.holds(m.channels[("box", "mass")], 0, 100) == [(5.0, 15.0)]  # same value: a hold


def test_box_select_move_snap_and_collisions():
    m = _model()
    m.box([("node", "box", "")], 9.5, 20.5, add=False)  # keys at 10, 15, 20 of box
    assert m.selected == {("box", "position.z", 10.0), ("box", "position.z", 20.0), ("box", "mass", 15.0)}
    edits = m.move(2.4, snap=True)
    assert edits[("box", "position.z")] == [[0.0, 0.0, "smooth"], [12.0, 1.0, "constant"], [22.0, 2.0, "linear"]]
    assert edits[("box", "mass")] == [[5.0, 1.0, "ease"], [17.0, 1.0, "smooth"]]
    assert ("ball", "radius") not in edits
    m.select(("chan", "box", "position.z"), 10.0, add=False)
    hit = m.move(-10, snap=True)[("box", "position.z")]  # lands on the key at 0: the moved key wins
    assert hit == [[0.0, 1.0, "constant"], [20.0, 2.0, "linear"]]


def test_keys_never_land_on_each_other(app):
    """Scaling or snapping two picked keys onto one frame would lose one of them: nothing changes, and the sheet says so."""
    m = _model()
    m.box([("node", "box", "")], -1, 99, add=False)
    assert m.scale(0.01, pivot=10.0) == {} and m.crowded
    panel, ruler, got = _panel(app, NODES, end=100)
    said = []
    panel.sheet.on_refused = said.append
    panel.sheet.model.select_all()
    panel.sheet.scale(0.01)
    assert said and "same frame" in said[0] and not got
    panel.close()


def test_scale_round_the_playhead_and_keep_the_selection():
    m = _model()
    m.select(("chan", "ball", "radius"), 10.0, add=False)
    m.select(("chan", "ball", "radius"), 30.0, add=True)
    edits = m.scale(0.5, pivot=10.0)
    assert [k[0] for k in edits[("ball", "radius")]] == [10.0, 20.0]
    m.after(edits, factor=0.5, pivot=10.0)
    assert m.selected == {("ball", "radius", 10.0), ("ball", "radius", 20.0)}


def test_interpolation_and_delete():
    m = _model()
    m.select(("chan", "box", "position.z"), 0.0, add=False)
    assert m.set_interp("ease")[("box", "position.z")][0] == [0.0, 0.0, "ease"]
    with pytest.raises(ValueError):
        m.set_interp("bounce")
    assert [k[0] for k in m.delete()[("box", "position.z")]] == [10.0, 20.0]


def test_channel_colours_follow_the_axis():
    assert chan_colour("position.x").red() > chan_colour("position.x").blue()
    assert chan_colour("position.z").blue() > chan_colour("position.z").red()
    assert chan_colour("mass") == chan_colour("mass")


def _panel(app, nodes, w=1600, end=2000):
    ruler = TimelineWidget()
    ruler.setRange(0, end)
    ruler.set_play_range(end // 20, end - end // 20)
    ruler.markers = [{"frame": 50, "name": "impact", "note": ""}]
    got = []
    panel = SceneDopePanel(ruler, got.append, ruler.setValue)
    panel.resize(w, 300)
    panel.set_graph(nodes, None)
    panel.show()
    app.processEvents()
    return panel, ruler, got


def test_widget_paints_and_edits_through_the_mouse(app):
    panel, ruler, got = _panel(app, NODES, end=100)
    sh = panel.sheet
    assert not panel.isHidden() and sh.rows_fit() >= len(sh.model.rows())
    img = QImage(sh.size(), QImage.Format_ARGB32)
    sh.render(img)
    # click the box's name: its channels open
    y = 20 + 2 * 18 + 9
    QTest.mouseClick(sh, Qt.LeftButton, pos=QPoint(20, y))
    assert "box" in sh.model.open
    # click a key, drag it right by 5 frames
    x0 = int(sh.x_of(20))
    QTest.mousePress(sh, Qt.LeftButton, pos=QPoint(x0, y))
    QTest.mouseMove(sh, QPoint(int(sh.x_of(25)), y))
    QTest.mouseRelease(sh, Qt.LeftButton, pos=QPoint(int(sh.x_of(25)), y))
    assert got and got[-1][("box", "position.z")][-1][0] == 25.0
    assert panel.status.text() == "1 key selected"
    moved = {k: dict(v, anim=dict(v.get("anim", {}))) for k, v in NODES.items()}  # the window feeds the scene back
    moved["box"]["anim"]["position.z"] = got[-1][("box", "position.z")]
    panel.set_graph(moved, None)
    assert sh.model.selected == {("box", "position.z", 25.0)}
    sh.setFocus()
    QTest.keyClick(sh, Qt.Key_X)
    assert [k[0] for k in got[-1][("box", "position.z")]] == [0.0, 10.0]


def test_g_moves_the_selected_keys_and_never_the_object(app, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QCursor, QKeyEvent

    panel, _ruler, got = _panel(app, NODES, end=100)
    sh = panel.sheet
    sh.model.open.add("box")
    g = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key_G, Qt.NoModifier)
    g.ignore()
    sh.event(g)
    assert g.isAccepted() and not got, "over the sheet G never moves the object, not even with no key picked"
    g.ignore()
    sh.model.selected = {("box", "position.z", 20.0)}
    sh.event(g)
    assert g.isAccepted()
    y = 20 + 3 * 18 + 9
    monkeypatch.setattr(QCursor, "pos", staticmethod(lambda: sh.mapToGlobal(QPoint(int(sh.x_of(20)), y))))
    for end, frames in ((Qt.Key_Escape, None), (None, [0.0, 10.0, 26.0])):
        QTest.keyClick(sh, Qt.Key_G)
        QTest.mouseMove(sh, QPoint(int(sh.x_of(26)), y))
        if end:
            QTest.keyClick(sh, end)
            assert not got, "Esc puts them back"
        else:
            QTest.mouseClick(sh, Qt.LeftButton, pos=QPoint(int(sh.x_of(26)), y))
            assert [k[0] for k in got[-1][("box", "position.z")]] == frames


def test_a_number_typed_after_g_moves_the_keys_that_many_frames(app):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    panel, _ruler, got = _panel(app, NODES, end=100)
    sh, words = panel.sheet, []
    sh.on_typed = words.append
    sh.model.open.add("box")
    for typed, frames in (("5", [0.0, 10.0, 25.0]), ("-5", [0.0, 10.0, 15.0]), ("5-", [0.0, 10.0, 15.0])):
        sh.model.selected = {("box", "position.z", 20.0)}
        QTest.keyClick(sh, Qt.Key_G)
        for c in typed:
            e = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key_5 if c == "5" else Qt.Key_Minus, Qt.NoModifier, c)
            e.ignore()
            sh.event(e)
            assert e.isAccepted(), "the number is the keys', not a view's shortcut"
            QTest.keyClicks(sh, c)
        QTest.mouseMove(sh, QPoint(int(sh.x_of(60)), 60))  # the number counts, not the mouse
        assert typed.strip("-") in words[-1]
        QTest.keyClick(sh, Qt.Key_Return)
        assert [k[0] for k in got[-1][("box", "position.z")]] == frames and words[-1] == ""


def test_500_channels_by_2000_keys_scroll_at_60_fps(app):
    nodes = {f"n{i:03d}": {"anim": {"v": [[f, float(f % 7), "smooth"] for f in range(2000)]}} for i in range(500)}
    panel, _ruler, _ = _panel(app, nodes, w=1920)
    sh = panel.sheet
    sh.model.open = set(nodes)
    sh.resized()
    img = QImage(sh.size(), QImage.Format_ARGB32_Premultiplied)
    sh.render(img)  # warm: the summary row's merged keys are built once
    t = time.perf_counter()
    frames = 30
    for i in range(frames):
        sh.row_scroll = i * 7
        sh.render(img)
    per = (time.perf_counter() - t) / frames
    assert_fast(per, 1 / 60, "one Dope Sheet frame at 500 x 2,000 keys")


@pytest.mark.usefixtures("undrawn_water")
def test_window_moves_keys_on_two_nodes_as_one_undo_step(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(end_frame=48)
    try:
        w.resize(1400, 900)
        w.show()
        w.load_preset("fluid_tank_gate", spacing=0.08)
        wait_until(lambda: w.engine.sim is not None and not w.busy, 120, pump=app.processEvents)
        boxes = [k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == "rigid_box"][:1]
        assert boxes
        b = boxes[0]
        for f in (4, 12):
            w.engine.set_keyframe(b, "position", f, 0.5 + f * 0.01, component="z")
        w._refresh_dope()
        app.processEvents()
        sd = w.scene_dope
        assert not sd.isHidden() and ("node", b, "") in sd.sheet.model.rows()
        sd.sheet.model.select_all()
        sd.sheet.move_keys(3)
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        keys = w.engine.get_animation(b)["channels"]["position.z"]["keys"]
        assert [k[0] for k in keys] == [7, 15]
        w.engine.undo()
        keys = w.engine.get_animation(b)["channels"]["position.z"]["keys"]
        assert [k[0] for k in keys] == [4, 12]
    finally:
        w.close()


# -- the Curves editor: line styles, handles, Fit / Normalize / Bake -----------------------------------------
def test_curves_tell_channels_apart_by_line_style_and_bake_every_frame(app):
    from orrunfx.app.curve_editor import LINE_STYLES, CurveEditor

    c = CurveEditor()
    samples = [(f / 4, (f / 4) * 0.5) for f in range(0, 41)]  # v = f / 2 from frame 0 to 10
    c.set_channels("box", {"a": {"keys": [[0, 0.0, "linear"], [10, 5.0, "linear"]], "samples": samples},
                           "b": {"keys": [[0, 1.0, "linear"], [10, 1.0, "linear"]], "samples": [(0, 1.0), (10, 1.0)]}},
                   (0, 10))
    assert len({c.line_style(i) for i in range(len(LINE_STYLES))}) == len(LINE_STYLES)
    got = []
    c.keysEdited.connect(lambda n, ch, keys: got.append((n, ch, keys)))
    c.selected = ("a", 0)
    c.bake()
    n, ch, keys = got[-1]
    assert (n, ch) == ("box", "a") and [k[0] for k in keys] == [float(f) for f in range(11)]
    assert keys[4][1] == pytest.approx(2.0)
    c.resize(600, 300)
    from PySide6.QtGui import QImage

    img = QImage(c.size(), QImage.Format_ARGB32)
    c.render(img)  # paints the handles of the selected key without error


def test_curves_handles_bend_the_curve(app):
    """Dragging the end of a key's handle bends its side of the curve and turns the other side with it; with Shift
    that side alone. The rest of the curve keeps its shape."""
    from orrunfx.app.curve_editor import CurveEditor
    from orrunfx.core.animation import evaluate_keys

    keys = [[0, 0.0, "smooth"], [10, 5.0, "smooth"], [20, 3.0, "smooth"], [30, 0.0, "smooth"]]
    frames = [f / 2 for f in range(61)]
    c = CurveEditor()
    c.resize(800, 400)
    c.show()
    got = []
    c.keysEdited.connect(lambda n, ch, ks: got.append(ks))

    def show(ks):
        c.set_channels("box", {"a": {"keys": ks, "samples": [(f, evaluate_keys(ks, f)) for f in frames]}}, (0, 30))

    def drag(side, dx, dy, mods=Qt.NoModifier):
        q = c.handles()[side].toPoint()
        QTest.mousePress(c, Qt.LeftButton, mods, q)
        QTest.mouseMove(c, q + QPoint(dx, dy))
        QTest.mouseRelease(c, Qt.LeftButton, mods, q + QPoint(dx, dy))
        return got[-1]

    show(keys)
    QTest.mouseClick(c, Qt.LeftButton, pos=c.to_px(10, 5.0, "a").toPoint())
    assert set(c.handles()) == {"hl", "hr"}
    new = drag("hr", 0, -60)
    assert [k[2] for k in new] == ["bezier", "bezier", "smooth", "smooth"]
    assert evaluate_keys(new, 14.0) > evaluate_keys(keys, 14.0) + 0.3  # bent up after the key
    assert evaluate_keys(new, 6.0) < evaluate_keys(keys, 6.0) - 0.05  # and down before it: one line through it
    assert all(abs(evaluate_keys(new, f) - evaluate_keys(keys, f)) < 1e-9 for f in (20.0, 23.0, 27.0))
    show(keys)
    one = drag("hr", 0, -60, Qt.ShiftModifier)
    assert all(abs(evaluate_keys(one, f) - evaluate_keys(keys, f)) < 1e-9 for f in (3.0, 6.0, 9.0, 23.0))
    assert evaluate_keys(one, 14.0) > evaluate_keys(keys, 14.0) + 0.3
    # a key close to the end of a handle is still a key to grab
    show(keys)
    c.selected = ("a", 1)
    f, v = c.from_px(c.handles()["hr"], "a")
    ks = [*new[:2], [round(f, 3), v, "smooth"], *keys[2:]]
    show(ks)
    c.selected = ("a", 1)
    p = c.to_px(ks[2][0], ks[2][1], "a").toPoint()
    assert c.handle_at(p) or c.key_at(p) == ("a", 2)
    QTest.mouseClick(c, Qt.LeftButton, pos=p)
    assert c.selected == ("a", 2)
    c.close()


def test_a_handle_made_by_hand_leaves_its_neighbours_smooth():
    from orrunfx.anim import keys as K
    from orrunfx.anim.curve import with_handle

    keys = [[0, 0.0, "smooth"], [10, 5.0, "smooth"], [20, 3.0, "smooth"], [30, 0.0, "smooth"]]
    new = with_handle(keys, 1, "hr", 4.0, 2.0)
    assert all(K.extras(k).get("ht") != "free" for k in new)
    split = with_handle(new, 1, "hr", 4.0, -2.0, align=False)
    assert K.extras(split[1])["ht"] == "free"
    assert K.extras(with_handle(split, 2, "hl", -4.0, 1.0)[1])["ht"] == "free"  # a corner made on purpose stays

# -- characters in the sheet ---------------------------------------------------------------------------------
def _hero():
    from orrunfx.anim import keys as K

    arm = [[0, 0.0, "ease"], K.make(6, 20.0, "ease", k="breakdown"), [12, 40.0, "ease"]]
    chans = {f"{j}.{x}": arm for j in ("upperarm.L", "lowerarm.L") for x in ("rx", "ry", "rz")}
    chans.update({"root.z": [[0, 0.0, "linear"], [12, -0.1, "linear"]], "muscle:biceps.L": [[4, 0.8, "smooth"]]})
    return Body(chans, limbs=[{"name": "Left arm", "joints": ["upperarm.L", "lowerarm.L"]}], rest=[24.0],
                physics=[{"start": 0, "end": 12, "kind": "ground", "state": "off", "label": "Off", "off": 0.2}])


def test_a_characters_rows_go_from_its_pose_to_one_channel():
    m = DopeModel()
    m.set_graph(NODES, {"hero": _hero()})
    top = ("node", "hero", "")
    assert m.rows()[-2:] == [top, ("physics", "hero", "")]  # closed: its physics bar still shows
    assert [k[0] for k in m.keys_in(top, -1, 99)] == [0.0, 4.0, 6.0, 12.0, 24.0]  # a rest pose is a key too
    assert m.breakdowns(top) == {6}
    m.open |= {"hero", "hero|Left arm", "hero|upperarm.L"}
    rows = m.rows()[m.rows().index(top) + 1 :]
    assert rows == [("physics", "hero", ""), ("group", "hero", "path"), ("group", "hero", "Left arm"),
                    ("joint", "hero", "upperarm.L"), *(("chan", "hero", f"upperarm.L.{x}") for x in ("rx", "ry", "rz")),
                    ("joint", "hero", "lowerarm.L"), ("group", "hero", "muscles")]  # fmt: skip
    # a joint's row holds that joint's keys alone
    m.select(("joint", "hero", "lowerarm.L"), 12, False)
    assert {ch for _n, ch, _f in m.selected} == {"lowerarm.L.rx", "lowerarm.L.ry", "lowerarm.L.rz"}


def test_what_leads_a_hand_and_the_breath_have_rows_of_their_own():
    b, m = _hero(), DopeModel()
    b.channels.update({c: [[2, 1.0, "constant"]] for c in ("ik:l_arm", "stretch:l_arm", "constraint:copy_location.influence", "breath:effort", "face:jawOpen")})
    m.set_graph(NODES, {"hero": b})
    m.open |= {"hero", "hero|controls", "hero|breathing"}
    words = [m.label(r) for r in m.rows()]
    assert {"Hands, feet and constraints", "Left arm, IK", "Left arm, length", "Copy location, influence", "Breathing", "Effort", "Face"} <= set(words)
    m.select(("group", "hero", "controls"), 2, False)
    assert {ch for _n, ch, _f in m.selected} == {"ik:l_arm", "stretch:l_arm", "constraint:copy_location.influence"}


def test_search_shows_what_matches_and_where_it_sits():
    m = DopeModel()
    m.set_graph(NODES, {"hero": _hero()})
    m.search = "lowerarm"
    rows = m.rows()
    assert ("joint", "hero", "lowerarm.L") in rows and ("group", "hero", "Left arm") in rows and ("node", "hero", "") in rows
    assert not any("upperarm" in r[2] or r[1] == "box" for r in rows)
    m.search = "mass"
    assert m.rows() == [("summary", "", ""), ("node", "box", ""), ("chan", "box", "mass")]
    m.search = "left arm"  # a limb shows what is in it
    assert ("joint", "hero", "upperarm.L") in m.rows()


def test_a_breakdown_rides_between_its_keys():
    m = DopeModel()
    m.set_graph({}, {"hero": _hero()})
    m.select(("node", "hero", ""), 12, False)
    out = m.move(8)
    assert [k[0] for k in out[("hero", "upperarm.L.rx")]] == [0, 10, 20]  # halfway stays halfway
    assert m.breakdowns(("node", "hero", "")) == {6}
    copied = m.copy(8)[("hero", "upperarm.L.rx")]
    assert [k[0] for k in copied] == [0, 6, 12, 20]  # a copy moves nothing
    m.selected = m.keys_of(("node", "hero", ""), {6})
    plain = m.mark(None)[("hero", "upperarm.L.rx")]
    assert all(not isinstance(k, dict) for k in plain)


def test_a_characters_rows_paint_with_the_physics_bar_in_words(app):
    ruler = TimelineWidget()
    ruler.setRange(0, 48)
    panel = SceneDopePanel(ruler, lambda e: None, ruler.setValue)
    panel.resize(1200, 300)
    panel.set_graph({}, "hero", {"hero": _hero()})
    panel.show()
    sh = panel.sheet
    assert "hero" in sh.model.open  # a character just selected opens
    sh.model.open |= {"hero|muscles", "hero|Left arm"}
    sh.resized()
    img = QImage(sh.size(), QImage.Format_ARGB32)
    sh.render(img)
    assert "breakdown" in sh.tip(("node", "hero", ""), 6)
    assert "80% on" in sh.tip(("chan", "hero", "muscle:biceps.L"), 4)
    menu = [a.text() for a in sh.menu(("node", "hero", ""), 6).actions()]
    assert "Make it a key" in menu and "Paste mirrored at the playhead" in menu
    panel.search.setText("biceps")
    assert [r[0] for r in sh.model.rows()] == ["summary", "node", "group", "chan"]
    panel.close()


def test_a_low_sheet_scrolls_to_every_row(app):
    nodes = {f"n{i}": {"anim": {"v": [[0, 1.0, "smooth"], [9, 2.0, "smooth"]]}} for i in range(12)}
    panel, _ruler, _ = _panel(app, nodes)
    sh = panel.sheet
    sh.resized = lambda: None
    sh.setFixedHeight(20 + 4 * 18)
    app.processEvents()
    assert sh.rows_fit() == 4 and len(sh.visible_rows()) == 4
    last = sh.model.rows()[-1]
    sh.show_row(last)
    assert sh.visible_rows()[0][0] == "summary" and sh.visible_rows()[-1] == last
    sh.toggle(last)  # its channel opens below it and comes into sight
    assert sh.visible_rows()[-1] == ("chan", last[1], "v")


def test_limbs_are_named_the_way_an_animator_says_them():
    from orrunfx.app.scene_dope import limb_label

    assert limb_label("clavicle (left) to hand (left)") == "Arm (left)"
    assert limb_label("thigh (right) to toe (right)") == "Leg (right)"
    assert limb_label("spine01 to chest") == "Spine"
    assert limb_label("index1 (left) to index3 (left)") == "index (left)"
    assert limb_label("wing (left) to tip (left)") == "wing to tip (left)"
    assert limb_label("tail1 to fin") == "tail1 to fin"


def test_joint_keys_move_along_when_a_characters_keys_are_picked_with_them():
    """Edits that hold a character once went out whole as anim_edit_keys, which knows no joint of a rig."""
    from types import SimpleNamespace as NS

    from orrunfx.app.main_window import MainWindow

    rig = {"type": "rig_pose", "params": {"channels": json.dumps({"hinge": {"keys": [[0, 10.0, "linear"], [12, 40.0, "linear"]]}})}}
    said = []
    w = NS(_bodies={"hero": (None, NS(channels={}))}, notice=lambda *a: None,
           engine=NS(scene=NS(graph={"nodes": {"arm": rig}}, find=lambda n: NS(blend="curves"))),
           _graph_edit=lambda name, **a: said.append((name, a)))  # fmt: skip
    MainWindow._scene_keys(w, {("arm", "joint:hinge"): [[0, 0, "linear"], [20, 1, "linear"]], ("hero", "rx"): [[5, 1.0, "linear"]]})
    assert [n for n, _ in said] == ["rig_set_keys", "anim_edit_keys"]
    assert said[0][1]["node"] == "arm" and [list(k)[:2] for k in said[0][1]["keys"]["hinge"]] == [[0, 10.0], [20, 40.0]]
    assert list(said[1][1]["edits"]) == ["hero/rx"]
