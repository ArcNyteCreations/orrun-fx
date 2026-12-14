# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 3: selection marks, the edit box and the hover box (design bible "Selection and edit boxes",
BUILD_PLAN phase 3 and the re-judge items it accepted).

White + keyline + brackets on the selection; one edit box beside it on a leader line that never crosses its
object; a clear gap, the main action on the side nearest the object, and parking at the window edge when the
object fills the view (owner); never in the centre third at 1366 x 768; scrub fields that drag, step (Shift for
more) and type, with a neutral grey fill bar; actions at least 32 px; the many-selected form; the hover box."""

import random

import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx.app import theme as T
from orrunfx.app.theme import MIN_TARGET
from orrunfx.core import params as P
from orrunfx.app.stage.editbox import EditBox, FieldDef, ScrubField
from orrunfx.app.stage.selection import (
    GAP,
    MANY,
    SelectionMarks,
    centre_third,
    group_rect,
    leader,
    marked,
    place_box,
)

BOX = QSize(272, 200)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage_theme(app):
    T.use_theme("stage")
    yield
    T.use_theme("classic")


def _gap(a: QRectF, b: QRect) -> float:
    """Shortest distance between two rects (0 when they touch or overlap)."""
    dx = max(b.left() - a.right(), a.left() - (b.right() + 1), 0)
    dy = max(b.top() - a.bottom(), a.top() - (b.bottom() + 1), 0)
    return max(dx, dy) if (dx == 0 or dy == 0) else (dx * dx + dy * dy) ** 0.5


# -- placement (pure geometry) -------------------------------------------------------------------------------
FREE = QRect(62, 64, 1242, 640)  # the free view at 1366 x 768 between the two Ls


def test_box_sits_right_of_the_object_with_a_clear_gap():
    obj = QRectF(200, 300, 80, 70)
    pl = place_box(obj, BOX, FREE, [])
    assert pl.side == "right" and pl.near == "left"
    assert _gap(marked(obj), pl.rect) >= GAP - 1
    assert FREE.contains(pl.rect)


def test_box_goes_left_when_the_right_has_no_room():
    obj = QRectF(1100, 300, 80, 70)
    pl = place_box(obj, BOX, FREE, [])
    assert pl.side == "left" and pl.near == "right"
    assert pl.rect.right() < marked(obj).left()


def test_box_slides_clear_of_a_drawer():
    obj = QRectF(200, 300, 80, 70)
    drawer = QRect(300, 64, 400, 400)  # the right of the object is taken near its height
    pl = place_box(obj, BOX, FREE, [drawer])
    assert not pl.rect.intersects(drawer)
    assert _gap(marked(obj), pl.rect) >= GAP - 1


def test_zoomed_in_close_the_box_parks_at_the_edge_covering_least():
    """Owner: when the object fills the view the box parks at the window edge, never crowding the model."""
    obj = QRectF(250, 40, 900, 900)
    pl = place_box(obj, BOX, FREE, [])
    assert pl.side == "park"
    assert pl.rect.left() == FREE.left() or pl.rect.right() == FREE.right()
    # it took the edge where it hides less of the object
    other = QRect(FREE.right() - BOX.width() + 1 if pl.rect.left() == FREE.left() else FREE.left(), pl.rect.top(),
                  BOX.width(), BOX.height())
    seen = marked(obj).toAlignedRect()
    hid = pl.rect.intersected(seen)
    alt = other.intersected(seen)
    assert hid.width() * hid.height() <= alt.width() * alt.height()


def test_off_screen_object_parks_without_a_leader():
    pl = place_box(QRectF(-900, -900, 50, 50), BOX, FREE, [])
    assert pl.side == "park"
    assert leader(QPointF(pl.rect.left(), pl.rect.center().y()), None, QRectF(pl.rect)) is None


def test_box_never_enters_the_centre_third_at_1366():
    mid = centre_third(1366, 768)
    r = random.Random(4)
    for _ in range(200):
        w, h = r.uniform(10, 300), r.uniform(10, 300)
        obj = QRectF(r.uniform(-100, 1400), r.uniform(-100, 800), w, h)
        pl = place_box(obj, BOX, FREE, [mid])
        if FREE.contains(pl.rect):
            assert not pl.rect.intersects(mid), (obj, pl)


def test_leader_never_crosses_its_object_or_its_box():
    """Rafe's rule, over many objects and placements: the line meets the brackets and stops."""
    r = random.Random(7)
    drawn = 0
    for _ in range(400):
        obj = QRectF(r.uniform(0, 1300), r.uniform(0, 700), r.uniform(4, 600), r.uniform(4, 500))
        pl = place_box(obj, BOX, FREE, [centre_third(1366, 768)])
        box = QRectF(pl.rect)
        for anchor in (QPointF(box.left(), box.center().y()), QPointF(box.right() + 1, box.center().y()),
                       QPointF(box.center().x(), box.top()), QPointF(box.center().x(), box.bottom() + 1)):
            line = leader(anchor, obj, box)
            if line is None:
                continue
            drawn += 1
            a, b = line
            inner_o = marked(obj).adjusted(1.5, 1.5, -1.5, -1.5)
            inner_b = box.adjusted(1.5, 1.5, -1.5, -1.5)
            for i in range(1, 50):
                t = i / 50
                q = QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)
                assert not inner_o.contains(q) and not inner_b.contains(q), (obj, pl, line)
    assert drawn > 200  # most placements do get a leader


# -- the many-selected form (designed before building: re-judge) -------------------------------------------------
def _marks_image(rects, app) -> QImage:
    host = QWidget()
    host.resize(800, 600)
    m = SelectionMarks(host)
    m.setGeometry(host.rect())
    m.set_marks(rects, None, None)
    img = QImage(800, 600, QImage.Format_ARGB32)
    img.fill(QColor("#404850"))
    m.render(img)
    return img


def _white(img, r: QRectF) -> int:
    n = 0
    for x in range(max(0, int(r.left())), min(img.width(), int(r.right()) + 1)):
        for y in range(max(0, int(r.top())), min(img.height(), int(r.bottom()) + 1)):
            c = QColor(img.pixel(x, y))
            n += c.red() > 240 and c.green() > 240 and c.blue() > 240
    return n


def test_many_selected_brackets_then_dots(app, stage_theme):
    few = [QRectF(60 + i * 90, 100, 40, 60) for i in range(3)]
    many = [QRectF(60 + (i % 8) * 80, 60 + (i // 8) * 90, 40, 60) for i in range(38)]
    assert group_rect(few) is not None and group_rect(few[:1]) is not None
    img = _marks_image(few, app)
    c = marked(few[1])  # a few: each object keeps its own (small) top-left bracket
    assert _white(img, QRectF(c.left() - 1, c.top() - 1, 7, 7)) > 0
    img = _marks_image(many, app)
    assert len(many) > MANY
    r = many[9]
    assert _white(img, QRectF(r.center().x() - 2, r.center().y() - 2, 4, 4)) > 0  # a dot at its centre
    c = marked(r)
    assert _white(img, QRectF(c.left() - 1, c.top() - 1, 7, 7)) == 0  # and no bracket of its own
    g = group_rect(many)
    assert _white(img, QRectF(g.left() - 1, g.top() - 1, 10, 10)) > 0  # the group bracket


def test_selection_is_white_over_a_dark_keyline(app, stage_theme):
    img = _marks_image([QRectF(300, 200, 100, 80)], app)
    o = marked(QRectF(300, 200, 100, 80))
    x, y = int(o.left()), int(o.top()) + 8  # down the top-left bracket's upright
    inner = QColor(img.pixel(x, y))
    outer = QColor(img.pixel(x - 2, y))
    assert min(inner.red(), inner.green(), inner.blue()) > 240  # white
    assert max(outer.red(), outer.green(), outer.blue()) < 0x40  # the dark keyline just outside it


# -- scrub fields ------------------------------------------------------------------------------------------
def _field(app, value=1.0, spec=None):
    spec = spec or P.ParamSpec("Density", unit="kg/m³", min=0, max=10, soft_min=0, soft_max=10, step=0.5,
                               decimals=2)
    f = ScrubField(spec, value, "Density")
    f.resize(80, MIN_TARGET)
    f.show()
    app.processEvents()
    got = []
    f.committed.connect(got.append)
    return f, got


def test_arrows_step_and_shift_steps_ten(app):
    f, got = _field(app)
    f.setFocus()
    QTest.keyClick(f, Qt.Key_Up)
    assert f.value == 1.5
    QTest.keyClick(f, Qt.Key_Down, Qt.ShiftModifier)
    assert f.value == pytest.approx(-3.5 if f.spec.min < -3.5 else 0.0)  # clamped at its minimum
    QTest.keyClick(f, Qt.Key_Right, Qt.ShiftModifier)
    assert f.value == 5.0
    assert got == []  # a held key is one edit: it commits a moment after the last step
    QTest.qWait(ScrubField.STEP_IDLE_MS + 150)
    assert got == [5.0]
    f.close()


def test_drag_scrubs_and_commits_once_on_release(app):
    f, got = _field(app)
    QTest.mousePress(f, Qt.LeftButton, Qt.NoModifier, QPoint(10, 16))
    for x in (14, 20, 30, 42):
        QTest.mouseMove(f, QPoint(x, 16))
    QTest.mouseRelease(f, Qt.LeftButton, Qt.NoModifier, QPoint(42, 16))
    assert f.value > 1.0 and got == [f.value]
    f.close()


def test_typing_sets_and_escape_keeps_the_old_value(app):
    f, got = _field(app)
    f.setFocus()
    QTest.keyClick(f, Qt.Key_Return)
    assert f._edit is not None
    f._edit.setText("7.25")
    QTest.keyClick(f._edit, Qt.Key_Return)
    assert f.value == 7.25 and got == [7.25]
    f.start_typing()
    f._edit.setText("2")
    QTest.keyClick(f._edit, Qt.Key_Escape)
    assert f.value == 7.25 and got == [7.25]
    f.close()


def test_fill_bar_stays_neutral_grey_when_focused(app, stage_theme):
    """Owner (Signal colours): the fill is grey, focused or not; focus is the amber ring. No cyan."""
    f, _ = _field(app, value=8.0)
    f.setFocus()
    app.processEvents()
    img = QImage(f.size(), QImage.Format_ARGB32)
    img.fill(QColor("#06101a"))
    f.render(img)
    c = QColor(img.pixel(20, MIN_TARGET // 2))  # inside the fill, clear of the ring and the text
    assert abs(c.red() - c.blue()) < 24 and abs(c.green() - c.blue()) < 24, c.name()
    f.close()


# -- the edit box ----------------------------------------------------------------------------------------------
def _box(app):
    host = QWidget()
    host.resize(800, 600)
    box = EditBox(host)
    spec = P.spec("rigid_box", "position")
    box.set_object("crate", "rigid box", [FieldDef("position", "Position", [0.0, 0.5, 1.0], spec, ("x", "y", "z")),
                                          FieldDef("density", "Density", 1000.0, P.spec("rigid_box", "density"))])
    host.show()
    box.show()
    app.processEvents()
    return host, box


def test_actions_and_fields_are_at_least_32px(app):
    host, box = _box(app)
    for b in box.buttons.values():
        assert b.height() >= MIN_TARGET and b.width() >= MIN_TARGET, b.text()
    for f in box.fields.values():
        assert f.height() >= MIN_TARGET
    host.close()


def test_main_action_sits_on_the_side_nearest_the_object(app):
    host, box = _box(app)
    main = box.main
    for near, flip, end in (("left", False, "left"), ("right", False, "right"), ("top", True, "right"),
                            ("bottom", False, "left")):
        box.set_near(near, flip)
        app.processEvents()
        xs = [b.x() for b in box.buttons.values()]
        assert main.x() == (min(xs) if end == "left" else max(xs)), (near, flip)
        a = box.anchor()
        g = box.geometry()
        m = box.main.mapTo(host, QPoint(0, 0))
        if near in ("left", "right"):  # the leader meets the box level with the main action
            assert m.y() <= a.y() <= m.y() + main.height()
            assert a.x() == (g.left() if near == "left" else g.right() + 1)
        else:
            assert m.x() <= a.x() <= m.x() + main.width()
    box.set_near("top", False)
    app.processEvents()
    assert box.action_row.y() < box.header.y()  # below the object: the actions row faces it
    box.set_near("left", False)
    app.processEvents()
    assert box.action_row.y() > box.body.y()
    host.close()


def test_edit_box_sends_edits_and_actions(app):
    host, box = _box(app)
    edits, acts = [], []
    box.on_edit = lambda *a: edits.append(a)
    box.on_action = lambda *a: acts.append(a)
    box.fields[("position", "z")].committed.emit(1.25)
    box.buttons["Frame"].click()
    assert edits == [("crate", "position", "z", 1.25)] and acts == [("Frame", "crate")]
    box.set_object(None, "rigid box", [], title="38 objects")  # many: no actions until multi-select editing
    assert box.title.text() == "38 objects" and not box.main.isEnabled()
    host.close()


def test_focus_runs_fields_then_actions(app):
    host, box = _box(app)
    order = box.focus_order()
    assert order[:4] == [box.fields[("position", a)] for a in "xyz"] + [box.fields[("density", None)]]
    assert order[4:] == sorted(box.buttons.values(), key=lambda b: b.x())
    host.close()


# -- in the window: one test per process in this container (MainWindow aborts on close in a shared process) ------
def _window(app, w, h):
    from orrunfx.app.main_window import MainWindow

    win = MainWindow(layout="stage")
    win.show()
    app.processEvents()
    win.resize(w, h)  # after show: showing restores the saved window size
    for _ in range(5):
        app.processEvents()
    win.send("create_object", kind="rigid_box", name="crate", position=[0.3, 0.2, 0.3], half_extents=[0.1] * 3)
    for _ in range(200):
        app.processEvents()
        if not win.busy and "crate" in win.engine.scene.object_names():
            break
        QTest.qWait(25)
    return win


def _settle(app):
    for _ in range(5):
        app.processEvents()
    QTest.qWait(50)
    for _ in range(5):
        app.processEvents()


def test_window_edit_box_follows_the_selection_and_edits_the_object(app):
    win = _window(app, 1366, 768)
    try:
        L = win.sel_layer
        win.select("crate")
        _settle(app)
        assert L.box.isVisible() and L.box.title.text() == "crate"
        rect = L.rect_of("crate")
        assert rect is not None
        assert not L.box.geometry().intersects(centre_third(win.viewport.width(), win.viewport.height()))
        if L.placement.side != "park":
            assert _gap(marked(rect), L.box.geometry()) >= GAP - 1
            assert L.marks.line is not None  # the leader joins them
        L.box.fields[("density", None)].committed.emit(2500.0)
        for _ in range(200):
            app.processEvents()
            if not win.busy:
                break
            QTest.qWait(25)
        assert win.engine.get_object("crate")["density"] == 2500.0
        _settle(app)
        assert L.box.fields[("density", None)].value == 2500.0  # the box shows what the scene now holds
        win.deselect()
        _settle(app)
        assert not L.box.isVisible() and L.marks.line is None
    finally:
        win.close()
        T.use_theme("classic")


def test_window_hover_box_and_zoomed_in_parking(app):
    win = _window(app, 1366, 768)
    try:
        L = win.sel_layer
        win.viewport.frame_object("crate")
        _settle(app)
        c = L.rect_of("crate").center()
        win.viewport._hover_at(c)  # the mouse over it: a small read-only box with its name
        _settle(app)
        assert L.hover == "crate" and L.hover_box.isVisible() and L.hover_box.label.text() == "crate"
        assert "rigid box" in L.hover_box.detail.text()
        order = list(win.viewport.children())
        L.sync()
        L.sync()  # placing again restacks nothing (each raise repaints the view, whose frame places again)
        assert list(win.viewport.children()) == order
        win.select("crate")  # selected: the edit box takes over
        _settle(app)
        assert not L.hover_box.isVisible()
        win.viewport.camera.distance *= 0.7  # zoomed in close: the box parks at the edge
        win.viewport.update()
        L.sync()
        _settle(app)
        free = L.free()
        assert L.placement.side == "park"
        assert L.box.x() in (free.left(), free.right() - L.box.width() + 1)
    finally:
        win.close()
        T.use_theme("classic")


# -- review fixes ------------------------------------------------------------------------------------------------
def test_whole_number_fields_send_whole_numbers(app):
    host = QWidget()
    box = EditBox(host)
    box.set_object("wall", "breakable", [FieldDef("pieces", "Pieces", 40, P.spec("breakable", "pieces"))])
    got = []
    box.on_edit = lambda *a: got.append(a)
    f = box.fields[("pieces", None)]
    f.setFocus()
    QTest.keyClick(f, Qt.Key_Up)
    f.flush()
    assert got == [("wall", "pieces", None, 41)] and isinstance(got[0][3], int)
    host.close()


def test_a_waiting_step_lands_on_its_own_object(app):
    """Up on A's field, then a new selection within the idle moment: the step goes to A, never to B."""
    host = QWidget()
    box = EditBox(host)
    spec = P.spec("rigid_box", "density")
    box.set_object("A", "rigid box", [FieldDef("density", "Density", 1000.0, spec)])
    got = []
    box.on_edit = lambda *a: got.append(a)
    f = box.fields[("density", None)]
    f.setFocus()
    QTest.keyClick(f, Qt.Key_Up)
    box.set_object("B", "rigid box", [FieldDef("density", "Density", 500.0, spec)])
    assert got == [("A", "density", None, 1000.0 + spec.step)]
    host.close()


def test_decimal_steps_do_not_pile_up_float_noise(app):
    spec = P.ParamSpec("Viscosity", min=0, max=1, soft_min=0, soft_max=0.2, step=0.01, decimals=3)
    f, got = _field(app, value=0.1, spec=spec)
    f.setFocus()
    for _ in range(7):
        QTest.keyClick(f, Qt.Key_Up)
    f.flush()
    assert got == [0.17]
    f.close()


def test_classic_selection_wears_the_active_colour():
    from orrunfx.app.stage.selection import sel_colour

    T.use_theme("classic")
    assert sel_colour("sel.line").name() == QColor(T.TOKENS["active"]).name()
    assert sel_colour("sel.keyline").alpha() == 0
    T.use_theme("stage")
    try:
        assert sel_colour("sel.line").name() == "#ffffff" and sel_colour("sel.keyline").alpha() > 200
    finally:
        T.use_theme("classic")
