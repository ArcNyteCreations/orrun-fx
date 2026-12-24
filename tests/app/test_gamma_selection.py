# SPDX-License-Identifier: GPL-3.0-or-later
"""Selection marks and the scrub field (design bible "Selection").

White + keyline + brackets on the selection, the many-selected form, and scrub fields that drag, step (Shift for more)
and type, with a neutral grey fill bar."""

import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx.app import theme as T
from orrunfx.app.theme import MIN_TARGET
from orrunfx.core import params as P
from orrunfx.app.stage.editbox import ScrubField
from orrunfx.app.stage.selection import (
    MANY,
    SelectionMarks,
    group_rect,
    marked,
)

@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage_theme(app):
    T.use_theme("stage")
    yield
    T.use_theme("classic")


# -- the many-selected form (designed before building: re-judge) -------------------------------------------------
def _marks_image(rects, app) -> QImage:
    host = QWidget()
    host.resize(800, 600)
    m = SelectionMarks(host)
    m.setGeometry(host.rect())
    m.set_marks(rects, None)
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
