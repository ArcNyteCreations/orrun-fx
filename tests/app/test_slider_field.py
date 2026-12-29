# SPDX-License-Identifier: GPL-3.0-or-later
"""Number fields with a drag slider and a number that can be typed (app/slider_field.py), and the boxes that group
settings (app/widgets.py)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel, QLineEdit, QSlider, QVBoxLayout, QWidget  # noqa: E402

from orrunfx.app import slider_field as SF  # noqa: E402
from orrunfx.app.widgets import ChoiceBox, PropPanel, box_up, section_head  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def field(app):
    s = QDoubleSpinBox()
    s.setRange(-100.0, 100.0)
    s.setValue(2.0)
    SF.slider(s, 0.0, 10.0)
    s.resize(300, 26)
    s.show()
    app.processEvents()
    s.sent = []
    s.editingFinished.connect(lambda: s.sent.append(s.value()))
    yield s
    s.close()


def _x(s, value):
    track, _ = SF.split(s.rect(), s)
    return QPoint(round(SF.knob_x(track, value / 10.0)), s.height() // 2)


def test_a_drag_moves_the_value_and_is_sent_once(field):
    QTest.mousePress(field, Qt.LeftButton, pos=_x(field, 2.0))
    for v in (3.0, 5.0, 7.0):
        QTest.mouseMove(field, _x(field, v))
    assert field.value() == pytest.approx(7.0, abs=0.1) and not field.sent  # the number follows the knob
    QTest.mouseRelease(field, Qt.LeftButton, pos=_x(field, 7.0))
    assert field.sent == [field.value()]


def test_escape_gives_a_drag_up(field):
    QTest.mousePress(field, Qt.LeftButton, pos=_x(field, 2.0))
    QTest.mouseMove(field, _x(field, 8.0))
    QTest.keyClick(field, Qt.Key_Escape)
    assert field.value() == 2.0 and not field.sent
    QTest.mouseRelease(field, Qt.LeftButton, pos=_x(field, 8.0))
    assert field.value() == 2.0


def test_a_typed_number_may_go_past_the_slider(field):
    edit = field.findChild(QLineEdit)
    edit.selectAll()
    QTest.keyClicks(edit, "42")
    QTest.keyClick(edit, Qt.Key_Return)
    assert field.value() == 42.0 and SF.fraction(field) == 1.0


def test_a_narrow_field_is_a_plain_number(field):
    field.resize(90, 26)
    assert SF.split(field.rect(), field) is None


def test_a_number_typed_beside_a_qslider_moves_it_as_one_drag(app):
    s, heard = QSlider(Qt.Horizontal), []
    s.setRange(0, 100)
    box = SF.NumberBox(s, words=lambda x: f"{x}%")
    s.sliderReleased.connect(lambda: heard.append(s.value()))
    assert box.text() == "0%"
    box.selectAll()
    QTest.keyClicks(box, "35")
    QTest.keyClick(box, Qt.Key_Return)
    assert s.value() == 35 and heard == [35]


def test_a_typed_length_is_read_in_the_unit_it_shows():
    assert SF.number_in("12", "8 cm") == pytest.approx(0.12) and SF.number_in("12 mm", "8 cm") == pytest.approx(0.012)
    assert SF.number_in("words") is None


def test_every_heading_becomes_a_box(app):
    page = QWidget()
    v = QVBoxLayout(page)
    top, a, b, c = QLabel("top"), QLabel("a"), QLabel("b"), QLabel("c")
    for w in (top, section_head("First"), a, b, section_head("Second"), c):
        v.addWidget(w)
    v.addStretch(1)
    box_up(v)
    boxes = [v.itemAt(i).widget() for i in range(v.count()) if isinstance(v.itemAt(i).widget(), PropPanel)]
    assert len(boxes) == 2 and v.itemAt(0).widget() is top
    assert boxes[0].isAncestorOf(a) and boxes[0].isAncestorOf(b) and boxes[1].isAncestorOf(c) and not boxes[1].isAncestorOf(a)


def test_a_choice_shows_names_and_gives_keys(app):
    box = ChoiceBox(["catmull_rom", "linear"], "linear", "")
    assert box.key() == "linear" and box.currentText() == "Linear"
    box.put("catmull_rom")
    assert box.key() == "catmull_rom" and "_" not in box.currentText()


def test_the_text_over_the_track_still_drags_the_slider(app):
    """Until Qt placed the text beside the track it lay over it, and a drag there moved a third as far (testers, round ten)."""
    from orrunfx.app.main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setRange(0.0, 1.0)
    s.setSingleStep(0.01)
    s.setValue(0.35)
    s.resize(227, 24)
    SF.slider(s, 0.0, 1.0)
    s.show()
    track = SF.split(s.rect(), s)[0]
    x = round(SF.knob_x(track, 0.35))
    line = s.lineEdit()
    line.setGeometry(s.rect())
    QTest.mousePress(line, Qt.MouseButton.LeftButton, pos=QPoint(x, 12))
    QTest.mouseMove(line, QPoint(x + 50, 12))
    QTest.mouseRelease(line, Qt.MouseButton.LeftButton, pos=QPoint(x + 50, 12))
    assert abs(s.value() - 0.35 - 50 / track.width()) < 0.05
