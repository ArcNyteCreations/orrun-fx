# SPDX-License-Identifier: GPL-3.0-or-later
"""Every pop-up window has the app's one frame (stage/dialogs.py)."""

import re
from pathlib import Path

import orrunfx
import pytest
from orrunfx.app.stage import dialogs as D
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLineEdit

SRC = Path(orrunfx.__file__).parent


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def answer(act):
    """``act`` on the pop-up once it is open."""
    QTimer.singleShot(0, lambda: act(QApplication.activeModalWidget()))


def test_no_plain_system_box_is_made_anywhere():
    plain = re.compile(r"QMessageBox|QInputDialog|QColorDialog|QProgressDialog")
    assert [str(p) for p in SRC.rglob("*.py") if p.name != "dialogs.py" and plain.search(p.read_text(encoding="utf-8"))] == []
    bare = re.compile(r"class (\w+)\(QDialog\)|= QDialog\(")
    found = [m.group(0) for p in SRC.rglob("*.py") if p.name != "dialogs.py" for m in bare.finditer(p.read_text(encoding="utf-8"))]
    assert found == ["class RenderView(QDialog)"], "the render's window is a window of its own, with minimise and maximise"


def test_questions_give_the_button_pressed(app):
    rows = [("save", "Save", "main"), ("drop", "Don't Save", "danger"), ("no", "Cancel", "cancel")]
    for key, want in (("save", "save"), ("drop", "drop"), ("no", None)):
        answer(lambda d, k=key: d.keys[k].click())
        assert D.choose(None, "Save Changes", "Save?", rows) == want
    answer(lambda d: QTest.keyClick(d, Qt.Key.Key_Escape))
    assert D.choose(None, "Save Changes", "Save?", rows) is None
    answer(lambda d: QTest.keyClick(d, Qt.Key.Key_Return))
    assert D.choose(None, "Save Changes", "Save?", rows) == "save"
    answer(lambda d: d.close_btn.click())
    assert D.ask_save(None, "Save Changes", "Save?") == "cancel"


def test_only_the_button_that_goes_ahead_is_filled(app):
    d = D.Message(None, "Delete Preset", "Delete it?", [("go", "Delete", "danger"), ("no", "Cancel", "cancel")])
    d.show()
    assert d.keys["go"].property("role") == "danger" and d.keys["go"].isDefault() and not d.keys["no"].property("role")
    d.close()
    n = D.NameBox(None, "Save View", "Name", "View 1", "Save")
    n.show()
    assert [b.property("role") for b in n.box.buttons()].count("main") == 1 and n.ok.property("role") == "main"
    n.close()


def test_a_name_and_a_number(app):
    answer(lambda d: (d.edit.setText("  Crate "), QTest.keyClick(d.edit, Qt.Key.Key_Return)))
    assert D.ask_name(None, "Rename", "Name", "Box") == "Crate"
    answer(lambda d: d.reject())
    assert D.ask_name(None, "Rename", "Name", "Box") is None
    d = D.NameBox(None, "Rename", "Name", "")
    assert not d.ok.isEnabled()
    assert D.NameBox(None, "Marker", "Name", "", empty=True).ok.isEnabled()
    answer(lambda d: (d.edit.setValue(85), d.accept()))
    assert D.ask_number(None, "Focal Length", "Focal length", 50, 1, 1000) == 85


def test_the_frame_keeps_its_contents_below_the_title(app):
    d = D.NameBox(None, "Save View", "Name", "View 1")
    d.show()
    app.processEvents()
    assert d.windowFlags() & Qt.WindowType.FramelessWindowHint and d._title.text() == "Save View"
    assert min(w.mapTo(d, w.rect().topLeft()).y() for w in (*d.findChildren(QLineEdit), *d.findChildren(QDialogButtonBox))) >= D.HEAD
    d.close()
    e = D.StageDialog(None, framed=False)
    assert isinstance(e, QDialog) and not e.windowFlags() & Qt.WindowType.FramelessWindowHint
