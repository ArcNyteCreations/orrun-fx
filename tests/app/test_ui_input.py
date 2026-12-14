# SPDX-License-Identifier: GPL-3.0-or-later
"""The hands-on judges' mouse and keyboard (app/ui_input.py): clicks, keys, typing, menus at the pointer,
drags, the wheel and window pictures reach the widgets at the points dump_ui prints, through the live link."""

import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtGui import QCursor, QKeySequence, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QLineEdit,
    QMenu,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt  # noqa: E402

from orrunfx.app.ui_input import InputError, UiInput, parse_key  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Board(QWidget):
    def __init__(self):
        super().__init__()
        self.resize(400, 300)
        lay = QVBoxLayout(self)
        self.button = QPushButton("Go")
        self.field = QLineEdit()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        for w in (self.button, self.field, self.slider):
            lay.addWidget(w)
        self.clicks = []
        self.button.clicked.connect(lambda: self.clicks.append("go"))
        self.menu = QMenu(self)
        self.menu.addAction("Rigid Box", lambda: self.clicks.append("box"))
        self.undo = []
        QShortcut(QKeySequence("Ctrl+Z"), self, lambda: self.undo.append(1))
        QShortcut(QKeySequence("Shift+A"), self, lambda: self.menu.popup(QCursor.pos()))
        self.show()


def centre(board, w):
    return w.mapTo(board, w.rect().center())


def test_keys_parse_like_the_linux_harness():
    assert parse_key("ctrl+z") == (Qt.Key_Z, Qt.ControlModifier)
    assert parse_key("Escape")[0] == Qt.Key_Escape
    assert parse_key("Return")[0] == Qt.Key_Return
    assert parse_key("shift+a") == (Qt.Key_A, Qt.ShiftModifier)
    assert parse_key("F3")[0] == Qt.Key_F3
    assert parse_key("space")[0] == Qt.Key_Space
    with pytest.raises(InputError):
        parse_key("hyper+q")
    with pytest.raises(InputError):
        parse_key("notakey")


def test_click_type_keys_and_menus_at_the_pointer(app, tmp_path):
    b = Board()
    hands = UiInput(b, tmp_path)
    real_pos = QCursor.pos
    try:
        QCursor.pos = staticmethod(lambda *_a: hands.pointer_pos())
        p = centre(b, b.button)
        assert hands.click(p.x(), p.y())["ok"]
        assert b.clicks == ["go"]
        f = centre(b, b.field)
        hands.click(f.x(), f.y())
        hands.type("heavy box")
        assert b.field.text() == "heavy box"
        hands.click(p.x(), p.y())  # out of the field: there Ctrl+Z is the field's own undo, as for a person
        hands.key("ctrl+z")
        assert b.undo == [1]
        hands.hover(100, 40, wait=0)
        r = hands.key("shift+a")
        assert r["popup_open"]
        assert b.menu.isVisible()
        item = b.menu.mapToGlobal(b.menu.actionGeometry(b.menu.actions()[0]).center())
        local = b.mapFromGlobal(item)
        if 0 <= local.x() < b.width() and 0 <= local.y() < b.height():  # the menu opened at the driver's pointer
            hands.click(local.x(), local.y())
            assert b.clicks[-1] == "box"
        else:
            hands.key("Escape")
        assert not b.menu.isVisible()
    finally:
        QCursor.pos = real_pos


def test_drag_wheel_resize_and_picture(app, tmp_path):
    b = Board()
    hands = UiInput(b, tmp_path)
    s = b.slider
    a = s.mapTo(b, s.rect().topLeft())
    y = a.y() + s.height() // 2
    hands.drag(a.x() + 3, y, a.x() + s.width() - 3, y)
    assert s.value() > 50
    before = s.value()
    hands.scroll(a.x() + s.width() // 2, y, "down", 3)
    assert s.value() != before
    with pytest.raises(InputError):
        hands.click(5000, 5)
    shot = hands.shot(str(tmp_path / "board.png"))
    assert (shot["width"], shot["height"]) == (b.width(), b.height())
    assert os.path.getsize(shot["image"]) > 0
    assert hands.resize(800, 600)["width"] == 800


def test_input_tools_only_with_agent_input(app, tmp_path):
    from orrunfx.app.main_window import MainWindow
    from orrunfx.mcp import live

    plain = MainWindow()
    plain.start_agent_link(path=tmp_path / "plain.json")
    try:
        assert "ui_click" not in plain.agent_link.server.extra
    finally:
        plain.stop_agent_link()
        plain.close()
    w = MainWindow()
    w.show()
    w.start_agent_link(path=tmp_path / "live.json", ui_input=True)
    try:
        client = live.find_live(tmp_path / "live.json")
        assert {"ui_click", "ui_key", "ui_type", "ui_shot"} <= set(client.info()["tools"])
        box: dict = {}
        t = threading.Thread(target=lambda: box.update(r=client.call("ui_shot", {"path": str(tmp_path / "w.png")})))
        t.start()
        while t.is_alive():
            app.processEvents()
            t.join(0.02)
        assert box["r"]["width"] == w.width()
    finally:
        w.stop_agent_link()
        w.close()


def test_dump_lists_an_open_combo_boxs_choices(app, tmp_path):
    from PySide6.QtWidgets import QComboBox

    from orrunfx.app.ui_dump import dump

    b = Board()
    combo = QComboBox(b)
    combo.addItems(["cotton", "silk", "denim"])
    combo.move(10, 250)
    combo.show()
    hands = UiInput(b, tmp_path)
    c = combo.mapTo(b, combo.rect().center())
    hands.click(c.x(), c.y())
    text = dump(b, coords=True)["text"]
    assert "item 'silk'" in text and "@" in text.split("item 'silk'")[1].split("\n")[0]
    hands.key("Escape")


def test_dump_lists_graph_nodes_with_click_points(app):
    from PySide6.QtWidgets import QGraphicsRectItem, QGraphicsScene, QGraphicsView

    from orrunfx.app.ui_dump import dump

    b = Board()
    scene = QGraphicsScene()
    item = QGraphicsRectItem(0, 0, 80, 30)
    item.node = {"title": "Fluid Solver", "type": "fluid_solver"}
    scene.addItem(item)
    view = QGraphicsView(scene, b)
    view.resize(300, 200)
    view.show()
    text = dump(b, coords=True)["text"]
    assert "node 'Fluid Solver' (fluid_solver) @" in text
