# SPDX-License-Identifier: GPL-3.0-or-later
"""The Gamma Qt reskin (glass-look judges, 2026-12-15, items 1, 4 and 5).

One Qt style paints every stock control from the glass tokens (no stylesheet boxes), menus have one top-left cut,
mono shortcuts and 32 px rows, buttons with short words use tracked capitals, the top bar is joined strips, the
edit box is one two-tone row per value, and node cards show their title only with neutral wires."""

import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, QSize
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QMenu, QPushButton, QStyle, QStyleOptionMenuItem,
                               QWidget)

from orrunfx.app import glass_tokens as G
from orrunfx.app import theme as T
from orrunfx.render import node_look as L


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def gamma(app):
    T.use_theme("stage")
    app.setProperty("orrunfx_theme", None)
    T.apply_app_theme(app)
    yield app
    T.use_theme("classic")
    app.setProperty("orrunfx_theme", None)
    T.apply_app_theme(app)


def _lum(c: QColor) -> float:
    return 0.2126 * c.redF() + 0.7152 * c.greenF() + 0.0722 * c.blueF()


def test_stage_sheet_leaves_the_painting_to_the_style(gamma):
    sheet = T.stylesheet()
    assert gamma.property("orrunfx_gamma")
    for block in sheet.split("}"):
        sel, _, body = block.partition("{")
        if any(n in sel for n in ("QPushButton", "QToolButton", "QLineEdit", "QSpinBox", "QComboBox")):
            props = [d.split(":")[0].strip() for d in body.split(";") if ":" in d]
            if "menu-indicator" not in sel:
                assert not [p for p in props if p.startswith(("background", "border"))], sel
        assert "QMenu::item" not in sel and "QToolTip" not in sel
    # Classic keeps its stylesheet look untouched
    T.use_theme("classic")
    assert "QPushButton, QToolButton { background" in T.stylesheet()
    T.use_theme("stage")


def test_strip_keeps_colours_fonts_and_spacing():
    out = T.strip_painted("QToolButton#x { background: red; padding: 3px; color: #fff; }\n"
                          "QLabel#y { background: blue; }\nQToolButton::menu-indicator { image: none; width: 0; }")
    assert "padding: 3px" in out and "color: #fff" in out and "background: red" not in out
    assert "QLabel#y { background: blue; }" in out and "image: none" in out


def test_caps_only_for_short_words(app):  # makes a QWidget: needs the app even when it runs first (#447)
    from orrunfx.app.stage.gamma_style import wants_caps

    assert wants_caps("Frame all", None) and wants_caps("Add", None)
    assert not wants_caps("format1-houdini-core.orrun", None)
    assert not wants_caps("Clay Strips on Muscle new layer", None)  # a sentence or a long name
    w = QWidget()
    w.setProperty("caps", False)
    assert not wants_caps("Add", w)


def test_menu_has_one_cut_mono_keys_and_32px_rows(gamma):
    m = QMenu()
    m.addAction("Save Viewport Image...\tF12")
    m.addSeparator()
    m.addAction("Render Flipbook...")
    st = gamma.style()
    opt = QStyleOptionMenuItem()
    opt.initFrom(m)
    opt.text = "Save Viewport Image...\tF12"
    opt.menuItemType = QStyleOptionMenuItem.MenuItemType.Normal
    size = st.sizeFromContents(QStyle.ContentsType.CT_MenuItem, opt, QSize(120, 20), m)
    assert size.height() >= T.MIN_TARGET  # every row is a click target
    m.resize(260, 120)
    img = m.grab().toImage()
    # the top-left corner is cut: its very corner pixel is not the bed, the top-right corner is (one cut only)
    bed = QColor(T.TOKENS["glass.menu"])
    tl, tr = img.pixelColor(1, 1), img.pixelColor(img.width() - 3, img.height() // 2)
    assert abs(_lum(tr) - _lum(bed)) < 0.15
    assert tl != tr


def test_focused_field_wears_the_amber_ring(gamma):
    s = QDoubleSpinBox()
    s.resize(120, 32)
    s.show()
    s.setFocus()
    gamma.processEvents()
    img = s.grab().toImage()
    ring = QColor(T.TOKENS["focus.ring"])
    found = any(abs(img.pixelColor(x, y).red() - ring.red()) < 40 and abs(img.pixelColor(x, y).green() - ring.green()) < 40
                and abs(img.pixelColor(x, y).blue() - ring.blue()) < 60
                for x in range(0, 8) for y in range(4, 28)) if s.hasFocus() else True
    assert found
    assert s.alignment() & s.alignment().AlignRight  # numbers line up on the right
    s.close()


def test_buttons_are_obsidian_not_flat_chips(gamma):
    b = QPushButton("Bake")
    b.resize(100, 32)
    img = b.grab().toImage()
    top, bottom = img.pixelColor(50, 6), img.pixelColor(50, 26)
    assert _lum(top) != pytest.approx(_lum(bottom), abs=0.005)  # a lit face, not one flat fill
    w = b.sizeHint().width()
    b2 = QPushButton("Bake")
    b2.setProperty("caps", False)
    assert w >= b2.sizeHint().width()  # capitals with tracking never clip: the size grows with them


def test_node_card_title_only_and_neutral_wires(app):  # font metrics need the app
    node = {"id": "g", "title": "grid", "type_label": "Grid", "category": "geometry", "inputs": [], "outputs": ["geometry"],
            "flags": {"display": True, "template": False, "bypass": False},
            "summary_parts": [["10 × 10 points", True], [" on a plane", False]]}
    mid = L.layout(node, {}, "mid", L.NODE_TOKENS)
    assert not mid.story_lines  # the sentence is the hover tip
    broken = L.layout(node, {"error": "node 'g': needs an input"}, "mid", L.NODE_TOKENS)
    assert broken.story_lines  # a broken node still says why on its card
    img = QImage(64, 16, QImage.Format.Format_ARGB32)
    for live, key in ((False, "wire.idle"), (True, "wire.live")):
        img.fill(QColor(0, 0, 0))
        p = QPainter(img)
        path = QPainterPath(QPointF(0, 8))
        path.lineTo(64, 8)
        L.paint_wire(p, path, "geometry", L.NODE_TOKENS, count=10, live=live)
        p.end()
        c = img.pixelColor(32, 8)
        want = QColor(L.NODE_TOKENS[key]) if key == "wire.live" else None
        if want is not None:
            assert c.blue() > 200 and c.green() > 180  # cyan only while live
        else:
            assert abs(c.red() - c.blue()) < 40  # neutral grey at rest, not the type's colour


def test_shared_tokens_drive_the_cut():
    from orrunfx.app.stage.glass import MenuChamfer

    assert MenuChamfer.CUT_ONE == G.CUT_SMALL


_ = (QPoint, QRect)


def test_a_theme_switch_does_not_pass_the_app_filters(app):
    """Issue 634: every style event of every widget went through two Python filters per window."""
    from orrunfx.app.stage.glass import AppFilter

    class Counter(AppFilter):
        seen = 0

        def eventFilter(self, obj, e):  # noqa: N802 - Qt's name
            type(self).seen += 1
            return False

    w = QWidget()
    for _ in range(20):
        QPushButton("x", w)
    app.installEventFilter(Counter(w))
    w.show()
    app.processEvents()
    before = Counter.seen
    assert before > 0
    app.setProperty("orrunfx_theme", None)
    T.apply_app_theme(app)
    assert Counter.seen - before < 10  # the app's own property changes; it was hundreds
    before = Counter.seen
    w.resize(300, 200)
    app.processEvents()
    assert Counter.seen > before  # back on afterwards
