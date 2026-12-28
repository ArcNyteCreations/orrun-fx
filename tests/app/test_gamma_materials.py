# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage materials: flat gray panels, raised boxes with a soft shadow, the slab and flat buttons, the 12 px and 32 px
floors, and the two typefaces."""

import re

import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx.app import fonts
from orrunfx.app import theme as T
from orrunfx.app.stage.components import FLOOR_PX, StageButton, ui_font
from orrunfx.app.stage.paint import colour, paint_card, paint_panel


def _lum(c: QColor) -> float:
    f = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in (c.redF(), c.greenF(), c.blueF())]
    return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]


def _contrast(a: QColor, b: QColor) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage_tokens(app):
    T.use_theme("stage")
    yield T.TOKENS
    T.use_theme("classic")


def _panel(paint=paint_panel, shot="#ffffff", **how) -> QImage:
    """A panel painted over a shot of one color (default white, the hardest for light words)."""
    img = QImage(240, 140, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(shot))
    p = QPainter(img)
    paint(p, how.pop("rect", QRectF(0, 0, 240, 140)), **how)
    p.end()
    return img


def test_a_panel_is_one_flat_gray_over_any_shot(stage_tokens):
    for shot in ("#ffffff", "#000000", "#33a0ff"):
        img = _panel(shot=shot)
        assert {img.pixel(x, y) for x in range(4, 236, 7) for y in range(4, 136, 7)} == {colour(stage_tokens["bg.panel"]).rgba()}
    for role in ("text.value", "text.key", "text.tertiary"):
        assert _contrast(QColor(stage_tokens[role]), QColor(stage_tokens["bg.panel"])) >= 4.5, role


def test_a_box_of_settings_stands_off_the_panel(stage_tokens):
    """The box that holds a group is a step lighter than the panel, with a soft shadow that is darkest under it."""
    bg = stage_tokens["bg.panel"]
    img = _panel(paint_card, shot=bg, rect=QRectF(20, 20, 200, 100))
    light = [QColor(img.pixel(120, y)).lightnessF() for y in range(140)]
    panel = QColor(bg).lightnessF()
    assert light[70] > panel  # the box
    assert light[121] < light[123] <= panel + 1e-3 and light[139] == pytest.approx(panel, abs=1e-3)  # the shadow fades out below it
    assert min(light[121:125]) <= min(light[15:19])


def test_focused_panel_has_a_white_edge(stage_tokens):
    plain, focused = _panel(), _panel(focused=True)
    assert QColor(focused.pixel(120, 0)).lightness() > QColor(plain.pixel(120, 0)).lightness() + 60
    assert focused.pixel(120, 70) == plain.pixel(120, 70)


def test_floors_12px_type_and_32px_targets(stage_tokens):
    assert min(T.TYPE_SCALE) == 12 == FLOOR_PX
    assert T.MIN_TARGET == 32
    for t in (T.CLASSIC, stage_tokens):
        assert all(v >= 12 for k, v in t.items() if k.startswith("size.") and k != "size.row")
    assert all(int(s) >= 12 for s in re.findall(r"font-size: (\d+)px", T.stylesheet()))
    assert ui_font("size.xs").pixelSize() >= 12
    for kind in ("slab", "flat"):
        hint = StageButton("Go", "Go", kind=kind).sizeHint()
        assert hint.height() >= 32 and hint.width() >= 32
    assert StageButton("", "Close the shelf").sizeHint().width() >= 32


def _button(kind, **state) -> QImage:
    b = StageButton("Model", "Model", kind=kind, checkable=True)
    b.resize(96, 32)
    if state.get("on"):
        b.setChecked(True)
    if state.get("down"):
        b.setDown(True)
    img = QImage(96, 32, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(T.TOKENS["bg.stage"]))
    b.render(img, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)  # over the stage, not the palette
    return img


def test_buttons_show_pressed_and_on(stage_tokens):
    amber = QColor(stage_tokens["latch.edge"])
    for kind in ("slab", "flat"):
        up, down, on = _button(kind), _button(kind, down=True), _button(kind, on=True)
        assert down != up and on != up, kind
        assert any(abs(QColor(on.pixel(48, y)).hue() - amber.hue()) < 12 and QColor(on.pixel(48, y)).saturation() > 100 for y in range(8)), kind
    assert _lum(QColor(_button("slab", down=True).pixel(80, 6))) < _lum(QColor(_button("slab").pixel(80, 6)))


def test_focus_is_amber_inside_white(stage_tokens, app):
    b = StageButton("Model", "Model", kind="flat")
    b.resize(96, 32)
    b.show()
    b.activateWindow()
    b.setFocus(Qt.TabFocusReason)
    app.processEvents()
    if not b.hasFocus():
        b.close()
        pytest.skip("no focus without an active window on this platform")
    img = QImage(96, 32, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(T.TOKENS["bg.stage"]))
    b.render(img, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)  # over the stage, not the palette
    b.close()
    # the flat face is only a little taller than its words, centred in the 32 px target: its top edge sits
    # lower with a taller fallback font (Windows), so look down the whole top half
    col = [QColor(img.pixel(48, y)) for y in range(0, 16)]
    assert any(c.lightness() > 230 and abs(c.red() - c.blue()) < 20 for c in col)  # white outline
    assert any(c.red() > 200 and c.blue() < 120 for c in col)  # amber ring


def test_icon_only_buttons_say_their_name(stage_tokens):
    b = StageButton("", "Wireframe view")
    assert b.name() == "Wireframe view" and b.accessibleName() == "Wireframe view"
    with pytest.raises(ValueError):
        StageButton("x", kind="round")


def test_stage_window_buttons_all_have_names_and_32px(stage_tokens, app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    try:
        buttons = [b for b in w.findChildren(StageButton) if b.isVisible()]
        assert buttons
        for b in buttons:
            assert b.name().strip(), b.objectName()
            if not b.text().strip() or len(b.text().strip()) <= 1:  # icon or glyph only: needs a tooltip
                assert b.toolTip(), b.objectName()
            assert b.height() >= 32, (b.text(), b.height())
        main_l = [*w.stage.verb_buttons.values(), *w.stage.tab_buttons.values(), w.stage.search_btn]
        assert all(b.kind == "slab" for b in main_l)
    finally:
        w.close()


def test_fonts_come_from_their_components(tmp_path, monkeypatch, app):
    from orrunfx.components import manifest

    by_id = {c.id: c for c in manifest.load()}
    for cid in fonts.FONTS:
        c = by_id[cid]
        assert c.licence == "OFL-1.1" and c.redistribute and c.bundle
        assert "orrunfx.app.fonts" in c.modules and any(f.path == "OFL.txt" for f in c.files)
    monkeypatch.setenv("ORRUNFX_FONT_INTER", str(tmp_path))
    monkeypatch.setenv("ORRUNFX_FONT_JETBRAINS_MONO", str(tmp_path / "missing"))
    (tmp_path / "broken.ttf").write_bytes(b"not a font")
    assert fonts.folders() == [tmp_path]
    assert fonts.load() == []  # a broken or missing font never stops the app


def test_stage_fonts_are_inter_and_jetbrains_mono(stage_tokens):
    assert stage_tokens["font.ui"].startswith("Inter")
    assert "JetBrains Mono" in stage_tokens["font.mono"].split(",")[0]
    f = ui_font("size.sm")
    assert f.families()[0] == "Inter"
