# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 1, materials (design bible "Orrun FX design bible (Gamma)", 2026-12-13): the glass rim, text bed
and cut-glass chamfers, the slab and flat buttons, the 12 px and 32 px floors, and the two typefaces."""

import re

import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx.app import fonts
from orrunfx.app import theme as T
from orrunfx.app.stage.components import FLOOR_PX, StageButton, ui_font
from orrunfx.app.stage.glass import chamfer_path, inset_path, paint_glass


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


def _glass(w=240, h=140, shot=None, behind=True, focused=False) -> QImage:
    """Paint glass over a flat shot of one colour (default white: the bright-scene worst case)."""
    shot = QColor("white") if shot is None else shot
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(shot)
    p = QPainter(img)
    small = QImage(16, 16, QImage.Format_ARGB32_Premultiplied)
    small.fill(shot)
    paint_glass(p, QRectF(0, 0, w, h), "drawer", focused, behind=(small, QRectF(0, 0, 16, 16)) if behind else None)
    p.end()
    return img


def test_text_on_the_bed_reads_over_a_white_shot(stage_tokens):
    """The judges' main required change: words sit on a bed of about 88 %, readable over any scene."""
    img = _glass()
    bed = QColor(img.pixel(120, 70))
    for role in ("text.value", "text.key", "text.tertiary"):
        assert _contrast(QColor(stage_tokens[role]), bed) >= 4.5, role
    assert _contrast(QColor(stage_tokens["text.tertiary"]), bed) >= 6.0  # judges measured 7.7:1 on the mockup


def test_no_grain_on_the_glass(stage_tokens):
    """Bible "No decoration": no noise on the bed. The obsidian body (owner 2026-12-20) adds broad flow bands, a
    top gloss and one streak, so along a row the colour drifts smoothly and turns only a few times (the old frost
    had a noise tile, which jumps up and down from pixel to pixel)."""
    img = _glass(shot=QColor("#203040"))
    for y in range(30, 110, 7):
        row = [QColor(img.pixel(x, y)).lightness() for x in range(40, 200)]
        steps = [b - a for a, b in zip(row, row[1:]) if b != a]
        assert all(abs(d) <= 1 for d in steps), y
        turns = sum(1 for a, b in zip(steps, steps[1:]) if (a > 0) != (b > 0))
        assert turns <= 16, (y, turns)  # broad bands and rounding, not grain (a noise tile turns ~80 times)


def test_rim_is_glass_not_steel_and_lit_from_the_top_left(stage_tokens):
    img = _glass(shot=QColor("#101820"))
    top, bottom = QColor(img.pixel(120, 0)), QColor(img.pixel(120, 139))
    left, right = QColor(img.pixel(0, 70)), QColor(img.pixel(239, 70))
    assert _lum(top) > _lum(bottom) and _lum(left) > _lum(right)
    for c in (top, left):  # glass catching light: cool and near neutral, never a steel grey band or cyan
        assert c.blue() >= c.red() and c.saturationF() < 0.35
    band = QColor(img.pixel(120, 3))  # the pale band sits between the outer line and the bed
    bed = QColor(img.pixel(120, 70))
    assert _lum(band) > _lum(bed)
    assert "steel" not in "".join(k for k in stage_tokens if k.startswith(("rim.", "facet.")))


def test_chamfers_are_cut_glass_top_left_lit_bottom_right_shaded(stage_tokens):
    img = _glass(shot=QColor("#101820"))
    c = stage_tokens["chamfer"]
    assert QColor(img.pixel(1, 1)) == QColor("#101820")  # the cut corners show the shot
    assert QColor(img.pixel(238, 138)) == QColor("#101820")
    tl = QColor(img.pixel(round(c / 2) + 2, round(c / 2) + 2))  # on the top-left facet
    br = QColor(img.pixel(239 - round(c / 2) - 2, 139 - round(c / 2) - 2))
    assert _lum(tl) > _lum(br)
    assert QColor(img.pixel(238, 1)) != QColor("#101820")  # the other two corners are square


def test_blur_falls_back_to_a_plain_tint(stage_tokens):
    a, b = _glass(behind=False), _glass(behind=False, shot=QColor("black"))
    ca, cb = QColor(a.pixel(120, 70)), QColor(b.pixel(120, 70))  # no backdrop: the shot barely shows through
    assert max(abs(ca.red() - cb.red()), abs(ca.green() - cb.green()), abs(ca.blue() - cb.blue())) <= 4
    assert QColor(a.pixel(120, 5)) != QColor("white")


def test_focused_panel_is_white_not_cyan(stage_tokens):
    plain, focused = _glass(shot=QColor("#101820")), _glass(shot=QColor("#101820"), focused=True)
    diff = [QColor(focused.pixel(120, y)) for y in range(0, 12) if focused.pixel(120, y) != plain.pixel(120, y)]
    assert diff, "focus changes the rim"
    assert all(abs(c.red() - c.blue()) < 40 for c in diff), "no cyan on panels"


def test_inset_path_keeps_the_45_degree_cut():
    r = QRectF(0, 0, 200, 100)
    inner = inset_path(r, 10, 6)
    assert inner.boundingRect() == QRectF(6, 6, 188, 88)
    assert not inner.contains(QRectF(6, 6, 2, 2).center())  # still cut
    assert chamfer_path(r, 10).contains(inner.boundingRect().center())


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


def test_press_is_felt_at_once(stage_tokens):
    """Bible: the face drops a pixel, its top highlight goes dark and its fill deepens. No cyan (live data only)."""
    for kind in ("slab", "flat"):
        up, down = _button(kind), _button(kind, down=True)
        assert _lum(QColor(down.pixel(70, 16))) <= _lum(QColor(up.pixel(70, 16)))
        for y in range(32):
            c = QColor(down.pixel(70, y))
            assert not (c.blue() > 150 and c.red() < 100), "pressed is never cyan"
    slab_up, slab_down = _button("slab"), _button("slab", down=True)
    assert _lum(QColor(slab_down.pixel(48, 2))) < _lum(QColor(slab_up.pixel(48, 1)))


def test_latched_is_steel_with_an_amber_square(stage_tokens):
    """Latched buttons are steel blue with an amber square in them, slab and flat alike (the owner approved the steel of
    mockup v4 on 2026-12-23; plain grey before, 2026-12-14)."""
    amber = QColor(stage_tokens["latch.mark"])
    m = stage_tokens["latch.mark.size"]
    for kind in ("slab", "flat"):
        on, off = _button(kind, on=True), _button(kind)
        assert QColor(on.pixel(6 + m // 2, 16)) == amber
        assert QColor(off.pixel(6 + m // 2, 16)) != amber
        steel = QColor(on.pixel(80, 8))
        assert 10 < steel.blue() - steel.red() < 50 and steel.lightness() > QColor(off.pixel(80, 8)).lightness()
    assert QColor(stage_tokens["state.warning"]).hue() - amber.hue() >= 12  # warnings are yellow, apart from amber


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
    monkeypatch.setenv("ORRUNFX_FONT_RAJDHANI", str(tmp_path))
    monkeypatch.setenv("ORRUNFX_FONT_JETBRAINS_MONO", str(tmp_path / "missing"))
    (tmp_path / "broken.ttf").write_bytes(b"not a font")
    assert fonts.folders() == [tmp_path]
    assert fonts.load() == []  # a broken or missing font never stops the app


def test_stage_fonts_are_rajdhani_and_jetbrains_mono(stage_tokens):
    assert stage_tokens["font.ui"].startswith("Rajdhani")
    assert "JetBrains Mono" in stage_tokens["font.mono"].split(",")[0]
    f = ui_font("size.sm")
    assert f.families()[0] == "Rajdhani" and f.weight() == f.Weight.DemiBold
