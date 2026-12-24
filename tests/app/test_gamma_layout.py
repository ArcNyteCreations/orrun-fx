# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 2: the layout (design bible "Layout", BUILD_PLAN phase 2 and the re-judge items it accepted).

The main glass L top left (toolbar arm + verb leg with sideways words), its mirror bottom right (view info,
mini ruler, frame and Play on the arm; view modes on the leg), a frameless view, the horizontal tool shelf, the
1366 x 768 fold to icon legs, the centre-third rule, focus order, 200 % zoom, forced colours, and the glass
holding up over a bright, busy shot."""

import pytest
from orrunfx_testing import wait_until
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPalette, QRegion
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton

from orrunfx.app import theme as T
from orrunfx.app.main_window import SHADINGS, MainWindow
from orrunfx.app.stage.components import StageButton
from orrunfx.app.stage.glass import inset_polygon, l_points, luminance, paint_glass, polygon_path
from orrunfx.app.stage.window import COMPACT_W


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _window(app, w, h):
    win = MainWindow(layout="stage")
    win.show()
    app.processEvents()
    win.resize(w, h)  # after show: showing restores the saved window size
    for _ in range(5):
        app.processEvents()
    return win


@pytest.fixture
def small(app):
    w = _window(app, 1366, 768)
    yield w
    w.close()
    T.use_theme("classic")


@pytest.fixture
def wide(app):
    w = _window(app, 1920, 1080)
    yield w
    w.close()
    T.use_theme("classic")


def _region(widget) -> QRegion:
    """Where a part really is on the viewport: its mask (an L) or its box."""
    m = widget.mask()
    r = m if not m.isEmpty() else QRegion(widget.rect())
    return r.translated(widget.pos())


def test_l_outline_cuts_only_top_left_and_bottom_right():
    """Both Ls: every 45 degree edge faces top left or bottom right (bible: chamfers TL + BR only)."""
    for corner in ("tl", "br"):
        pts = l_points(600, 300, corner, 48, 46, 18)
        diag = 0
        for i, a in enumerate(pts):
            b = pts[(i + 1) % len(pts)]
            dx, dy = b.x() - a.x(), b.y() - a.y()
            if abs(dx) > 1e-6 and abs(dy) > 1e-6:
                diag += 1
                assert abs(abs(dx) - abs(dy)) < 1e-6, "cuts are 45 degrees"
                # clockwise: up-right = a top-left facet, down-left = a bottom-right facet; never the other two
                assert (dx > 0 and dy < 0) or (dx < 0 and dy > 0), (corner, a, b)
        assert diag == 4  # the outer corner, both ends and the inner corner
        path = polygon_path(pts)
        if corner == "tl":
            assert path.contains(QPointF(300, 20)) and path.contains(QPointF(20, 200))
            assert not path.contains(QPointF(300, 200)), "the inside of the L is the shot"
        else:
            assert path.contains(QPointF(300, 280)) and path.contains(QPointF(580, 100))
            assert not path.contains(QPointF(300, 100))


def test_inset_polygon_keeps_the_shape():
    sq = [QPointF(0, 0), QPointF(10, 0), QPointF(10, 10), QPointF(0, 10)]
    got = [(round(p.x(), 6), round(p.y(), 6)) for p in inset_polygon(sq, 1)]
    assert got == [(1, 1), (9, 1), (9, 9), (1, 9)]
    pts = l_points(400, 200, "tl", 48, 46, 18)
    inner = polygon_path(inset_polygon(pts, 3))
    outer = polygon_path(pts)
    assert all(outer.contains(p) for p in inset_polygon(pts, 3)) and inner.boundingRect().width() < 400


def test_main_l_holds_toolbar_and_verbs_and_lets_the_shot_through(wide, app):
    st = wide.stage
    ml, vl = st.main_l, st.view_l
    assert ml.parent() is wide.viewport and vl.parent() is wide.viewport
    assert ml.pos() == QPoint(8, 8)
    arm, leg = ml.arm.geometry(), ml.leg.geometry()
    for b in (st.menu_btn, st.add_btn, st.undo_btn, st.redo_btn, st.search_btn, *st.drawer_buttons.values()):
        assert b.parent() is ml.arm and ml.arm.rect().contains(b.geometry()), b.text()
    for b in st.verb_buttons.values():
        assert b.parent() is ml.leg
    assert arm.left() >= ml.leg_w and leg.top() >= ml.arm_h
    # outside the L (its inner corner) the mask lets clicks reach the shot
    assert not ml.mask().contains(QPoint(ml.width() - 4, ml.height() - 4))
    assert ml.mask().contains(QPoint(ml.width() // 2, 20)) and ml.mask().contains(QPoint(20, ml.height() // 2))
    # the mirror sits bottom right; arm: camera, selection, cook state, cache, ruler, frame, Play
    v = wide.viewport
    assert vl.geometry().right() == v.width() - 9 and vl.geometry().bottom() == v.height() - 9
    for w in (st.cam_label, st.chip, st.cook_label, st.cache_label, st.ruler, st.frame_btn, st.play_btn):
        assert w.parent() is vl.arm and w.isVisible()
    assert list(st.view_buttons) == [k for k, *_ in SHADINGS]
    assert all(b.parent() is vl.leg for b in st.view_buttons.values())
    # the two Ls never close into a frame around the view: the bottom arm starts a fifth in
    assert vl.x() >= int(v.width() * 0.2) - 1
    assert not _region(ml).intersects(_region(vl))


WORDS_PX = 163  # "Light: Default studio" in the Stage's DejaVu Sans fallback


def _widen(monkeypatch, percent: int) -> None:
    """Every UI font drawn `percent` % as wide as DejaVu Sans (WORDS_PX), whichever font this machine has."""
    from orrunfx.app.stage.components import ui_font

    T.use_theme("stage")
    natural = QFontMetrics(ui_font()).horizontalAdvance("Light: Default studio")
    stretch = max(1, round(WORDS_PX * percent / natural))
    set_px = QFont.setPixelSize

    def wider(font, px):
        set_px(font, px)
        font.setStretch(stretch)

    monkeypatch.setattr(QFont, "setPixelSize", wider)


@pytest.mark.parametrize("stretch", [100, 160])
def test_the_light_gives_up_its_name_before_the_arm_reaches_left(app, monkeypatch, stretch):
    """A PC without the UI font draws wider words (the Windows CI machines): the light button
    shortens, so the bottom arm still starts a fifth in."""
    _widen(monkeypatch, stretch)
    win = _window(app, 1920, 1080)
    try:
        st = win.stage
        st.set_light("Default studio", True)
        assert st.view_l.x() == int(win.viewport.width() * 0.2)
        assert st.light_btn.width() >= T.MIN_TARGET and st.light_btn.accessibleName() == "Light: Default studio"
        if stretch > 100:  # at 100 it depends on this machine's number font whether the name fits
            assert st.light_btn.text() != "Light: Default studio"
    finally:
        win.close()
        T.use_theme("classic")


def test_the_library_button_turns_to_its_icon_before_the_arm_reaches_left(app, monkeypatch):
    _widen(monkeypatch, 170)
    win = _window(app, 1920, 1080)
    try:
        st = win.stage
        st.set_light("Default studio", True)
        assert st.view_l.x() == int(win.viewport.width() * 0.2)
        b = st.library_btn
        assert not b.text() and not b.icon().isNull() and b.accessibleName() == "Library"
        assert b.width() >= T.MIN_TARGET
    finally:
        win.close()
        T.use_theme("classic")


def test_sideways_words_at_full_width(wide):
    st = wide.stage
    assert not st.compact and wide.viewport.width() >= COMPACT_W
    for b in [*(b for b in st.verb_buttons.values() if b.isVisible()), *st.view_buttons.values()]:
        assert b.vertical and b.text() and b.height() > b.width(), b.text()
        assert b.width() >= T.MIN_TARGET
    # every verb is built since Paint landed (the folding is tested with a stand-in in test_stage.py)
    assert not st.soon_label.text() and st.more_btn.isHidden()


def test_legs_fold_to_icons_at_1366(small):
    """1366 x 768: both legs and the tool shelf fold to icons; each keeps its name (tooltip, accessible name) and
    says it when the keyboard reaches it (re-judge: all three judges)."""
    st = small.stage
    assert st.compact
    for b in [*(b for b in st.verb_buttons.values()), st.more_btn, *st.view_buttons.values()]:
        assert not b.text() and not b.icon().isNull() and not b.vertical
        assert b.toolTip() and b.accessibleName() and b.name()
        assert b.sizeHint().width() >= T.MIN_TARGET and b.sizeHint().height() >= T.MIN_TARGET
    assert not st.soon_label.isVisible()
    assert st.word(st.verb_buttons["Model"]) == "Model"
    small._stage_verb("Simulate")  # a verb with a tool shelf
    QApplication.processEvents()
    shelf = small.shelf
    if shelf.isVisible():
        assert shelf.compact
        for b in shelf.buttons.values():
            assert b.toolButtonStyle() == Qt.ToolButtonIconOnly and b.toolTip() and b.accessibleName()
            assert min(b.width(), b.height()) >= T.MIN_TARGET


def _centre_third(v) -> QRect:
    W, H = v.width(), v.height()
    return QRect(W // 3, H // 3, W // 3, H // 3)


def test_chrome_and_tool_shelf_stay_out_of_the_centre_third(small, app):
    """1366 x 768: nothing of the frame or the tool shelf enters the middle third of the view (re-judge)."""
    st = small.stage
    for verb in ("Model", "Simulate", "Dress"):
        small._stage_verb(verb)
        for _ in range(3):
            app.processEvents()
        mid = QRegion(_centre_third(small.viewport))
        for part in (st.main_l, st.view_l):
            assert not _region(part).intersects(mid), (verb, part.objectName())
        if st.hint.isVisible():
            assert not st.hint.geometry().intersects(_centre_third(small.viewport)), verb
        if small.shelf.isVisible() and small.shelf.parent() is small.viewport:
            assert not small.shelf.geometry().intersects(_centre_third(small.viewport)), verb


def test_focus_runs_arm_leg_bottom_arm_then_view_modes(wide):
    st = wide.stage
    order = st.focus_order()
    assert order[0] is st.menu_btn and order[-1] is list(st.view_buttons.values())[-1]
    i = {id(w): n for n, w in enumerate(order)}
    assert i[id(st.search_btn)] < i[id(st.verb_buttons["Model"])] < i[id(st.chip)] < i[id(st.play_btn)] \
        < i[id(st.view_buttons["solid"])]
    for a, b in zip(order, order[1:]):  # Qt's own Tab chain follows it
        n = a.nextInFocusChain()
        while n is not b and n.focusPolicy() == Qt.NoFocus:
            n = n.nextInFocusChain()
        assert n is b, (a.accessibleName(), b.accessibleName())
    for w in order:
        assert w.focusPolicy() & Qt.TabFocus, w.accessibleName()


def test_every_control_type_shows_focus(wide):
    st = wide.stage
    for w in (st.add_btn, st.verb_buttons["Model"], st.chip, st.ruler, st.view_buttons["lit"]):
        w.setFocus(Qt.TabFocusReason)
        QApplication.processEvents()
        img = w.grab().toImage()
        amber = QColor(T.TOKENS["focus.ring"])
        found = any(_near(QColor(img.pixel(x, y)), amber) for x in range(0, img.width(), 1)
                    for y in (3, 4, img.height() // 2))
        assert found, f"{w.accessibleName()} shows no amber focus ring"


def _near(a: QColor, b: QColor, tol: int = 40) -> bool:
    return abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue()) < tol


@pytest.mark.parametrize("name", ["", "A long selected object name"])
def test_a_squashed_row_keeps_every_button_on_the_arm(app, monkeypatch, name):
    """Where the row cannot fit, Qt squashes the buttons and rounds: the last one stays inside (Windows CI: Graph 1 px out)."""
    _widen(monkeypatch, 180)
    w = _window(app, 683, 384)
    try:
        st = w.stage
        for extra in range(0, 60, 3):
            w.resize(683 + extra, 384)
            st.set_selection(name)
            st.place()
            app.processEvents()
            if st.tight:
                for b in st.drawer_buttons.values():
                    assert st.main_l.arm.rect().contains(b.geometry()), (extra, st.word(b), b.geometry(), st.main_l.arm.rect())
    finally:
        w.close()


@pytest.mark.parametrize("wide_font", [None, "dejavu", "stretched"], ids=["ui-font", "wide-system-font", "windows-ci"])
def test_layout_holds_at_200_percent_zoom_on_1366x768(app, monkeypatch, wide_font):
    """200 % zoom on a 1366 x 768 screen is a 683 x 384 window: the two Ls still fit, do not overlap, and every
    toolbar control stays whole on its arm (re-judge, Ingrid). Also with a wider fallback font a size up, as on a
    machine without Rajdhani (Windows CI ran 1 px over)."""
    if wide_font == "stretched":  # as wide as the Windows CI machines' fallback
        _widen(monkeypatch, 180)
    elif wide_font:
        build = T.build_tokens

        def wider(*a, **k):
            t = build(*a, **k)
            t["font.ui"] = "DejaVu Sans"
            t["font.mono"] = "DejaVu Serif"  # no JetBrains Mono either: a wide proportional fallback
            for k in ("size.xs", "size.sm", "size.md"):
                if k in t:
                    t[k] = int(t[k]) + 2
            return t

        monkeypatch.setattr(T, "build_tokens", wider)
    w = _window(app, 683, 384)
    try:
        st = w.stage
        st.set_selection("A long selected object name")  # the name shortens before any button is cut
        v = w.viewport

        def check():
            assert st.compact
            inside = QRegion(v.rect())
            for part in (st.main_l, st.view_l):
                assert inside.united(_region(part)) == inside, part.objectName()
            assert not _region(st.main_l).intersects(_region(st.view_l))
            for b in (st.menu_btn, st.add_btn, st.undo_btn, st.redo_btn, st.search_btn,
                      *st.drawer_buttons.values()):
                assert st.main_l.arm.rect().contains(b.geometry()), st.word(b)
                assert b.width() >= T.MIN_TARGET
            for b in (st.chip, st.frame_btn, st.play_btn):
                assert b.isVisible() and st.view_l.arm.rect().contains(b.geometry()), (st.word(b), b.geometry())
            assert st.tight and not st.undo_btn.text() and st.undo_btn.toolTip()

        def settled():
            try:
                check()
                return True
            except AssertionError:
                return False

        # the layout settles over queued events (resize, place, the name's elision); three pumps were not always
        # enough on a busy runner (issue 357). A layout that never fits still fails, with check()'s message.
        try:
            wait_until(settled, 10, pump=app.processEvents)
        except AssertionError:
            pass
        check()
    finally:
        w.close()
        T.use_theme("classic")


def test_latched_mark_holds_in_forced_colours(app):
    """Forced colours (Windows high contrast) repaint the palette, not Gamma's own drawing: a latched button keeps
    its amber square and a stylesheet button its corner square (re-judge, Ingrid)."""
    T.use_theme("stage")
    old = app.palette()
    hc = QPalette()
    for role in (QPalette.Window, QPalette.Base, QPalette.Button):
        hc.setColor(role, QColor("#000000"))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.Highlight):
        hc.setColor(role, QColor("#ffff00"))
    app.setPalette(hc)
    try:
        b = StageButton("Model", "x", checkable=True, kind="slab")
        b.resize(120, 32)
        b.setChecked(True)
        img = b.grab().toImage()
        amber = QColor(T.TOKENS["latch.mark"])
        assert any(_near(QColor(img.pixel(x, y)), amber) for x in range(4, 16) for y in range(10, 22))
        b.set_vertical(True)
        b.resize(32, 120)
        img = b.grab().toImage()
        assert any(_near(QColor(img.pixel(x, y)), amber) for x in range(8, 24) for y in range(100, 116)), \
            "sideways, the square sits at the leading (bottom) end"
        from orrunfx.app.stage.glass import LatchMarks

        marks = LatchMarks()
        q = QToolButton()
        q.setCheckable(True)
        q.setChecked(True)
        q.resize(40, 32)
        q.installEventFilter(marks)
        img = q.grab().toImage()
        assert _near(QColor(img.pixel(6, 6)), amber)
    finally:
        app.setPalette(old)
        T.use_theme("classic")


def test_ruler_scrubs_and_view_modes_switch_the_view(wide, app):
    st = wide.stage
    got = []
    st.on_scrub = got.append
    st.set_status("cooked", "Ready", 10, 200)
    r = st.ruler
    QTest.mouseClick(r, Qt.LeftButton, pos=QPoint(r.width() - 6, r.height() // 2))
    assert got[-1] == 200
    r.setFocus(Qt.TabFocusReason)
    QTest.keyClick(r, Qt.Key_Right, Qt.ShiftModifier)
    assert got[-1] == 20
    st.on_scrub = wide.slider.setValue
    st.view_buttons["debug"].click()
    assert wide.viewport.shading == "debug" and st.view_buttons["debug"].isChecked()
    wide.set_shading("solid")
    assert st.view_buttons["solid"].isChecked() and not st.view_buttons["debug"].isChecked()


def test_frameless_view_fills_the_window(wide):
    """No viewport frame: the shot runs edge to edge under the glass."""
    v = wide.viewport
    win = wide.centralWidget()
    assert v.width() >= win.width() - 2 and v.height() >= win.height() - 2


def test_glass_text_bed_holds_over_a_bright_busy_shot(app):
    """Rafe's re-judge: prove the frost over a bright, busy region. White and saturated noise behind the L: the
    text bed under the words stays dark enough for the label colour at 4.5:1 (the plain-tint fallback too)."""
    import numpy as np

    T.use_theme("stage")
    try:
        rng = np.random.default_rng(3)
        w, h = 640, 320
        noise = rng.integers(0, 256, (h // 4, w // 4, 3), dtype=np.uint8)
        noise[::2, ::2] = 255  # pure white cells in the mix
        rgba = np.dstack([noise, np.full(noise.shape[:2], 255, np.uint8)]).copy()
        shot = QImage(rgba.data, w // 4, h // 4, (w // 4) * 4, QImage.Format_RGBA8888).copy()
        pts = l_points(w, h, "tl", 48, 46, 18)
        text = QColor(T.TOKENS["text.value"])
        for behind in ((shot, QRectF(0, 0, shot.width(), shot.height())), None):
            img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
            img.fill(QColor("#ffffff"))  # a white shot under it as well
            p = QPainter(img)
            paint_glass(p, QRectF(0, 0, w, h), "chrome", behind=behind, shape=pts, band=3.0)
            p.end()
            bed = polygon_path(inset_polygon(pts, 5))
            worst = 0.0
            for y in range(6, h - 6, 3):
                for x in range(6, w - 6, 3):
                    if bed.contains(QPointF(x, y)):
                        worst = max(worst, luminance(QColor(img.pixel(x, y))))
            ratio = (luminance(text) + 0.05) / (worst + 0.05)
            assert ratio >= 4.5, f"text on the bed is {ratio:.2f}:1 ({'blur' if behind else 'plain tint'})"
    finally:
        T.use_theme("classic")
