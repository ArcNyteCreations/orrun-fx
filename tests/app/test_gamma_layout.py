# SPDX-License-Identifier: GPL-3.0-or-later
"""The frame round the shot (owner's layout, 2026-12-23; docs/plans/two-ls-and-basics.md, part A).

Top left: one glass L with the workspaces in whole words along the top and the tools as icons down the left. Bottom
right: one glass L, thin along the bottom and thick up the right edge, where the object list and the settings live. In
the view: bare controls with no panel behind them. Also the centre-third rule, focus order, 200 % zoom, forced colours,
and the glass and the bare text holding up over a bright, busy shot."""

import pytest
from orrunfx_testing import wait_until
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPalette, QRegion
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton, QWidget

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow, shadings
from orrunfx.app.stage.components import StageButton
from orrunfx.app.stage.glass import inset_polygon, l_points, luminance, paint_glass, polygon_path
from orrunfx.app.stage.hud import halo_text
from orrunfx.app.stage.window import GROUPS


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


SIZES = [(1366, 768), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)]


def _whole(b) -> bool:
    """The button's word fits it: nothing cut, nothing shortened."""
    return b.width() >= QFontMetrics(b.font()).horizontalAdvance(b.text()) and "…" not in b.text()


@pytest.mark.parametrize("size", SIZES)
def test_two_ls_hold_everything_at_every_size(app, size):
    win = _window(app, *size)
    try:
        st, v = win.stage, win.viewport
        ml, vl = st.main_l, st.view_l
        assert ml.parent() is v and vl.parent() is v
        assert not _region(ml).intersects(_region(vl))
        # top left: the workspaces in whole words with the sidebar open, then undo, redo and search
        shown = [b for b in st.tab_buttons.values() if b.isVisible()]
        assert [b.text() for b in shown] == list(GROUPS) if size[0] >= 1920 else len(shown) >= 5
        assert st.more_tabs.isVisible() == (len(shown) < len(GROUPS)), "what does not fit is one click away in More"
        for b in (st.menu_btn, *shown, st.undo_btn, st.redo_btn, st.search_btn):
            assert b.parent() is ml.arm and ml.arm.rect().contains(b.geometry()) and _whole(b), b.name()
        for b in st.tool_buttons.values():  # tools: icons only, named by the tooltip
            assert b.isVisible() and ml.leg.rect().contains(b.geometry())
            assert not b.text() and not b.icon().isNull() and b.toolTip() and b.accessibleName()
        assert ml.leg_w <= 46 * st._leg_cols + 8, "the left column is one icon wide"
        # bottom right: one piece of glass, thin along the bottom, thick up the right edge to the window's top
        assert vl.geometry().right() == v.width() - 9 and vl.geometry().bottom() == v.height() - 9 and vl.y() == 8
        assert vl.arm_h < 60 and vl.leg_w >= 300 and vl.leg_w <= v.width() // 2
        for w in (*[b for b in st.drawer_buttons.values() if b.isVisible()], *st.transport.values(), st.ruler):
            assert vl.arm.isAncestorOf(w) and w.isVisible() and vl.arm.rect().contains(w.geometry())
        assert vl.isAncestorOf(win.outliner) and vl.isAncestorOf(win.params)
        assert win.outliner.isVisible() and win.params.isVisible(), "the list and the settings are both in sight"
        assert _region(vl).contains(QRect(st.sidebar.mapTo(v, QPoint(0, 0)), st.sidebar.size()))
        # the inside of both Ls lets clicks reach the shot
        assert not ml.mask().contains(QPoint(ml.width() - 4, ml.height() - 4))
        assert not vl.mask().contains(QPoint(4, 40))
    finally:
        win.close()
        T.use_theme("classic")


def test_workspaces_stand_closer_before_any_moves_into_more(wide):
    st = wide.stage
    tabs = list(st.tab_buttons.values())
    st._fit_arm(4000)  # (the words are wider on Windows: at 1920 they may already stand closer)
    usual = [b.sizeHint().width() for b in tabs]
    room = next(r for r in range(4000, 0, -10) if st._fit_arm(r) or st.more_tabs.isVisible()) + 10
    st._fit_arm(room)
    assert all(b.isVisible() for b in tabs) and all(b.sizeHint().width() < w for b, w in zip(tabs, usual))
    assert all(_whole(b) for b in tabs if not b.resize(b.sizeHint()))
    st._fit_arm(4000)
    assert [b.sizeHint().width() for b in tabs] == usual, "with room again they stand as before"


def test_the_view_controls_are_bare_and_clear_of_each_other(wide):
    """No panel behind anything in the view; nothing overlaps; the shot keeps most of the window."""
    st, v = wide.stage, wide.viewport
    parts = [p for p in (st.hud_left, st.hud_right, st.axis_ball, *st.nav_buttons.values(), st.view_text)
             if p.isVisible()]
    assert len(parts) == 7
    for i, a in enumerate(parts):
        assert a.parent() is v and st.region().contains(a.geometry()), a.objectName()
        for b in parts[i + 1:]:
            assert not a.geometry().intersects(b.geometry()), (a.objectName(), b.objectName())
        assert not _region(st.main_l).intersects(a.geometry()) and not _region(st.view_l).intersects(a.geometry())
    for row in (st.hud_left, st.hud_right):
        img = QImage(row.size(), QImage.Format_ARGB32)
        img.fill(0)
        row.render(img, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
        clear = sum(QColor.fromRgba(img.pixel(x, y)).alpha() < 8 for x in range(img.width()) for y in range(img.height()))
        assert clear > 0.4 * img.width() * img.height(), f"{row.objectName()} has a background"
    assert list(st.view_buttons) == [k for k, *_ in shadings()]
    assert {"View", "Select", "Add", "Object"} <= set(st.view_menus)


@pytest.mark.parametrize("ground", ["#ffffff", "#000000", "#808080"])
def test_bare_text_reads_over_any_shot(app, ground):
    """The face or its dark halo stands out at 4.5:1 or more from a white, a black and a grey shot."""
    T.use_theme("stage")
    try:
        img = QImage(160, 30, QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor(ground))
        p = QPainter(img)
        halo_text(p, QRectF(6, 4, 150, 22), Qt.AlignVCenter, "Object Mode")
        p.end()
        lum = [luminance(QColor(img.pixel(x, y))) for x in range(160) for y in range(30)]
        lo, hi = min(lum), max(lum)
        assert (hi + 0.05) / (lo + 0.05) >= 4.5, (ground, lo, hi)
        assert hi > 0.6, "the letters themselves are light"
    finally:
        T.use_theme("classic")


def test_focus_runs_the_top_arm_the_tools_the_view_then_the_bottom_arm(wide):
    st = wide.stage
    order = st.focus_order()
    i = {id(w): n for n, w in enumerate(order)}
    tool = next(iter(st.tool_buttons.values()))
    assert order[0] is st.menu_btn
    assert i[id(st.search_btn)] < i[id(tool)] < i[id(st.mode_btn)] < i[id(st.play_btn)] < i[id(st.sidebar.tabs["Lens"])]
    for a, b in zip(order, order[1:]):  # Qt's own Tab chain follows it
        n = a.nextInFocusChain()
        while n is not b and (n.focusPolicy() == Qt.NoFocus or a.isAncestorOf(n) or b.isAncestorOf(n)):
            n = n.nextInFocusChain()
        assert n is b, (a.accessibleName(), b.accessibleName())
    for w in order:
        assert w.focusPolicy() & Qt.TabFocus, w.accessibleName()


def test_every_control_type_shows_focus(wide):
    st = wide.stage
    for w in (st.search_btn, next(iter(st.tool_buttons.values())), st.mode_btn, st.ruler, st.view_buttons["lit"],
              st.sidebar.tabs["Lens"]):
        w.setFocus(Qt.TabFocusReason)  # (no event loop here: the view takes the keyboard when the mouse enters it)
        img = w.grab().toImage()
        amber = QColor(T.TOKENS["focus.ring"])
        found = any(_near(QColor(img.pixel(x, y)), amber) for x in range(0, img.width(), 1)
                    for y in (3, 4, img.height() // 2))
        assert found, f"{w.accessibleName()} shows no amber focus ring"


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


def _centre_third(st) -> QRect:
    """The middle third of what the shot keeps: the window less the sidebar."""
    W, H = st.shot_rect().width(), st.shot_rect().height()
    return QRect(W // 3, H // 3, W // 3, H // 3)


def test_chrome_and_tool_shelf_stay_out_of_the_centre_third(small, app):
    """1366 x 768: nothing of the frame or the tool shelf enters the middle third of the view (re-judge)."""
    st = small.stage
    for verb in ("Model", "Simulate", "Dress"):
        small._stage_verb(verb)
        for _ in range(3):
            app.processEvents()
        mid = QRegion(_centre_third(st))
        for part in (st.main_l, st.view_l):
            assert not _region(part).intersects(mid), (verb, part.objectName())
        if st.hint.isVisible():
            assert not st.hint.geometry().intersects(_centre_third(st)), verb
        if small.shelf.isVisible() and small.shelf.parent() is small.viewport:
            assert not small.shelf.geometry().intersects(_centre_third(st)), verb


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
            for b in st.drawer_buttons.values():
                if b.isVisible():
                    arm = b.parentWidget()
                    assert arm.rect().contains(b.geometry()), (extra, b.accessibleName(), b.geometry(), arm.rect())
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
            for b in (st.menu_btn, st.more_tabs, st.undo_btn, st.redo_btn, st.search_btn):
                assert b.isVisible() and st.main_l.arm.rect().contains(b.geometry()), b.name()
                assert b.width() >= T.MIN_TARGET
            for b in (*[b for b in st.drawer_buttons.values() if b.isVisible()], *st.transport.values()):
                assert b.isVisible() and st.view_l.arm.rect().contains(b.geometry()), (b.name(), b.geometry())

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
