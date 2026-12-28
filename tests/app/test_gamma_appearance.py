# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 5: the Appearance setting (design bible "Gamma", owner 2026-12-13 and 2026-12-14).

Dark / Light / Follow system is a user setting, dark by default and never driven by the scene. Light gives a mid,
cool stage with a grid you can see, and turns Stage's panels, menus and buttons light gray with dark text. Classic and High Contrast change the stage only."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import prefs as P  # noqa: E402
from orrunfx.app import theme as T  # noqa: E402
from orrunfx.app.stage import paint as G  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _factory_tokens():
    yield
    T.set_tokens(T.FACTORY)
    T.THEME["name"], T.THEME["appearance"] = "classic", "dark"


def test_dark_is_the_default():
    assert P.Preferences().get("theme.appearance") == "dark"
    assert T.build_tokens("stage") == T.build_tokens("stage", appearance="dark")


def test_light_changes_the_stage_and_its_panels():
    assert all(k.startswith(("vp.", "geo.")) for k in T.LIGHT_STAGE)
    assert set(T.LIGHT_PANELS) <= set(T.FACTORY)  # every Light panel value overrides a real token
    for preset in T.THEMES:
        dark, light = T.build_tokens(preset), T.build_tokens(preset, appearance="light")
        changed = {k for k in dark if dark[k] != light[k]}
        allowed = set(T.LIGHT_STAGE) | (set(T.LIGHT_PANELS) if preset == "stage" else set())
        assert changed <= allowed, (preset, changed - allowed)
        assert light["vp.top"] == T.LIGHT_STAGE["vp.top"]
    light = T.build_tokens("stage", appearance="light")
    assert G.luminance(G.colour(light["bg.panel"])) > 0.6  # light gray panels...
    assert G.luminance(G.colour(light["text.value"])) < 0.02  # ...with dark text
    dark = T.build_tokens("stage")  # the owner's amber stays, deep enough to be seen on light gray
    assert light["focus.ring"] != dark["focus.ring"] and abs(G.colour(light["focus.ring"]).hue() - G.colour(dark["focus.ring"]).hue()) < 8


def test_light_stage_grid_reads():
    """Owner: the first Light stage hid the floor grid. The major lines stand 1.5:1 off the studio."""
    t = T.build_tokens("stage", appearance="light")

    def ratio(a, b):
        hi, lo = sorted((G.luminance(G.colour(t[a])), G.luminance(G.colour(t[b]))), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    assert ratio("vp.grid.major", "vp.top") >= 1.5 and ratio("vp.grid", "vp.top") >= 1.2
    assert G.luminance(G.colour(t["vp.top"])) < 0.5  # not a white page


def test_stage_ink_reads_on_both_stages():
    for preset in T.THEMES:
        for appearance in ("dark", "light"):
            t = T.build_tokens(preset, appearance=appearance)
            assert T.contrast_failures(t, T.STAGE_PAIRS) == [], (preset, appearance)
            assert T.contrast_failures(t) == [], (preset, appearance)  # panels are untouched
    # the dark ink follows each preset's own text roles, as the tank edges did before
    stage = T.build_tokens("stage")
    assert stage["vp.tank"] == stage["text.dim"] and stage["vp.tank.back"] == stage["text.faint"]


def test_user_colours_win_over_light():
    t = T.build_tokens("stage", {"vp.top": "#808080"}, appearance="light")
    assert t["vp.top"] == "#808080" and t["vp.bottom"] == T.LIGHT_STAGE["vp.bottom"]
    # the custom-colours page warns when the user's stage loses its ink
    assert T.contrast_failures(T.build_tokens("stage", {"vp.top": "#101010"}, appearance="light"))


def test_dark_ink_follows_the_users_text_colours():
    """Before phase 5 the tank edges read text.dim straight; a custom text.dim still reaches them in Dark."""
    t = T.build_tokens("stage", {"text.dim": "#ffcc00"})
    assert t["vp.tank"] == t["vp.label"] == "#ffcc00"
    t = T.build_tokens("stage", {"text.dim": "#ffcc00", "vp.tank": "#00ff00"})
    assert t["vp.tank"] == "#00ff00"
    assert T.build_tokens("stage", {"text.dim": "#ffcc00"}, appearance="light")["vp.tank"] == T.LIGHT_STAGE["vp.tank"]


def test_panels_are_neutral_grays():
    """Arc, 2026-12-27: tones of gray, no tint. Amber is the only color, on what is on or focused."""
    for appearance in ("dark", "light"):
        t = T.build_tokens("stage", appearance=appearance)
        for k in ("bg.app", "bg.panel", "bg.raised", "bg.input", "card", "slab.base", "slab.hover"):
            c = G.colour(t[k])
            assert max(c.red(), c.green(), c.blue()) - min(c.red(), c.green(), c.blue()) <= 4, (appearance, k, t[k])


def test_icons_follow_a_theme_change(app):
    """An icon made in Dark is redrawn when Light comes on (it stayed pale on the light buttons)."""
    from PySide6.QtWidgets import QPushButton

    from orrunfx.app.icons import icon, recolour

    def ink(b):
        img = b.icon().pixmap(32, 32).toImage()
        return max((img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height())), key=lambda c: c.alpha()).lightness()

    T.set_tokens(T.build_tokens("stage"))
    b = QPushButton()
    b.setIcon(icon("op_knife"))
    dark = ink(b)
    T.set_tokens(T.build_tokens("stage", appearance="light"))
    recolour()
    assert dark > 150 > ink(b)


def test_resolve_appearance(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    assert T.resolve_appearance("dark") == "dark" and T.resolve_appearance("light") == "light"
    assert T.resolve_appearance("nonsense") == "dark"
    hints = QGuiApplication.styleHints()
    if not hasattr(hints, "colorScheme"):
        pytest.skip("Qt older than 6.5 has no color scheme")
    scheme = Qt.ColorScheme.Light if hints.colorScheme() == Qt.ColorScheme.Light else None
    assert T.resolve_appearance("system") == ("light" if scheme else "dark")


def test_setting_applies_live(app, monkeypatch):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage", prefs=P.Preferences())
    w.show()
    app.processEvents()
    try:
        p = w.prefs
        dark_top = T.TOKENS["vp.top"]
        assert T.THEME["appearance"] == "dark" and dark_top != T.LIGHT_STAGE["vp.top"]
        p.set("theme.appearance", "light")
        assert T.TOKENS["vp.top"] == T.LIGHT_STAGE["vp.top"] and T.THEME["appearance"] == "light"
        assert T.THEME["name"] == "stage"  # still the Stage token set and stylesheet
        assert T.TOKENS["bg.panel"] == T.LIGHT_PANELS["bg.panel"]  # light gray panels
        # menus too: the Gamma style paints them from TOKENS at paint time (the stylesheet no longer draws them)
        assert T.TOKENS["bg.header"] == T.LIGHT_PANELS["bg.header"] and app.property("orrunfx_gamma")
        # Follow system: the computer's switch reaches the window only while the setting follows it
        monkeypatch.setattr(T, "resolve_appearance", lambda c: "light" if c == "system" else c)
        p.set("theme.appearance", "system")
        assert T.TOKENS["vp.top"] == T.LIGHT_STAGE["vp.top"]
        monkeypatch.setattr(T, "resolve_appearance", lambda c: "dark" if c == "system" else c)
        w.prefs_link._system_scheme()
        assert T.TOKENS["vp.top"] == dark_top
        p.set("theme.appearance", "light")
        w.prefs_link._system_scheme()  # not following: ignored
        assert T.TOKENS["vp.top"] == T.LIGHT_STAGE["vp.top"]
        p.set("theme.appearance", "dark")
        assert T.TOKENS["vp.top"] == dark_top
    finally:
        w.close()
