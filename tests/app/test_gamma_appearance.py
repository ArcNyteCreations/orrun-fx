# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 5: the Appearance setting (design bible "Gamma", owner 2026-12-13 and 2026-12-14).

Dark / Light / Follow system is a user setting, dark by default and never driven by the scene. Light gives a mid,
cool stage with a grid you can see, and (owner 2026-12-14) turns Stage's glass, menus and buttons into a pale blue
glass with dark text. Classic and High Contrast change the stage only."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import prefs as P  # noqa: E402
from orrunfx.app import theme as T  # noqa: E402
from orrunfx.app.stage import glass as G  # noqa: E402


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


def test_light_changes_the_stage_and_stage_glass():
    assert all(k.startswith(("vp.", "geo.")) for k in T.LIGHT_STAGE)
    assert set(T.LIGHT_GLASS) <= set(T.FACTORY)  # every Light glass value overrides a real token
    for preset in T.THEMES:
        dark, light = T.build_tokens(preset), T.build_tokens(preset, appearance="light")
        changed = {k for k in dark if dark[k] != light[k]}
        allowed = set(T.LIGHT_STAGE) | (set(T.LIGHT_GLASS) if preset == "stage" else set())
        assert changed <= allowed, (preset, changed - allowed)
        assert light["vp.top"] == T.LIGHT_STAGE["vp.top"]
    light = T.build_tokens("stage", appearance="light")
    assert G.luminance(G.colour(light["glass.textbed"])) > 0.6  # pale glass...
    assert G.luminance(G.colour(light["text.value"])) < 0.02  # ...with dark text
    assert light["latch.mark"] == light["focus.ring"] == "#ff9f2e"  # the owner's amber stays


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
            assert T.contrast_failures(t) == [], (preset, appearance)  # glass and panels are untouched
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


def test_frost_keeps_text_readable_either_way(app):
    """Dark glass over a bright patch thickens until light text reads (TEXT_BED_LUMINANCE); pale glass over a dark
    patch thickens until dark text reads (LIGHT_BED_LUMINANCE). Reference: the 4.5:1 limit, worked by hand."""
    dark_tint = G.colour(T.build_tokens("stage")["glass.top"])
    pale_tint = G.colour(T.build_tokens("stage", appearance="light")["glass.top"])
    for shot, tint, check in (("#ffffff", dark_tint, lambda v: v <= G.TEXT_BED_LUMINANCE + 1e-6),
                              ("#000000", pale_tint, lambda v: v >= G.LIGHT_BED_LUMINANCE - 1e-6),
                              ("#202830", pale_tint, lambda v: v >= G.LIGHT_BED_LUMINANCE - 1e-6)):
        img = QImage(64, 64, QImage.Format_RGB32)
        img.fill(QColor(shot))
        a = G.frost_alpha(img, QRectF(0, 0, 64, 64), tint)
        assert a >= tint.alphaF()
        lb, lt = G.luminance(QColor(shot)), G.luminance(tint)
        assert check(lb * (1 - a) + lt * a), shot
    # the dark text on pale glass meets 4.5:1 on the dimmest bed frost_alpha allows
    assert (G.LIGHT_BED_LUMINANCE + 0.05) / (G.luminance(G.colour(T.LIGHT_GLASS["text.value"])) + 0.05) >= 4.5


def test_resolve_appearance(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    assert T.resolve_appearance("dark") == "dark" and T.resolve_appearance("light") == "light"
    assert T.resolve_appearance("nonsense") == "dark"
    hints = QGuiApplication.styleHints()
    if not hasattr(hints, "colorScheme"):
        pytest.skip("Qt older than 6.5 has no colour scheme")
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
        assert T.TOKENS["glass.textbed"] == T.LIGHT_GLASS["glass.textbed"]  # pale blue glass
        # menus too: the Gamma style paints them from TOKENS at paint time (the stylesheet no longer draws them)
        assert T.TOKENS["glass.menu"] == T.LIGHT_GLASS["glass.menu"] and app.property("orrunfx_gamma")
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
