# SPDX-License-Identifier: GPL-3.0-or-later
"""Workspaces: the character workspaces, switching, and saved layouts."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import workspaces as WS
from orrunfx.app.character_panel import CharacterPanel
from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow

TEST_BODY = Path(__file__).parents[1] / "data" / "insideout" / "TestBody"  # a real InsideOut package


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents)


def make(app, settings=None):
    w = MainWindow(end_frame=24, settings=settings)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    return w


@pytest.fixture
def window(app, undrawn_water):
    w = make(app)
    yield w
    w.close()


def test_table_is_consistent():
    names = [w.name for w in WS.WORKSPACES]
    assert len(names) == len(set(names))
    assert {"Layout", "Poly"} <= set(names)
    keys = [w.shortcut for w in WS.WORKSPACES if w.shortcut]
    assert len(keys) == len(set(keys))
    for w in WS.WORKSPACES:
        assert w.hint and w.group in ("scene", "character", "shot")
    assert set(WORKSPACE_DOCKS) == {w.name for w in WS.WORKSPACES if w.enabled}


def test_neighbour_wraps_and_skips_disabled():
    names = [w.name for w in WS.enabled()]
    assert WS.neighbour(names[-1], 1) == names[0]
    assert WS.neighbour(names[0], -1) == names[-1]
    assert "Cloth" in names  # the pattern window and the 3D view


def test_the_poly_workspace_opens_the_character_area(window):
    assert window.character_dock.isHidden()
    window.set_workspace("Poly")
    assert window.character_dock.isVisible()
    window.set_workspace("Layout")
    assert window.character_dock.isHidden()


def test_switching_keeps_scene_selection_and_frame(window, app):
    window.select("light")
    window.step(2)
    wait(app, lambda: not window.busy)
    frame = window.slider.value()
    for name in ("Poly", "Groom", "FX", "Review", "Layout"):
        window.set_workspace(name)
        assert window.selected == "light" and window.slider.value() == frame
        assert window.engine.scene.object_names() == ["light", "neutral", "heavy", "water"]


def test_shortcuts_switch_workspaces(window, app):
    window.activateWindow()
    actions = {a.text(): a for a in window.actions()}
    actions["Poly Workspace"].trigger()
    assert window.workspace == "Poly"
    actions["Next Workspace"].trigger()
    assert window.workspace == WS.neighbour("Poly", 1)
    actions["Previous Workspace"].trigger()
    assert window.workspace == "Poly"
    assert actions["Poly Workspace"].shortcut().toString() == "Ctrl+3"


def test_palette_lists_workspaces(window):
    titles = {e.title: e for e in window.palette_entries()}
    assert titles["Poly workspace"].enabled and titles["Cloth workspace"].enabled
    assert "Import character…" in titles
    titles["Poly workspace"].run()
    assert window.workspace == "Poly"


def test_empty_character_workspace_offers_import(window, app):
    window.set_workspace("Poly")
    app.processEvents()
    assert window.viewport_hint.isVisible() and "No character" in window.viewport_hint_title.text()
    assert window.character_panel.empty.isVisible()
    window.set_workspace("Layout")
    assert not window.viewport_hint.isVisible()


def test_panel_shows_one_character(app):
    p = CharacterPanel()
    p.show()
    assert p.empty.isVisible() and not p.core.isVisible()
    p.set_characters([{"name": "Kestrel", "source": "/x/kestrel/v003/kestrel.usda", "triangles": 27420,
                       "frames": 48, "version": "v003", "skinned": True}])
    assert p.current["name"] == "Kestrel" and not p.empty.isVisible()
    said = [p.core_grid.itemAt(i).widget().text() for i in range(p.core_grid.count())]
    assert "27,420 triangles, 48 frames" in said and "v003" in said
    p.set_characters([{"name": "Kestrel", "source": "k.usda"}, {"name": "Shawna", "source": ""}])
    assert p.current["name"] == "Kestrel"
    picked = []
    p.characterPicked.connect(picked.append)
    p.picker.setCurrentText("Shawna")
    assert picked == ["Shawna"]
    p.set_characters([])
    assert p.empty.isVisible() and p.current is None


def test_imported_character_shows_in_outliner_and_panel(window, app):
    pytest.importorskip("pxr")
    window.import_character(str(TEST_BODY))
    wait(app, lambda: not window.busy)
    assert [c["name"] for c in window.characters()] == ["TestBody"]
    window.set_workspace("Poly")
    app.processEvents()
    assert not window.viewport_hint.isVisible() and window.character_panel.current["name"] == "TestBody"
    assert window.character_panel.current["triangles"] == 176
    rows = [window.outliner.topLevelItem(i) for i in range(window.outliner.topLevelItemCount())]
    chars = next(g for g in rows if g.text(0) == "Characters")
    body = chars.child(0)
    assert body.text(0) == "TestBody"
    window.outliner.setCurrentItem(body)
    assert window.selected == "TestBody"
    window.undo()  # importing is one undo step
    wait(app, lambda: not window.busy)
    assert window.characters() == [] and window.character_panel.empty.isVisible()


@pytest.mark.usefixtures("vulkan")
def test_old_layouts_are_ignored(app, tmp_path):
    settings = QSettings(str(tmp_path / "old.ini"), QSettings.IniFormat)
    settings.setValue("layout_version", 1)
    settings.setValue("workspace", "Review")
    w = make(app, settings)
    try:
        assert w.workspace == "Layout"
    finally:
        w.close()
