# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stars and Moons box of the World page: moons, stars, the real sky of a place, and the picked moon dragged in the view."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QDate, QTime
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QScrollArea

from orrunfx.core.commands import CommandError
from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import night_handles as NH
from orrunfx.app import night_panel as NP
from orrunfx.app.main_window import MainWindow
from orrunfx.look import Moon, Night


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(app):
    w = MainWindow(layout="stage")
    w.autocook_btn.setChecked(False)
    w.resize(1600, 900)
    w.show()
    w._refresh_scene()
    w._stage_verb("Light")
    wait_until(lambda: w.lighting_panel.isVisible(), 60, pump=app.processEvents)
    w.toggle_drawer("World", True)
    wait_until(lambda: w.lighting_panel.world_page.isVisible(), 60, pump=app.processEvents)
    yield w
    w.close()


def test_every_setting_of_the_night_has_a_control():
    moon = {k for k, *_ in NP.MOON_FIELDS} | {"name", "enabled", "surface", "color", "color2", "light_color"}
    assert moon == set(Moon.__dataclass_fields__)
    night = {k for k, *_ in NP.STAR_FIELDS + NP.BAND_FIELDS} | {"stars", "enabled", "catalog", "milky_way_color", "below_horizon", "fade_in_daylight", "moons"}
    assert night == set(Night.__dataclass_fields__)


def test_moons_and_stars_from_the_page(app, w):
    t = w.lighting_panel.night_tab
    now = lambda: w.engine.get_lighting().get("night")  # noqa: E731
    wait = lambda cond, what="": wait_until(cond, 30, pump=app.processEvents, what=what)  # noqa: E731
    assert not t.on_box.isChecked() and t.moon_box.isHidden()
    t.add_btn.click()
    wait(lambda: now() and t.moon_name == "Moon" and t.on_box.isChecked() and t.moon_list.count() == 1)
    ahead = t.ahead()
    assert now()["moons"][0]["azimuth"] == ahead["azimuth"] and now()["moons"][0]["elevation"] == ahead["elevation"]
    t.boxes[("moon", "size")].setValue(8.0)
    t.boxes[("moon", "phase")].setValue(0.25)
    wait(lambda: now()["moons"][0]["size"] == 8.0 and now()["moons"][0]["phase"] == 0.25)
    t.add_btn.click()
    wait(lambda: len(now()["moons"]) == 2 and t.moon_name == "Moon 2")  # the new one is picked
    t.surface.setCurrentIndex(t.surface.findData("lava"))
    t.surface.activated.emit(t.surface.currentIndex())
    t.swatches[("moon", "color")].put(QColor("#ff8000"))
    wait(lambda: now()["moons"][1]["surface"] == "lava" and np.allclose(now()["moons"][1]["color"], [1.0, 0.2158, 0.0], atol=2e-3))
    assert now()["moons"][0]["surface"] == "moon"
    t.name_edit.setText("Ember")
    t.name_edit.editingFinished.emit()
    wait(lambda: now()["moons"][1]["name"] == "Ember" and t.moon_name == "Ember" and t.moon_list.item(1).text() == "Ember")
    t.name_edit.setText("Moon")  # taken: it keeps its own
    t.name_edit.editingFinished.emit()
    assert t.name_edit.text() == "Ember" and t.moon_name == "Ember"
    with pytest.raises(CommandError, match="already a moon"):
        w.engine.set_moon("Ember", rename="Moon")
    t.boxes[("night", "density")].setValue(0.5)
    wait(lambda: now()["density"] == 0.5)
    t.remove_btn.click()
    wait(lambda: [m["name"] for m in now()["moons"]] == ["Moon"] and t.moon_name == "Moon")
    t.on_box.click()
    wait(lambda: now()["enabled"] is False)
    assert now()["moons"][0]["size"] == 8.0, "off keeps the settings"
    t.lat.setValue(51.5)
    t.date.setDate(QDate(2026, 6, 21))
    t.time.setTime(QTime(23, 30))
    t.place_btn.click()
    wait(lambda: now()["catalog"] == "earth" and now()["latitude"] == 51.5 and t.catalog.currentData() == "earth")


def test_drag_the_moon_across_the_sky(app, w):
    wait = lambda cond, what="": wait_until(cond, 30, pump=app.processEvents, what=what)  # noqa: E731
    w.engine.add_moon(size=10.0, azimuth=0.0, elevation=20.0)
    w.lighting_panel.reload()
    w.set_shading("lit")
    w._refresh_handles()
    g = w.viewport.handles[0]
    assert isinstance(g, NH.MoonGizmo) and g.node == "Moon"
    cam = w.viewport.camera
    g.shapes(cam, 900)
    want = NH.towards(15.0, 35.0)
    by = (np.asarray(cam.eye()) + NH.FAR * 1.3 * want - np.asarray(g.desc["origin"])).tolist()
    w._on_handle(g, "center", {"by": by}, False)
    w._on_handle(g, "center", {"by": by}, False)  # each step counts from where the drag began
    assert abs(g.m["azimuth"] - 15.0) < 0.01 and w.engine.get_lighting()["night"]["moons"][0]["azimuth"] == 0.0
    w._on_handle(g, "center", {"by": by}, True)
    wait(lambda: abs(w.engine.get_lighting()["night"]["moons"][0]["elevation"] - 35.0) < 0.01)
    wait(lambda: abs(w.viewport.handles[0].m["azimuth"] - 15.0) < 0.01)
    g = w.viewport.handles[0]
    shapes = {s.part: s for s in g.shapes(cam, 900)}
    d = shapes["size"].dots[0] - shapes["center"].dots[0]
    w._on_handle(g, "size", {"by": d.tolist()}, True)  # the rim twice as far out
    wait(lambda: abs(w.engine.get_lighting()["night"]["moons"][0]["size"] - 20.0) < 0.4)
    w.toggle_drawer("Lighting", True)  # no moon in the way there
    wait(lambda: not w.lighting_panel.world_page.isVisible())
    w._refresh_handles()
    assert not any(isinstance(g, NH.MoonGizmo) for g in w.viewport.handles)


def test_the_page_fits_the_sidebar(app, w):
    t = w.lighting_panel.night_tab
    w.engine.add_moon()
    w.lighting_panel.reload()
    app.processEvents()
    area = t.parentWidget()
    while not isinstance(area, QScrollArea):
        area = area.parentWidget()
    assert area.widget().minimumSizeHint().width() <= area.viewport().width()
