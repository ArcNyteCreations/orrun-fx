# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lamps tab: gel, pattern, flaps, blockers, portals and Solo (docs/plans/light-and-render.md)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, what=""):
    wait_until(cond, 60, pump=app.processEvents, what=what)


@pytest.fixture
def window(app):
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "subject", position=[0.0, 0.0, 0.9], half_extents=[0.2, 0.15, 0.9])
    e.set_lighting(world={"kind": "const"})
    e.add_light("area", name="panel")
    e.add_light("spot", name="spot")
    w = MainWindow(engine=e, layout="stage")
    w.autocook_btn.setChecked(False)
    w.resize(1600, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    w._stage_verb("Light")
    wait(app, w.lighting_panel.isVisible)
    yield w
    w.cancel_cook()
    w.close()


def pick(w, name):
    p = w.lighting_panel
    p.lamp_list.setCurrentRow([li["name"] for li in p.lighting()["lights"]].index(name))


def lamp(w, name):
    return next(x for x in w.engine.get_lighting()["lights"] if x["name"] == name)


def test_what_a_lamp_has_on_it(app, window):
    w, x = window, window.lighting_panel.extras
    pick(w, "spot")
    assert not x.portal.isEnabled() and not x.boxes[("lamp", "pattern_size", 0)].isEnabled()
    x.pattern.setCurrentIndex(x.pattern.findData("leaves"))
    x.pattern.activated.emit(x.pattern.currentIndex())
    wait(app, lambda: lamp(w, "spot").get("pattern") == "leaves")
    wait(app, x.boxes[("lamp", "pattern_size", 0)].isEnabled)
    x.boxes[("lamp", "pattern_size", 1)].setValue(2.0)
    wait(app, lambda: tuple(lamp(w, "spot").get("pattern_size", ())) == (0.0, 2.0))
    x.gel.changed([1.0, 0.5, 0.0])
    x.shadow.click()
    wait(app, lambda: lamp(w, "spot")["cast_shadow"] is False and lamp(w, "spot").get("gel"))
    pick(w, "panel")
    assert x.shadow.isChecked() and x.pattern.currentText() == "None" and "gel" not in lamp(w, "panel")
    x.portal.click()
    wait(app, lambda: lamp(w, "panel").get("portal") is True)


def test_blockers(app, window):
    w, x = window, window.lighting_panel.extras
    pick(w, "spot")
    x.add_btn.click()
    wait(app, lambda: x.list.count() == 1 and not x.blocker_box.isHidden())
    assert x.works_on.currentText() == "spot"
    x.boxes[("blocker", "position", 2)].setValue(2.5)
    wait(app, lambda: w.engine.get_lighting()["blockers"][0]["position"][2] == 2.5)
    x.works_on.setCurrentIndex(0)
    x.works_on.activated.emit(0)
    wait(app, lambda: not w.engine.get_lighting()["blockers"][0]["lights"])
    x.remove_btn.click()
    wait(app, lambda: x.list.count() == 0 and x.blocker_box.isHidden())


def test_portals_from_the_panel(app, window):
    w, x = window, window.lighting_panel.extras
    assert not x.portals_btn.isEnabled()
    w.engine.building_add(kind="cottage", at=[5.0, 3.0, 0.0], detail="far")
    w.lighting_panel.reload()
    assert x.building.count() == 1
    x.portals_btn.click()
    wait(app, lambda: any(li.get("portal") for li in w.engine.get_lighting()["lights"]))


def test_solo_is_the_views_own(app, window):
    w, p = window, window.lighting_panel
    pick(w, "spot")
    saved, whole = w.engine.scene.to_dict(), w.viewport.render_look()
    p.solo.button.click()
    alone = w.viewport.render_look()
    assert [li.name for li in alone.lights] == ["spot"] and alone.world.color == (0.0, 0.0, 0.0)
    assert w.viewport.render_look() is alone, "the same Look while nothing changed (Rendered keys on it)"
    assert w.engine.scene.to_dict() == saved
    from orrunfx.app import final_render as FR

    assert {li.name for li in FR.shot_from_view(w.viewport, w.engine).look.lights} >= {"panel", "spot"}, "renders keep every lamp"
    assert [li.name for li in FR.shot_from_view(w.viewport, w.engine, fine=False).look.lights] == ["spot"]
    pick(w, "panel")
    assert [li.name for li in w.viewport.render_look().lights] == ["panel"]
    p.solo.button.click()
    assert w.viewport.render_look() is whole
