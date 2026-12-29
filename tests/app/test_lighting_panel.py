# SPDX-License-Identifier: GPL-3.0-or-later
"""The Light verb's panel (docs/plans/lighting.md, acceptance 4): a preset click lights the shot as one undo step,
the view follows the scene's lighting, and lamps can be added, changed and removed from the panel."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine
from orrunfx.look import lighting as LT


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60, what=""):
    wait_until(cond, timeout, pump=app.processEvents, what=what)


@pytest.fixture
def window(app):
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "subject", position=[0.0, 0.0, 0.9], half_extents=[0.2, 0.15, 0.9])
    w = MainWindow(engine=e, layout="stage")
    w.autocook_btn.setChecked(False)
    w.resize(1600, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.cancel_cook()
    w.close()


def test_light_verb_preset_lamps_and_undo(app, window):
    w = window
    w._stage_verb("Light")
    wait(app, lambda: w.lighting_panel.isVisible())
    p = w.lighting_panel
    assert w.viewport.render_look().preset == ""  # an old scene: the studio until it is lit
    p.preset_group.setCurrentText("Studio")
    btn = p.findChild(QPushButton, "lightPreset_portrait")
    assert btn is not None and btn.toolTip()
    btn.click()
    wait(app, lambda: (w.engine.scene.lighting or {}).get("preset") == "portrait")
    look = w.viewport.render_look()
    assert look.preset == "portrait" and look.backdrop is not None and len(look.lights) == 3
    assert w.viewport.render_look() is look, "the same Look while nothing changed (Rendered keys on it)"
    wait(app, lambda: btn.isChecked() and p.lamp_list.count() == 3)
    # a lamp: add a spot, then change its power from the panel
    p.add_kind.setCurrentText("Spot")
    p.findChild(QPushButton, "lightingAdd").click()
    wait(app, lambda: len(w.engine.get_lighting()["lights"]) == 4 and p.lamp_list.count() == 4)
    new = w.engine.get_lighting()["lights"][-1]["name"]
    p.lamp_list.setCurrentRow(3)
    assert p.light_name == new
    p.lamp_boxes["power"].setValue(123.0)
    wait(app, lambda: abs(next(x for x in w.engine.get_lighting()["lights"] if x["name"] == new)["power"] - 123) < 1e-6)
    assert w.viewport.render_look() is not look
    # the lamp on the stage: its handle moves it, its aim dot turns it (one set_light on release)
    w._refresh_handles()
    g = w.viewport.handles[0]
    assert getattr(g, "light", False) and g.node == new
    pos0 = next(x for x in w.engine.get_lighting()["lights"] if x["name"] == new)["position"]
    w._on_handle(g, "x", {"by": [0.5, 0.0, 0.0]}, False)  # preview: only the drawing moves
    assert next(x for x in w.engine.get_lighting()["lights"] if x["name"] == new)["position"] == pos0
    w._on_handle(g, "x", {"by": [0.5, 0.0, 0.0]}, True)
    wait(app, lambda: abs(next(x for x in w.engine.get_lighting()["lights"]
                               if x["name"] == new)["position"][0] - (pos0[0] + 0.5)) < 1e-6)
    # the handle follows: a new one with the lamp's new place (the dragged one's drawing was there from the preview on)
    wait(app, lambda: abs(w.viewport.handles[0].li["position"][0] - (pos0[0] + 0.5)) < 1e-6)
    g = w.viewport.handles[0]
    target = [0.0, 0.0, 0.0]
    w._on_handle(g, "aim", {"to": target}, True)
    def aimed():
        li = next(x for x in w.engine.get_lighting()["lights"] if x["name"] == new)
        v = [t - q for t, q in zip(target, li["position"])]
        n = sum(c * c for c in v) ** 0.5
        return sum(a * b / n for a, b in zip(v, li["direction"])) > 0.999
    wait(app, aimed)
    # exposure and the world
    w.render_panel.exposure.setValue(1.5)
    w.render_panel.exposure.editingFinished.emit()
    wait(app, lambda: abs(w.engine.get_lighting()["exposure"] - 1.5) < 1e-6,
         what=lambda: f"{w.render_panel.exposure.value()} {w.notice_label.text()} {[w.log.item(i).text() for i in range(w.log.count())][-6:]}")
    p.fog_box.setChecked(True)
    wait(app, lambda: w.engine.get_lighting()["atmosphere"] is not None and p.fog_vis.isEnabled())
    p.fog_vis.setValue(7.5)
    wait(app, lambda: abs(w.engine.get_lighting()["atmosphere"]["visibility"] - 7.5) < 1e-6)
    p.fog_box.setChecked(False)
    wait(app, lambda: w.engine.get_lighting()["atmosphere"] is None and not p.fog_vis.isEnabled())
    p.world_kind.setCurrentIndex(p.world_kind.findData("sky"))
    wait(app, lambda: w.engine.get_lighting()["world"]["kind"] == "sky",
         what=lambda: f"{p.world_kind.currentData()} {w.notice_label.text()} {w.engine.get_lighting()['world']}")
    p.world_kind.setCurrentIndex(p.world_kind.findData("hdri"))  # switching to HDRI takes the one the combo shows
    wait(app, lambda: w.engine.get_lighting()["world"]["kind"] == "hdri"
         and w.engine.get_lighting()["world"]["hdri"] == p.hdri_combo.currentText())
    # remove, then undo back
    p.findChild(QPushButton, "lightingRemove").click()
    wait(app, lambda: len(w.engine.get_lighting()["lights"]) == 3)
    w.undo()
    wait(app, lambda: len(w.engine.get_lighting()["lights"]) == 4 and p.lamp_list.count() == 4, 20,
         what=lambda: f"{w.engine.get_history()} {p.lamp_list.count()}")


def test_lighting_edits_keep_the_simulated_frames():
    """Light never touches the simulation: the live sim is kept when only lighting or render settings change."""
    from orrunfx.app.worker import _sans_render

    assert _sans_render({"render": {"spp": 4}, "lighting": {"exposure": 1.0}, "objects": [1]}) == {"objects": [1]}


def test_presets_from_the_view_that_shows_the_light(app, window):
    """Owner, 2026-12-21: no lighting presets in sight in Rendered. The view's top right names the light while Lit or
    Rendered shows it, and its menu lights the shot in one undo step, facing this view."""
    w = window
    st = w.stage
    assert st.light_btn.accessibleName() == "Light: Default Studio", "a window that opens in Lit shows it without a mode change"
    w.set_shading("solid")
    assert st.light_btn.isHidden()
    w.set_shading("lit")
    assert st.light_btn.isVisible() and st.light_btn.accessibleName() == "Light: Default Studio"
    assert st.light_btn in st.focus_order()
    m = w.light_menu()
    acts = {a.text(): a for a in m.actions()}
    assert m.actions()[0].text() == "Three-point Portrait" and {"Studio", "Outdoor", "Dramatic", "Stylized"} <= set(acts)
    assert sum(len(a.menu().actions()) for a in m.actions() if a.menu() is not None) == len(LT.PRESETS)
    assert acts["Default Studio"].isChecked()
    w.selected = "a node with no place in the scene"  # lights everything instead of refusing
    w.viewport.camera.yaw += 2.0  # not the front a scene has by default
    eye = w.viewport.camera.eye()
    acts["Three-point Portrait"].trigger()
    wait(app, lambda: st.light_btn.accessibleName() == "Light: Three-point Portrait")
    drop = w.engine.scene.lighting["backdrop"]
    yaw = LT.frame(*w.engine._subject("")[:2], [float(x) for x in eye]).yaw()
    assert drop["yaw"] == pytest.approx(yaw), "the sweep stands behind the subject as this view sees it"
    w.undo()
    wait(app, lambda: st.light_btn.accessibleName() == "Light: Default Studio")
    w.set_shading("solid")
    assert st.light_btn.isHidden()
    w.light_preset("candle")  # from the Z menu in Solid: the view changes to one that shows it
    wait(app, lambda: st.light_btn.isVisible() and st.light_btn.accessibleName() == "Light: Candle")
    assert w.viewport.shading == "lit"
    w.resize(760, 700)  # a small window
    app.processEvents()
    if st.light_btn.isVisible():  # a far wider fallback font leaves no room for it at this size
        assert st.light_btn.width() >= st.light_btn.sizeHint().width() - 2
    wait(app, lambda: st.view_l.arm.rect().contains(st.play_btn.geometry()))
    w.resize(2560, 1200)  # room for the name in any font (the Windows CI machines' fallback is far wider)
    app.processEvents()
    assert st.light_btn.text() == "Candle"
