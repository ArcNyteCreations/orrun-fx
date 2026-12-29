# SPDX-License-Identifier: GPL-3.0-or-later
"""UI tests: run headless (QT_QPA_PLATFORM=offscreen) on the CPU."""

import importlib.util
import os
import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast, wait_until

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import CommandError  # noqa: E402
from orrunfx.app.theme import TOKENS, stylesheet  # noqa: E402
from orrunfx.app.viewport import OrbitCamera, quat_to_matrix  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300, what=""):
    wait_until(cond, timeout, pump=app.processEvents, what=what)


@pytest.fixture
def window(app, undrawn_water):
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06)
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_stylesheet_uses_tokens():
    css = stylesheet()
    assert TOKENS["accent"] in css and TOKENS["bg.app"] in css


def test_camera_projects_target_to_centre():
    cam = OrbitCamera()
    cam.target[:] = (1.0, 2.0, 3.0)
    xy, z = cam.project(cam.target, 800, 600)
    assert xy[0] == pytest.approx([400, 300]) and z[0] == pytest.approx(cam.distance)


def test_camera_starts_above_the_ground():
    cam = OrbitCamera()
    cam.target[:] = (0.5, 0.5, 0.2)
    assert cam.eye()[2] > cam.target[2]


def test_quat_identity():
    assert (quat_to_matrix([0, 0, 0, 1]) == pytest.approx(__import__("numpy").eye(3)))


def test_scene_loads_into_outliner_and_viewport(window):
    top = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert top == ["Rigid Bodies", "Water", "Colliders"]
    assert window.outliner.topLevelItem(0).childCount() == 3
    assert window.viewport.snapshot is not None and window.viewport.snapshot.frame == 0


def test_step_play_and_scrub(app, window):
    window.step(2)
    wait(app, lambda: not window.busy and max(window.frames) >= 2)
    assert window.frame_label.text() == "F 002"
    window.toggle_play()
    wait(app, lambda: max(window.frames) >= 4)
    window.toggle_play()
    wait(app, lambda: not window.busy)
    assert not window.play_timer.isActive()
    window.slider.setValue(1)  # scrubbing shows a cached frame without simulating
    assert window.viewport.snapshot.frame == 1


@pytest.mark.serial
def test_ui_never_blocks_while_stepping(app, window):
    # sending a step returns at once: the simulation runs on the worker thread
    t0 = time.perf_counter()
    window.step(6)
    assert_fast(time.perf_counter() - t0, 0.05, "sending a step")
    # while it runs, the event loop keeps turning (each pass only paints a frame)
    while window.busy:
        t0 = time.perf_counter()
        app.processEvents()
        assert_fast(time.perf_counter() - t0, 0.5, "one pass of the event loop while stepping")
        time.sleep(0.01)


def test_select_and_edit_parameter_rebuilds(app, window):
    window.select("heavy")
    assert window.viewport.selected == "heavy"
    window._edit("heavy", "density", None, 2500.0)
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_param("heavy", "density") == 2500.0
    assert window.engine.sim.frame == 0


def test_activity_log_merges_steps(app, window):
    window.step(1)
    wait(app, lambda: not window.busy)
    window.step(1)
    wait(app, lambda: not window.busy)
    assert window.log.item(window.log.count() - 1).text().endswith("step × 2")


def test_errors_are_shown_not_raised(app, window):
    window.send("set_param", name="nope", param="density", value=1)
    wait(app, lambda: not window.busy)
    assert "nope" in window.status_left.text()


def test_reset(app, window):
    window.step(2)
    wait(app, lambda: not window.busy)
    window.reset()
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame == 0 and list(window.frames) == [0]


def test_screenshot(window, tmp_path):
    img = window.grab()
    assert img.width() > 1000
    assert img.save(str(tmp_path / "ui.png"))


def test_workspaces_switch_panels(app, window):
    """Stage: a workspace opens its verb's drawers; Review shows only the shot."""
    w = window
    w.set_workspace("Review")
    # watching: shot, time and the render settings (the Render bench pins them right; benches, 2026-12-20)
    assert {"Render", "Timeline"} <= set(w.stage_open) and "Graph" not in w.stage_open
    assert not w.stage.drawers["Lens"].isVisible()
    w.set_workspace("FX")
    assert "Graph" in w.stage_open and w.stage.drawers["Graph"].isVisible()  # the Lens follows the selection
    w.set_workspace("Cloth")  # the pattern window beside the 3D view
    assert "Pattern" in w.stage_open and w.stage.drawers["Pattern"].isVisible()
    assert "Graph" not in w.stage.open  # slides away
    w.set_workspace("Bogus")  # not a workspace: ignored
    assert w.workspace == "Cloth"
    w.set_workspace("Character")  # its own panels open beside the shot
    assert w.character_dock.isVisible() and w.create_dock.isVisible()
    w.set_workspace("Layout")
    assert "Pattern" not in w.stage.open and not w.character_dock.isVisible()


def test_view_rails(window):
    window.set_view("top")
    assert window.viewport.camera.pitch > 1.4 and window.view_buttons["top"].isChecked()
    window.set_view("front")
    assert window.viewport.camera.pitch == 0.0
    window.display_buttons["particles"].setChecked(False)
    assert window.viewport.show_particles is False
    window.set_display("particles", True)
    assert window.viewport.show_particles and window.display_buttons["particles"].isChecked()


def test_preset_strip_loads_presets(app, window):
    assert window.preset_actions["fluid_tank_gate"].isChecked()
    window.preset_actions["dam_break"].trigger()
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.scene.object_names() == ["water"]
    assert window.scene_label.text() == "Dam break"


def test_undo_redo_from_the_window(app, window, monkeypatch):
    assert not window.redo_btn.isEnabled()
    window._edit("heavy", "density", None, 2200.0)
    wait(app, lambda: not window.busy)
    assert window.undo_btn.isEnabled() and "heavy: density" in window.undo_btn.toolTip()
    said, notice = [], window.notice  # what was said, not what still shows: it goes after 5 s, and a slow machine can miss it
    monkeypatch.setattr(window, "notice", lambda text, *a, **k: (said.append(text), notice(text, *a, **k))[1])
    window.undo()
    wait(app, lambda: any(t.startswith("Undid") for t in said), what=lambda: f"said {said}, pending {window.pending}, "
         f"status {window.status_left.text()!r}, history {window.engine.get_history()}")
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "density") == 3000.0
    assert window.redo_btn.isEnabled()
    window.redo()
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "density") == 2200.0


def test_auto_cook_resimulates_to_the_playhead(app, window):
    window.step(3)
    wait(app, lambda: not window.busy)
    assert window.slider.value() == 3
    window._edit("light", "density", None, 300.0)
    wait(app, lambda: not window.busy)
    assert window.cooking is None and window.engine.sim.frame == 3
    assert sorted(window.frames) == [0, 1, 2, 3]


def test_the_playhead_put_somewhere_while_an_edit_is_built_stays_there(app, window):
    """An edit at frame 0, then the playhead put at 5 before the rebuilt first frame is here: that frame took it back to 0,
    and the next key landed on (and deleted) the first one (judges, 2026-12-28)."""
    window.slider.setValue(0)
    window._edit("light", "density", None, 305.0)
    window.slider.setValue(5)
    wait(app, lambda: not window.busy)
    assert window.slider.value() == 5


def test_edits_while_it_cooks_again_never_move_the_playhead(app, window):
    """The frame went to 0 and walked back after an edit; a second edit on the way took the frame it had reached for the
    one being worked on, and stayed there (bots, 2026-12-25)."""
    window.step(8)
    wait(app, lambda: not window.busy)
    assert window.slider.value() == 8
    from PySide6.QtCore import QObject, Slot

    seen = set()

    class Look(QObject):  # (a plain function would run on the worker's thread, beside the window)
        @Slot(object)
        def look(self, snap):
            window._on_frame(snap)
            seen.add((window.slider.value(), window.frame_label.text()))

    see = Look()
    window.worker.frameReady.disconnect(window._on_frame)
    window.worker.frameReady.connect(see.look)
    try:
        for density in (310.0, 320.0, 330.0):
            window._edit("light", "density", None, density)
            wait(app, lambda: window.cooking is not None and window.last_cooked >= 2)
        window._edit("light", "density", None, 340.0)  # and two at once
        window._edit("light", "density", None, 345.0)
        wait(app, lambda: not window.busy and window.cooking is None)
    finally:
        window.worker.frameReady.disconnect(see.look)
        window.worker.frameReady.connect(window._on_frame)
    assert seen == {(8, "F 008")}
    assert sorted(window.frames) == list(range(9)) and window.engine.sim.frame == 8
    assert window.viewport.snapshot.frame == 8
    window.step(1)  # the playhead goes with a frame that was asked for
    wait(app, lambda: not window.busy)
    assert window.slider.value() == 9


def test_auto_cook_off_only_rebuilds(app, window):
    window.autocook_btn.setChecked(False)
    window.step(2)
    wait(app, lambda: not window.busy)
    window._edit("light", "density", None, 350.0)
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame == 0


def test_cook_can_be_cancelled(app, window):
    window.cook_to(40)
    window._stage_sync()
    assert window.cooking is not None and window.stage.cancel_btn.isVisibleTo(window)
    wait(app, lambda: len(window.frames) >= 2)
    window.stage.cancel_btn.click()
    assert window.cooking is None and "cancelled" in window.notice_label.text()
    window._stage_sync()
    assert not window.stage.cancel_btn.isVisibleTo(window)
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame < 40


def test_next_frame_past_the_simulated_ones_can_be_cancelled(app, window):
    window.slider.blockSignals(True)
    window.slider.setValue(39)  # nothing is simulated yet: the next frame needs 40 of them
    window.slider.blockSignals(False)
    window.step(1)
    assert window.cooking is not None and window.cooking["target"] == 40
    wait(app, lambda: len(window.frames) >= 2)
    window.cancel_cook()
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame < 40


def test_palette_runs_window_actions(app, window):
    window.open_palette()
    titles = [e.title for e in window.palette_entries()]
    assert "Select heavy" in titles and "Load preset: Dam break" in titles and "Top view" in titles
    window.palette.input.setText("top view")
    window.palette.run_current()
    assert window.view_buttons["top"].isChecked()


def test_playback_through_cache_and_loop(app, window):
    window.step(4)
    wait(app, lambda: not window.busy and window.last_cooked >= 4)
    window.set_play_range(1, 3)
    assert (window.in_spin.value(), window.out_spin.value()) == (1, 3)
    window.slider.setValue(0)
    window.toggle_play()  # starts at the range start, plays cached frames, loops
    seen = set()
    wait(app, lambda: seen.add(window.slider.value()) or seen >= {1, 2, 3})
    window.stop()
    assert window.last_cooked == 4  # nothing extra was cooked
    assert 0 not in seen and 4 not in seen


def test_play_without_loop_stops_at_end(app, window):
    window.loop_btn.setChecked(False)
    window.set_play_range(0, 2)
    window.toggle_play()
    wait(app, lambda: not window.play_timer.isActive())
    assert window.slider.value() == 2


def test_typing_past_the_end_extends_the_timeline(window):
    window.set_play_range(0, 300)
    assert window.slider.maximum() == 300 and window.end_frame == 300


def test_prev_frame_and_realtime(app, window):
    window.step(2)
    wait(app, lambda: not window.busy and window.last_cooked >= 2)
    window.prev_frame()
    assert window.slider.value() == 1
    window.realtime_btn.setChecked(True)
    assert window.play_timer.interval() == round(1000 / 24)


def test_markers_from_the_window(app, window):
    window.slider.setValue(0)
    window.add_marker("start")
    wait(app, lambda: not window.busy)
    assert window.slider.markers and window.slider.markers[0]["name"] == "start"
    assert any(e.title.startswith("Go to marker start") for e in window.palette_entries())
    window.undo()
    wait(app, lambda: not window.busy)
    assert window.slider.markers == [] and window.engine.sim is not None


def test_cache_lanes_follow_the_solvers(window):
    assert [name for name, _ in window.slider.lanes] == ["rigid", "fluid"]


def test_sound_material_is_a_drop_down_that_edits_the_box(app, window):
    from PySide6.QtWidgets import QComboBox

    from orrunfx.app.widgets import PropPanel

    window.select("heavy")
    app.processEvents()
    window.lens_trays.show_tray("PHYSICS")
    for box in window.params.findChildren(PropPanel):
        if box.toggle.text() == "Sound" and not box.toggle.isChecked():
            box.toggle.click()
    combos = [w for w in window.params.findChildren(QComboBox) if w.isVisibleTo(window.params) and w.findData("auto") >= 0 and w.findData("wood") >= 0]
    assert len(combos) == 1 and combos[0].key() == "auto" and combos[0].count() > 10
    combos[0].setCurrentText("Wood")
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_param("heavy", "sound_material") == "wood"
    window._edit("heavy", "sound_material", None, "teapot")  # not on the list: refused, not raised
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "sound_material") == "wood"


def test_a_force_from_the_window(app, window):
    """Wind and a magnet land in the outliner, are drawn in the viewport and their settings show."""
    window.new_scene()
    wait(app, lambda: not window.busy)
    window.add_force("wind")
    wait(app, lambda: not window.busy)
    window.add_force("magnet")
    wait(app, lambda: not window.busy)
    names = [f.name for f in window.engine.scene.forces]
    assert len(names) == 2
    top = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert "Force Fields" in top
    window.select(names[0])
    app.processEvents()
    drawn = window.viewport.force_lines()
    assert len(drawn) == 2 and {token for _pts, (token, _s) in drawn} == {"select", "geo.points"}
    window._edit(names[0], "speed", None, 12.0)
    wait(app, lambda: not window.busy)
    assert window.engine.get_param(names[0], "speed") == 12.0
    window.viewport.hidden = {names[1]}
    assert len(window.viewport.force_lines()) == 1
    window.undo()
    wait(app, lambda: not window.busy)
    assert window.engine.get_param(names[0], "speed") != 12.0


def test_pyro_preset_from_the_window(app, window):
    """A smoke preset lands in the outliner, its panels show, and the ride-on name is a text field."""
    from PySide6.QtWidgets import QLineEdit

    window.new_scene()  # nothing else in the scene may refresh the views for it
    wait(app, lambda: not window.busy)
    window.add_pyro("smoke_column", scale=0.25, detail=0.5)
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    top = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert "Smoke and Fire" in top
    assert [d.name for d in window.engine.scene.gas_domains] == ["smoke1"]
    source = window.engine.scene.gas_sources[0].name
    window.select(source)
    app.processEvents()
    fields = [w for w in window.params.findChildren(QLineEdit)
              if w.isVisibleTo(window.params) and w.objectName() not in ("qt_spinbox_lineedit", "lensFilter") and w.toolTip()]
    assert [f.text() for f in fields] == [""] * 3  # what it rides on (the preset's own, and what the source got from it), and the model it could fill
    window._edit(source, "attach_to", None, "ghost")  # names nothing: refused, not raised
    wait(app, lambda: not window.busy)
    assert window.engine.get_param(source, "attach_to") == ""
    window.add_pyro("campfire")  # one gas domain per scene: a notice, not a crash
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.gas_domains) == 1
    window.step(1)
    wait(app, lambda: not window.busy and 1 in window.frames)
    window.select("smoke1")
    app.processEvents()


def test_a_ready_made_fire_is_changed_from_its_own_panel(app, window):
    """Clicking a fire (its domain or its source) shows controls that work: smoke, strength, wind and the rest."""
    from orrunfx.app.main_window import NODE_OWNER

    window.new_scene()
    wait(app, lambda: not window.busy)
    window.add_pyro("campfire", scale=0.25, detail=0.3)
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    fire, bed = window.engine.scene.gas_domains[0].name, window.engine.scene.gas_sources[0].name
    was = window.engine.scene.gas_domains[0].soot
    for name in (fire, bed):
        window.select(name)
        app.processEvents()
        window.lens_trays.show_tray("PHYSICS")
        smoke = window._lens_spins[(NODE_OWNER + fire, "smoke", None)]
        assert smoke.isEnabledTo(window.params) and smoke.isVisibleTo(window.params)
        if (name, "soot", None) in window._lens_spins:
            assert not window._lens_spins[(name, "soot", None)].isEnabledTo(window.params)  # worked out, not set
    smoke.setValue(3.0)
    smoke.editingFinished.emit()
    wait(app, lambda: not window.busy)
    assert window.engine.scene.gas_domains[0].soot == pytest.approx(3 * was)


def test_a_breakable_wall_from_the_node_menu_shows_its_panels_and_pieces(app, window):
    from PySide6.QtWidgets import QComboBox

    window.new_scene()
    wait(app, lambda: not window.busy)
    window.add_node("breakable")
    wait(app, lambda: not window.busy and window.engine.scene.breakables)
    name = window.engine.scene.breakables[0].name
    shown = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert "Rigid Bodies" in shown
    window.select(name)
    app.processEvents()
    window.lens_trays.show_tray("PHYSICS")  # as in Blender, on the Physics tab
    combos = [w for w in window.params.findChildren(QComboBox) if w.isVisibleTo(window.params)]
    assert {c.currentText() for c in combos} >= {"Concrete", "Auto", "On"}
    window._edit(name, "material", None, "glass")
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_object(name)["material"] == "glass"
    window.step()
    wait(app, lambda: not window.busy and window.engine.sim is not None and window.engine.sim.frame >= 1)
    # the status line takes the frame's stats a few events after the step answers: one pump of the event loop was
    # not always enough on a busy runner (issue 124)
    wait(app, lambda: "pieces" in window.status_left.text(), timeout=30)


def test_params_without_a_spec_show_text_and_toggles_not_number_boxes(window):
    # A node removed by the worker mid-refresh has no spec; its text value went into a number box and
    # crashed the window (ui-stress seed 7415 on main, issue 96).
    from orrunfx.app.main_window import NODE_OWNER
    from orrunfx.app.widgets import PropPanel

    panel = PropPanel("Parameters")
    window._rows(panel, "group", NODE_OWNER + "gone", {"class": "point", "on": True, "size": 2.0},
                 ["class", "on", "size"])


def test_objects_with_unset_or_nested_values_open_in_the_lens(app):
    """ui-stress seeds 29625, 30015, 27411: a value left unset (a buckle's density comes from its material, a snap
    that never lets go) or nested (a field collider's keyframes) went into a number box and crashed the window;
    and a field collider or hair object had no kind, so get_object itself failed. They read as text instead."""
    from PySide6.QtWidgets import QLabel

    from orrunfx.scene.scene import FieldCollider, HairObject, Hardware, Keyframe, Snap, Strap

    w = MainWindow(end_frame=24)
    sc = w.engine.scene
    sc.hardware.append(Hardware("buckle", (0.0, 0.0, 1.0), (0.02, 0.02, 0.004)))
    sc.straps.append(Strap("strap", (0.0, 0.0, 1.0), (0.3, 0.0, 1.0)))
    sc.snaps.append(Snap("snap", "strap", "start", "buckle"))
    sc.field_colliders.append(FieldCollider("mould", node="field1", keys=[Keyframe(0.0, (0.0, 0.0, 0.0))]))
    sc.hair.append(HairObject("fur"))
    assert w.engine.get_object("mould")["kind"] == "field_collider" and w.engine.get_object("fur")["kind"] == "hair"
    for name, text in (("buckle", "auto"), ("strap", "auto"), ("snap", "auto"), ("mould", "1 item")):
        w.select(name)
        assert [lab for lab in w.params.findChildren(QLabel) if lab.text() == text], f"{name}: shows {text}"
    w.select("fur")
    for name in ("mould", "fur"):  # moving one is a plain refusal, never an internal error
        with pytest.raises(CommandError, match="cannot be moved"):
            w.engine.translate_object(name, [0.0, 0.0, 1.0])
    w.close()


def test_field_colliders_and_hair_objects_are_listed_in_the_outliner(app):
    """ui-stress seed 32224 on main: Use Field As Collider made rk_part_collider, an object of the scene, but the
    Outliner listed no field colliders (nor hair objects), so it was out of step with the scene."""
    from PySide6.QtCore import Qt

    from orrunfx.scene.scene import FieldCollider, HairObject

    w = MainWindow(end_frame=24)
    sc = w.engine.scene
    sc.field_colliders.append(FieldCollider("rk_part_collider", node="rk_part"))
    sc.hair.append(HairObject("fur"))
    w._refresh_scene()
    shown = {w.outliner.topLevelItem(i).text(0): [w.outliner.topLevelItem(i).child(k).data(0, Qt.UserRole)
                                                 for k in range(w.outliner.topLevelItem(i).childCount())]
             for i in range(w.outliner.topLevelItemCount())}
    assert shown["Field Colliders"] == ["rk_part_collider"] and shown["Hair"] == ["fur"]
    assert sorted(n for names in shown.values() for n in names if n) == sorted(sc.object_names())
    w.close()


def test_closing_a_window_mid_command_waits_for_it_before_winding_down(app):
    """A command longer than closeEvent's 5 s wait (a character build) kept running while the window deleted its
    thread, which aborted the whole process. The thread is now kept alive until the command ends, and only then are
    its sim process and autosave wound down, on the main thread."""
    from orrunfx.app import main_window as M

    w = MainWindow()
    w.show()
    calls = []
    w.worker.shutdown = lambda: calls.append(w.thread.isRunning())
    w.engine.slow_for_test = lambda: time.sleep(6.5) or {}
    w.send("slow_for_test")
    wait(app, lambda: w.busy, timeout=10)
    w.close()
    assert len(M._RUNNING_ON) == 1 and calls == []  # still running: held, nothing closed under it
    wait(app, lambda: not M._RUNNING_ON and calls, timeout=30)
    assert calls == [False]  # wound down once, after the thread stopped


def test_a_sand_pour_from_the_window(app, window, monkeypatch):
    """Add > Sand, Snow and Mud > Sand Pour: the shape it falls from is drawn and picked in the viewport."""
    if importlib.util.find_spec("slangpy") is None:
        pytest.skip("sand needs SlangPy")
    monkeypatch.setattr(window, "_scene_changed", lambda target: None)  # the sand itself is tests/mpm's
    window.new_scene()
    wait(app, lambda: not window.busy)
    window.add_mpm("sand")
    window.add_mpm("sand", pour=True)
    wait(app, lambda: not window.busy)
    heap, pour = window.engine.scene.mpm_bodies
    assert heap.flow == "body" and pour.flow == "inflow" and pour.shape == "cylinder"
    window.select(pour.name)
    app.processEvents()
    window.viewport.scene = window.engine.scene
    assert len(window.viewport.force_lines()) == 1  # the heap has no outline
    from orrunfx.app.picking import pick

    mid = np.add(pour.lo, pour.hi) / 2
    assert pick(window.engine.scene, None, mid + (0.0, -2.0, 0.0), np.array([0.0, 1.0, 0.0])) == pour.name


def test_taps_from_the_window(app, window, monkeypatch):
    """A tap and a drain are drawn in the viewport, are picked there, and refuse a river's scene."""
    if importlib.util.find_spec("slangpy") is None:
        pytest.skip("water needs SlangPy")
    monkeypatch.setattr(window, "_scene_changed", lambda target: None)  # the water itself is tests/flip's
    window.new_scene()
    wait(app, lambda: not window.busy)
    for preset in ("tap", "drain"):
        window.add_tap(preset)
        wait(app, lambda: not window.busy)
    names = [b.name for b in window.engine.scene.liquid_bodies]
    assert len(names) == 2
    window.select(names[0])
    app.processEvents()
    window.viewport.scene = window.engine.scene
    drawn = window.viewport.force_lines()
    assert len(drawn) == 2 and {token for _pts, (token, _s) in drawn} == {"select", "geo.points"}
    from orrunfx.app.picking import pick

    lo, hi = window.engine.scene.liquid_bodies[0].lo, window.engine.scene.liquid_bodies[0].hi
    mid = np.add(lo, hi) / 2
    assert pick(window.engine.scene, None, mid + (0.0, -2.0, 0.0), np.array([0.0, 1.0, 0.0])) == names[0]
    window._edit(names[0], "on", None, False)
    wait(app, lambda: not window.busy)
    window.viewport.scene = window.engine.scene
    assert min(s for _pts, (_t, s) in window.viewport.force_lines()) < 1.0  # shut: faint
    window.engine.set_keyframe(names[0], "on", 0, 1)
    window._edit(names[0], "on", None, False)  # keyed: the edit is a key on this frame, as for a number
    wait(app, lambda: not window.busy)
    assert window.engine.get_animation(names[0])["channels"]["on"]["keys"] == [[0, 0.0, "constant"]]
    window.add_river()  # says why not
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.liquid_bodies) == 2


def test_a_field_as_water_from_the_window(app, window, monkeypatch):
    if importlib.util.find_spec("slangpy") is None:
        pytest.skip("water needs SlangPy")
    monkeypatch.setattr(window, "_scene_changed", lambda target: None)  # the water itself is tests/flip's
    window.new_scene()
    wait(app, lambda: not window.busy)
    window.send("create_node", type="field_sphere", name="jug", params={"radius": 0.1, "center": [0, 0, 0.5]})
    wait(app, lambda: not window.busy)
    for act, flow in ((window.act_field_water, "body"), (window.act_field_pour, "inflow"), (window.act_field_drain, "outflow")):
        window.selected_node = "jug"
        act.trigger()
        wait(app, lambda: not window.busy)
        b = window.engine.scene.liquid_bodies[-1]
        assert (b.flow, b.shape, b.model) == (flow, "model", "jug")
    pour = next(a for a in window.field_mpm_menu.actions() if a.text() == "Pour Mud")
    window.selected_node = "jug"
    pour.trigger()
    wait(app, lambda: not window.busy)
    b = window.engine.scene.mpm_bodies[-1]
    assert (b.flow, b.shape, b.model, b.material) == ("inflow", "model", "jug", "mud") and len(window.engine.scene.mpm_domains) == 1
    window.selected_node = "jug"
    next(a for a in window.field_smoke_menu.actions() if a.text() == "Explosion").trigger()
    wait(app, lambda: not window.busy)
    s = window.engine.scene.gas_sources[-1]
    assert (s.shape, s.model, s.end) == ("model", "jug", 3) and s.trails and len(window.engine.scene.gas_domains) == 1


def test_news_that_can_wait_does_not_replace_an_answer(app, window):
    """The start's "Simple view" took the place of "Undid ..." when the undo came within its first seconds."""
    window.notice("Undid something", 1200)
    window._notice_when_quiet("Simple view", 5000)
    assert window.notice_label.text().strip() == "Undid something"
    wait(app, lambda: window.notice_label.text().strip() == "Simple view", 20)
