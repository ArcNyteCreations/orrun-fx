# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A8 parts 2 and 3 in the window: the Pose Lens's Motion capture rows (read a BVH or USD file,
edit the limb mapping and follow-through, Import from the playhead) and the Pose tool's controls and live flesh following the keys' root track."""

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("splatchar")
pytest.importorskip("pxr")
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QSpinBox

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine

WALK = str(Path(__file__).parent.parent / "data" / "motion" / "biped_walk.bvh")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from splatchar.package import publish
    from splatchar.rig import build_plan

    return str(publish(build_plan("quadruped").character, str(tmp_path_factory.mktemp("quad")), note="quad").path)


def wait(app, cond, timeout=120):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "dog", package=package, tier="far")
    w = MainWindow(engine=e, end_frame=48)
    w.autocook_btn.setChecked(False)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.rig.set_on(False)
    w.cancel_cook()
    w.close()


def select(w, name):
    w.selected = name
    w.viewport.selected = name
    w._fill_props()
    w._refresh_handles()


def find(w, cls, name):
    QApplication.processEvents()  # a refilled Lens drops its old widgets later
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    return w.findChild(cls, name)


def test_motion_rows_map_limbs_and_import(app, window):
    w = window
    select(w, "dog")
    assert find(w, QPushButton, "rig_motion_pick").isEnabled() and not find(w, QPushButton, "rig_motion_auto").isEnabled()
    w.rig.pick_motion("dog", WALK)  # read on the worker
    wait(app, lambda: w.rig.motion_for("dog") is not None)
    assert "biped_walk.bvh" in find(w, QLabel, "rig_motion_about").text()
    combo = find(w, QComboBox, "rig_motion_map_leg.L.1")
    phase = find(w, QSpinBox, "rig_motion_phase_leg.L.1")
    assert combo.currentData() == "leg.L.0" and phase.value() == 25
    phase.setValue(50)  # the dog's left front leg half a step behind
    assert w.rig.motion["mapping"]["leg.L.1"] == ["leg.L.0", 0.5]
    other = find(w, QComboBox, "rig_motion_map_leg.R.1")
    assert other.findData("arm.R.0") < 0  # a leg follows a leg
    other.setCurrentIndex(other.findData("leg.L.0"))  # the right front leg follows the human's left leg
    assert w.rig.motion["mapping"]["leg.R.1"][0] == "leg.L.0"
    find(w, QPushButton, "rig_motion_auto").click()  # back to automatic
    assert w.rig.motion["mapping"] == w.rig.motion["auto"]
    find(w, QComboBox, "rig_motion_map_leg.L.1").setCurrentIndex(
        find(w, QComboBox, "rig_motion_map_leg.L.1").findData("leg.L.0"))
    find(w, QSpinBox, "rig_motion_phase_leg.L.1").setValue(50)
    find(w, QSpinBox, "rig_motion_every").setValue(2)
    w.slider.setValue(6)
    find(w, QPushButton, "rig_motion_import").click()
    wait(app, lambda: len(w.engine.get_object("dog")["keys"]) > 10)
    keys = w.engine.get_object("dog")["keys"]
    assert abs(keys[0]["time"] - 6 / 24) < 1e-6 and abs(keys[1]["time"] - keys[0]["time"] - 2 / 24) < 1e-6
    wait(app, lambda: "Imported" in w.notice_label.text())
    w.send("undo")
    wait(app, lambda: not w.engine.get_object("dog")["keys"])


def test_pose_tool_follows_the_walk(app, window):
    """After an import the controls sit on the travelled body, a drag still lands where the mouse is, and the live
    flesh is drawn there too."""
    w = window
    r = w.engine.char_rig_import_bvh("dog", WALK)
    select(w, "dog")
    end = round(r["end"] * 24)
    w.slider.setValue(end)
    w.rig.set_on(True)
    from orrunfx.solvers.character import root_at

    root = root_at(w.engine.scene.find("dog"), end / 24)
    pos = np.array(list(w.rig.positions.values()))
    assert np.linalg.norm(pos[:, :2].mean(0) - np.asarray(root[:2])) < 0.6 and np.hypot(*root[:2]) > 0.5
    # the live flesh is posed on the travelled body (checked before the drag below, whose key edit rebuilds the scene)

    def placed():
        if "dog" not in (getattr(w.viewport, "live_characters", None) or {}):
            return False
        pts = w.viewport.characters()["dog"]["mesh"]["points"]
        return np.linalg.norm(pts[:, :2].mean(0) - np.asarray(root[:2])) < 0.6

    wait(app, placed)
    paw = "forepaw.L"
    a = np.radians(root[3])  # forward and up for the dog as it stands now (it has turned): a way this leg can go
    target = w.rig.positions[paw] + np.array([0.05 * np.sin(a), -0.05 * np.cos(a), 0.05])
    g = w.viewport.handles[0]
    w._on_handle(g, paw, {"to": list(target)}, True)
    # the paw ends a planted stride near its limits, so it gets most of the way (a wrong frame would miss by metres)
    assert np.linalg.norm(w.rig.positions[paw] - target) < 0.5 * np.linalg.norm([0.05, 0.05])
    # the key's rebuild (auto-cook off) leaves the playhead on the posed frame: it threw it back to frame 0
    # (issue 308; judges 2026-12-14: an edit never moves the playhead)
    wait(app, lambda: not w.busy)
    assert w.slider.value() == end


WALK_USD = str(Path(__file__).parent.parent / "data" / "motion" / "biped_walk.usda")


def test_usd_motion_with_follow_through(app, window):
    """A8 part 3: a USD skeletal animation reads into the same rows; the dog's tail is listed as swinging after the
    body, the Follow slider sets how loosely, and Import keys the walk with the tail swung."""
    from PySide6.QtWidgets import QSlider

    w = window
    select(w, "dog")
    w.rig.pick_motion("dog", WALK_USD)
    wait(app, lambda: w.rig.motion_for("dog") is not None)
    assert "biped_walk.usda" in find(w, QLabel, "rig_motion_about").text()
    assert w.rig.motion["kind"] == "usd" and w.rig.motion["up"] == "y" and w.rig.motion["unit"] == 0.01
    assert "Tail 1" in find(w, QLabel, "rig_motion_tail_tail.0").text()
    assert find(w, QComboBox, "rig_motion_map_leg.L.1").findData("follow") < 0  # a leg never follows through
    slider = find(w, QSlider, "rig_motion_follow")
    assert slider.value() == 50
    slider.setValue(80)
    assert w.rig.motion["follow"] == 0.8
    find(w, QPushButton, "rig_motion_import").click()
    wait(app, lambda: len(w.engine.get_object("dog")["keys"]) > 10)
    wait(app, lambda: "Imported" in w.notice_label.text())
    assert "follow-through swings" in w.notice_label.text()
    w.rig.pick_motion("dog", WALK_USD)  # read again: the slider keeps its place
    wait(app, lambda: find(w, QSlider, "rig_motion_follow") is not None and w.rig.motion.get("follow") == 0.8)
