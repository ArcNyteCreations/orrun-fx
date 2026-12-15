# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A7: animating in the window (Dope Sheet, onion skins, pose library, live flesh)."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("splatchar")
pytest.importorskip("pxr")
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLineEdit,
    QPushButton,
)

from orrunfx_testing import wait_until
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from splatchar.package import publish
    from splatchar.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


_W = []


def key_times_any():
    return key_times(_W[-1]) if _W else None


def wait(app, cond, timeout=90):
    wait_until(cond, timeout, pump=app.processEvents, what=lambda: f"keys {key_times_any()}")


@pytest.fixture
def window(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=package)
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 40.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 80.0}, "lowerarm.L": {"flex": 60.0}})
    w = MainWindow(engine=e, end_frame=48)
    w.autocook_btn.setChecked(False)  # posing needs no cook; a cook left running would outlive the test
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    _W.append(w)
    yield w
    w.rig.set_on(False)
    w.cancel_cook()
    w.close()


def select(w, name):
    w.selected = name
    w.viewport.selected = name
    w._fill_props()
    w._refresh_handles()


def key_times(w):
    return [k["time"] for k in w.engine.get_object("hero")["keys"]]


def test_dope_sheet_shows_keys_and_drags_one(app, window):
    w = window
    d = w.dope
    assert not d.isVisible() or d.name is None
    select(w, "hero")
    assert d.name == "hero" and [k["time"] for k in d.keys] == [0.5, 1.0]
    assert d.rows() == [("pose", None), ("limb", d.limbs[0]["name"])]  # one control (the left arm), closed
    d.toggle(0)
    assert d.rows()[2:] == [("joint", "upperarm.L"), ("joint", "lowerarm.L")]
    d.toggle(0)
    d.grab()  # paints without error
    x12 = round(w.slider.x_of(12))
    assert d.key_at(x12, 2 + 9)[0]["time"] == 0.5
    # drag the first key from frame 12 to frame 6: one move command, playhead follows
    QTest.mousePress(d, Qt.LeftButton, Qt.NoModifier, QPoint(x12, 11))
    assert w.slider.value() == 12
    x6 = round(w.slider.x_of(6))
    f6 = w.slider.frame_at(x6)  # the frame under that pixel
    QTest.mouseMove(d, QPoint(x6, 11))
    QTest.mouseRelease(d, Qt.LeftButton, Qt.NoModifier, QPoint(x6, 11))
    t6 = f6 / 24
    wait(app, lambda: key_times(w) == [t6, 1.0])
    wait(app, lambda: [k["time"] for k in d.keys] == [t6, 1.0])
    assert w.slider.value() == f6
    # Delete removes the selected key; undo brings it back
    d.selected = 1.0
    d.setFocus()
    QTest.keyClick(d, Qt.Key_Delete)
    wait(app, lambda: key_times(w) == [t6])
    w.send("undo")
    wait(app, lambda: key_times(w) == [t6, 1.0])
    wait(app, lambda: len(d.keys) == 2)
    # copy to the playhead (the right-click menu's action)
    w.slider.setValue(36)
    d.to_playhead(d.keys[1], copy=True)
    wait(app, lambda: key_times(w) == [t6, 1.0, 1.5])
    # a non-character hides it
    w.selected = None
    w._fill_props()
    assert d.name is None and d.height() == 0


def test_onion_skins_and_live_flesh(app, window):
    w = window
    select(w, "hero")
    w.slider.setValue(18)  # between the two keys
    w.rig.set_on(True)
    w.rig.set_onion(True)
    g = w.viewport.handles[0]
    tokens = {s.token for s in g.shapes(w.viewport.camera, w.viewport.height())}
    assert {"rig.onion.before", "rig.onion.after"} <= tokens
    # live flesh: the posed skin shows with no cook, and follows a drag
    wait(app, lambda: "hero" in (getattr(w.viewport, "live_characters", None) or {}))
    first = w.viewport.characters()["hero"]["mesh"]["points"].copy()
    assert len(first) > 1000 and w.viewport.characters()["hero"]["source"] == "pose"
    g.hot = "hand.L"
    w._on_handle(g, "hand.L", {"by": [0.0, -0.1, 0.15]}, False)
    wait(app, lambda: not np.allclose(w.viewport.characters()["hero"]["mesh"]["points"], first))
    w._cancel_handle(g)
    w.rig.set_flesh(False)
    assert not w.viewport.live_characters


def test_pose_library_in_the_lens(app, window):
    w = window
    select(w, "hero")
    w.rig.set_on(True)
    w._fill_props()
    wait(app, lambda: not w.busy)  # the engine has no lock: never call it while the worker runs (issue 269)
    for p in w.rig.poses():
        w.engine.char_rig_delete_pose("hero", p)
    w._fill_props()
    lim = w.rig.lim
    q = np.zeros(lim.D)
    q[lim._index[("upperarm.R", "flex")]] = 50.0
    w.rig.q = q
    name = w.findChild(QLineEdit, "rig_pose_name")
    name.setText("wave")
    w.findChild(QPushButton, "rig_save_pose").click()
    assert w.rig.poses() == ["wave"]
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)  # the Lens refilled: drop the old widgets
    pick = w.findChild(QComboBox, "rig_pose_pick")
    assert pick.currentText() == "wave"
    w.slider.setValue(40)
    w.findChild(QPushButton, "rig_apply_pose").click()
    wait(app, lambda: 40 / 24 in key_times(w))
    back = w.engine.char_rig_pose("hero", 40 / 24)["pose"]
    assert back["upperarm.R"]["flex"] == pytest.approx(50.0, abs=0.05)
    w.rig.delete_pose("wave")
    assert w.rig.poses() == []


def test_dope_sheet_moves_and_stretches_many_keys(app, window):
    """A7 part 3: Shift+click picks several keys; a drag moves them together and Alt+drag stretches their
    timing around the playhead, each one undo step; Delete removes them all at once."""
    w = window
    d = w.dope
    select(w, "hero")
    y = 11
    x12, x24 = round(w.slider.x_of(12)), round(w.slider.x_of(24))
    QTest.mouseClick(d, Qt.LeftButton, Qt.NoModifier, QPoint(x12, y))
    QTest.mouseClick(d, Qt.LeftButton, Qt.ShiftModifier, QPoint(x24, y))
    assert d.selection() == [0.5, 1.0]
    # drag both six frames later
    QTest.mousePress(d, Qt.LeftButton, Qt.NoModifier, QPoint(x24, y))
    x30 = round(w.slider.x_of(30))
    by = (w.slider.frame_at(x30) - 24) / 24
    QTest.mouseMove(d, QPoint(x30, y))
    d.grab()  # paints the landing keys
    QTest.mouseRelease(d, Qt.LeftButton, Qt.NoModifier, QPoint(x30, y))
    wait(app, lambda: key_times(w) == pytest.approx([0.5 + by, 1.0 + by]))
    wait(app, lambda: len(d.keys) == 2 and d.keys[0]["time"] == pytest.approx(0.5 + by))
    assert d.selection() == pytest.approx([0.5 + by, 1.0 + by])
    # Alt+drag the later key: the timing stretches around the playhead (frame 0)
    w.slider.setValue(0)
    f0, f1 = d.frame_of(d.keys[0]), d.frame_of(d.keys[1])
    QTest.mousePress(d, Qt.LeftButton, Qt.AltModifier, QPoint(round(w.slider.x_of(f1)), y))
    xt = round(w.slider.x_of(2 * f1))
    QTest.mouseMove(d, QPoint(xt, y))
    QTest.mouseRelease(d, Qt.LeftButton, Qt.AltModifier, QPoint(xt, y))
    s = w.slider.frame_at(xt) / f1
    want = [round(s * f0) / 24, round(s * f1) / 24]  # whole frames
    wait(app, lambda: key_times(w) == pytest.approx(want))
    wait(app, lambda: [k["time"] for k in d.keys] == pytest.approx(want))
    assert len(d.selection()) == 2
    assert w.slider.value() == 0  # stretching does not move the playhead
    # Delete: both keys, one undo step
    d.setFocus()
    QTest.keyClick(d, Qt.Key_Delete)
    wait(app, lambda: key_times(w) == [])
    w.send("undo")
    wait(app, lambda: len(key_times(w)) == 2)


def test_paste_mirrored_flip_and_blend(app, window):
    w = window
    d = w.dope
    select(w, "hero")
    w.rig.set_on(True)
    w._fill_props()
    w.slider.setValue(36)
    d.to_playhead(d.keys[1], copy=True, mirror=True)  # the menu's "Paste mirrored at the playhead"
    wait(app, lambda: 1.5 in key_times(w))
    p = w.engine.char_rig_pose("hero", 1.5)["pose"]
    assert set(p) == {"upperarm.R", "lowerarm.R"}
    # Flip at frame 12 (the arm raised 40 on the left): the right arm now
    w.slider.setValue(12)
    w.rig.load("hero")
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    w._fill_props()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    w.findChild(QPushButton, "rig_flip").click()
    wait(app, lambda: "upperarm.R" in w.engine.char_rig_pose("hero", 0.5)["pose"])
    assert w.engine.char_rig_pose("hero", 0.5)["pose"]["upperarm.R"]["flex"] == pytest.approx(40.0, abs=0.05)
    # blend: a library pose applied halfway. The flip's rebuild may still be on the worker: the engine has no lock,
    # so calling it from here meanwhile raced the worker, and the pose key could be lost (issue 269, a 90 s wait)
    wait(app, lambda: not w.busy)
    for name in w.rig.poses():
        w.engine.char_rig_delete_pose("hero", name)
    w.engine.char_rig_save_pose("hero", "up", pose={"upperarm.R": {"flex": 80.0}})
    w._fill_props()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    from PySide6.QtWidgets import QSlider

    w.findChild(QSlider, "rig_blend").setValue(50)
    assert w.rig.blend == 0.5
    w.findChild(QPushButton, "rig_apply_pose").click()
    wait(app, lambda: abs(w.engine.char_rig_pose("hero", 0.5)["pose"]["upperarm.R"]["flex"] - 60.0) < 0.05)
    w.rig.delete_pose("up")


def test_flesh_settles_after_release(app, window):
    """Gate A7 "after release: muscles and skin settled" (< 0.5 s on the 4090): the live flesh (its own
    process) has the released pose's skin; on pull requests the limit only warns."""
    from orrunfx_testing import assert_fast

    w = window
    select(w, "hero")
    w.rig.set_on(True)
    wait(app, lambda: "hero" in (getattr(w.viewport, "live_characters", None) or {}))
    g = w.viewport.handles[0]
    g.hot = "hand.L"
    for i in range(3):  # warm: the first poses load the flesh step's kernels
        w._on_handle(g, "hand.L", {"by": [0.0, -0.03 * i, 0.05 * i]}, False)
        flesh = w.rig.flesh
        wait(app, lambda flesh=flesh: flesh.done >= flesh.asked)
    t0 = time.perf_counter()
    w._on_handle(g, "hand.L", {"by": [0.0, -0.12, 0.18]}, True)
    flesh, asked = w.rig.flesh, w.rig.flesh.asked
    wait(app, lambda: flesh.done >= asked)  # the released pose (not an older drag step) is what shows
    # the skin is settled when its mesh is back from the flesh process (drawing it is the viewport's cost)
    assert_fast(flesh.done_at - t0, 0.5, "the flesh settling after a release")
    assert flesh.error is None and flesh.ms > 0



def test_limb_row_retimes_one_limb(app, window):
    """A7 part 4: in a limb's row a drag moves only that limb's part of the keys (per-joint keys)."""
    w = window
    d = w.dope
    select(w, "hero")
    d.toggle(0)  # open the arm: its joints' rows
    rows = d.rows()
    i = rows.index(("joint", "lowerarm.L"))
    y = 2 + i * 18 + 9
    x24, x36 = round(w.slider.x_of(24)), round(w.slider.x_of(36))
    QTest.mousePress(d, Qt.LeftButton, Qt.NoModifier, QPoint(x24, y))
    assert d.scope == ("joint", "lowerarm.L")
    QTest.mouseMove(d, QPoint(x36, y))
    QTest.mouseRelease(d, Qt.LeftButton, Qt.NoModifier, QPoint(x36, y))
    f36 = w.slider.frame_at(x36)
    wait(app, lambda: len(key_times(w)) == 3)
    keys = {k["time"]: set(k["pose"]) for k in w.engine.get_object("hero")["keys"]}
    assert "lowerarm.L" not in keys[1.0] and "upperarm.L" in keys[1.0]
    assert keys[f36 / 24] == {"lowerarm.L"}
    d.toggle(0)


def test_muscle_channel_from_the_lens_shows_in_dope_sheet_and_curves(app, window):
    from PySide6.QtWidgets import QSlider

    w = window
    select(w, "hero")
    w.rig.set_on(True)
    w.slider.setValue(12)
    w.rig.joint = "lowerarm.L"
    w._fill_props()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    pick = w.findChild(QComboBox, "rig_muscle_pick")
    assert pick is not None and pick.count() > 0
    muscle = pick.currentData()
    w.findChild(QSlider, "rig_muscle_value").setValue(80)
    w.findChild(QPushButton, "rig_muscle_key").click()
    wait(app, lambda: muscle in w.engine.char_rig_muscles("hero")["keyed"])
    assert w.engine.char_rig_muscles("hero")["keyed"][muscle] == [[0.5, 0.8, "smooth"]]
    wait(app, lambda: ("muscle", muscle) in w.dope.all_rows())
    w.dope.grab()  # the channel's curve and dot paint
    # Curves: the character's muscle channel, and an edit there keys the muscle
    w._refresh_anim()
    chan = "muscle:" + muscle
    assert w.curves.node == "hero" and chan in w.curves.channels
    w._anim_edit("set_keyframe", "hero", chan, frame=24.0, value=0.25)
    wait(app, lambda: len(w.engine.char_rig_muscles("hero")["keyed"][muscle]) == 2)
    # the Dope Sheet's muscle row: Delete removes its selected key
    d = w.dope
    wait(app, lambda: len(d.muscles.get(muscle, [])) == 2)
    d.scope, d.selected, d.extra = ("muscle", muscle), 1.0, []
    d.delete_selected()
    wait(app, lambda: w.engine.char_rig_muscles("hero")["keyed"][muscle] == [[0.5, 0.8, "smooth"]])
    w.findChild(QPushButton, "rig_from_motion").click()
    wait(app, lambda: w.engine.scene.find("hero").activation == "motion")


def test_posed_skin_ghosts_and_playblast(app, window, tmp_path):
    w = window
    select(w, "hero")
    w.slider.setValue(18)
    w.rig.set_on(True)
    w.rig.set_onion_count(2)
    w.rig.set_onion(True)
    # posed-skin onion skins: the keys before and after, from the flesh process (cached per pose)
    wait(app, lambda: len(getattr(w.viewport, "live_ghosts", None) or []) == 2)
    tokens = [t for t, _m in w.viewport.live_ghosts]
    assert tokens == ["rig.onion.before", "rig.onion.after"]
    a, b = (m["points"] for _t, m in w.viewport.live_ghosts)
    assert len(a) > 1000 and np.abs(a - b).max() > 0.05
    w.viewport.grab()  # draws them
    w.rig.set_onion(False)
    assert not w.viewport.live_ghosts
    # playblast: frames 10..13 as pictures, posed with no cook; the Pose tool comes back on after
    w.prefs.set("paths.renders", str(tmp_path)) if hasattr(w.prefs, "set") else None
    from orrunfx.app.playblast import Playblast

    pb = Playblast(w, 10, 13, tmp_path / "pb", "pose", "shot")
    w._playblast_rig = False
    pb.run()
    wait(app, lambda: pb.done)
    assert pb.error is None and pb.written == [f"shot_{f:04d}.png" for f in range(10, 14)]
    assert (tmp_path / "pb" / "playblast.json").exists() and pb.posed == ["hero"]
    from PySide6.QtGui import QImage

    img = QImage(str(tmp_path / "pb" / "shot_0010.png"))
    assert img.width() > 100
    assert w.slider.value() == 18  # the playhead is back where it was
