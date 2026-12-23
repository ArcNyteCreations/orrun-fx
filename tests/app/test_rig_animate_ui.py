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
from orrunfx.app.scene_dope import ROW_H, RULER_H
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
    wait_until(cond, timeout, pump=app.processEvents, what=lambda: f"keys {key_times_any()}, sheet {frames(_W[-1].scene_dope.sheet)}")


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
    w.toggle_drawer("Timeline", True)  # the Dope Sheet is in it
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
    QApplication.processEvents()  # the Dope Sheet takes its size


def key_times(w):
    return [k["time"] for k in w.engine.get_object("hero")["keys"]]


HERO = ("node", "hero", "")


def y_of(d, row):
    """The middle of a row on the Dope Sheet, scrolled into sight."""
    d.show_row(row)
    return RULER_H + d.visible_rows().index(row) * ROW_H + ROW_H // 2


def drag(d, row, a, b, mods=Qt.NoModifier):
    """Drag the row's key at frame ``a`` to frame ``b``; the frame under the mouse where it let go."""
    y, x = y_of(d, row), round(d.x_of(b))
    QTest.mousePress(d, Qt.LeftButton, mods, QPoint(round(d.x_of(a)), y))
    QTest.mouseMove(d, QPoint(x, y))
    d.grab()  # paints where the keys land
    QTest.mouseRelease(d, Qt.LeftButton, mods, QPoint(x, y))
    return x


def frames(d, row=HERO):
    return [k[0] for k in d.model.keys_in(row, -1e9, 1e9)]


def test_dope_sheet_shows_keys_and_drags_one(app, window):
    w = window
    d = w.scene_dope.sheet
    select(w, "hero")
    assert w.scene_dope.isVisible() and frames(d) == [12.0, 24.0]
    limb = d.model.bodies["hero"].limbs[0]["name"]
    arm = ("group", "hero", limb)
    assert d.model.rows() == [("summary", "", ""), HERO, arm]  # selected: open; one limb (the left arm), closed
    QTest.mouseClick(d, Qt.LeftButton, Qt.NoModifier, QPoint(30, y_of(d, arm)))
    assert d.model.rows()[3:] == [("joint", "hero", "upperarm.L"), ("joint", "hero", "lowerarm.L")]
    QTest.mouseClick(d, Qt.LeftButton, Qt.NoModifier, QPoint(30, y_of(d, arm)))
    d.grab()  # paints without error
    # drag the first key from frame 12 to frame 6: one edit, playhead follows
    drag(d, HERO, 12, 6)
    wait(app, lambda: key_times(w) == [0.25, 1.0])
    wait(app, lambda: frames(d) == [6.0, 24.0])
    assert w.slider.value() == 6
    # Delete removes the selected key; undo brings it back
    QTest.mouseClick(d, Qt.LeftButton, Qt.NoModifier, QPoint(round(d.x_of(24)), y_of(d, HERO)))
    assert w.slider.value() == 24
    d.setFocus()
    QTest.keyClick(d, Qt.Key_Delete)
    wait(app, lambda: key_times(w) == [0.25])
    w.send("undo")
    wait(app, lambda: key_times(w) == [0.25, 1.0])
    wait(app, lambda: len(frames(d)) == 2)
    # copy to the playhead (the right-click menu's action)
    w.slider.setValue(36)
    d.model.select(HERO, 24.0, False)
    d.to_playhead(24.0, copy=True)
    wait(app, lambda: key_times(w) == [0.25, 1.0, 1.5])
    # and with Ctrl+drag
    wait(app, lambda: len(frames(d)) == 3)
    drag(d, HERO, 6, 12, Qt.ControlModifier)
    wait(app, lambda: key_times(w) == [0.25, 0.5, 1.0, 1.5])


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
    """Shift+click picks several keys; a drag moves them together and Alt+drag stretches their timing around the
    playhead, each one undo step; Delete removes them all at once."""
    w = window
    d = w.scene_dope.sheet
    select(w, "hero")
    y = y_of(d, HERO)
    QTest.mouseClick(d, Qt.LeftButton, Qt.NoModifier, QPoint(round(d.x_of(12)), y))
    QTest.mouseClick(d, Qt.LeftButton, Qt.ShiftModifier, QPoint(round(d.x_of(24)), y))
    assert w.scene_dope.status.text() == "2 keys selected"
    # drag both six frames later
    drag(d, HERO, 24, 30)
    wait(app, lambda: key_times(w) == pytest.approx([0.75, 1.25]))
    wait(app, lambda: frames(d) == [18.0, 30.0])
    assert w.scene_dope.status.text() == "2 keys selected"
    # Alt+drag the later key: the timing stretches around the playhead
    w.slider.setValue(6)
    drag(d, HERO, 30, 42, Qt.AltModifier)
    wait(app, lambda: key_times(w) == pytest.approx([1.0, 1.75]))  # 1.5 times as far from frame 6
    wait(app, lambda: frames(d) == [24.0, 42.0])
    assert w.slider.value() == 6  # stretching does not move the playhead
    # Delete: both keys, one undo step
    d.setFocus()
    QTest.keyClick(d, Qt.Key_Delete)
    wait(app, lambda: key_times(w) == [])
    w.send("undo")
    wait(app, lambda: len(key_times(w)) == 2)


def test_paste_mirrored_flip_and_blend(app, window):
    w = window
    d = w.scene_dope.sheet
    select(w, "hero")
    w.rig.set_on(True)
    w._fill_props()
    w.slider.setValue(36)
    menu = d.menu(HERO, 24.0)
    next(a for a in menu.actions() if a.text() == "Paste mirrored at the playhead").trigger()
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
    d = w.scene_dope.sheet
    select(w, "hero")
    row = ("joint", "hero", "lowerarm.L")
    d.toggle(("group", "hero", d.model.bodies["hero"].limbs[0]["name"]))  # open the arm: its joints' rows
    drag(d, row, 24, 36)
    wait(app, lambda: len(key_times(w)) == 3)
    keys = {k["time"]: set(k["pose"]) for k in w.engine.get_object("hero")["keys"]}
    assert "lowerarm.L" not in keys[1.0] and "upperarm.L" in keys[1.0]
    assert keys[1.5] == {"lowerarm.L"}


def test_curves_show_the_picked_joint_and_a_handle_changes_the_motion(app, window):
    from orrunfx.character import motion as MO

    w = window
    select(w, "hero")
    w.rig.set_on(True)
    w.rig.joint = "upperarm.L"
    w._fill_props()
    c = w.curves
    assert c.node == "hero" and set(c.channels) == {f"upperarm.L.{x}" for x in ("rx", "ry", "rz")}
    hero = w.engine.scene.find("hero")
    chan = max(c.channels, key=lambda ch: abs(c.channels[ch]["keys"][-1][1]))  # the way the arm lifts
    i = "rx ry rz".split().index(chan[-2:])
    for f in (6.0, 18.0):  # the curve is what plays
        assert dict(c.channels[chan]["samples"])[f] == pytest.approx(
            MO.played_pose(hero, f / 24)["upperarm.L"][i], abs=1e-6)
    before = MO.played_pose(hero, 18 / 24)["upperarm.L"][i]
    keys = c.channels[chan]["keys"]
    j = next(n for n, k in enumerate(keys) if k[0] == 24.0)
    from orrunfx.anim import curve as C

    dx, dy = C.handles_at(keys, j)["hl"]
    c.keysEdited.emit("hero", chan, C.with_handle(keys, j, "hl", dx, dy + 30.0))
    wait(app, lambda: w.engine.scene.find("hero").blend == "curves")
    after = MO.played_pose(w.engine.scene.find("hero"), 18 / 24)["upperarm.L"][i]
    assert after == pytest.approx(before + 30.0 * 3 / 8, abs=1.5)  # a cubic's share of its handle halfway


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
    d = w.scene_dope.sheet
    row = ("chan", "hero", "muscle:" + muscle)
    d.model.open |= {"hero", "hero|muscles"}
    wait(app, lambda: row in d.model.rows())
    d.grab()  # the channel's curve and dot paint
    # Curves: the character's muscle channel, and an edit there keys the muscle
    w._refresh_anim()
    chan = "muscle:" + muscle
    assert w.curves.node == "hero" and chan in w.curves.channels
    w._anim_edit("set_keyframe", "hero", chan, frame=24.0, value=0.25)
    wait(app, lambda: len(w.engine.char_rig_muscles("hero")["keyed"][muscle]) == 2)
    # the Dope Sheet's muscle row: Delete removes its selected key
    wait(app, lambda: frames(d, row) == [12.0, 24.0])
    d.model.select(row, 24.0, False)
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
