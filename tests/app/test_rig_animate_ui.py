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
from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QLineEdit,
    QPushButton,
)

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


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
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, f"timed out: keys {key_times_any()}"
        app.processEvents()
        time.sleep(0.01)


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
    assert d.rows()[0] is None and d.rows()[1:] == ["upperarm.L", "lowerarm.L"]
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
