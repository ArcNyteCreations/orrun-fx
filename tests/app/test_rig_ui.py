# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A6 part 2: posing a character on its body in the window (Pose tool, Lens section, keys)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("splatchar")
pytest.importorskip("pxr")
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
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


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=package)
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.close()


def select(w, name):
    w.selected = name
    w.viewport.selected = name
    w._fill_props()
    w._refresh_handles()


def test_pose_tool_draws_controls_and_keys_a_drag(app, window):
    w = window
    select(w, "hero")
    pose = [b for b in w.findChildren(QPushButton) if b.text() == "Pose"]
    assert pose, "the Lens shows a Pose section for a character"
    pose[0].click()
    assert w.rig.on and w.viewport.handles and getattr(w.viewport.handles[0], "rig", False)
    g = w.viewport.handles[0]
    shapes = g.shapes(w.viewport.camera, w.viewport.height())
    parts = {s.part for s in shapes if s.part}
    assert "hand.L" in parts and "hand.L" in w.rig.ends
    assert {s.token for s in shapes} <= {"rig.room", "rig.near", "rig.limit", "handle.hot"}
    start = np.asarray(w.rig.positions["hand.L"], float)
    g.hot = "hand.L"
    w._on_handle(g, "hand.L", {"by": [0.0, -0.1, 0.15]}, False)
    moved = np.asarray(w.rig.positions["hand.L"], float)
    assert np.linalg.norm(moved - start) > 0.05, "dragging the hand moves it"
    assert w.rig.lim.allowed(w.rig.q), "never past the limits"
    assert "room" in w.notice_label.text(), "the hint line names the joint and its room left"
    w._on_handle(g, "hand.L", {"by": [0.0, -0.1, 0.15]}, True)
    wait(app, lambda: w.engine.get_object("hero")["keys"])
    keys = w.engine.get_object("hero")["keys"]
    assert len(keys) == 1 and keys[0]["time"] == 0.0
    w.send("undo")
    wait(app, lambda: not w.engine.get_object("hero")["keys"])


def test_drag_past_reach_stays_inside_limits_and_cancel_restores(app, window):
    w = window
    select(w, "hero")
    w.rig.set_on(True)
    g = w.viewport.handles[0]
    q0 = np.asarray(w.rig.q, float).copy()
    w._on_handle(g, "hand.L", {"by": [0.0, 3.0, 0.0]}, False)  # far out of reach
    assert w.rig.lim.allowed(w.rig.q)
    assert min(w.rig.room.values()) < 0.35, "a stretched arm shows it is near a limit"
    w._cancel_handle(g)
    assert np.allclose(w.rig.q, q0)
    assert w.engine.get_object("hero")["keys"] == []


def test_rest_and_mirror_key(app, window):
    w = window
    select(w, "hero")
    w.rig.set_on(True)
    lim = w.rig.lim
    q = np.zeros(lim.D)
    q[lim._index[("upperarm.L", "flex")]] = 30.0
    w.rig.q = q
    w.rig.mirror()
    wait(app, lambda: w.engine.get_object("hero")["keys"])
    assert abs(w.rig.q[lim._index[("upperarm.R", "flex")]] - 30.0) < 1e-6
    w.rig.reset()
    assert np.allclose(w.rig.q, 0.0)
    wait(app, lambda: not any(any(abs(v) > 1e-6 for v in e) for e in w.engine.get_object("hero")["keys"][0]["pose"].values()))


def test_closing_the_window_stops_the_live_flesh(app):
    """The live flesh's thread called back into a closed, deleted window and crashed the worker (#388)."""

    class Flesh:
        closed = False

        def close(self):
            self.closed = True

    w = MainWindow(engine=Engine(), end_frame=24)
    w.rig.flesh = f = Flesh()
    w.close()
    assert f.closed and w.rig.flesh is None
    w.rig._flesh_ready()  # a result queued before the close finds nothing to do
