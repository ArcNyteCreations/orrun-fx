# SPDX-License-Identifier: GPL-3.0-or-later
"""issue 388: the Pose tool's live flesh must never call back into a window that is closing. A pose that finishes
after ``close`` (or whose signal was already queued) is dropped, and the window's close stops the flesh first."""

import threading

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import rig_controls as RC  # noqa: E402


class _SlowProc:
    device = "cpu"

    def __init__(self):
        self.started = threading.Event()
        self.go = threading.Event()

    def pose(self, build, euler, activation):
        self.started.set()
        self.go.wait(10)
        return np.zeros((3, 3)), np.zeros((1, 3), int), 1.0


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _flesh(monkeypatch, proc, calls):
    import orrunfx.core.liveflesh as LF

    monkeypatch.setattr(LF, "shared", lambda: proc)
    monkeypatch.setattr(RC, "_flesh_device", lambda: "cpu")
    obj = {"package": "pkg", "position": [0, 0, 0]}
    return RC.LiveFlesh("bob", obj, lambda: calls.append(1))


def test_a_pose_that_finishes_after_close_never_reaches_the_window(app, monkeypatch):
    proc, calls = _SlowProc(), []
    f = _flesh(monkeypatch, proc, calls)
    f.request({"hip": [0, 0, 0]})
    assert proc.started.wait(5)
    f.close()  # the window closes while the flesh process is still posing
    proc.go.set()
    f._thread.join(5)
    for _ in range(20):
        app.processEvents()
    assert calls == [] and not f._thread.is_alive()


def test_a_signal_already_queued_is_dropped_by_close(app, monkeypatch):
    proc, calls = _SlowProc(), []
    proc.go.set()
    f = _flesh(monkeypatch, proc, calls)
    f.request({"hip": [0, 0, 0]})
    for _ in range(200):  # the mesh came back: its signal waits in the UI thread's queue
        if f.done:
            break
        threading.Event().wait(0.01)
    assert f.done == 1
    f.close()
    for _ in range(20):
        app.processEvents()
    assert calls == []


def test_the_pose_tool_shut_down_starts_no_flesh():
    class W:
        selected = "bob"

    rc = RC.RigControls.__new__(RC.RigControls)
    rc.w, rc.flesh, rc.closed, rc.on, rc.flesh_on, rc.name, rc.lim = W(), None, False, True, True, "bob", object()
    rc.shutdown()
    rc._show_flesh()
    rc._flesh_ready()
    assert rc.flesh is None and rc.closed


def test_a_window_deleted_without_close_stops_the_flesh(app, monkeypatch):
    """Test teardown can delete a window without closeEvent: the flesh stops and no callback runs."""
    from PySide6.QtWidgets import QWidget

    proc, calls = _SlowProc(), []
    import orrunfx.core.liveflesh as LF

    monkeypatch.setattr(LF, "shared", lambda: proc)
    monkeypatch.setattr(RC, "_flesh_device", lambda: "cpu")
    win = QWidget()
    win.selected = "bob"
    rc = RC.RigControls(win)
    rc.on, rc.name = True, "bob"
    rc.flesh = f = RC.LiveFlesh(
        "bob", {"package": "pkg", "position": [0, 0, 0]}, lambda: (calls.append(1), rc._flesh_ready())
    )
    f.request({"hip": [0, 0, 0]})
    assert proc.started.wait(5)
    import shiboken6

    shiboken6.delete(win)  # no close(), no closeEvent
    proc.go.set()
    f._thread.join(5)
    for _ in range(20):
        app.processEvents()
    assert rc.closed and rc.flesh is None and not f._thread.is_alive() and calls == []
