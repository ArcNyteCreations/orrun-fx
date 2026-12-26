# SPDX-License-Identifier: GPL-3.0-or-later
"""B15 on Stage: sims play in their own process by default. A crash in it shows a toast with the frame and the
log, play carries on from the last checkpoint, and nothing in the app reads the engine's own sim."""

import functools
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import worker
from orrunfx.app.main_window import MainWindow
from orrunfx.app.worker import sim_process_default

pytestmark = [pytest.mark.shipped_defaults, pytest.mark.timeout(900)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents)


def test_the_default_is_a_sim_process(monkeypatch):
    monkeypatch.delenv("ORRUNFX_SIM_PROCESS", raising=False)
    assert sim_process_default()
    for off in ("0", "off", "false"):
        monkeypatch.setenv("ORRUNFX_SIM_PROCESS", off)
        assert not sim_process_default()


@pytest.mark.usefixtures("vulkan")
def test_a_crash_shows_a_toast_with_the_frame_and_log_and_play_carries_on(app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))  # the log folder (errors.log_dir)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")
    monkeypatch.setenv("ORRUNFX_TEST_CRASH_AT", "3")  # the sim process aborts at frame 3, like a solver segfault
    monkeypatch.delenv("ORRUNFX_SIM_PROCESS", raising=False)
    # no free-RAM reserve: on a runner short of memory the guard stops play before frame 3, so nothing crashes
    monkeypatch.setattr(worker, "SimProcess", functools.partial(worker.SimProcess, reserve=0))
    w = MainWindow(end_frame=12)
    try:
        assert w.worker.sim_process
        w.show()
        w.autocook_btn.setChecked(False)
        w.load_preset("fluid_tank_gate", spacing=0.1, device="cpu")
        wait(app, lambda: not w.busy)
        w.send("step", frames=5)
        wait(app, lambda: not w.busy)
        assert w.engine.sim is None  # the app's own process never built the sim
        toast = w.crash_toast
        assert toast.isVisible() and "crashed at frame 2" in toast.reason.text()
        log = toast.reason.text().split("Log: ", 1)[1].strip()
        assert os.path.exists(log) and str(tmp_path / "state") in log
        assert "frame 2" in open(log, encoding="utf-8").read()
        assert w.worker.live is not None and w.worker.live.alive  # restarted from the checkpoint
        assert w.worker.sim_frame == max(w.frames)
        assert all(f <= w.worker.sim_frame for f in w.frames)  # nothing from the dead run past the checkpoint
    finally:
        w.stop()
        w.cancel_cook()
        w.close()


@pytest.mark.usefixtures("vulkan")
def test_bake_then_reset_is_logged_and_closing_deletes_the_frames(app, tmp_path, monkeypatch, caplog):
    """As the app ships: the play process holds the baked frames, so Reset empties them there, and closing the
    window must get the file back before deleting it."""
    from orrunfx.app import recovery as R

    monkeypatch.delenv("ORRUNFX_SIM_PROCESS", raising=False)
    monkeypatch.setattr(worker, "SimProcess", functools.partial(worker.SimProcess, reserve=0))
    caplog.set_level("INFO", logger="orrunfx.bake")
    w = MainWindow(end_frame=3)
    try:
        assert w.worker.sim_process
        orc = R.cache_files(w.start_autosave(tmp_path))[0]
        w.engine.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
        w.bake(end=3)
        wait(app, lambda: w._baking is None and not w.busy)
        w.send("reset")
        wait(app, lambda: not w.busy)
        assert "bake to frame 3 done" in caplog.text
        assert "reset cleared the frames in" in caplog.text and orc.name in caplog.text
        w.send("step", frames=1)
        wait(app, lambda: not w.busy)
        assert orc.exists()
    finally:
        w.stop()
        w.cancel_cook()
        w.close()
    assert not orc.exists()
