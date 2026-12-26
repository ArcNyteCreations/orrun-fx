# SPDX-License-Identifier: GPL-3.0-or-later
"""B15 on Stage: sims play in their own process by default. A crash in it shows a toast with the frame and the
log, play carries on from the last checkpoint, and nothing in the app reads the engine's own sim."""

import functools
import os
import threading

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


@pytest.mark.usefixtures("vulkan")
def test_quick_edits_build_the_last_scene_and_not_each_one(app, monkeypatch):
    """Each edit asks for a build. One that is still waiting when the scene was edited again is passed over."""
    monkeypatch.delenv("ORRUNFX_SIM_PROCESS", raising=False)
    w = MainWindow(end_frame=12)
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        built, asked = [], threading.Event()
        run = w.worker._run_live

        def held(name, args):  # the first build is on its way until every edit has asked for its own
            built.append(name)
            assert asked.wait(120)
            return run(name, args)

        monkeypatch.setattr(w.worker, "_run_live", held)
        w.send("create_object", kind="rigid_box", name="crate", position=[0.0, 0.0, 1.0], half_extents=[0.2, 0.2, 0.2])
        w._scene_changed(0)
        wait(app, lambda: built)
        for z in (2.0, 3.0, 4.0, 5.0, 6.0):
            w.send("set_param", name="crate", param="position", value=[0.0, 0.0, z])
            w._scene_changed(0)
        asked.set()
        wait(app, lambda: not w.busy and not w.pending)
        assert built == ["build", "build"], "the first and the last, none between"
        assert w.engine.get_object("crate")["position"][2] == pytest.approx(6.0)
        assert w.worker._live_scene == (w.engine.scene, w.engine.changes)
        assert w.viewport.snapshot is not None and w.viewport.snapshot.frame == 0
        w.send("build")  # asked for alone, it runs
        wait(app, lambda: not w.busy and not w.pending)
        assert built == ["build"] * 3
    finally:
        asked.set()
        w.stop()
        w.cancel_cook()
        w.close()


@pytest.mark.usefixtures("vulkan")
def test_a_setting_changed_and_put_back_at_once_keeps_every_played_frame(app, monkeypatch):
    """The first of the two builds is passed over, and the scene is again the one that played."""
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")
    monkeypatch.delenv("ORRUNFX_SIM_PROCESS", raising=False)
    w = MainWindow(end_frame=12)
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        w.send("create_object", kind="rigid_box", name="crate", position=[0.0, 0.0, 1.0], half_extents=[0.2, 0.2, 0.2])
        w._scene_changed(0)
        w.send("step", frames=6)
        wait(app, lambda: not w.busy and not w.pending and 6 in w.frames)
        for z in (2.0, 1.0):
            w.send("set_param", name="crate", param="position", value=[0.0, 0.0, z])
            w._scene_changed(6)
        wait(app, lambda: not w.busy and not w.pending)
        newest = max(w.frames)
        assert sorted(w.frames) == list(range(newest + 1)), "no frame before the newest is missing"
        assert newest == w.worker.sim_frame
    finally:
        w.stop()
        w.cancel_cook()
        w.close()
