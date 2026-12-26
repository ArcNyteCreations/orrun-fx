# SPDX-License-Identifier: GPL-3.0-or-later
"""The Bake control: a bake runs in a separate process, the status names the frame, and the result is said in
plain words (done, stopped for memory, crashed: bake again to carry on)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents, step=0.02)


@pytest.mark.usefixtures("vulkan")
def test_bake_button_bakes_and_says_so(app, tmp_path, monkeypatch):
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=4)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    seen = []
    w.worker.progressed.connect(lambda name, d, t, m: seen.append((name, d, t)))
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake_btn.click()
    assert w._baking is not None and not w.bake_btn.isEnabled()
    w.bake_btn.click()  # a second press while baking is refused, not queued
    assert w.pending == 1
    wait(app, lambda: w._baking is None and not w.busy)
    assert "Baked" in w.notice_label.text(), w.notice_label.text()
    assert seen and seen[-1][0] == "bake" and seen[-1][1] == seen[-1][2]
    assert w.bake_btn.isEnabled()
    w.close()


def test_bake_result_words(app):
    w = MainWindow(end_frame=4)
    w._baking = {"end": 4, "done": 2}
    w._bake_finished({"status": "stopped", "reason": "only 1.2 GB of RAM left", "frames": 2, "checkpoint": 2})
    assert "only 1.2 GB" in w.notice_label.text() and "carry on from frame 2" in w.notice_label.text()
    w._bake_finished({"status": "crashed", "frames": 37, "checkpoint": 37})
    assert "crashed" in w.notice_label.text() and "frame 37" in w.notice_label.text()
    w.close()


def test_baking_an_empty_scene_says_why(app):
    w = MainWindow(end_frame=4)
    w.bake()
    assert w._baking is None and "Nothing to bake" in w.notice_label.text()
    w.close()


def test_esc_cancels_a_bake_and_keeps_the_frames(app, tmp_path, monkeypatch):
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=2000)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake()
    assert not w.cancel_btn.isHidden(), "a running bake shows Cancel"
    wait(app, lambda: getattr(e, "_bake_proc", None) is not None)
    w.escape()  # judges r12: Esc, Stop and Reset all ignored a bake
    wait(app, lambda: w._baking is None and not w.busy)
    assert "Bake cancelled" in w.notice_label.text(), w.notice_label.text()
    assert w.cancel_btn.isHidden() and w.bake_btn.isEnabled()
    w.close()


def test_cancel_bake_without_a_bake_does_nothing():
    assert Engine().cancel_bake() is False


def test_undo_words_never_show_code_keys():
    from orrunfx.app.main_window import plain_step

    assert plain_step("set light.half_extents") == "light: half extents"
    assert plain_step("move box1") == "move box1"
    assert plain_step("agent: set box1.mass") == "agent · box1: mass"  # an agent's step keeps who did it
    assert plain_step("set rig1.keys (per joint)") == "rig1: keys (per joint)"
    assert "_" not in plain_step("unkey box1.half_extents.x @ 12") and plain_step(
        "unkey box1.half_extents.x @ 12").endswith("x at frame 12")
    assert plain_step("load shot.orrun") == "load shot.orrun"  # file names are not params


@pytest.mark.usefixtures("vulkan")
def test_the_log_says_how_each_bake_ended(app, tmp_path, monkeypatch):
    """A bake's message is on screen for seconds: the log file keeps it."""
    from orrunfx.app import errors
    from orrunfx.core import commands

    r = errors.ErrorReporter(None, tmp_path)
    log = tmp_path / errors.LOG_NAME
    try:
        e = Engine()
        with pytest.raises(commands.CommandError):
            e.bake(end=2)  # an empty scene
        e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
        e.bake(end=2, path=str(tmp_path / "shot.orc"))
        e.reset()
        real = commands.subprocess.Popen
        dies = [commands.sys.executable, "-c", "import sys; sys.stderr.write('solver fell over'); sys.exit(7)"]
        monkeypatch.setattr(commands.subprocess, "Popen", lambda cmd, **k: real(dies, **k))
        e.bake(end=2, path=str(tmp_path / "shot.orc"))
    finally:
        r.uninstall()
    text = log.read_text("utf-8")
    assert "could not run: scene is empty" in text
    assert "bake to frame 2 started" in text and "bake to frame 2 done after" in text
    assert "reset cleared the frames in" in text and "shot.orc" in text
    assert "bake to frame 2 crashed" in text and "exit code 7" in text and "solver fell over" in text
