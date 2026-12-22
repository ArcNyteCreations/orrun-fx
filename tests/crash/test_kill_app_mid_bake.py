# SPDX-License-Identifier: GPL-3.0-or-later
"""The pre-release kill test (docs/handoff/PRE_RELEASE.md 2.2): kill the app and its bake process mid-bake; the
next launch recovers the scene, and baking again carries on from the bake's last checkpoint, not from frame 0.

The child is the real app window (offscreen) with the shipped defaults; this test is the next launch. It runs on
the CPU (Linux and Windows full runs) and on CUDA (``gpu-tests`` on the 4090, every merge and nightly), so nobody
runs it by hand (docs/handoff/KILL_TEST.md).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytestmark = [pytest.mark.timeout(900), pytest.mark.slow]

END = 10
KILL_AFTER = 4  # frames the bake reports before the kill


def _kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _wait(app, cond, timeout: float, what: str) -> None:
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            pytest.fail(f"timed out waiting for {what}")
        app.processEvents()
        time.sleep(0.02)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_kill_the_app_and_its_bake_then_recover_and_bake_on(tmp_path, monkeypatch, device):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")  # a checkpoint with every baked frame
    folder, ready = tmp_path / "autosave", tmp_path / "ready.txt"
    env = {**os.environ, "ORRUNFX_CHECKPOINT_SECONDS": "0", "ORRUNFX_KILL_DEVICE": device}
    env.pop("ORRUNFX_SIM_PROCESS", None)  # the shipped default
    child = subprocess.Popen([sys.executable, str(Path(__file__).with_name("app_bake_worker.py")), str(folder),
                              str(ready), str(END)], env=env)
    try:
        end = time.time() + 600
        frame, bake_pid = 0, 0
        while frame < KILL_AFTER:
            assert child.poll() is None, "the app exited before the kill"
            assert time.time() < end, "the bake never reached the kill frame"
            ended = ready.with_suffix(".ended")
            assert not ended.exists(), f"the bake ended before the kill: {ended.read_text()}"
            try:
                frame, bake_pid = (int(x) for x in ready.read_text().split())
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        _kill(bake_pid)  # both at once, like a power cut or a driver reset taking everything down
        _kill(child.pid)
        child.wait(60)
    finally:
        if child.poll() is None:
            child.kill()
    assert list(folder.glob("session-*.orc")), "the bake left no frame cache beside the autosave"

    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=END)
    try:
        assert w.worker.sim_process  # the shipped default: sims play in their own process
        w.autocook_btn.setChecked(False)
        w.start_autosave(folder)
        assert w.offer_recovery(folder, ask=lambda text: "recover") == "recover"
        _wait(app, lambda: not w.busy, 300, "the recovered scene to load")
        assert w.engine.scene.object_names()
        assert w.recovered_from

        reported, results = [], []
        w.worker.progressed.connect(lambda name, done, total, msg: reported.append(done))
        w.worker.commandDone.connect(lambda name, result: results.append(result) if name == "bake" else None)
        out = {"status": "stopped"}
        end = time.time() + 600
        while out["status"] == "stopped" and time.time() < end:  # by the memory guard: baking again carries on
            results.clear()
            w.bake(END)
            _wait(app, lambda: results and w._baking is None, 600, "the second bake")
            out = results[0]
        assert out["status"] == "done", out
        assert out["frames"] == END + 1 and out["checkpoint"] == END
        # carried on from the checkpoint the killed bake left, not from frame 1
        assert reported and min(reported) >= KILL_AFTER - 1, reported
    finally:
        w.stop()
        w.cancel_cook()
        w.close()
