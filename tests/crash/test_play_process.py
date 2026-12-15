# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's sim worker playing the sim in its own process (SimWorker(sim_process=True), core/livesim.py)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from orrunfx.app.worker import SimWorker  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402

pytestmark = pytest.mark.timeout(600)


def _worker():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    w = SimWorker(e, sim_process=True)
    frames, crashes = [], []
    w.frameReady.connect(frames.append)
    w.simCrashed.connect(lambda *a: crashes.append(a))
    return e, w, frames, crashes


def test_play_matches_in_process_and_an_edit_starts_again_in_the_same_process():
    e, w, frames, _ = _worker()
    ref = Engine()
    ref.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    ref.step(3)
    try:
        assert w._run("step", {"frames": 3})["frame"] == 3
        assert [f.frame for f in frames] == [1, 2, 3]
        assert np.array_equal(frames[-1].points, ref.sim.solvers["fluid"].positions())
        assert e.sim is None  # the app's process never built the sim
        first = w.live
        w._run("step", {"frames": 1})
        assert w.live is first and frames[-1].frame == 4  # same scene: the same process carries on
        pid = first.proc.pid
        e.translate_object("heavy", [0.05, 0.0, 0.0])
        w._run("step", {"frames": 1})
        # an edit starts again from frame 0, in the same process: a new process per edit took seconds each, and
        # the UI monkey's bursts of edits never went idle in 600 s (ui-stress seeds 32200, 32217, December 2026)
        assert w.live is first and first.proc.pid == pid and frames[-1].frame == 1
        ref.translate_object("heavy", [0.05, 0.0, 0.0])
        ref.step(1)
        assert np.array_equal(frames[-1].points, ref.sim.solvers["fluid"].positions())  # the edited scene
        assert w._run("reset", {})["frame"] == 0
    finally:
        w.shutdown()


def test_a_crash_in_play_is_reported_and_play_carries_on(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")
    monkeypatch.setenv("ORRUNFX_TEST_CRASH_AT", "3")
    e, w, frames, crashes = _worker()
    try:
        out = w._run("step", {"frames": 5})
        assert out["crashed"] and out["frame"] == 2
        # the restarted process has the same crash switch, so it carries on from the last checkpoint and is
        # still alive; the app's engine and scene are untouched
        assert len(crashes) == 1 and crashes[0][0] == 2 and crashes[0][1] >= 2
        assert e.scene.object_names()
        monkeypatch.delenv("ORRUNFX_TEST_CRASH_AT")
    finally:
        w.shutdown()


def test_a_refused_edit_keeps_the_play_process():
    e, w, frames, _ = _worker()
    try:
        w._run("step", {"frames": 2})
        first = w.live
        with pytest.raises(CommandError):
            e.set_param("heavy", "density", -5.0)  # refused: the scene rolls back to an equal copy
        w._run("step", {"frames": 1})
        assert w.live is first and frames[-1].frame == 3  # play carries on, never back to frame 0
    finally:
        w.shutdown()
