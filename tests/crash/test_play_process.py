# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's sim worker playing the sim in its own process (SimWorker(sim_process=True), core/livesim.py)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from orrunfx.app.snapshot import snapshot  # noqa: E402
from orrunfx.app.worker import SimWorker  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402

pytestmark = pytest.mark.timeout(600)


def water(snap) -> np.ndarray:
    """The cells a frame's water is in and how fast it goes there: any particle elsewhere changes them."""
    return np.concatenate([np.column_stack([f["cells"], f["velocity"]]) for f in snap.flows.values()])


def _step(w, frames):
    """Play ``frames`` more; an early stop fails here with its reason, not later with a wrong frame number."""
    out = w._run("step", {"frames": frames})
    assert not out.get("stopped") and not out.get("crashed"), out
    return out


def _worker():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    w = SimWorker(e, sim_process=True)
    frames, crashes = [], []
    w.frameReady.connect(frames.append)
    w.simCrashed.connect(lambda *a: crashes.append(a))
    return e, w, frames, crashes


@pytest.mark.usefixtures("vulkan")
def test_play_matches_in_process_and_an_edit_starts_again_in_the_same_process():
    e, w, frames, _ = _worker()
    ref = Engine()
    ref.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    ref.step(3)
    try:
        assert _step(w, 3)["frame"] == 3
        assert [f.frame for f in frames] == [1, 2, 3]
        assert np.array_equal(water(frames[-1]), water(snapshot(ref)))
        assert e.sim is None  # the app's process never built the sim
        first = w.live
        _step(w, 1)
        assert w.live is first and frames[-1].frame == 4  # same scene: the same process carries on
        pid = first.proc.pid
        e.translate_object("heavy", [0.05, 0.0, 0.0])
        _step(w, 1)
        # an edit starts again from frame 0, in the same process: a new process per edit took seconds each, and
        # the UI monkey's bursts of edits never went idle in 600 s (ui-stress seeds 32200, 32217, December 2026)
        assert w.live is first and first.proc.pid == pid and frames[-1].frame == 1
        ref.translate_object("heavy", [0.05, 0.0, 0.0])
        ref.step(1)
        assert np.array_equal(water(frames[-1]), water(snapshot(ref)))  # the edited scene
        assert w._run("reset", {})["frame"] == 0
    finally:
        w.shutdown()


@pytest.mark.usefixtures("vulkan")
def test_a_crash_in_play_is_reported_and_play_carries_on(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")
    monkeypatch.setenv("ORRUNFX_TEST_CRASH_AT", "3")
    e, w, frames, crashes = _worker()
    try:
        out = w._run("step", {"frames": 5})
        assert out.get("crashed") and out["frame"] == 2, out
        # the restarted process has the same crash switch, so it carries on from the last checkpoint and is
        # still alive; the app's engine and scene are untouched
        assert len(crashes) == 1 and crashes[0][0] == 2 and crashes[0][1] >= 2
        assert e.scene.object_names()
        monkeypatch.delenv("ORRUNFX_TEST_CRASH_AT")
    finally:
        w.shutdown()


@pytest.mark.usefixtures("vulkan")
def test_a_refused_edit_keeps_the_play_process():
    e, w, frames, _ = _worker()
    try:
        _step(w, 2)
        first = w.live
        with pytest.raises(CommandError):
            e.set_param("heavy", "density", -5.0)  # refused: the scene rolls back to an equal copy
        _step(w, 1)
        assert w.live is first and frames[-1].frame == 3  # play carries on, never back to frame 0
    finally:
        w.shutdown()


@pytest.mark.usefixtures("vulkan")
def test_an_edited_key_carries_play_on_from_the_checkpoint_before_it(monkeypatch):
    """C4 (docs/plans/sims-cache-boxless.md): play keeps the frames before the first one an edit changes and carries
    on from the newest checkpoint before it; its frames equal a fresh run of the edited scene."""
    import copy

    from orrunfx.scene.scene import AnimatedBox, Keyframe, RigidBox, Scene, Settings, Tank

    monkeypatch.setenv("ORRUNFX_CHECKPOINT_FRAMES", "10")

    def scene(x_last):
        s = Scene(settings=Settings(device="cpu", repeatable=True), tank=Tank((-1, -1, 0), (1, 1, 2)))
        s.animated_boxes.append(AnimatedBox("pusher", (0.1, 0.1, 0.1), [
            Keyframe(0.0, (-0.6, 0.0, 0.1)), Keyframe(0.4, (-0.4, 0.0, 0.1)), Keyframe(0.8, (-0.2, 0.0, 0.1)),
            Keyframe(1.2, (0.0, 0.0, 0.1)), Keyframe(1.6, (x_last, 0.0, 0.1))]))
        s.rigid_boxes.append(RigidBox("b", (0.2, 0.0, 0.1), (0.08, 0.08, 0.08), density=400.0))
        return s

    e = Engine(scene(0.6))
    w = SimWorker(e, sim_process=True)
    frames = []
    w.frameReady.connect(frames.append)
    try:
        _step(w, 30)
        new = copy.deepcopy(e.scene)
        k = new.animated_boxes[0].keys[-1]
        new.animated_boxes[0].keys[-1] = Keyframe(k.time, (0.9, 0.0, 0.1))
        e.scene = new
        e.changes += 1
        _step(w, 1)
        assert frames[-1].frame == 11  # first changed frame 19 (key two back at 0.8 s): checkpoint 10, then one step
        ref = Engine(copy.deepcopy(new))
        ref.step(11)
        assert np.array_equal(frames[-1].bodies, ref.sim.solvers["rigid"].body_transforms())
    finally:
        w.shutdown()
