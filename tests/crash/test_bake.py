# SPDX-License-Identifier: GPL-3.0-or-later
"""Baking in a separate process (Engine.bake, core/simworker.py) and the memory guard (core/memguard.py):
a crash or a memory stop in the bake never takes the app down, and baking again carries on bit for bit."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.core.memguard import MemoryGuard, process_rss, system_memory

pytestmark = pytest.mark.timeout(600)
END = 6


def _engine() -> Engine:
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    return e


@pytest.fixture(scope="module")
def reference():
    """The same run, in this process without stopping: points of every frame."""
    e = _engine()
    e.start_recording()
    e.step(END)
    return [f["points"].copy() for f in e.recorder.frames]


def _points(e: Engine) -> list[np.ndarray]:
    return [f["points"] for f in e.recorder.frames]


def _same(got, ref) -> None:
    assert len(got) == len(ref)
    for i, (a, b) in enumerate(zip(got, ref, strict=True)):
        assert np.array_equal(a, b), f"frame {i} differs"


def test_bake_matches_the_same_run_in_process(tmp_path, reference):
    e = _engine()
    out = e.bake(END, path=str(tmp_path / "b.orc"))
    assert out["status"] == "done" and out["frames"] == END + 1 and out["checkpoint"] == END
    _same(_points(e), reference)
    assert e.export_cache(str(tmp_path / "b.usda"))["frames"] == END + 1
    e.step(1)  # carries on in this process from the baked checkpoint
    assert e.resumed_from == END and e.sim.frame == END + 1


def test_a_crash_in_the_bake_leaves_the_app_up_and_baking_again_carries_on(tmp_path, monkeypatch, reference):
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")  # a checkpoint with every frame
    monkeypatch.setenv("ORRUNFX_TEST_CRASH_AT", "4")  # the worker aborts, like a segfault in a solver
    e = _engine()
    out = e.bake(END, path=str(tmp_path / "b.orc"))
    assert out["status"] == "crashed" and out["exit_code"] != 0
    assert out["frames"] >= 4 and out["checkpoint"] is not None and out["checkpoint"] >= 3
    assert e.scene.object_names()  # this process, and the open scene, are fine
    monkeypatch.delenv("ORRUNFX_TEST_CRASH_AT")
    again = e.bake(END, path=str(tmp_path / "b.orc"))
    assert again["status"] == "done"
    _same(_points(e), reference)


def test_the_memory_guard_stops_the_bake_with_a_checkpoint(tmp_path, reference):
    e = _engine()
    out = e.bake(END, path=str(tmp_path / "b.orc"), memory_limit_gb=0.01)  # far below what Python itself needs
    assert out["status"] == "stopped" and "limit" in out["reason"]
    assert out["checkpoint"] == 1 and out["frames"] == 2  # stopped after the first frame, checkpointed there
    done = e.bake(END, path=str(tmp_path / "b.orc"))
    assert done["status"] == "done"
    _same(_points(e), reference)


def test_a_changed_scene_bakes_from_the_start(tmp_path):
    e = _engine()
    p = str(tmp_path / "b.orc")
    e.bake(2, path=p)
    e.set_param(e.scene.rigid_boxes[0].name, "density", 900.0)
    out = e.bake(2, path=p)
    assert out["status"] == "done" and out["frames"] == 3  # not frames from the old scene plus new ones


def test_memory_guard_readings_and_limits():
    total, avail = system_memory()
    assert total > 0 and 0 <= avail <= total and process_rss() > 0
    assert MemoryGuard(reserve=0).check() is None
    assert "RAM" in MemoryGuard(reserve=total * 2).check()
    assert "limit" in MemoryGuard(reserve=0, rss_limit=1).check()


def test_cancel_stops_the_bake_and_baking_again_carries_on(tmp_path, monkeypatch, reference):
    import threading
    import time

    from orrunfx.core import progress

    monkeypatch.setenv("ORRUNFX_CHECKPOINT_SECONDS", "0")
    e = _engine()
    assert e.cancel_bake() is False  # nothing running
    started = threading.Event()
    result = {}

    def report(done, total, message):
        if done >= 2:
            started.set()

    def run():
        with progress.reporting(report):
            result.update(e.bake(10_000, path=str(tmp_path / "b.orc")))

    t = threading.Thread(target=run)
    t.start()
    assert started.wait(300)
    assert e.cancel_bake() is True
    t.join(60)
    assert result["status"] == "cancelled" and result["checkpoint"] is not None and result["checkpoint"] >= 1
    out = e.bake(END, path=str(tmp_path / "b.orc"))  # carries on from the checkpoint, same frames
    assert out["status"] == "done"
    _same(_points(e)[: END + 1], reference)
