# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive simulation in its own process (core/livesim.py): frames match the same run in this process bit
for bit, a solver crash leaves the app up, and a restart carries on from the frame cache's last checkpoint."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.app.snapshot import snapshot
from orrunfx.core.commands import Engine
from orrunfx.core.livesim import SimCrashed, SimError, SimProcess

pytestmark = pytest.mark.timeout(600)
END = 5


def water(snap) -> np.ndarray:
    """The cells a frame's water is in and how fast it goes there: any particle elsewhere changes them."""
    return np.concatenate([np.column_stack([f["cells"], f["velocity"]]) for f in snap.flows.values()])


def _engine() -> Engine:
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    return e


@pytest.fixture(scope="module")
def reference(vulkan):
    """How the water goes and the rigid transforms of every frame, run in this process."""
    e = _engine()
    e.build()
    out = []
    for _ in range(END):
        e.step(1)
        s = snapshot(e)
        out.append((water(s), None if s.bodies is None else s.bodies.copy()))
    return out


def _same(snaps, ref, start=0) -> None:
    for i, s in enumerate(snaps):
        p, b = ref[start + i]
        assert np.array_equal(water(s), p), f"frame {start + i + 1}: the water differs"
        assert (b is None and s.bodies is None) or np.array_equal(s.bodies, b)


# reserve=0: on a runner short of memory the guard would stop a run before its last frame
@pytest.mark.usefixtures("vulkan")
def test_frames_match_the_same_run_in_process(reference, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LIVESIM_INLINE", "0")  # every array through shared memory, as in big scenes
    seen = []
    with SimProcess(_engine().scene, reserve=0) as sim:
        assert sim.snapshot.frame == 0 and sim.snapshot.flows
        snaps = sim.step(END, on_frame=seen.append)
        assert [s.frame for s in snaps] == list(range(1, END + 1)) and len(seen) == END
        _same(snaps, reference)
        assert sim.call("get_scene_stats")["frame"] == END
        assert sim.reset().frame == 0


@pytest.mark.usefixtures("vulkan")
def test_a_solver_crash_leaves_the_app_up_and_a_restart_carries_on(tmp_path, monkeypatch, reference):
    monkeypatch.setenv("ORRUNFX_TEST_CRASH_AT", "3")  # the process aborts, like a segfault in a solver
    e = _engine()
    sim = SimProcess(e.scene, cache=tmp_path / "play.orc", checkpoint_seconds=0, reserve=0)  # a checkpoint every frame
    try:
        with pytest.raises(SimCrashed) as crash:
            sim.step(END)
        assert crash.value.frame == 2 and crash.value.exit_code != 0
        assert not sim.alive and e.scene.object_names()  # this process, and the open scene, are fine
        monkeypatch.delenv("ORRUNFX_TEST_CRASH_AT")
        snap = sim.restart()
        # the last checkpoint (frame 3 was committed before the abort), not frame 0
        assert snap.frame == 3
        _same(sim.step(END - 3), reference, start=3)  # and bit for bit the same run from there
    finally:
        sim.close()


@pytest.mark.usefixtures("vulkan")
def test_a_refused_request_keeps_the_process(tmp_path):
    with SimProcess(_engine().scene, reserve=0) as sim:
        with pytest.raises(SimError, match="no_such_command"):
            sim.call("no_such_command")
        assert sim.alive and len(sim.step(1)) == 1


@pytest.mark.usefixtures("vulkan")
def test_another_scene_loads_into_the_same_process(tmp_path, reference):
    """An edit while playing loads the edited scene into the running process instead of starting a new one, which
    took seconds per edit (ui-stress seeds 32200, 32217, December 2026). A refused scene leaves the process up with
    no scene, and the frame cache is closed between scenes, so the app can open or delete it."""
    from orrunfx.scene.scene import Scene

    cache = tmp_path / "play.orc"
    with SimProcess(_engine().scene, cache=cache, checkpoint_seconds=0, reserve=0) as sim:
        pid = sim.proc.pid
        sim.step(2)
        with pytest.raises(SimError):
            sim.load(Scene())  # nothing to simulate
        assert sim.alive and sim.scene_dict is None
        with pytest.raises(SimError, match="no scene"):
            sim.step(1)
        cache.unlink()  # closed, also on Windows
        assert sim.load(_engine().scene, cache=cache).frame == 0
        _same(sim.step(END), reference)  # bit for bit the run of a fresh process
        sim.unload()
        cache.unlink()
        assert sim.load(_engine().scene).frame == 0 and sim.proc.pid == pid


@pytest.mark.usefixtures("vulkan")
def test_the_memory_guard_stops_play_after_a_checkpoint(tmp_path):
    with SimProcess(_engine().scene, cache=tmp_path / "m.orc", rss_limit=1, reserve=0) as sim:  # any use is over 1 byte
        snaps = sim.step(4)
        assert len(snaps) == 1 and "limit" in sim.stopped
        assert sim.alive


def test_big_arrays_go_through_shared_memory_and_the_ring_regrows():
    from orrunfx.app.snapshot import Snapshot
    from orrunfx.core.livesim import SLOTS, _Reader, _Ring

    ring, reader = _Ring(), _Reader()
    try:
        small = Snapshot(1, 0.0, points=np.zeros((10, 3), np.float32))
        assert ring.pack(small)[1] is None  # small frames stay in the pipe message
        for n in (100_000, 100_000, 400_000, 100_000) * SLOTS:  # slots reused, then a bigger frame regrows it
            p = np.random.default_rng(n).random((n, 3)).astype(np.float32)
            got = reader.unpack(*ring.pack(Snapshot(2, 0.0, points=p)))
            assert np.array_equal(got.points, p) and got.points.flags.writeable
    finally:
        reader.close()
        ring.close()
