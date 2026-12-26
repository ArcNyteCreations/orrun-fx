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


@pytest.mark.usefixtures("vulkan")
def test_bake_matches_the_same_run_in_process(tmp_path, reference):
    e = _engine()
    out = e.bake(END, path=str(tmp_path / "b.orc"))
    assert out["status"] == "done" and out["frames"] == END + 1 and out["checkpoint"] == END
    _same(_points(e), reference)
    assert e.export_cache(str(tmp_path / "b.usda"))["frames"] == END + 1
    e.step(1)  # carries on in this process from the baked checkpoint
    assert e.resumed_from == END and e.sim.frame == END + 1


@pytest.mark.usefixtures("vulkan")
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


@pytest.mark.usefixtures("vulkan")
def test_the_memory_guard_stops_the_bake_with_a_checkpoint(tmp_path, reference):
    e = _engine()
    out = e.bake(END, path=str(tmp_path / "b.orc"), memory_limit_gb=0.01)  # far below what Python itself needs
    assert out["status"] == "stopped" and "limit" in out["reason"]
    assert out["checkpoint"] == 1 and out["frames"] == 2  # stopped after the first frame, checkpointed there
    done = e.bake(END, path=str(tmp_path / "b.orc"))
    assert done["status"] == "done"
    _same(_points(e), reference)


@pytest.mark.usefixtures("vulkan")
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


def test_the_ram_reserve_can_be_set_from_outside(monkeypatch):
    total, _ = system_memory()
    default = max(1 << 30, total // 20)
    for text, want in (("0", 0), ("2.5", 5 << 29), ("lots", default), ("nan", default), ("inf", default)):
        monkeypatch.setenv("ORRUNFX_RAM_RESERVE_GB", text)
        assert MemoryGuard().reserve == want, text
    assert MemoryGuard(reserve=7).reserve == 7  # a caller's own limit wins
    monkeypatch.delenv("ORRUNFX_RAM_RESERVE_GB")
    assert MemoryGuard().reserve == default


@pytest.mark.usefixtures("vulkan")
def test_cancel_stops_the_bake_and_baking_again_carries_on(tmp_path, monkeypatch, reference):
    import threading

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


@pytest.mark.usefixtures("vulkan")
def test_bake_writes_smoke_and_export_copies_it_without_stepping_the_app(tmp_path):
    """The frame cache holds no gas: the bake writes each frame's VDB beside it, and export_baked_gas copies the
    picked frames with pyro.json. The app's own sim is not built or stepped for it (it was: export_gas_sequence)."""
    import json

    from orrunfx.core.commands import CommandError
    from orrunfx.gas.vdb import read_vdb

    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    with pytest.raises(CommandError, match="bake first"):
        e.export_baked_gas(str(tmp_path / "none"))
    out = e.bake(4, path=str(tmp_path / "b.orc"))
    assert out["status"] == "done" and out["gas_frames"] == 4
    assert sorted(p.name for p in (tmp_path / "b.gas").glob("*.vdb")) == [f"gas_000{i}.vdb" for i in range(1, 5)]
    sim_before = e.sim
    r = e.export_baked_gas(str(tmp_path / "seq"), start=2, end=0, every=2)
    assert r["frames"] == [2, 4] and e.sim is sim_before  # nothing stepped or built here
    man = json.loads((tmp_path / "seq" / "pyro.json").read_text())
    assert man["format"] == "orrunfx-pyro-1" and man["burns"] and [f["frame"] for f in man["frames"]] == [2, 4]
    grids = read_vdb(tmp_path / "seq" / "gas_0004.vdb")
    assert {"flame", "temperature"} <= set(grids) and man["fire"] == grids["density"]["metadata"]["orrunfx_fire"]
    ref = Engine()  # the reference: the same fire stepped in one process
    ref.new_scene()
    ref.set_settings(device="cpu")
    ref.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    ref.export_gas_sequence(folder=str(tmp_path / "ref"), end=4, frames=[4])
    a, b = read_vdb(tmp_path / "seq" / "gas_0004.vdb"), read_vdb(tmp_path / "ref" / "gas_0004.vdb")
    assert a.keys() == b.keys()
    for k in a:  # the separate process writes the same smoke
        assert np.array_equal(a[k]["tiles"], b[k]["tiles"]), k
        assert np.allclose(a[k]["blocks"], b[k]["blocks"], atol=1e-5), k
    with pytest.raises(CommandError, match="no baked frames"):
        e.export_baked_gas(str(tmp_path / "late"), start=9)
    (tmp_path / "b.gas" / "gas_0003.vdb").unlink()  # a gap (an older bake, a file deleted by hand)
    with pytest.raises(CommandError, match="no baked frames between 3 and 3"):
        e.export_baked_gas(str(tmp_path / "gap"), start=3, end=3)
    e.set_settings(fps=30)  # an edited scene: the old smoke is not its smoke
    with pytest.raises(CommandError, match="bake first"):
        e.export_baked_gas(str(tmp_path / "stale"))
    assert e.bake(4, path=str(tmp_path / "b.orc"), fresh=True)["gas_frames"] == 4  # fresh: the old VDBs went
