# SPDX-License-Identifier: GPL-3.0-or-later
"""Solver checkpoints (core/checkpoint.py): a sim carried on from a checkpoint matches, bit for bit, the same
sim run without stopping; checkpoints go into the crash-safe frame cache and a recovered engine resumes."""

from __future__ import annotations

import numpy as np
import pytest

import orrunfx.core.commands as C
from orrunfx.core import checkpoint as K
from orrunfx.core.commands import Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import GasDomain, GasSource, RigidBox, Scene, Settings, Tank


def _same(a: dict, b: dict) -> list[str]:
    return [k for k in a if k not in b or a[k].shape != b[k].shape
            or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind in "fc")]


def _check_resume(make, before: int, after: int) -> None:
    a = make()
    a.step(before)
    arrays, scalars = K.snapshot(a)
    a.step(after)
    ref, _ = K.snapshot(a)
    b = make()
    K.resume(b, arrays, scalars)
    assert b.frame == before
    b.step(after)
    got, _ = K.snapshot(b)
    assert not _same(ref, got), f"differs after resuming: {_same(ref, got)[:5]}"


def _preset(name: str):
    def make():
        e = Engine()
        e.new_scene(name, device="cpu", **({"spacing": 0.1} if name == "fluid_tank_gate" else {}))
        e.build()
        return e.sim
    return make


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("name", ["fluid_tank_gate", "cloth_gate", "destruction_gate"])
def test_presets_resume_bit_identical(name):
    _check_resume(_preset(name), 3, 3)


@pytest.mark.usefixtures("vulkan")
def test_gas_with_rigid_bodies_resumes_bit_identical():
    """Gas tiles grow between frames: the restored sim takes the saved tile layout, not its own."""
    def make():
        sc = Scene(settings=Settings(device="cpu"), tank=Tank((-0.4, -0.4, 0.0), (0.4, 0.4, 0.02)))
        sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.6), voxel_size=0.05, closed=(),
                         pad=1, max_tiles=256))  # open sides: a wider pad wakes far more still air (minutes)
        sc.add(GasSource("jet", center=(0.0, 0.0, 0.15), size=(0.15, 0.15, 0.15), velocity=(0.0, 0.0, 12.0),
                         temperature=0.0))
        sc.add(RigidBox("chip", position=(0.0, 0.0, 0.5), half_extents=(0.04, 0.04, 0.005), density=30.0))
        sc.coupling = [{"source": "rigid", "target": "gas", "mode": "lagged"}]
        sims.append(Simulation(sc))
        return sims[-1]
    sims = []
    _check_resume(make, 4, 3)
    sim = make()
    sim.step(4)
    before = len(sim.solvers["gas"].gas.grid.active_tiles())
    gas = sims[0].solvers["gas"].gas
    assert len(gas.grid.active_tiles()) > before and not gas.budget_hit, "the test needs tiles that wake after the resume"


@pytest.mark.usefixtures("vulkan")
def test_sleeping_pile_resumes_with_its_sleep_state():
    """Checkpointed while asleep and woken after: sleep counters, islands and kinematic flags come back."""
    def make():
        s = Scene(settings=Settings(device="cpu", sleep=True), tank=Tank((-1, -1, 0), (1, 1, 6)))
        for k in range(4):
            s.rigid_boxes.append(RigidBox(f"b{k}", (-0.5 + 0.33 * k, 0.0, 0.1 + 0.02 * k), (0.08, 0.08, 0.08),
                                          density=600.0))
        s.rigid_boxes.append(RigidBox("late", (-0.5, 0.0, 4.0), (0.08, 0.08, 0.08), density=600.0))
        return Simulation(s)
    a = make()
    a.step(20)
    assert a.solvers["rigid"].sleep.asleep.numpy().astype(bool)[:4].any(), "the test needs sleepers"
    _check_resume(make, 20, 20)  # the late box lands and wakes its neighbour after the checkpoint


@pytest.mark.usefixtures("vulkan")
def test_cloth_whose_contact_lists_grew_resumes_bit_identical():
    """Cloth in many layers lists more contacts than it started with room for: the run that carries on needs the same room."""
    first = _preset("cloth_gate")()
    core = first.solvers["cloth"].core
    first.step(2)
    core.lists = 40
    core._make_lists()
    core._drop_recordings()
    core._dirty = True
    first.step(1)
    second = _preset("cloth_gate")()
    K.resume(second, *K.snapshot(first))
    first.step(2)
    second.step(2)
    assert second.solvers["cloth"].core.lists == 40
    assert not _same(K.snapshot(first)[0], K.snapshot(second)[0])


def test_a_checkpoint_of_another_scene_is_refused():
    arrays, scalars = K.snapshot(_preset("fluid_tank_gate")())
    with pytest.raises(K.CheckpointError):
        K.resume(_preset("cloth_gate")(), arrays, scalars)


@pytest.mark.usefixtures("vulkan")
def test_a_solver_out_of_process_is_not_checkpointed():
    sim = _preset("fluid_tank_gate")()
    sim.solvers["liquid"].checkpointable = False
    assert K.supports(sim) == ["liquid"]
    with pytest.raises(K.CheckpointError, match="liquid"):
        K.snapshot(sim)


@pytest.mark.usefixtures("vulkan")
def test_checkpoints_in_the_frame_cache_write_unchanged_arrays_once(tmp_path):
    from orrunfx.core.framecache import open_reader, open_writer

    sim = _preset("destruction_gate")()
    w, ck = open_writer(tmp_path / "c.orc"), K.CheckpointWriter()
    first = ck.write(w, 0, sim)
    w.commit(0)
    sim.step(1)
    second = ck.write(w, 1, sim)
    w.commit(1)
    w.close()
    assert 0 < second < first / 2, "the model's constant arrays are written once"
    r = open_reader(tmp_path / "c.orc")
    assert K.checkpoints(r) == [0, 1]
    arrays, scalars = K.load(r, 1)
    fresh = _preset("destruction_gate")()
    K.resume(fresh, arrays, scalars)
    assert fresh.frame == 1


@pytest.mark.usefixtures("vulkan")
def test_recovered_engine_carries_on_from_its_last_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CHECKPOINT_SECONDS", 0.0)  # a checkpoint with every frame
    auto = tmp_path / "autosave.json"
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    e.enable_autosave(auto)
    e.start_recording()
    e.step(6)
    ref = [f["points"].copy() for f in e.recorder.frames]
    e.recorder.close()  # the "crash": the engine is gone, its files stay
    r = Engine.recover(auto)
    r.step(1)  # builds, carries on from the checkpoint at frame 6
    assert r.resumed_from == 6 and r.sim.frame == 7
    r2 = Engine()  # the same run without stopping
    r2.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    r2.start_recording()
    r2.step(7)
    np.testing.assert_array_equal(r.recorder.frames[-1]["points"], r2.recorder.frames[-1]["points"])
    assert [f["frame"] for f in r.recorder.frames] == list(range(8))
    for i, p in enumerate(ref):
        np.testing.assert_array_equal(r.recorder.frames[i]["points"], p)
    r.disable_autosave()
