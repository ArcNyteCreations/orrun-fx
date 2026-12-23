# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-2 cloth gate as a regression test. Every later phase must keep this passing."""

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow
CHECKS = 10


@pytest.fixture(scope="module")
def gate_run():
    """The gate, run in a process of its own (main below) with one lavapipe thread: thousands of dispatches a frame, each
    over a few hundred points, spend their time handing work between threads. Beside three other test processes on four
    cores a frame took 9.4 s with lavapipe's four threads and 5.0 s with one. (Tests with many grains need all four.)"""
    out = subprocess.run([sys.executable, __file__], env={**os.environ, "LP_NUM_THREADS": "1"}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.splitlines()[-1])


def test_the_unified_solver_ran_it(gate_run, vulkan):
    assert gate_run["solver"] == "UnifiedClothSolver"
    # the hem catches on a strap's riveted end when the torso stops at 1.9 s; it must not go through
    assert gate_run["crossings"] == 0


def test_check_count(gate_run):
    assert len(gate_run["checks"]) == CHECKS


@pytest.mark.parametrize("idx", range(CHECKS))
def test_cloth_gate_check(gate_run, idx):
    name, passed, detail = gate_run["checks"][idx]
    assert passed, f"{name}: {detail}"


def test_cloth_and_rigid_two_way():
    """A sheet dropped on a rigid crate through the coupler rests on it, and the crate stays put."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import Garment, Panel, RigidBox, Scene, Settings

    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(RigidBox("crate", (0, 0, 0.2), (0.2, 0.2, 0.2), density=300.0))
    s.garments.append(Garment("sheet", [Panel("p", [(-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)],
                                              position=(0, 0, 0.45), material="denim")], resolution=0.05, sew_time=0.0))  # fmt: skip
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    sim = Simulation(s, cloth_substeps=24, substeps=48)
    sim.step(24)
    cloth = sim.solvers["cloth"]
    assert cloth.positions("sheet")[:, 2].min() > 0.4 - 0.005
    assert sim.stats()["rigid"]["bodies"]["crate"]["position"][2] == pytest.approx(0.2, abs=0.01)


def main() -> None:
    import asyncio

    from orrunfx.cloth.gate import check, run_gate
    from orrunfx.solid.checks import crossings

    engine, stats, track, _ = asyncio.run(run_gate(seconds=3.5, device="cpu", resolution=0.04))
    cloth = engine.sim.solvers["cloth"]
    tri = cloth.core.m.tri if hasattr(cloth, "core") else None  # (the Warp solver, where there is no Vulkan device)
    print(json.dumps({"solver": type(cloth).__name__, "crossings": None if tri is None else int(crossings(cloth.positions(), tri)),
                      "checks": [(str(n), bool(ok), str(d)) for n, ok, d in check(engine, stats, track)]}))


if __name__ == "__main__":
    main()
