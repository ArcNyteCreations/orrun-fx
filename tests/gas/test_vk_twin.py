# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas engine (gas/vk.py, Slang on Vulkan) against the answers of the Warp solver it replaced, saved before that solver
was removed (tests/data/gas): same settings and sources, step for step. Float order differs, so fields agree to float
rounding and the pressure solve takes the same number of iterations. Don't write the files again from the engine they check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orrunfx.gas import shape as S
from orrunfx.gas.combustion import flame_decay
from orrunfx.gas.settings import BOX, CAPSULES, GRID, SPHERE, Channel, GasSettings, Source
from orrunfx.gas.tiles import HI_Z, LO_Z
from orrunfx.scene.scene import GasSource, Scene

ALL = 63
DATA = Path(__file__).parents[1] / "data" / "gas"

vk = pytest.importorskip("orrunfx.gas.vk")
pytestmark = pytest.mark.usefixtures("vulkan")


def _tolerance(cpu: float) -> float:
    """A graphics card rounds differently, and smoke grows that: Warp on a 4080 differed from Warp on the processor by up
    to 1.8e-4 of the peak in a fire of a few steps, and the Vulkan solver on that card by the same amounts."""
    from orrunfx.core.vulkan_backend import is_cpu_adapter
    from orrunfx.simkit.device import sim_device

    return cpu if is_cpu_adapter(sim_device().info.adapter_name, 0) else max(cpu, 3e-4)


def _check(s, name: str, tol: float = 2e-5) -> None:
    """Step ``s`` as the Warp solver was stepped for the answers called ``name`` and hold it to them."""
    tol = _tolerance(tol)
    try:
        with np.load(DATA / "twin_answers.npz") as want:
            for tiles, iterations in want[f"{name}|steps"]:
                got = s.step(1 / 48)
                assert got["active_tiles"] == tiles and abs(got["pressure_iterations"] - iterations) <= 1
            for key in [k for k in want.files if k.startswith(name + "|") and not k.endswith("|steps")]:
                a = want[key]
                assert np.abs(a).max() > 0.01, key
                assert np.abs(a - s.grid.dense(key.split("|")[1])).max() <= tol * np.abs(a).max() + 1e-6, key
    finally:
        s.close()


def _smoke(st: GasSettings, sources, runner):
    s = vk.VkGasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)], runner=runner)
    s.sources = sources
    return s


SMOKE = Source(shape=SPHERE, transform=(0, 0, 0.15, 0, 0, 0, 1), size=(0.12,) * 3,
               values={"density": 1.0, "temperature": 300.0}, noise=0.5, seed=3)


@pytest.mark.parametrize("advection", ["conservative", "maccormack"])
def test_smoke_column_matches_warp(advection, gas_runner):
    st = GasSettings(lo=(-0.5, -0.5, 0), hi=(0.5, 0.5, 1.5), dx=0.04, scalar_advection=advection)
    _check(_smoke(st, [SMOKE], gas_runner), f"column {advection}")


def test_fire_with_turbulence_and_a_box_source_matches_warp():
    """Against the answers of the Warp engine's fire, saved before that engine was removed (tests/data/gas)."""
    st = GasSettings(lo=(-0.4, -0.4, 0), hi=(0.4, 0.4, 1.2), dx=0.04, scalar_advection="conservative", vorticity=0.5)
    # off the middle of the grid and at an odd angle: in a fire that mirrors itself exactly, the vorticity force divides
    # by a gradient that is zero but for rounding, so rounding picks its direction. A 1e-6 change to the Warp solver's
    # own air made it differ from itself by 3.5e-3 there, and by less than 1e-5 here
    s = vk.VkGasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5), Channel("fuel"),
                            Channel("flame", decay=flame_decay(0.12))])
    s.sources = [Source(shape=BOX, transform=(0.013, 0.007, 0.1, 0, 0, 0.31, 0.9507366), size=(0.1, 0.06, 0.05),
                        values={"fuel": 1.0, "temperature": 700.0}, velocity=(0.0, 0.0, 0.5), seed=9)]
    s.reactions.append(vk.VkCombustion())
    s.forces.append(vk.VkTurbulence(strength=4.0, size=0.2, seed=5))
    tol = _tolerance(2e-5)
    try:
        with np.load(DATA / "fire_answers.npz") as want:
            for tiles, iterations in want["steps"]:
                got = s.step(1 / 48)
                assert got["active_tiles"] == tiles and abs(got["pressure_iterations"] - iterations) <= 1
            for name in ("density", "temperature", "fuel", "flame", "w"):
                assert np.abs(want[name] - s.grid.dense(name)).max() <= tol * np.abs(want[name]).max() + 1e-6, name
    finally:
        s.close()


@pytest.mark.parametrize(("name", "closed", "wind"), [("closed_walls", ALL & ~HI_Z, (0.0, 0.0, 0.0)), ("wind", LO_Z, (0.4, 0.0, 0.0))])
def test_walls_and_wind_match_warp(name, closed, wind, gas_runner):
    # A box closed on every side with wind blowing into the walls has no solution (the old solver's pressure solve
    # stalls too), so walls and wind are two cases: closed except the top, then floor only with a cross wind.
    st = GasSettings(lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.6), dx=0.03, closed=closed, scalar_advection="conservative",
                     wind=wind)
    _check(_smoke(st, [SMOKE], gas_runner), name)


def test_shapes_match_warp(gas_runner):
    """Smoke out of a sampled cylinder and out of two capsules."""
    cylinder = GasSource("s", shape="cylinder", size=(0.2, 0.2, 0.1), skin=0.05)
    paths = S.capsules(np.array([[-0.3, 0, 0.5], [0.2, 0.2, 0.9]]), np.array([[-0.1, 0.1, 0.7], [0.4, 0.2, 0.8]]), np.array([0.05, 0.08]))
    src = [Source(shape=GRID, field=S.of_source(Scene(), cylinder), size=S.extent(cylinder), noise=0.4, seed=2,
                  transform=(0.02, 0.0, 0.3, 0.0, np.sin(0.4), 0.0, np.cos(0.4)), values={"density": 1.0, "temperature": 80.0},
                  speed=1.5, spread=30.0),
           Source(shape=CAPSULES, field=paths, values={"density": 0.7})]
    st = GasSettings(lo=(-0.6, -0.6, 0), hi=(0.6, 0.6, 1.2), dx=0.04, scalar_advection="conservative", buoyancy=0.0, vorticity=0.0)
    _check(_smoke(st, src, gas_runner), "shapes", tol=1e-4)
