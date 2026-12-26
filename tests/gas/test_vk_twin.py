# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas engine (gas/vk.py, Slang on Vulkan) against the Warp solver of the microsolver nodes
(gas/solver.py): same settings and sources, step for step. Float order differs (fixed-tree reductions vs Warp's), so fields agree to float rounding
and the pressure solve takes the same number of iterations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orrunfx.gas.combustion import flame_decay
from orrunfx.gas.settings import BOX, SPHERE, Channel, GasSettings, Source
from orrunfx.gas.solver import GasSolver
from orrunfx.gas.tiles import HI_Z, LO_Z

ALL = 63

vk = pytest.importorskip("orrunfx.gas.vk")
pytestmark = pytest.mark.usefixtures("vulkan")


def _pair(st: GasSettings, channels, sources):
    a = GasSolver(st, [Channel(**vars(c)) for c in channels], device="cpu")
    b = vk.VkGasSolver(st, [Channel(**vars(c)) for c in channels])
    for s in (a, b):
        s.sources = [Source(**vars(x)) for x in sources]
    return a, b


def _compare(a, b, steps: int, names, dt=1 / 48, tol=2e-5):
    try:
        for _ in range(steps):
            ia, ib = a.step(dt), b.step(dt)
            assert ia["active_tiles"] == ib["active_tiles"]
            assert abs(ia["pressure_iterations"] - ib["pressure_iterations"]) <= 1
        for name in names:
            da, db = a.grid.dense(name), b.grid.dense(name)
            scale = max(float(np.abs(da).max()), 1e-6)
            assert np.abs(da - db).max() <= tol * scale + 1e-6, name
    finally:
        b.close()


SMOKE = Source(shape=SPHERE, transform=(0, 0, 0.15, 0, 0, 0, 1), size=(0.12,) * 3,
               values={"density": 1.0, "temperature": 300.0}, noise=0.5, seed=3)


@pytest.mark.parametrize("advection", ["conservative", "maccormack"])
def test_smoke_column_matches_warp(advection):
    st = GasSettings(lo=(-0.5, -0.5, 0), hi=(0.5, 0.5, 1.5), dx=0.04, scalar_advection=advection)
    a, b = _pair(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)], [SMOKE])
    _compare(a, b, 10, ("density", "temperature", "u", "v", "w"))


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
    # A graphics card rounds differently, and a fire grows that: Warp on a 4080 differs from Warp on the processor by up
    # to 1.8e-4 over these steps, and the Vulkan solver on that card by the same amounts, field by field
    from orrunfx.core.vulkan_backend import is_cpu_adapter
    from orrunfx.simkit.device import sim_device

    tol = 2e-5 if is_cpu_adapter(sim_device().info.adapter_name, 0) else 3e-4
    try:
        with np.load(Path(__file__).parents[1] / "data" / "gas" / "fire_answers.npz") as want:
            for tiles, iterations in want["steps"]:
                got = s.step(1 / 48)
                assert got["active_tiles"] == tiles and abs(got["pressure_iterations"] - iterations) <= 1
            for name in ("density", "temperature", "fuel", "flame", "w"):
                assert np.abs(want[name] - s.grid.dense(name)).max() <= tol * np.abs(want[name]).max() + 1e-6, name
    finally:
        s.close()


@pytest.mark.parametrize(("closed", "wind"), [(ALL & ~HI_Z, (0.0, 0.0, 0.0)), (LO_Z, (0.4, 0.0, 0.0))],
                         ids=["closed_walls", "wind"])
def test_walls_and_wind_match_warp(closed, wind):
    # A box closed on every side with wind blowing into the walls has no solution (the Warp twin's pressure solve
    # stalls too), so walls and wind are two cases: closed except the top, then floor only with a cross wind.
    st = GasSettings(lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.6), dx=0.03, closed=closed, scalar_advection="conservative",
                     wind=wind)
    a, b = _pair(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)], [SMOKE])
    _compare(a, b, 6, ("density", "u", "w"))
