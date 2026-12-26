# SPDX-License-Identifier: GPL-3.0-or-later
"""Flux-form (conservative) scalar advection, gas_domain / pyro_preset version 2: smoke keeps its mass, leaves
only through open sides, stays non-negative and bounded."""

from __future__ import annotations


import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.gas.settings import GasSettings
from orrunfx.gas.tiles import HI_Y, LO_Y, LO_Z
from orrunfx.scene.scene import Scene


def _solver(runner, closed, wind=(0.0, 0.0, 0.0), dx=0.05):
    from orrunfx.gas.vk import VkGasSolver

    s = VkGasSolver(GasSettings(lo=(0, 0, 0), hi=(0.8, 0.8, 0.8), dx=dx, vorticity=0.0, closed=closed, wind=wind,
                              scalar_advection="conservative"), runner=runner)
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
    x = (np.indices(s.grid.shape).transpose(1, 2, 3, 0) + 0.5) * dx
    blob = np.exp(-((x - [0.4, 0.4, 0.2]) ** 2).sum(-1) / 0.01).astype(np.float32)
    s.grid.set_dense("density", blob)
    s.grid.set_dense("temperature", 300 * blob)
    return s, float(blob.sum()), float(blob.max())


def test_smoke_leaves_only_through_open_sides_and_never_goes_negative(gas_runner):
    """Floor and side walls closed, open top and open x ends, a side wind: mass only ever falls (it leaves through
    the top or the downwind end), never grows, and values stay in [0, start peak]."""
    s, m0, peak = _solver(gas_runner, LO_Y | HI_Y | LO_Z, wind=(0.5, 0.0, 0.0))
    last = m0
    for _ in range(96):
        s.step(1 / 48)
        d = s.grid.dense("density")
        m = float(d.sum())
        assert m <= last * (1 + 1e-6), "smoke mass grew with no source"
        assert d.min() >= 0.0 and d.max() <= peak * 1.001, "the advection made new extremes"
        last = m
    assert last < m0 * 0.999, "no smoke left through the open top"


def test_fast_wind_is_substepped_and_carries_the_smoke(gas_runner):
    s, m0, _ = _solver(gas_runner, LO_Z, wind=(6.0, 0.0, 0.0))
    s.step(1 / 24)  # 6 m/s * 1/24 s = 5 voxels: must substep
    assert s.last_flux_substeps >= 5
    d = s.grid.dense("density")
    assert np.isfinite(d).all() and d.min() >= 0.0
    cx = float((d * np.indices(d.shape)[0]).sum() / d.sum()) * 0.05
    assert cx == pytest.approx(0.4 + 0.25, abs=0.03), "the wind did not carry the smoke 25 cm"


def _cook(kind: str, params: dict) -> Scene:
    g = G.Graph()
    g.add_node(kind, "fx", params)
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    g.connect("fx", "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    sc = Scene()
    g.cook().apply(sc)
    return sc


def test_a_new_domain_solves_its_air_in_full_and_the_ready_made_fires_take_the_fast_air():
    """On the fast air a fan 12 cm in radius on 5 cm voxels moved hair half as far (tests/hair/test_hair_air.py)."""
    assert [d.air for d in _cook("gas_domain", {}).gas_domains] == ["full"]
    for fire in ("campfire", "torch", "candle", "wreckage_fire"):
        assert [d.air for d in _cook("pyro_preset", {"preset": fire}).gas_domains] == ["fast"], fire


def test_nodes_are_conservative():
    for kind, params in (("gas_domain", {"lo": (0, 0, 0), "hi": (0.8, 0.8, 0.8)}),
                         ("pyro_preset", {"preset": "torch", "scale": 0.5})):
        assert [d.advection for d in _cook(kind, params).gas_domains] == ["conservative"], kind
