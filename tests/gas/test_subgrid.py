# SPDX-License-Identifier: GPL-3.0-or-later
"""Subgrid turbulence, heat-release sources and inflow turbulence on the simkit gas engine (gas/vk.py, gas.slang):
the heat poured in is the asked-for kW, Deardorff's eddy viscosity keeps every scalar's total and vanishes in a
uniform flow, and inflow turbulence stirs the air round a source."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.gas.settings import BOX, SPHERE, Channel, GasSettings, Source

vk = pytest.importorskip("orrunfx.gas.vk")


@pytest.fixture(autouse=True)
def _device_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _solver(**kw):
    st = GasSettings(lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 0.8), dx=0.04, scalar_advection="conservative",
                     vorticity=0.0, **kw)
    return vk.VkGasSolver(st, [Channel("density"), Channel("temperature", threshold=0.05)])


@pytest.mark.parametrize("shape,size,rot,z", [(SPHERE, (0.07,) * 3, (0, 0, 0, 1), 0.3),
                                              (BOX, (0.1, 0.05, 0.03), (0, 0, 0.3826834, 0.9238795), 0.3),
                                              (SPHERE, (0.07,) * 3, (0, 0, 0, 1), 0.0)])  # half below the floor
def test_heat_release_pours_in_the_asked_for_power(shape, size, rot, z):
    """One step from still air: rho_a cp sum(dT) dV = Q dt (the source's voxel coverage inside the domain, not its
    exact volume)."""
    s = _solver()
    try:
        s.sources = [Source(shape=shape, transform=(0.013, -0.02, z, *rot), size=size, values={},
                            heat_release=5.0)]
        dt = 1 / 240
        s.step(dt)
        heat = vk.air_density(s.s.ambient) * vk.CP_AIR * s.total("temperature") / 1000.0
        assert heat == pytest.approx(5.0 * dt, rel=0.01)
    finally:
        s.close()


def _blob(s, seed=0):
    g = s.grid
    g.set_tiles(np.ones(g.tiles_shape, bool))
    rng = np.random.default_rng(seed)
    x = (np.indices(g.shape).transpose(1, 2, 3, 0) + 0.5) * g.dx
    blob = np.exp(-((x - [0.4, 0.4, 0.3]) ** 2).sum(-1) / 0.01).astype(np.float32)
    g.set_dense("temperature", 300 * blob)
    g.set_dense("density", blob)
    for name in ("u", "v", "w"):
        g.set_dense(name, rng.normal(0.0, 0.5, g.shape).astype(np.float32))


def test_subgrid_mixing_keeps_every_total_and_smooths():
    s = _solver(subgrid="deardorff")
    try:
        _blob(s)
        before = {n: s.total(n) for n in ("temperature", "density", "u", "v", "w")}
        peak = s.grid.dense("temperature").max()
        pl = s.r.plan()
        s._subgrid(pl, 1 / 48)
        pl.run()
        for n, v in before.items():
            assert s.total(n) == pytest.approx(v, rel=1e-4, abs=1e-6), n
        nu = s.grid.values("nu_t")
        assert nu.max() > 0.0 and nu.max() <= 0.95 * s.grid.dx ** 2 / (6 * (1 / 48) * 2) * 1.0001
        assert s.grid.dense("temperature").max() < peak  # the peak spreads out
        assert s.grid.dense("temperature").min() >= 0.0  # explicit but bounded: never negative
    finally:
        s.close()


def test_subgrid_viscosity_vanishes_in_a_uniform_flow():
    s = _solver(subgrid="deardorff")
    try:
        g = s.grid
        g.set_tiles(np.ones(g.tiles_shape, bool))
        full = tuple(8 * t for t in g.tiles_shape)  # the tiles reach past the nominal size: no box cuts them
        for name, val in (("u", 1.5), ("v", -0.5), ("w", 2.0)):
            g.set_dense(name, np.full(full, val, np.float32))
        pl = s.r.plan()
        s._subgrid(pl, 1 / 48)
        pl.run()
        # (cells next to the tiles' edge see the still air outside them in the test filter)
        assert np.abs(g.dense("nu_t")[1:-1, 1:-1, 1:-1]).max() < 1e-6
    finally:
        s.close()


def test_inflow_turbulence_stirs_the_air_round_the_source():
    s = _solver()
    try:
        s.sources = [Source(shape=SPHERE, transform=(0, 0, 0.2, 0, 0, 0, 1), size=(0.08,) * 3, values={},
                            heat_release=5.0, inflow_turbulence=0.2, seed=3)]
        s.step(1 / 48)
        u, v = s.grid.dense("u"), s.grid.dense("v")
        amp = 0.2 * vk.inflow_speed(s.sources[0], s.s)
        assert np.abs(u).max() > 0.05 * amp and np.abs(v).max() > 0.05 * amp
        assert np.abs(u).max() < 3.0 * amp  # curl noise of unit-ish size, scaled, then projected
    finally:
        s.close()


def test_warp_engine_refuses_the_simkit_only_features():
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import GasDomain, GasSource, Scene

    sc = Scene()
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 0.8), engine="warp", subgrid="deardorff"))
    sc.add(GasSource("heater", heat_release=5.0))
    with pytest.raises(ValueError, match="simkit"):
        Simulation(sc)


def test_a_source_too_small_to_cover_a_voxel_pours_nothing():
    """A 2 mm sphere at the corner of 8 voxels (4 cm): no voxel's coverage is above 0."""
    s = _solver()
    try:
        s.sources = [Source(shape=SPHERE, transform=(0.0, 0.0, 0.28, 0, 0, 0, 1), size=(0.002,) * 3, values={},
                            heat_release=5.0)]
        s.step(1 / 240)  # no division by a zero volume
        assert s.total("temperature") == 0.0
    finally:
        s.close()
