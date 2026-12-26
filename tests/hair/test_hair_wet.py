# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7d: wet hair. Fibres in a liquid soak, float and are carried; out of it they hang heavy, clump where
water bridges wet neighbours, and let go as they dry."""

import numpy as np
import pytest
import warp as wp
from scipy.spatial import cKDTree

from orrunfx.coupling.liquid import LiquidField
from orrunfx.hair import Strands
from orrunfx.hair.solver import FibreParams, FibreSolver

pytestmark = pytest.mark.usefixtures("vulkan")


def _patch(g=6, n=16, length=0.15, spacing=0.006) -> Strands:
    """A g x g patch of hanging fibres ``spacing`` apart."""
    S = g * g
    P = np.zeros((S, n, 3))
    xs, ys = np.meshgrid(np.arange(g) * spacing, np.arange(g) * spacing)
    P[:, :, 0] = xs.ravel()[:, None]
    P[:, :, 1] = ys.ravel()[:, None]
    P[:, :, 2] = -np.linspace(0.0, length, n)
    N = np.zeros_like(P)
    N[..., 0] = 1.0
    return Strands(P.reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(S * n, 4e-5, np.float32),
                   N.reshape(-1, 3).astype(np.float32), np.array(["hair"] * S), np.full((S, 3), -1, np.int32),
                   np.zeros((S, 3), np.float32), np.arange(S, dtype=np.int64))


def _pool(z_top: float, sp: float = 0.01):
    """Still water filling z < z_top as a particle lattice whose SPH density is the water's own."""
    g = np.arange(-0.1, 0.14, sp)
    X, Y, Z = np.meshgrid(g, g, np.arange(-0.3, z_top, sp))
    x = wp.array(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32), dtype=wp.vec3, device="cpu")
    h = 2 * sp
    grid = wp.HashGrid(64, 64, 64, device="cpu")
    grid.build(x, h)
    d = np.arange(-3, 4) * sp
    r2 = (np.stack(np.meshgrid(d, d, d), -1).reshape(-1, 3) ** 2).sum(1)
    s = (315 / (64 * np.pi * h**9) * np.clip(h * h - r2, 0, None) ** 3).sum()
    return LiquidField(grid.id, x, wp.zeros_like(x), h, 1000.0 / s, 1000.0), grid


def _tightness(s: FibreSolver) -> float:
    """Mean distance from each fibre's tip end to its three nearest neighbours' (smaller = clumped)."""
    T = s.points()[:, -4:].mean(1)
    return float(cKDTree(T).query(T, k=4)[0][:, 1:].mean())


def test_wet_hair_clumps_out_of_the_water_and_lets_go_as_it_dries():
    """Gate: dipped tips come out clumped at least 3x tighter than dry, and the clumps open again once dry."""
    s = FibreSolver(_patch(), FibreParams(hold=0.3))
    s.dry_time = 3.0
    for _ in range(12):
        s.step(1 / 24)
    dry = _tightness(s)
    liquid, _grid = _pool(-0.05)
    s.set_liquid_field(liquid)
    for _ in range(12):
        s.step(1 / 24)
    w = s.wet.wetness(s.S, s.n)
    assert w[:, -1].min() > 0.99 and w[:, :4].max() == 0.0  # tips soaked, roots above the water dry
    assert abs(_tightness(s) - dry) < 0.1 * dry  # under water there is no meniscus: no clumps
    s.set_liquid_field(None)
    m_wet = s.mass.numpy().reshape(s.S, s.n)
    for _ in range(24):
        s.step(1 / 24)
    assert _tightness(s) < dry / 3.0
    m0 = s.wet._m0.reshape(s.S, s.n)
    assert (m_wet[:, -1] > 1.3 * m0[:, -1]).all() and np.array_equal(m_wet[:, :4], m0[:, :4])  # tips carry water
    for _ in range(96):
        s.step(1 / 24)
    assert s.wet.dry() and abs(_tightness(s) - dry) < 0.05 * dry


def test_hair_floats_in_water():
    """Keratin (1300 kg/m3) in water weighs 23% of its weight in air, and water drag slows it: soft fibres held
    out sideways droop far less in the same time under water."""
    def lying():
        st = _patch(g=2)
        P = st.points.reshape(4, -1, 3)
        P[:, :, 0], P[:, :, 2] = -P[:, :, 2], 0.0  # along +x instead of down
        return st

    params = FibreParams(hold=0.0, youngs_scale=1e-2)
    air = FibreSolver(lying(), params)
    water = FibreSolver(lying(), params)
    liquid, _grid = _pool(0.05)  # all under water
    water.set_liquid_field(liquid)
    for _ in range(6):
        air.step(1 / 24)
        water.step(1 / 24)
    drop = lambda f: -f.points()[:, -1, 2].mean()
    assert drop(air) > 0.02 and drop(water) < 0.4 * drop(air)


@pytest.mark.slow
def test_hair_dipped_in_simulated_water_gets_wet():
    from orrunfx.core.commands import Engine
    from orrunfx.core.nodegraph import Graph

    e = Engine()
    e.set_tank([-0.3, -0.3, 0.0], [0.3, 0.3, 0.6])
    e.create_object("fluid_block", "water", lo=[-0.3, -0.3, 0.0], hi=[0.3, 0.3, 0.25], spacing=0.02)
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 0.45]})
    e.create_node("hair_roots", "roots", {"count": 100, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.25})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {"dry_time": 60.0})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("mane", "objects", Graph(e.scene.graph).solver_node("hair"), "objects")
    e.set_coupling("fluid", "hair", "field")
    e.step(12)
    st = e.get_scene_stats()["hair"]["objects"]["mane"]
    assert st["wet_points"] > 50 and st["max_wetness"] > 0.99
    s = e.sim.solvers["hair"].solvers["mane"]
    w = s.wet.wetness(s.S, s.n)
    low = s.points()[..., 2] < 0.2
    assert w[low].mean() > 0.9 and w[s.points()[..., 2] > 0.35].max() < 0.05
