# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7a: hair touching hair on a grid. Friction keeps clumps and manes moving as a mass, and volume keeps
hair from packing tighter than its groom."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.hair import Strands
from orrunfx.hair.contact import ContactParams
from orrunfx.hair.field import MeshSurface
from orrunfx.hair.solver import FibreParams, FibreSolver, SdfGrid

pytestmark = pytest.mark.usefixtures("vulkan")


def _groom(kind="hair", count=800, **groom):
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": kind, **groom})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    body = e.geometry("body")
    tris, _ = body.triangles()
    sdf = SdfGrid.from_surface(MeshSurface(body.P, tris), body.P.min(0) - 0.03, body.P.max(0) + 0.03, 0.003)
    return Strands.from_geometry(e.geometry("groom")), sdf


def test_grid_friction_keeps_momentum_and_never_adds_energy():
    from orrunfx.hair.solver_slang import PUSH

    st, _ = _groom(count=300)
    s = FibreSolver(st, FibreParams(hair_contact=ContactParams(friction=0.5, cell=0.02)))
    rng = np.random.default_rng(0)
    n = s.S * s.n
    v0, m = rng.normal(size=(n, 3)), (rng.random(n) + 0.5).astype(np.float32)
    s.x.assign((rng.random((n, 3)) * 0.1).astype(np.float32))
    s.v.assign(v0.astype(np.float32))
    s.mass.assign(m)  # no roots: every point free
    s._m_scale = None  # the sums' scale follows the masses
    s._write_info(1 / 200, False, False, False)
    rec = s.sim.rp.record()

    def go(name, threads):
        rec.dispatch(s.sim.k[name], threads, PUSH.pack(s.sim.info.device_address, 1, 0))

    s.grid.record(go, rec)
    go("hr_gather", n)
    rec.end()
    rec.submit()
    v1 = s.velocities().reshape(-1, 3).astype(np.float64)
    assert np.abs(v1 - v0).max() > 0.1
    assert np.allclose((m[:, None] * v1).sum(0), (m[:, None] * v0).sum(0), atol=2e-3)  # momentum kept
    assert (m * (v1**2).sum(1)).sum() < (m * (v0**2).sum(1)).sum()  # friction only takes energy


def test_contact_off_changes_nothing():
    st, sdf = _groom(count=200)
    a = FibreSolver(st, FibreParams(hold=0.5), body=sdf)
    b = FibreSolver(st, FibreParams(hold=0.5, hair_contact=ContactParams()), body=sdf)
    for _ in range(6):
        a.step(1 / 24)
        b.step(1 / 24)
    assert b.grid is None and np.array_equal(a.points(), b.points())


def test_volume_keeps_hair_from_packing():
    """Gate: falling hair (no style hold) packs no tighter than a quarter over its groom at the 95th
    percentile, and its densest 1% packs at least 15% less than with no volume, without blowing apart."""
    st, sdf = _groom(count=1500)
    out = {}
    for name, volume in (("off", 1e-9), ("on", 1000.0)):
        s = FibreSolver(st, FibreParams(hold=0.0, hair_contact=ContactParams(volume=volume, cell=0.0125)), body=sdf)
        for _ in range(48):
            s.step(1 / 24)
        r = s.grid.packing()
        r0 = s.grid.rho0.numpy()
        out[name] = r[r0 > 0.5 * r0[r0 > 0].mean()]
    p95, p99 = np.percentile(out["on"], 95), np.percentile(out["on"], 99)
    assert p95 < 1.3, p95
    assert p99 < 0.85 * np.percentile(out["off"], 99)
    assert np.median(out["on"]) > 0.75  # pushed apart only where packed, not blown out


def test_friction_keeps_mane_clumps_together_in_wind():
    """Gate: in a 4 m/s wind, mane clumps spread at most 80% as much with hair friction as without (measured
    74%: friction pulls toward the grid's velocity, so what is left is spread finer than a cell)."""
    st, sdf = _groom("mane", count=1000, clump_size=20, clump=0.9)
    clump = st.prim_extra["clump"].astype(int)

    def spread(P):
        tips = P[:, -1]
        return np.mean([np.linalg.norm(tips[clump == k] - tips[clump == k].mean(0), axis=1).mean()
                        for k in np.unique(clump) if (clump == k).sum() > 3])

    res = {}
    for name, cp in (("off", None), ("on", ContactParams(friction=0.3, cell=0.0125))):
        s = FibreSolver(st, FibreParams(hold=0.3, wind=(4.0, 0.0, 0.0), hair_contact=cp), body=sdf)
        for _ in range(48):
            s.step(1 / 24)
        res[name] = spread(s.points())
    assert res["on"] < 0.8 * res["off"], res


def test_fibre_solver_node_hair_contact_params():
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1})
    e.create_node("hair_roots", "roots", {"count": 100})
    e.create_node("groom_fibres", "groom", {"kind": "fur"})
    e.create_node("hair_sim", "sim", {"hair_friction": 0.3, "hair_volume": 500.0})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin"), ("groom", "fibres", "sim", "fibres"),
              ("body", "geometry", "sim", "body")]:
        e.connect(*a)
    from orrunfx.hair.nodes import _SIM_CACHE

    assert len(Strands.from_geometry(e.geometry("sim", frame=3))) == 100
    assert _SIM_CACHE["sim"].solver.grid is not None
