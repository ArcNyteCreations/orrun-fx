# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservation and drift gates over long runs, one per solver (backlog B33).

The short sanity tests (test_physics_sanity.py) check a few dozen frames. Drift is what ruins a long bake
unnoticed, so these run each solver for hundreds of frames and bound what must be conserved: energy never
grows without a source, mass stays, a body at rest stays at rest, cloth doesn't creep or stretch.

Bounds come from measured runs (2026-12-13, CPU) with a margin; a tighter solver may tighten them.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from orrunfx.core.commands import Engine
from orrunfx.gas.settings import GasSettings
from orrunfx.gas.tiles import HI_X, HI_Y, HI_Z, LO_X, LO_Y, LO_Z
from orrunfx.scene.scene import Attachment, FluidBlock, Scene, Settings, Strap, Tank
from orrunfx.solvers.cloth_vbd import ClothSolver
from orrunfx.solvers.sph_fluid import SPHFluidSolver

wp.config.quiet = True
G = 9.81


@pytest.mark.usefixtures("vulkan")
def test_rigid_energy_and_rest_hold_over_480_frames():
    """A bouncing box never gains energy; a box resting on the floor doesn't creep (20 s)."""
    e = Engine()
    e.set_settings(device="cpu")
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "b", position=[0.5, 0.5, 0.8], half_extents=[0.1, 0.1, 0.1], velocity=[0.5, 0.2, 0])
    e.create_object("rigid_box", "rest", position=[0.2, 0.2, 0.1], half_extents=[0.1, 0.1, 0.1])
    m = 1000 * 0.2**3
    e0 = m * G * 0.8 + 0.5 * m * (0.5**2 + 0.2**2)
    rest0 = None
    for f in range(480):
        e.step(1)
        r = e.sim.solvers["rigid"]
        q, qd = r.state_0.body_q.numpy(), r.state_0.body_qd.numpy()
        energy = m * G * q[0, 2] + 0.5 * m * float((qd[0, :3] ** 2).sum())
        assert energy <= e0 * 1.005, f"frame {f}: energy grew to {energy:.3f} J from {e0:.3f} J"
        rest0 = q[1, :3].copy() if rest0 is None else rest0
        assert np.abs(q[1, :3] - rest0).max() < 1e-3, f"frame {f}: the resting box crept to {q[1, :3]}"
    assert np.isfinite(q).all()


def test_sph_dam_break_keeps_mass_and_never_gains_energy():
    """A flowing dam break, not a still pool: 4 s of splashing, then the settled pool has the block's volume."""
    s = Scene(settings=Settings(device="cpu"), tank=Tank((0, 0, 0), (1.0, 0.3, 0.6)))
    s.fluids.append(FluidBlock("water", (0, 0, 0), (0.3, 0.3, 0.4), spacing=0.04))
    f = SPHFluidSolver(substeps=1)
    f.build(s, "cpu")
    n0 = f.n

    def energy():
        x, v = f.positions(), f.v.numpy()
        return f.mass * (0.5 * float((v**2).sum()) + G * float(x[:, 2].sum()))

    e0, t, k = energy(), 0.0, 0
    while t < 4.0:
        dt = f.max_dt
        f.step(dt)
        t, k = t + dt, k + 1
        if k % 50 == 0:
            assert energy() <= e0 * 1.01, f"t={t:.2f} s: energy grew by {energy() / e0 - 1:.1%}"
    x, v, rho = f.positions(), f.v.numpy(), f.rho.numpy()
    assert f.n == n0 and np.isfinite(x).all(), "particles were lost or blew up"
    assert np.linalg.norm(v, axis=1).max() < 1.0, "the pool never settled"
    # each particle stands for one spacing^3 cell of the block; spread over the 1.0 x 0.3 m floor that is the
    # pool's depth (about 0.105 m), and a uniform pool's mean particle height is half of it (measured: 2% under)
    depth = n0 * 0.04**3 / (1.0 * 0.3)
    assert float(x[:, 2].mean()) == pytest.approx(depth / 2, rel=0.08), "the settled pool lost or gained volume"
    assert float(rho.mean()) / f.rho0 == pytest.approx(1.0, abs=0.06), "density drifted from rest density"


_ALL = LO_X | HI_X | LO_Y | HI_Y | LO_Z | HI_Z


def _gas_box(runner, dx, buoyancy, advection="maccormack"):
    from orrunfx.gas.vk import VkGasSolver

    s = VkGasSolver(GasSettings(lo=(0, 0, 0), hi=(0.8, 0.8, 0.8), dx=dx, vorticity=0.0, closed=_ALL,
                                buoyancy=buoyancy, scalar_advection=advection), runner=runner)
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))
    x = (np.indices(s.grid.shape).transpose(1, 2, 3, 0) + 0.5) * dx
    blob = np.exp(-((x - [0.4, 0.4, 0.2]) ** 2).sum(-1) / 0.01).astype(np.float32)
    s.grid.set_dense("density", blob)
    s.grid.set_dense("temperature", 300 * blob)
    return s, float(blob.sum())


@pytest.mark.parametrize("advection", ["maccormack", "conservative"])
def test_gas_mass_is_exact_in_a_still_closed_box(advection, gas_runner):
    """No forces, no sources, no decay: 240 full steps (advect, walls, projection) keep the smoke's mass."""
    s, m0 = _gas_box(gas_runner, 0.05, buoyancy=0.0, advection=advection)
    for _ in range(240):
        s.step(1 / 48)
    assert s.grid.dense("density").sum() / m0 == pytest.approx(1.0, abs=2e-3)


def test_gas_mass_drift_stays_bounded_while_hot_smoke_rises(gas_runner):
    """Hot smoke rising in a closed box, 120 steps. MacCormack with its limiter is not conservative: at 5 cm
    voxels the total dips to about 64% while the plume hits the lid and recovers to ~77% (at 2.5 cm, 89%
    and ~98%; it converges with resolution). The bound catches a regression; a conservative advection or a
    mass correction would tighten it."""
    s, m0 = _gas_box(gas_runner, 0.05, buoyancy=1.0)
    ratios = []
    for _ in range(120):
        s.step(1 / 48)
        ratios.append(float(s.grid.dense("density").sum()) / m0)
    assert min(ratios) > 0.55, f"smoke mass fell to {min(ratios):.0%} of the start"
    assert max(ratios) < 1.02, f"smoke mass grew to {max(ratios):.0%} of the start"


def test_gas_mass_is_kept_while_hot_smoke_rises_with_conservative_advection(gas_runner):
    """The same rising plume with flux-form advection (gas_domain version 2): what leaves one voxel enters the
    next and the box is closed, so the total only moves by float rounding (measured: under 1e-6 at 5 cm and
    2.5 cm, 2026-12-13), while the plume still rises as far as with MacCormack."""
    s, m0 = _gas_box(gas_runner, 0.05, buoyancy=1.0, advection="conservative")
    ratios = []
    for _ in range(120):
        s.step(1 / 48)
        ratios.append(float(s.grid.dense("density").sum()) / m0)
    assert min(ratios) > 1 - 1e-4 and max(ratios) < 1 + 1e-4, f"smoke mass drifted to {min(ratios):.5f}-{max(ratios):.5f}"
    d = s.grid.dense("density")
    rise = float((d * np.indices(d.shape)[2]).sum() / d.sum()) * 0.05
    assert rise > 0.55, f"the plume's centre only reached {rise:.2f} m (it starts at 0.2 m, the lid is at 0.8 m)"


@pytest.mark.slow
def test_cloth_hanging_strap_loses_energy_and_does_not_creep():
    """A strap pinned at one end swings down and settles (4 s): mechanical energy never exceeds the start, the
    settled strap neither stretches nor keeps moving."""
    sub = 24
    s = Scene(settings=Settings(device="cpu"))
    s.straps.append(Strap("strap", (0, 0, 1.0), (0, 0.2, 1.0), width=0.025, material="cotton", resolution=0.0125))
    s.attachments.append(Attachment("strap", "start", "world", length=0.0))
    c = ClothSolver(substeps=sub)
    c.build(s, "cpu")
    m = c.model.particle_mass.numpy()
    tri = c.model.tri_indices.numpy()
    x0 = c.state_0.particle_q.numpy().copy()
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), 1), axis=0)
    rest = np.linalg.norm(x0[edges[:, 0]] - x0[edges[:, 1]], axis=1)
    scale = float(m.sum()) * G * 0.2  # m g L: the most energy the swing can release

    def state():
        x, v = c.state_0.particle_q.numpy(), c.state_0.particle_qd.numpy()
        ke = float((0.5 * m * (v**2).sum(1)).sum())
        return x, ke, (ke + float((m * G * (x[:, 2] - x0[:, 2])).sum())) / scale

    settled = []
    for frame in range(1, 4 * 24 + 1):
        for _ in range(sub):
            c.step(1 / 24 / sub)
        x, ke, energy = state()
        assert energy < 0.01, f"frame {frame}: the strap gained {energy:.1%} of m g L"
        if frame > 2 * 24:
            settled.append(x.copy())
    assert np.isfinite(x).all()
    assert ke / scale < 1e-4, "the strap never came to rest"
    strain = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) / rest - 1
    assert strain.max() < 0.02, f"the hanging strap stretched {strain.max():.1%}"
    assert np.abs(settled[-1] - settled[0]).max() < 1e-3, "the settled strap keeps creeping"
