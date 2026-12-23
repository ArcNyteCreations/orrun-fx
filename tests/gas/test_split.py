# SPDX-License-Identifier: GPL-3.0-or-later
"""Fine gas over coarser air (GasSettings.split): the fine grid keeps what the coarse one promises."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.gas.settings import Channel, GasSettings, Source


@pytest.fixture(autouse=True)
def _device():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _solver(detail=0.0, **kw):
    from orrunfx.gas.vk import VkGasSolver

    s = VkGasSolver(GasSettings(lo=(-0.8, -0.8, 0.0), hi=(0.8, 0.8, 1.6), dx=0.1, scalar_advection="conservative",
                                subgrid="deardorff", split=True, detail=detail, **kw),
                    [Channel("density", threshold=1e-6), Channel("temperature", threshold=0.5),
                     Channel("share", threshold=1e-3, intensive=True)])
    return s


def test_smoke_is_kept_and_shares_stay_shares():
    """Smoke let go in rising air keeps its mass; a share that is 1 inside a blob never passes 1, swirls or not."""
    s = _solver(detail=1.0)
    s.sources = [Source(transform=(0, 0, 0.4, 0, 0, 0, 1), size=(0.25,) * 3,
                        values={"density": 1.0, "temperature": 300.0, "share": 1.0})]
    s.step(1 / 48)
    s.sources = []
    m0 = s.total("density")
    for _ in range(12):
        s.step(1 / 48)
    assert s.cg.dx == pytest.approx(0.05) and s.cg.n_active > 0
    assert s.total("density") + s.lost["density"] == pytest.approx(m0, rel=2e-3)
    assert s.cg.values("share").max() < 1.02
    assert s.nonfinite() == 0
    s.close()


def test_coarse_copies_and_lift():
    """The air's copy of smoke is the mean of its 8 fine voxels; of heat, the mean that lifts as much."""
    s = _solver()
    s.sources = [Source(transform=(0, 0, 0.4, 0, 0, 0, 1), size=(0.25,) * 3,
                        values={"density": 1.0, "temperature": 900.0})]
    s.step(1 / 48)
    g, f = s.grid, s.cg
    for name in ("density", "temperature"):
        coarse, fine = g.values(name), f.values(name)
        lift = (lambda x: x / (s.s.ambient + x)) if name == "temperature" else (lambda x: x)
        assert lift(coarse).astype(np.float64).sum() == pytest.approx(lift(fine).astype(np.float64).sum() / 8, rel=2e-2)
    s.close()


def test_swirls_add_no_divergence_and_the_energy_they_should():
    from orrunfx.gas.vk import FINE_NU

    out = {}
    for detail in (0.0, 1.0):
        s = _solver(detail=detail)
        s.cg.set_tiles(s.cg.tiles_in_box((-0.8, -0.8, 0.0), (0.79, 0.79, 1.59)))
        s.grid.set_tiles(s.grid.tiles_in_box((-0.8, -0.8, 0.0), (0.79, 0.79, 1.59)))
        k = 0.5
        s.grid.set_field("nu_sgs", np.full(s.grid.capacity * 512, s.s.subgrid_cv * s.grid.dx * np.sqrt(k), np.float32))
        pl = s.r.plan()
        s._fine_air(pl, 0.01)
        pl.run()
        f = s.cg
        ijk = f.voxel_coords()
        inner = ((ijk > 4) & (ijk < np.array(f.shape) - 5)).all(1)
        out[detail] = ([f.values(c)[inner] for c in "uvw"], f.values("expansion")[inner])
        s.close()
    assert all(np.abs(v).max() < 1e-6 for v in out[0.0][0])
    vel, div = out[1.0]
    rms = np.sqrt(np.mean([np.mean(v.astype(np.float64)**2) for v in vel]))
    want = np.sqrt(2 / 3 * (1 - 0.5 ** (2 / 3)) * 0.5)
    print("swirl rms", rms, "want", want)
    assert np.abs(div).max() * 0.05 < 1e-4 * rms * 10
    assert rms == pytest.approx(want, rel=0.15)
    assert FINE_NU < 0.5


def test_tiles_are_chosen_again_before_the_gas_can_leave_them():
    """The awake tiles are kept for a few steps, and a hot rising blob still loses nothing at their edge: it ends where it
    does when they are chosen every step."""
    ends = []
    for every in (False, True):
        s = _solver()
        if every:
            s._tiles_hold = lambda: False
        chosen = []
        pick = s.wanted_tiles
        s.wanted_tiles = lambda pick=pick, chosen=chosen: (chosen.append(1), pick())[1]
        s.sources = [Source(transform=(0, 0, 0.3, 0, 0, 0, 1), size=(0.2,) * 3,
                            values={"density": 1.0, "temperature": 600.0})]
        for _ in range(12):
            s.step(1 / 48)
        z = s.cg.active_tiles()[:, 2]
        ends.append((s.total("density") + s.lost["density"], int(z.max()), len(chosen)))
        s.close()
    (held, top, few), (fresh, top2, many) = ends
    assert few < many
    assert held == pytest.approx(fresh, rel=0.02)
    assert abs(top - top2) <= 1


def test_a_fire_carries_on_from_a_checkpoint_as_if_never_stopped():
    """The map from place to tile is not an array, so a checkpoint leaves it out: it is made again after one. Two
    frames and more, with the plume reaching a new block of tiles (3.2 m up) on the way."""
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import GasDomain, GasSource, Scene, Settings

    def make():
        sc = Scene(settings=Settings(device="cpu"))
        sc.add(GasDomain("air", lo=(-0.4, -0.4, 0), hi=(0.4, 0.4, 4), voxel_size=0.05, air="fast",
                         advection="conservative", subgrid="deardorff", combustion="oxygen"))
        sc.add(GasSource("f", center=(0, 0, 2.85), size=(0.1, 0.1, 0.05), shape="box", temperature=900.0,
                         fire_power=20.0))
        return Simulation(sc)

    a, b = make(), make()
    a.step(6)
    arrays, scalars = checkpoint.snapshot(a)
    checkpoint.resume(b, arrays, scalars)
    ga, gb = a.solvers["gas"].gas, b.solvers["gas"].gas
    for g, h in ((ga.grid, gb.grid), (ga.cg, gb.cg)):
        assert g._top and g._top == h._top and g._free == h._free
    for _ in range(3):
        a.step(1)
        b.step(1)
        assert np.array_equal(ga.grid.active_tiles(), gb.grid.active_tiles())
        assert np.allclose(ga.grid.values("temperature"), gb.grid.values("temperature"), rtol=1e-4, atol=0.05)


@pytest.mark.parametrize("split", [False, True])
def test_fields_left_out_of_a_checkpoint_come_back_as_zeros(split, monkeypatch):
    """A sleeping tile holds zeros in every field, and a tile that wakes counts on it. New buffers hold whatever the
    memory held before, so a restore has to clear those the checkpoint leaves out."""
    from orrunfx.gas import vk

    s = vk.VkGasSolver(GasSettings(lo=(-0.4,) * 3, hi=(0.4,) * 3, dx=0.1, split=split, scalar_advection="conservative"), [Channel("density")])
    make = s.r.buffer
    monkeypatch.setattr(s.r, "buffer", lambda nbytes, data=None: make(nbytes, np.full(nbytes // 4, 7.0, np.float32) if data is None else data))
    s.before_checkpoint()
    s.after_restore()
    for g in (s.grid, s.cg):
        for name in g.fields:
            assert not g.fields[name].to_numpy().view(np.uint32).any(), name
