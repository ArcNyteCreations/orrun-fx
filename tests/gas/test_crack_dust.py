# SPDX-License-Identifier: GPL-3.0-or-later
"""Dust of breaking things in the gas (gas/dust.py): what cracks give is what the air gets."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.gas import dust as D  # noqa: E402

pytestmark = pytest.mark.usefixtures("vulkan")


def test_the_air_gets_what_the_cracks_give(monkeypatch):
    """D3 of docs/plans/destruction-film.md, in a scene with no gas domain of its own."""
    monkeypatch.setattr(D, "ACROSS", 12)  # coarse: this is about amounts
    e = Engine()
    e.create_object("breakable", "block", position=[0, 0, 0.2], half_extents=[0.2, 0.05, 0.2], material="concrete", pieces=6,
                    dust_cloud=1.0, strength=0.01, debris=0.0)
    e.create_object("rigid_box", "ram", position=[0, -0.2, 0.2], half_extents=[0.05, 0.05, 0.05], density=7800, velocity=[0, 6, 0])
    assert not e.scene.gas_domains
    own = D.domain(e.scene)
    assert own.look == "dust" and own.closed == ("-z",)
    for _ in range(3):
        e.step(1)
    gas = e.sim.solvers["gas"]
    g = gas.gas.grid
    dens = g.field_numpy("density").astype(float)
    got = dens.sum() * g.dx**3 + gas.gas.lost["density"]
    assert gas.dust.total > 0.01
    assert gas.dust.total == pytest.approx(gas.dust.owed(), rel=1e-9)
    assert got == pytest.approx(gas.dust.total, rel=0.01)
    # no more than a sliver of it is where a piece is
    assert dens[g.field_numpy("solid") > 0.5].sum() < 0.02 * dens.sum()
    assert e.sim.solvers["gas"].domain.name == "dust" and gas.volume()["look"] == "dust"


def test_ground_that_ruptures_blows_its_dust_up(monkeypatch):
    """The slabs hardly move: the air driven out of the crack lifts the dust, none of which is lost for it."""
    monkeypatch.setattr(D, "ACROSS", 16)
    high = {}
    for gap in (0.0, D.GAP):
        monkeypatch.setattr(D, "GAP", gap)
        e = Engine()
        ground = e.create_object("breakable", "ground", position=[0, -0.6, -0.15], half_extents=[0.8, 1.2, 0.15], material="concrete",
                                 pieces=1, dust_cloud=0.3, breaks=0, shards=0)["name"]
        curve = e.curve_new("line", [[0, 0, 0], [0.1, -0.6, 0], [0, -1.2, 0]])["node"]
        e.create_fissure(curve=curve, ground=ground, start=1, speed=6.0, width=0.3, branches=0)
        for _ in range(6):
            e.step(1)
        gas = e.sim.solvers["gas"]
        g = gas.gas.grid
        dens = g.field_numpy("density").astype(float)
        assert dens.sum() * g.dx**3 + gas.gas.lost["density"] == pytest.approx(gas.dust.total, rel=0.01)
        x, d, _ = gas.preview(10**7, 1e-4)
        high[gap] = float(d[x[:, 2] > 0.15].sum() / d.sum())
    assert high[D.GAP] > 0.05 and high[D.GAP] > 3 * high[0.0]


def test_no_dust_no_gas():
    e = Engine()
    e.create_object("breakable", "pane", position=[0, 0, 0.2], half_extents=[0.2, 0.01, 0.2], material="glass", pieces=6, dust_cloud=1.0)
    e.build()
    assert "gas" not in e.sim.solvers  # glass breaks clean


def test_a_bake_keeps_dust_that_has_no_domain_of_its_own(tmp_path):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "b", position=[0, 0, 0.3], half_extents=[0.2, 0.2, 0.2], pieces=4, dust_cloud=1.0)
    got = e.bake(1, path=str(tmp_path / "s.orc"))
    assert got["status"] == "done" and got["gas_frames"] >= 1
    out = e.export_baked_gas(str(tmp_path / "vdb"))
    assert out["frames"] and (tmp_path / "vdb" / "pyro.json").exists()


def test_a_scene_with_only_dust_can_be_written_out_as_gas(vulkan, tmp_path):
    from types import SimpleNamespace

    from orrunfx.app.export import why_not
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.4, 0.08, 0.5], pieces=6, dust_cloud=1.0)
    assert not e.scene.gas_domains
    out = e.export_gas_sequence(str(tmp_path / "gas"), end=1)
    assert out["frames"] == [1] and (tmp_path / "gas" / "pyro.json").exists()
    assert why_not(SimpleNamespace(engine=e, _baking=None), "gas") == ""


def test_looking_a_frame_ahead_for_blur_leaves_the_gas_as_it_was(vulkan):
    """A step ahead and back (motion blur) from before the gas first moved: what follows is what a run without
    looking ahead gives."""
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import GasDomain, GasSource, Scene

    def sim():
        s = Scene()
        s.gas_domains.append(GasDomain("air", (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0), voxel_size=1 / 12))
        s.gas_sources.append(GasSource("puff", center=(0.8, 0.8, 0.3), size=(0.2, 0.2, 0.2), velocity=(6.0, 6.0, 0.0)))
        return Simulation(s)

    a, b = sim(), sim()
    for _ in range(4):
        state = checkpoint.snapshot(a)
        a.step(2)
        checkpoint.restore(a, *state)
        a.step()
        b.step()
    ga, gb = (x.solvers["gas"].gas for x in (a, b))
    assert ga.grid._top == gb.grid._top
    assert np.array_equal(ga.grid._lin, gb.grid._lin)
    assert np.allclose(ga.grid.values("density"), gb.grid.values("density"), atol=1e-5)


def test_the_block_map_comes_back_from_the_tiles():
    """A checkpoint keeps the arrays, not a map keyed by places: with several blocks, some of them freed."""
    from orrunfx.gas.vk import VkGrid

    g = VkGrid.__new__(VkGrid)
    g._top, g._leaf, g._block_free = {}, np.zeros((0, 4096), np.int32), []
    c = np.array([[0, 0, 0], [1, 2, 3], [20, 0, 0], [-1, 5, 40], [21, 1, 0]])
    g._leaf_put(c, np.arange(5))
    g._leaf_put(c[:2], -1)  # the first block is empty again
    g._coord = c.astype(np.int32)
    g._active, g.capacity = np.array([2, 3, 4]), 5
    want = dict(g._top)
    g._top = {(9, 9, 9): 0}
    g.reindex()
    assert g._top == want and len(want) == 2
