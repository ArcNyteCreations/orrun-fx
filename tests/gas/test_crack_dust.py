# SPDX-License-Identifier: GPL-3.0-or-later
"""Dust of breaking things in the gas (gas/dust.py): what cracks give is what the air gets."""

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
