# SPDX-License-Identifier: GPL-3.0-or-later
"""FS2 follow-ups (docs/FIELD_MODELING.md): melted metal pours into the fluid solver with the same mass, the gas
solver's heat melts parts, and acid dissolves them."""

import json

import numpy as np
import pytest

pytest.importorskip("splatchar.model.band")

from orrunfx.core.commands import CommandError, Engine
from orrunfx.destruction.materials import structural
from orrunfx.fields import melt as M
from orrunfx.fields.model import FieldError, FieldModel
from orrunfx.scene.scene import Tank
from orrunfx.solvers.sph_fluid import _free_spot, plan_births

ALU = structural("aluminium")
STEEL = structural("steel")


def top_z(f, x=0.0, y=0.0, lo=-0.02, hi=0.03):
    """Height of the top surface over (x, y): coming down from ``hi``, the first z inside the part."""
    z = np.linspace(hi, lo, int(round((hi - lo) / 1e-4)) + 1)
    d = f.recipe().distance(np.c_[np.full_like(z, x), np.full_like(z, y), z])
    return float(z[np.argmax(d <= 0)])


# -- drops into the fluid solver ---------------------------------------------------------------------------------
def test_births_keep_the_mass_and_spread_big_drops():
    """Rows of any mass become whole particles whose total mass is the rows' total within half a particle, in
    time order; a row worth several particles spreads them a spacing apart, inside the tank."""
    rng = np.random.default_rng(1)
    rows = np.c_[rng.uniform(0, 2, 300), rng.uniform(0.1, 0.5, (300, 3)), rng.uniform(0, 3e-4, 300)]
    rows[5, 4] = 5e-3  # one big drop (about 11 particles)
    mass = 4.5e-4
    t, p = plan_births(rows, mass, 0.004, Tank((0, 0, 0), (0.6, 0.6, 0.6)))
    assert abs(len(t) * mass - rows[:, 4].sum()) <= 0.5 * mass + 1e-12
    assert np.all(np.diff(t) >= 0) and np.all((p > 0) & (p < 0.6))
    big = p[np.isclose(t, rows[5, 0])]
    assert len(big) >= 10
    gaps = np.linalg.norm(big[:, None] - big[None], axis=2) + np.eye(len(big))
    assert gaps.min() >= 0.004 - 1e-9


def test_a_particle_born_on_another_moves_to_a_free_spot():
    live = np.array([[0.3, 0.3, 0.3]])
    lo, hi = np.zeros(3), np.ones(3)
    q = _free_spot(np.array([0.3, 0.3, 0.3]), live, 0.004, lo, hi)
    assert q is not None and np.linalg.norm(q - live[0]) >= 0.6 * 0.004
    far = _free_spot(np.array([0.5, 0.5, 0.5]), live, 0.004, lo, hi)
    assert np.allclose(far, [0.5, 0.5, 0.5])


def pour_engine(seconds=1.0):
    e = Engine()
    e.set_tank([0, 0, 0], [0.6, 0.6, 0.7])
    e.create_node("field_box", "bar", {"size": [0.2, 0.04, 0.04], "center": [0.3, 0.3, 0.4]})
    e.create_node("field_melt", "melt", {})
    e.connect("bar", "field", "melt", "field")
    e.field_torch("melt", [0.3, 0.3, 0.7], [0, 0, -1], power=10000.0, radius=0.006, start=0.0, end=seconds)
    return e


@pytest.mark.slow
def test_melted_steel_pours_into_the_fluid_solver_with_the_same_mass():
    """The gate's balance carried into the liquid: the fluid solver's liquid mass equals the metal melted within
    2%, it pours in over the burn (not all at once), falls and lands on the tank floor without blowing up."""
    e = pour_engine(2.0)
    got = e.field_pour("melt", seconds=2.0)
    melted = e.field_melt_report("melt", frame=48)["melted_kg"]
    assert got["liquid_kg"] == pytest.approx(melted, rel=1e-9) and melted > 5e-3
    e.step(24)
    mid = e.get_scene_stats()["fluid"]
    e.step(48)
    end = e.get_scene_stats()["fluid"]
    assert 0 < mid["emitted"] < end["emitted"] and end["to_emit"] == 0
    assert end["liquid_mass"] == pytest.approx(melted, rel=0.02)
    x = e.sim.solvers["fluid"].positions()
    assert np.all(np.isfinite(x)) and x[:, 2].max() < 0.05  # landed (fell from 0.38 m)
    with pytest.raises(CommandError, match="one"):
        e.field_pour("melt")  # the scene's fluid solver already holds this liquid


def test_pour_needs_a_tank_and_a_melt_node():
    e = pour_engine()
    e.create_node("field_erode", "wear", {})
    with pytest.raises(CommandError, match="not a Field Melt node"):
        e.field_pour("wear")
    e2 = Engine()
    e2.create_node("field_box", "bar", {"size": [0.2, 0.04, 0.04]})
    e2.create_node("field_melt", "melt", {})
    e2.connect("bar", "field", "melt", "field")
    with pytest.raises(CommandError, match="tank"):
        e2.field_pour("melt")


def test_liquid_until_gives_the_whole_shot_on_every_frame():
    """With Liquid until, frame 0 already holds every drop of the burn (with birth times); the field at frame 0
    is still the unmelted bar; the drops-so-far output is unchanged when it is 0."""
    e = pour_engine(1.0)
    so_far = e.field_melt_report("melt", frame=12)["melted_kg"]
    e.set_node_param("melt", "liquid_until", 1.0)
    from orrunfx.core import nodegraph as G

    out = G.Graph(e.scene.graph).evaluate("melt", frame=0.0, fps=24.0)
    births = out["drops"].attrib("point", "birth")
    assert out["field"].recipe().nodes[out["field"].root]["kind"] == "box"
    assert len(births) and births.max() > 0.9 and births.min() < 0.3
    assert out["drops"].attrib("point", "mass").sum() > so_far


def test_poured_drops_are_whole_drops_not_one_per_tile_per_frame():
    """For the fluid solver (Liquid until), part-drops wait between frames: a frame's melt over many tiles is a
    few drops, not one per tile, and they still add up to everything melted."""
    e = pour_engine(1.0)
    e.set_node_param("melt", "liquid_until", 1.0)
    from orrunfx.core import nodegraph as G

    out = G.Graph(e.scene.graph).evaluate("melt", frame=0.0, fps=24.0)
    m = out["drops"].attrib("point", "mass")
    m_drop = STEEL.density * 0.002 ** 3 * 8.0
    melted = 10000.0 / (STEEL.specific_heat * (STEEL.melting_point - 293.15) + STEEL.latent_heat)
    assert m.sum() == pytest.approx(melted, rel=0.03)
    assert len(m) <= m.sum() / m_drop + 40  # whole drops plus at most one part-drop a tile


# -- gas heat ----------------------------------------------------------------------------------------------------
def hot_layer(temperature=1200.0):
    """Gas at ``temperature`` above ambient over the middle of a plate (6 x 6 cm, from its top up 4 cm)."""
    ii, kk = np.arange(-3, 3), np.arange(1, 5)
    ijk = np.stack(np.meshgrid(ii, ii, kk, indexing="ij"), -1).reshape(-1, 3)
    return M.GasHeat((0.0, 0.0, 0.0), 0.01, ijk, np.full(len(ijk), temperature))


def plate():
    return FieldModel.build("plate", {"kind": "box", "size": [0.12, 0.12, 0.02]})  # top at z = 0.01


def test_hot_gas_melts_at_the_speed_its_heat_flux_allows():
    """Convection plus the flame's radiation from the gas next to the wall: the surface under the hot layer goes
    down at front_speed(q) (deep pits keep going), the far corner of the plate stays put."""
    g = hot_layer()
    tg = 293.15 + 1200.0
    q = M.FIRE_H * (tg - 293.15) + M.FLAME_EMISSIVITY * M.SIGMA * (tg ** 4 - 293.15 ** 4)
    assert g.peak() == pytest.approx(q)
    v = float(M.front_speed(np.array([q]), ALU)[0])
    f = plate()
    for seconds in (40.0, 160.0):
        r = M.recede(f, g, lambda x: M.front_speed(x, ALU), ALU.density, seconds, 0.002)
        banded = M.banded(f, r.band, 0.0)
        assert top_z(banded) == pytest.approx(0.01 - v * seconds, abs=3e-4)
        assert top_z(banded, 0.055, 0.055) == pytest.approx(0.01, abs=1.5e-4)  # out of the gas: untouched


def test_gas_heat_entries_round_trip_and_play_on_the_melt_node():
    """A gas snapshot written as a heat entry (what field_heat_from_sim writes) parses back, and the Field Melt
    node melts with it only during its window."""
    entry = M.gas_heat_entry(hot_layer(), 0.0, 2.0)
    (h,) = M.parse_heat(json.dumps([entry]))
    assert h["torch"].peak() == pytest.approx(hot_layer().peak())
    e = Engine()
    e.create_node("field_box", "plate", {"size": [0.12, 0.12, 0.02]})
    e.create_node("field_melt", "melt", {"material": "aluminium", "heat": json.dumps([entry])})
    e.connect("plate", "field", "melt", "field")
    a = e.field_melt_report("melt", frame=48)["melted_kg"]
    b = e.field_melt_report("melt", frame=96)["melted_kg"]
    assert a > 0 and b == pytest.approx(a, rel=1e-9)
    with pytest.raises(FieldError):
        M.parse_heat(json.dumps([{**entry, "temperature": [1.0]}]))


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_a_fire_from_the_gas_solver_melts_an_aluminium_plate():
    """field_heat_from_sim: a short fire under a plate writes gas heat windows to the melt node and the plate
    melts where the flame reaches it (aluminium; steel would need far longer)."""
    e = Engine()
    e.create_node("field_box", "plate", {"size": [0.16, 0.16, 0.01], "center": [0, 0, 0.35]})
    e.create_node("field_melt", "melt", {"material": "aluminium"})
    e.connect("plate", "field", "melt", "field")
    with pytest.raises(CommandError, match="gas domain"):
        e.field_heat_from_sim("melt", seconds=1.0)
    e.create_object("gas_domain", "air", lo=[-0.3, -0.3, 0.0], hi=[0.3, 0.3, 0.6], voxel_size=0.03, closed=[],
                    pad=1, max_tiles=64)  # open sides: without a budget the hot gas fills far more tiles (minutes)
    e.create_object("gas_source", "fire", center=[0, 0, 0.15], size=[0.08, 0.08, 0.04], temperature=900.0,
                    fuel=1.0, density=0.1)
    r = e.field_heat_from_sim("melt", seconds=1.0, every=0.5)
    assert r["written"] and r["windows"] >= 1 and r["hottest_k"] > ALU.melting_point
    assert e.field_melt_report("melt", frame=24)["melted_kg"] > 1e-3
    e.undo()
    assert json.loads(e.get_node("melt")["params"]["heat"]) == []


# -- acid --------------------------------------------------------------------------------------------------------
def test_an_acid_bath_dissolves_below_its_level_only():
    """Every wetted face goes in at acid_rate x strength; above the level nothing changes; a resistant material
    is refused."""
    f = FieldModel.build("block", {"kind": "box", "size": [0.06, 0.06, 0.06]})  # z from -0.03 to 0.03
    bath = M.AcidBath(level=0.0, strength=0.5)
    r = M.dissolve(f, bath, STEEL, 60.0, 0.002)
    d = M.banded(f, r.band, 0.0).recipe().distance(np.array([[0.03, 0.0, -0.015], [0.03, 0.0, 0.015]]))
    eaten = STEEL.acid_rate * 0.5 * 60.0
    assert d[0] == pytest.approx(eaten, abs=2.5e-4) and abs(d[1]) < 1e-4
    assert len(r.drops) == 0 and r.melted_mass > 0
    with pytest.raises(FieldError, match="resists acid"):
        M.dissolve(f, bath, structural("glass"), 1.0)


def test_acid_spray_and_bath_through_the_erode_node():
    """field_acid adds a spray or a bath to a Field Erode node (one undo step each); aluminium dissolves faster
    than steel, titanium barely; bad input is refused."""
    depth = {}
    for mat in ("aluminium", "steel", "titanium"):
        e = Engine()
        e.create_node("field_box", "plate", {"size": [0.1, 0.1, 0.02]})
        e.create_node("field_erode", "wear", {"material": mat})
        e.connect("plate", "field", "wear", "field")
        e.field_acid("wear", [0, 0, 0.3], [0, 0, -1], radius=0.01, strength=1.0, start=0.0, end=8.0)
        depth[mat] = float(e.field("wear", 24 * 8).recipe().distance(np.array([[0.0, 0.0, 0.01]]))[0])
    assert depth["aluminium"] > depth["steel"] > 10 * depth["titanium"]
    assert depth["steel"] == pytest.approx(STEEL.acid_rate * 8.0, rel=0.15)
    e.field_acid("wear", level=-0.005, strength=0.2)
    assert json.loads(e.get_node("wear")["params"]["jets"])[-1]["kind"] == "acid_bath"
    e.undo()
    assert len(json.loads(e.get_node("wear")["params"]["jets"])) == 1
    for bad in ({"at": [0, 0, 1]}, {"level": 0.0, "at": [0, 0, 1], "direction": [0, 0, -1]},
                {"at": [0, 0, 1], "direction": [0, 0, -1], "strength": 2.0}):
        with pytest.raises(CommandError):
            e.field_acid("wear", **bad)
