# SPDX-License-Identifier: GPL-3.0-or-later
"""FS2 melting (docs/FIELD_MODELING.md): heat takes material off a field part through a thin band of sparse
tiles, at the speed the material melts, and the metal leaves as liquid of the same mass."""

import json

import numpy as np
import pytest

pytest.importorskip("orrunfx.fields.core.band")

from orrunfx.fields.core.band import SPAN, BandStore

from orrunfx.core.commands import CommandError, Engine
from orrunfx.destruction.materials import structural
from orrunfx.fields import melt as M
from orrunfx.fields.model import FieldError, FieldModel

STEEL = structural("steel")
PER_KG = STEEL.specific_heat * (STEEL.melting_point - 293.15) + STEEL.latent_heat  # J to melt 1 kg


def bar(length=0.2):
    return FieldModel.build("bar", {"kind": "box", "size": [length, 0.04, 0.04]})


def torch(power=3000.0):
    return M.Torch(at=[0.0, 0.0, 0.3], direction=[0, 0, -1], power=power, radius=0.006)


def solid_volume(f, lo, hi, res=0.001):
    r = f.recipe()
    n = np.round((np.asarray(hi) - lo) / res).astype(int)
    xs = [lo[a] + (np.arange(n[a]) + 0.5) * res for a in range(3)]
    X = np.stack(np.meshgrid(*xs, indexing="ij"), -1).reshape(-1, 3)
    d = np.concatenate([r.distance(X[i:i + 100_000]) for i in range(0, len(X), 100_000)])
    return float((d < 0).sum()) * res ** 3


def test_the_torchs_heat_melts_what_its_energy_can_melt():
    """Melted mass = energy in / energy per kg (heat to the melting point plus latent heat), deep pit or not."""
    for seconds in (1.0, 8.0):
        r = M.melt(bar(), torch(), STEEL, seconds, 0.002)
        assert r.melted_mass == pytest.approx(3000.0 * seconds / PER_KG, rel=0.02)


def test_solid_mass_lost_equals_liquid_mass_made():
    """The gate's balance: what the part lost (counted on a 1 mm grid of the banded field) is the liquid made,
    within 2%, and every drop's mass adds up to it."""
    f = bar()
    r = M.melt(f, torch(), STEEL, 15.0, 0.002)
    lo, hi = np.array([-0.11, -0.03, -0.03]), np.array([0.11, 0.03, 0.03])
    lost = (solid_volume(f, lo, hi) - solid_volume(M.banded(f, r.band, 0.0), lo, hi)) * STEEL.density
    assert r.masses.sum() == pytest.approx(r.melted_mass, rel=1e-9)
    assert r.masses.sum() == pytest.approx(lost, rel=0.02)
    assert len(r.drops) > 10 and np.all(r.drops[:, 2] < 0.021)  # drops leave from the melted top


def test_the_band_stays_small_and_only_where_it_melted():
    """1 m bar at 2 mm cells under a minute of torch: the band holds only tiles under the jet (far below 300 MB)."""
    r = M.melt(bar(1.0), torch(), STEEL, 60.0, 0.002)
    assert r.store.nbytes() < 300e6
    assert r.stats["tiles"] < 100
    keys = np.asarray(list(r.store.tiles))
    assert np.abs(keys[:, 0]).max() * SPAN * 0.002 < 0.05  # nothing far along the bar


def test_a_long_burn_melts_right_through():
    r = M.melt(bar(), torch(6000.0), STEEL, 30.0, 0.002)
    f = M.banded(bar(), r.band, 0.0)
    column = np.stack([np.zeros(41), np.zeros(41), np.linspace(-0.02, 0.02, 41)], 1)
    assert f.recipe().distance(column).min() > 0  # a hole all the way down under the jet
    side = np.array([[0.05, 0.0, 0.0]])
    assert f.recipe().distance(side)[0] < 0  # the bar away from the jet is untouched


def test_wood_does_not_melt():
    with pytest.raises(FieldError, match="does not melt"):
        M.melt(bar(), torch(), structural("oak"), 1.0, 0.002)


def test_band_tiles_are_continuous_and_save_and_load():
    st = BandStore(0.01)
    for key in [(0, 0, 0), (1, 0, 0)]:
        v = st.vertices(key)
        st.set_vertices(key, np.sin(v[..., 0] * 9) * 0.003)
    x = SPAN * 0.01  # the shared face between the two tiles
    p = np.array([[x - 1e-9, 0.02, 0.03], [x + 1e-9, 0.02, 0.03]])
    a, b = st.sample(p)
    assert a == pytest.approx(b, abs=1e-7)
    assert st.sample(np.array([[5.0, 5.0, 5.0]]))[0] == 0.0
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        back = BandStore.load(st.save(Path(d) / "b.npz"))
    assert back.digest() == st.digest()


def engine():
    e = Engine()
    e.create_node("field_box", "bar", {"size": [0.3, 0.04, 0.04]})
    e.create_node("field_melt", "melt", {})
    e.connect("bar", "field", "melt", "field")
    return e


def test_the_melt_node_plays_the_torch_over_the_shot():
    """field_torch adds a torch (one undo step); the field is untouched before it starts, melts while it burns,
    keeps the drops' mass equal to the melt, and jumping to a frame gives what playing to it gives."""
    e = engine()
    e.field_torch("melt", [0, 0, 0.3], [0, 0, -1], power=3000.0, radius=0.006, start=1.0, end=6.0)
    assert e.field("melt", 12).recipe().nodes[e.field("melt", 12).root]["kind"] == "box"  # before the start
    rep = e.field_melt_report("melt", frame=24 * 8)
    assert rep["melted_kg"] == pytest.approx(3000.0 * 5.0 / PER_KG, rel=0.03)
    assert 0 < rep["band_bytes"] < 1e6
    M._SEQ.clear()
    again = e.field_melt_report("melt", frame=24 * 8)  # straight to the frame, from scratch
    assert again["melted_kg"] == pytest.approx(rep["melted_kg"], rel=1e-9)
    mid = e.field_melt_report("melt", frame=24 * 3)
    assert 0 < mid["melted_kg"] < rep["melted_kg"]
    e.undo()
    assert json.loads(e.get_node("melt")["params"]["heat"]) == []
    with pytest.raises(CommandError):
        e.field_torch("melt", [0, 0, 0.3], [0, 0, 0])
    with pytest.raises(CommandError, match="not a Field Melt node"):
        e.field_torch("bar", [0, 0, 0.3], [0, 0, -1])


# -- erosion -----------------------------------------------------------------------------------------------------
SANDSTONE = structural("sandstone")


def cliff():
    return FieldModel.build("cliff", {"kind": "box", "size": [0.4, 0.3, 0.4]})  # top face at z = 0.2


def test_a_sweeping_water_jet_wears_a_groove_that_follows_it():
    """The gate: a jet swept diagonally across sandstone cuts a groove along its path (deepest under the
    nozzle's line at each point, nothing beyond the ends), the grains weigh what the stone lost, and the band
    stays far under 300 MB at 2 mm cells."""
    jets = M.parse_jets(json.dumps([{"at": [-0.1, -0.05, 0.6], "at_end": [0.1, 0.05, 0.6], "direction": [0, 0, -1],
                                     "speed": 40.0, "radius": 0.006, "start": 0.0, "end": 10.0}]))
    store, grains, masses, _ = M.erode_at(cliff(), jets, SANDSTONE, 24 * 10, 24, 0.002)
    assert store.nbytes() < 300e6 and len(store.tiles) < 400
    f = M.banded(cliff(), store.register(), 0.0)
    r = f.recipe()

    def depth(x, y):
        col = np.stack([np.full(400, x), np.full(400, y), np.linspace(0.16, 0.2, 400)], 1)
        inside = col[r.distance(col) < 0, 2]
        return 0.2 - inside.max()

    for x in (-0.06, 0.0, 0.06):
        on_path = 0.5 * x  # the nozzle's line: y = x / 2
        ys = np.linspace(on_path - 0.02, on_path + 0.02, 21)
        prof = [depth(x, y) for y in ys]
        assert max(prof) > 0.002  # a groove at least 2 mm deep
        assert abs(ys[int(np.argmax(prof))] - on_path) <= 0.004  # centred on the path
    assert depth(-0.15, -0.075) < 0.0005 and depth(0.15, 0.075) < 0.0005  # nothing past the ends
    lo, hi = np.array([-0.15, -0.1, 0.15]), np.array([0.15, 0.1, 0.205])
    lost = (solid_volume(cliff(), lo, hi) - solid_volume(f, lo, hi)) * SANDSTONE.density
    assert masses.sum() == pytest.approx(lost, rel=0.05)
    assert len(grains) == len(masses) > 10


def test_granite_barely_wears_and_steel_does_not():
    jet = M.WaterJet((0.0, 0.0, 0.6), (0, 0, -1), 0.0, 0.006, 40.0)
    soft = M.erode(cliff(), jet, SANDSTONE, 2.0, 0.002).melted_mass
    hard = M.erode(cliff(), jet, structural("stone"), 2.0, 0.002).melted_mass
    assert soft > 20 * hard
    with pytest.raises(FieldError, match="does not wear"):
        M.erode(cliff(), jet, STEEL, 1.0, 0.002)


def test_the_erode_node_and_field_jet_command():
    e = Engine()
    e.create_node("field_box", "rock", {"size": [0.4, 0.3, 0.4]})
    e.create_node("field_erode", "wear", {})
    e.connect("rock", "field", "wear", "field")
    e.field_jet("wear", [-0.05, 0, 0.6], [0, 0, -1], speed=40.0, radius=0.006, start=0.0, end=2.0,
                at_end=[0.05, 0, 0.6])
    f = e.field("wear", 48)
    assert f.recipe().nodes[f.root]["kind"] == "band"
    with pytest.raises(CommandError, match="needs an end"):
        e.field_jet("wear", [0, 0, 0.6], [0, 0, -1], at_end=[0.1, 0, 0.6])
    with pytest.raises(CommandError, match="not a Field Erode node"):
        e.field_jet("rock", [0, 0, 0.6], [0, 0, -1])
