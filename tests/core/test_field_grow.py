# SPDX-License-Identifier: GPL-3.0-or-later
"""Growth on field parts (docs/FIELD_MODELING.md, FS6): ice, frost, rust, moss and crystals grow in the thin band,
add their mass and change collisions; frames are repeatable."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import grow as G
from orrunfx.fields.model import FieldError, FieldModel

STEEL = {"material": "steel", "form": "solid", "thickness": 0.0, "grain": [0.0, 0.0, 0.0]}


def _box(name="plate", size=(0.1, 0.1, 0.02), at=(0.0, 0.0, 0.0), material=None) -> FieldModel:
    f = FieldModel.build(name, {"kind": "box", "size": list(size), "transform": {"translate": list(at)}})
    return f.tagged(name, {**STEEL, "material": material}) if material else f


def _thickness(f: FieldModel, P: np.ndarray, n, lo=-0.005, hi=0.03) -> np.ndarray:
    """How far out along n from each point the grown part's surface is (bisection on the distance)."""
    n = np.asarray(n, np.float64)
    a, b = np.full(len(P), lo), np.full(len(P), hi)
    for _ in range(40):
        m = 0.5 * (a + b)
        inside = f.distance(P + n * m[:, None]) < 0
        a, b = np.where(inside, m, a), np.where(inside, b, m)
    return a


def _face_points(x, y, z, k=7):
    u = np.linspace(-0.8, 0.8, k)
    return np.asarray([[x * s, y * t, z] for s in u for t in u])


def test_ice_grows_5_mm_a_minute_evenly_within_10_percent():
    f = _box()
    rate = 0.005 / 60.0
    r = G.grow(f, G.parse_growth(json.dumps([{"kind": "ice", "rate": rate}])), G.Climate(), 60.0, 0.002)
    g = r.field
    top = _thickness(g, _face_points(0.05, 0.05, 0.01), [0, 0, 1])
    side = _thickness(g, np.asarray([[0.05, y, z] for y in np.linspace(-0.04, 0.04, 7) for z in (-0.005, 0, 0.005)]),
                      [1, 0, 0])
    h = np.concatenate([top, side])
    assert np.all(np.abs(h - 0.005) <= 0.1 * 0.005), (h.min(), h.max())
    # its mass: the 5 mm coat round the plate (rounded edges and corners) at ice's density, within 2%
    a, b, c = 0.1, 0.1, 0.02
    t = 0.005
    coat = 2 * (a * b + b * c + a * c) * t + math.pi * t * t * (a + b + c) + 4 / 3 * math.pi * t ** 3
    assert r.layers[0]["mass"] == pytest.approx(coat * 917.0, rel=0.02)
    assert r.added_mass == pytest.approx(r.layers[0]["mass"])
    # half the time, half the ice
    half = G.grow(f, G.parse_growth(json.dumps([{"kind": "ice", "rate": rate}])), G.Climate(), 30.0, 0.002)
    assert _thickness(half.field, _face_points(0.05, 0.05, 0.01), [0, 0, 1]) == pytest.approx(0.0025, rel=0.1)


def test_ice_needs_cold_and_wet_and_grows_on_the_windward_side():
    f = _box()
    spray = [{"kind": "ice", "wind": [0, 0, -20], "water": 0.001}]
    warm = G.grow(f, G.parse_growth(json.dumps(spray)), G.Climate(air_temperature=275.0), 600.0, 0.002)
    assert warm.field is f and warm.added_mass == 0.0
    dry = G.grow(f, G.parse_growth(json.dumps([{**spray[0], "water": 0.0}])), G.Climate(253.15), 600.0, 0.002)
    assert dry.field is f
    cold = G.Climate(air_temperature=253.15)
    r = G.grow(f, G.parse_growth(json.dumps(spray)), cold, 600.0, 0.002)
    up = _thickness(r.field, _face_points(0.05, 0.05, 0.01), [0, 0, 1])
    down = _thickness(r.field, _face_points(0.05, 0.05, -0.01), [0, 0, -1])
    # ISO 12494: all 20 g/(m^2 s) that hits freezes only if the air takes the latent heat away; at -20 C in a
    # 20 m/s wind it can (h dT / L = 4.8 g/(m^2 s) here, so the growth is wet: heat-limited)
    expect = min(0.001 * 20, G.convection(20.0) * 20.0 / 334000.0) / 917.0 * 600.0
    assert up == pytest.approx(expect, rel=0.05)
    assert np.all(down < 1e-4)


def test_frost_only_on_a_part_colder_than_the_frost_point():
    humid = {"air_temperature": 275.15, "humidity": 0.9}
    assert G.frost_rate(G.Growth("frost"), G.Climate(**humid, surface_temperature=280.0)) == 0.0
    assert G.frost_rate(G.Growth("frost"), G.Climate(air_temperature=275.15, humidity=0.2,
                                                     surface_temperature=270.0)) == 0.0  # air too dry
    v = G.frost_rate(G.Growth("frost"), G.Climate(**humid, surface_temperature=253.15))
    assert 0.05e-3 / 3600 < v < 5e-3 / 3600  # a fraction of a millimetre to millimetres an hour, as measured
    # Murphy and Koop (2005) table: 611.15 Pa over ice at 273.16 K, 103.26 Pa at 253.15 K
    assert G.vapour_pressure(273.16, True) == pytest.approx(611.15, rel=2e-3)
    assert G.vapour_pressure(253.15, True) == pytest.approx(103.26, rel=5e-3)


def test_rust_only_on_steel_and_the_steel_it_eats_turns_to_rust():
    steel = _box("bar", (0.06, 0.04, 0.04), (-0.03, 0, 0), "steel")
    oak = _box("handle", (0.06, 0.04, 0.04), (0.03, 0, 0), "oak")
    both = FieldModel.build("both", {"kind": "union", "children": [steel.root, oak.root]}, [steel, oak])
    r = G.grow(both, G.parse_growth('[{"kind": "rust", "rate": 1e-6}]'), G.Climate(), 1000.0, 0.001)
    g = r.field
    for x in (-0.05, -0.04, -0.02):
        P = np.asarray([[x, 0.0, 0.02]])
        h = _thickness(g, P, [0, 0, 1])
        assert h[0] == pytest.approx(0.002, abs=2e-5)  # 1 mm eaten, rust 3x that: 2 mm above the old face
        _, owner = g.evaluate(P + [0, 0, h[0] - 2e-4])
        assert g.shape_parts()[owner[0]].endswith("_rust0")
        assert g.tags[g.shape_parts()[owner[0]]]["material"] == "rust"
    for x in (0.01, 0.03, 0.05):
        P = np.asarray([[x, 0.0, 0.02]])
        assert abs(_thickness(g, P, [0, 0, 1])[0]) < 1e-6
        _, owner = g.evaluate(P - [0, 0, 1e-3])
        assert g.shape_parts()[owner[0]] == "handle"
    # untagged parts do not rust
    bare = _box("plain")
    assert G.grow(bare, G.parse_growth('[{"kind": "rust", "rate": 1e-6}]'), G.Climate(), 1000.0, 0.002).field is bare


def test_rust_mass_follows_iso_9224_and_keeps_the_iron():
    s = _box("s", (0.06, 0.04, 0.04), material="steel")
    years = 10.0
    gr = G.parse_growth(json.dumps([{"kind": "rust", "time_scale": G.YEAR}]))
    r = G.grow(s, gr, G.Climate(corrosivity="C5"), years, 0.001)
    loss = 140e-6 * years ** 0.523  # ISO 9223 C5 first year, ISO 9224 b
    assert G.rust_loss(gr[0], G.Climate(corrosivity="C5"), years) == pytest.approx(loss)
    X, Y, Z = 0.06, 0.04, 0.04
    eaten = X * Y * Z - (X - 2 * loss) * (Y - 2 * loss) * (Z - 2 * loss)
    assert r.metal_lost == pytest.approx(eaten * 7850.0, rel=0.05)
    # the rust keeps the iron it was made of: rust mass / steel eaten = FeOOH / Fe
    assert r.layers[0]["mass"] / r.metal_lost == pytest.approx(88.85 / 55.85, rel=0.05)
    assert r.added_mass > 0  # oxygen and water from the air


def test_moss_on_damp_wood_not_on_steel_and_thicker_on_top():
    wood = _box("beam", (0.1, 0.1, 0.04), (0, 0, 0), "oak")
    damp = G.Climate(air_temperature=288.15, humidity=0.9)
    gr = G.parse_growth(json.dumps([{"kind": "moss", "time_scale": G.YEAR}]))
    r = G.grow(wood, gr, damp, 5.0, 0.002)
    top = _thickness(r.field, _face_points(0.05, 0.05, 0.02), [0, 0, 1])
    bottom = _thickness(r.field, _face_points(0.05, 0.05, -0.02), [0, 0, -1])
    assert top.mean() > 0.005 and bottom.mean() < 0.1 * top.mean()
    assert G.grow(wood, gr, G.Climate(humidity=0.4), 5.0, 0.002).field is wood
    steel = _box("plate", material="steel")
    assert G.grow(steel, gr, damp, 5.0, 0.002).field is steel


def _crystal_run(t=20.0, cell=0.001):
    rock = FieldModel.build("rock", {"kind": "sphere", "radius": 0.05})
    gr = G.parse_growth(json.dumps([{"kind": "crystals", "material": "quartz", "count": 4, "seed": 3,
                                     "rate": 0.001, "per_seed": 5}]))
    return rock, gr, G.grow(rock, gr, G.Climate(), t, cell)


def test_a_crystal_cluster_grows_from_seeds_with_memory_only_in_the_band():
    from orrunfx.fields.core.band import SPAN, get

    rock, gr, r = _crystal_run()
    cs = G.crystals(rock, gr[0], 20.0, 0.001)
    assert len(cs) == 20 and r.layers[0]["thickest"] == pytest.approx(max(c.length for c in cs))
    g = r.field
    # each crystal's tip is solid and is quartz
    tips = np.asarray([c.base + c.axis * 0.9 * c.length for c in cs])
    d, owner = g.evaluate(tips)
    assert np.all(d < 0)
    assert {g.tags[g.shape_parts()[o]]["material"] for o in owner} == {"quartz"}
    # memory: every stored tile holds part of the new surface's band, none of the volume
    st = get(r.layers[0]["band"])
    band = 3 * 0.001
    diag = math.sqrt(3) * SPAN * 0.001
    for k in st.tiles:
        v = st.vertices(k).reshape(-1, 3)
        assert np.abs(g.distance(v)).min() <= band + diag
    tile_bytes = 512 * 4
    area = sum(2 * math.pi * c.width * c.length * 1.2 for c in cs) + 4 * math.pi * 0.05 ** 2 * 0  # crystal skins
    assert len(st.tiles) * tile_bytes < 64 * tile_bytes * area / (SPAN * 0.001) ** 2  # follows surface, not volume
    # a crystal grows longer with time
    _, _, early = _crystal_run(t=5.0)
    assert early.layers[0]["thickest"] < 0.5 * r.layers[0]["thickest"]
    assert r.layers[0]["mass"] > early.layers[0]["mass"] > 0


def test_frames_are_repeatable_and_order_free():
    _, _, a = _crystal_run(t=12.0)
    _, _, b = _crystal_run(t=12.0)
    assert a.layers[0]["band"] == b.layers[0]["band"]  # content id of the tiles
    # the same digest in a fresh process (no caches, nothing carried over)
    code = ("import json;from orrunfx.fields import grow as G;from orrunfx.fields.model import FieldModel;"
            "r=FieldModel.build('rock',{'kind':'sphere','radius':0.05});"
            "g=G.parse_growth(json.dumps([{'kind':'crystals','material':'quartz','count':4,'seed':3,'rate':0.001,"
            "'per_seed':5}]));print(G.grow(r,g,G.Climate(),12.0,0.001).layers[0]['band'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == a.layers[0]["band"]


def _grow_scene(growth, **params):
    e = Engine()
    e.create_node("field_box", "plate_shape", {"size": [0.1, 0.1, 0.02]})
    e.create_node("field_material", "plate", {"material": "steel"})
    e.connect("plate_shape", "field", "plate", "field")
    e.create_node("field_grow", "weather", {"growth": json.dumps(growth), **params})
    e.connect("plate", "field", "weather", "field")
    return e


def test_field_grow_node_jumping_to_a_frame_gives_what_playing_does():
    e = _grow_scene([{"kind": "ice", "rate": 0.005 / 60.0}, {"kind": "rust", "rate": 1e-5}])
    fps = e.scene.settings.fps
    jump = e.field("weather", frame=48.0)
    for fr in (1.0, 12.0, 30.0, 48.0):
        played = e.field("weather", frame=fr)
    assert played.key() == jump.key()
    P = _face_points(0.05, 0.05, 0.01, 3)
    h = _thickness(jump, P, [0, 0, 1])
    t = 48.0 / fps
    assert h == pytest.approx(t * (0.005 / 60.0 + 2 * 1e-5), rel=0.1)  # ice on the rust
    parts = {jump.tags[p]["material"] for p in jump.tags}
    assert parts == {"steel", "rust", "ice"}


def test_field_grow_command_adds_growth_and_refuses_bad_ones():
    e = _grow_scene([])
    out = e.field_grow("weather", "crystals", material="salt", count=3, seed=1, rate=0.001)
    assert out["growths"] == 1
    entry = json.loads(e.scene.graph["nodes"]["weather"]["params"]["growth"])[0]
    assert entry["kind"] == "crystals" and entry["material"] == "salt"
    with pytest.raises(CommandError):
        e.field_grow("weather", "lava")
    with pytest.raises(CommandError):
        e.field_grow("weather", "crystals", material="gold", count=2)
    with pytest.raises(CommandError):
        e.field_grow("plate", "ice")
    with pytest.raises(FieldError):
        G.parse_growth('[{"kind": "ice", "colour": 1}]')


def test_grown_ice_is_a_part_of_its_own_for_field_to_physical():
    from orrunfx.fields.physical import to_physical

    f = _box(material="steel")
    r = G.grow(f, G.parse_growth(json.dumps([{"kind": "ice", "rate": 0.005 / 60.0}])), G.Climate(), 60.0, 0.002)
    m = to_physical(r.field, prefix="x_", resolution=32, pieces=1, joint="none")
    ice = [b for b in m.breakables if b.material == "ice"]
    assert len(ice) == 1 and ice[0].name == "x_grow_ice0"
    pts = np.asarray(ice[0].points, np.float64).reshape(-1, 3)
    hi = pts.max(0)
    assert hi[2] == pytest.approx(0.015, abs=0.002)  # what the ice collides with: 5 mm over the plate


def test_viewport_draws_each_layer_in_its_material_colour():
    from orrunfx.app import geo_overlay as O

    e = _grow_scene([{"kind": "rust", "rate": 1e-4, "start": -20.0}])
    e.create_node("field_to_mesh", "mesh", {"resolution": 48})
    e.connect("weather", "field", "mesh", "field")
    geo = e.geometry("mesh")
    m = O.build(geo, "mesh")
    # the rust covers the steel plate all round: every face is rust, drawn in rust's colour
    assert [(r[1], r[2]) for r in m.material_runs] == [(len(m.tris), O.material_rgb("rust"))]
    assert len(m.tri_shape) == len(m.tris)
    # two materials: sorted into one run each, the shape lookup moved with the triangles
    tags = np.asarray(["steel", "rust", "", "steel", "rust"], object)
    m2 = O.OverlayMesh(tris=np.arange(15, dtype=np.uint32).reshape(5, 3), tri_shape=np.asarray(list("abcde"), object))
    O._material_runs(m2, tags)
    assert [(a, c) for a, c, _ in m2.material_runs] == [(0, 1), (1, 2), (3, 2)]
    assert m2.material_runs[0][2] is None and m2.material_runs[1][2] == O.material_rgb("rust")
    assert list(m2.tri_shape) == ["c", "b", "e", "a", "d"] and m2.tris[1, 0] == 3


def test_two_rusts_stack_and_quartz_tips_reach_their_length():
    s = _box("s", (0.06, 0.04, 0.04), material="steel")
    one = G.grow(s, G.parse_growth('[{"kind": "rust", "rate": 1e-6}]'), G.Climate(), 1000.0, 0.001)
    two = G.grow(s, G.parse_growth('[{"kind": "rust", "rate": 5e-7}, {"kind": "rust", "rate": 5e-7}]'),
                 G.Climate(), 1000.0, 0.001)
    P = np.asarray([[0.0, 0.0, 0.02]])
    assert _thickness(two.field, P, [0, 0, 1]) == pytest.approx(_thickness(one.field, P, [0, 0, 1]), abs=2e-5)
    assert sum(x["mass"] for x in two.layers) == pytest.approx(one.layers[0]["mass"], rel=0.02)
    with pytest.raises(FieldError):
        G.parse_growth('[{"kind": "ice", "name": "a"}, {"kind": "frost", "name": "a"}]')
    c = G.Crystal(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.01, 0.001, False)
    zs = np.linspace(0.0, 0.012, 1201)
    on_axis = c.distance(np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], -1))
    assert zs[on_axis < 0].max() == pytest.approx(0.01, abs=2e-5)  # the apex is at the crystal's length
