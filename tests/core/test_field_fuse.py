# SPDX-License-Identifier: GPL-3.0-or-later
"""FS3 morphing and fusing (docs/FIELD_MODELING.md): hot parts weld into one, liquid metal cools and sets into a
part of the same mass, ice coats a part following its surface, and two fields morph with their volume kept."""

import math

import numpy as np
import pytest

pytest.importorskip("splatchar.model.band")

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.destruction.materials import structural
from orrunfx.fields import fuse as U
from orrunfx.fields.mesh import mesh_field
from orrunfx.fields.model import FieldError, FieldModel

STEEL = structural("steel")
AL = structural("aluminium")


def mesh(f, res=128):
    lo, hi = f.bounds()
    V, Q, cell = mesh_field(f.distance, f.gradient, lo, hi, res)[:3]
    return V, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), cell


def volume(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def pieces(V, T) -> int:
    parent = np.arange(len(V))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(i) for i in np.unique(T)})


def closed(T) -> bool:
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(n == 2))


def t_joint(gap=0.0005):
    base = FieldModel.build("base", {"kind": "box", "size": [0.2, 0.2, 0.02]})
    web = FieldModel.build("web", {"kind": "box", "size": [0.02, 0.2, 0.1],
                                   "transform": {"translate": [0.0, 0.0, 0.01 + gap + 0.05]}})
    return base, web


# -- welds ------------------------------------------------------------------------------------------------
def test_gate_two_hot_plates_weld_into_one_closed_piece_with_the_seam_their_heat_makes():
    base, web = t_joint()
    f, r = U.weld(base, web, "weld", 1500.0, STEEL, 1500.0, STEEL, 2.0)
    alpha = STEEL.conductivity / (STEEL.density * STEEL.specific_heat)
    s = (1500.0 / STEEL.melting_point - U.WELD_START) / (1 - U.WELD_START)
    reach = min(2 * math.sqrt(alpha * 2.0), 0.01)  # the heat's reach, at most half the 2 cm plates' thickness
    assert r == pytest.approx(s * s * (3 - 2 * s) * reach, rel=1e-3)
    V, T, cell = mesh(f)
    assert pieces(V, T) == 1 and closed(T)  # one piece, no gap
    # the seam is a circle of radius r in the inside corner, centred r out from both faces: every mesh vertex on
    # it lies r from that centre, within one cell
    c = np.array([0.01, 0.0, 0.01])
    q = V - c
    on = (q[:, 0] > 0.2 * r) & (q[:, 2] > 0.2 * r) & (q[:, 0] < 0.8 * r) & (q[:, 2] < 0.8 * r)
    on &= np.abs(V[:, 1]) < 0.05
    assert on.sum() >= 10
    got = np.linalg.norm(q[on][:, [0, 2]] - r, axis=1)
    assert np.all(np.abs(got - r) < cell), (got.min(), got.max(), r, cell)


def test_cold_parts_do_not_weld_and_the_seam_grows_with_heat_and_time():
    base, web = t_joint()
    f, r = U.weld(base, web, "cold", 600.0, STEEL, 600.0, STEEL, 10.0)
    assert r == 0.0
    gap = f.distance(np.array([[0.0, y, 0.01025] for y in np.linspace(-0.09, 0.09, 19)]))
    assert np.all(gap > 0)  # the 0.5 mm gap between them stays open
    r1 = U.weld_radius(1400, STEEL, 1400, STEEL, 1.0)
    assert U.weld_radius(1600, STEEL, 1600, STEEL, 1.0) > r1 > 0
    assert U.weld_radius(1400, STEEL, 1400, STEEL, 4.0) == pytest.approx(2 * r1)  # sqrt(time)
    assert U.weld_radius(1783, STEEL, 1783, STEEL, 1e6, cap=0.01) == pytest.approx(0.01)
    # a hot part on a cold one: the contact sits between, nearer the one that takes heat better
    assert 300 < U.contact_temperature(1500, STEEL, 300, AL) < 900
    with pytest.raises(FieldError):
        U.weld_radius(1500, structural("oak"), 1500, STEEL, 1.0)


# -- morphs -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("other", ["bar", "cube"])
def test_gate_a_morph_keeps_its_volume_within_one_percent(other):
    ball = FieldModel.build("ball", {"kind": "sphere", "radius": 0.1})
    b = (FieldModel.build("bar", {"kind": "box", "size": [0.3, 0.08, 0.08], "transform": {"rotate": [0, 0, 30]}})
         if other == "bar" else FieldModel.build("cube", {"kind": "box", "size": [0.1612] * 3}))
    va, vb = volume(*mesh(ball)[:2]), volume(*mesh(b)[:2])
    for t in (0.25, 0.5, 0.75):
        v = volume(*mesh(U.morph(ball, b, t, "m"))[:2])
        assert abs(v / ((1 - t) * va + t * vb) - 1) < 0.01
    plain = volume(*mesh(U.morph(ball, b, 0.5, "p", keep_volume=False))[:2])
    assert abs(plain / (0.5 * (va + vb)) - 1) > 0.015  # the plain in-between loses volume
    ends = U.morph(ball, b, 0.0, "e")
    assert ends.distance(np.array([[0.1, 0, 0]]))[0] == pytest.approx(0.0, abs=1e-9)


# -- ice --------------------------------------------------------------------------------------------------
def statue():
    plinth = FieldModel.build("plinth", {"kind": "box", "size": [0.2, 0.2, 0.05], "round": 0.005})
    body = FieldModel.build("body", {"kind": "sphere", "radius": 0.07, "transform": {"translate": [0, 0, 0.1]}})
    ring = FieldModel.build("ring", {"kind": "torus", "major": 0.06, "minor": 0.015,
                                     "transform": {"translate": [0, 0, 0.18], "rotate": [90, 0, 0]}})
    return FieldModel.build("statue", {"kind": "union", "children": ["plinth", "body", "ring"], "blend": "round",
                                       "radius": 0.01}, [plinth, body, ring])


def test_ice_grows_as_stefan_says():
    ice = structural("ice")
    ste = ice.specific_heat * 20.0 / ice.latent_heat
    lam = U.stefan_lambda(ste)
    assert lam * math.exp(lam * lam) * math.erf(lam) == pytest.approx(ste / math.sqrt(math.pi), rel=1e-9)
    h = U.ice_thickness(253.15, 600.0)
    assert 0.011 < h < 0.014  # about 13 mm in ten minutes at -20 C
    assert U.ice_thickness(253.15, 2400.0) == pytest.approx(2 * h)  # sqrt(time)
    assert U.ice_thickness(280.0, 600.0) == 0.0  # warm parts get none


def test_gate_ice_coating_a_statue_follows_its_surface_within_one_cell():
    s = statue()
    h = U.ice_thickness(253.15, 600.0)
    f, st = U.ice_coat(s, "ice", h, cell=0.002)
    V, T, cell = mesh(f, 160)
    owner = np.array(f.shapes())[f.evaluate(V)[1]]
    coat = owner == "ice:ice"
    assert coat.mean() > 0.99  # the coat covers it all
    err = np.abs(U._exact(s, V[coat]) - h)
    assert err.max() < min(cell, 0.002)
    assert closed(T) and pieces(V, T) == 1
    assert f.shape_parts()[f.shapes().index("ice:ice")] == "ice"
    assert set(f.shape_parts()) == {"", "ice"}  # the statue under it keeps its own (no) material
    assert st["band_bytes"] < 16e6


def test_a_little_water_makes_only_a_little_ice_where_it_landed():
    plate = FieldModel.build("plate", {"kind": "box", "size": [0.2, 0.2, 0.02]})
    rho = structural("ice").density
    spot = np.array([[0.0, 0.0, 0.011]])
    mass = 0.002  # 2 g of water
    f, _ = U.ice_coat(plate, "rime", 0.01, cell=0.001, water=(spot, np.array([mass])), spread=0.01)
    zs = np.linspace(0.0101, 0.02, 2000)
    d = f.distance(np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs]))
    peak = zs[np.argmax(d > 0)] - 0.01
    assert peak == pytest.approx(mass / (2 * math.pi * 0.01 ** 2) / rho, rel=0.1)  # thickest under the spot
    d_far = f.distance(np.array([[0.08, 0.08, 0.0105]]))[0]
    assert d_far > 0  # 8 cm away there is almost none


# -- hardening --------------------------------------------------------------------------------------------
def test_frozen_liquid_becomes_one_solid_of_the_same_mass_at_the_solids_density():
    sp = 0.004
    ax, az = np.arange(0, 0.08, sp), np.arange(0, 0.016, sp)
    pts = np.stack(np.meshgrid(ax, ax, az, indexing="ij"), -1).reshape(-1, 3)
    m = np.full(len(pts), 2375.0 * sp ** 3)  # liquid aluminium
    f, _ = U.solid_from_points(pts, m, AL.density, "ingot", cell=0.001)
    V, T, _ = mesh(f, 160)
    assert pieces(V, T) == 1 and closed(T)
    assert volume(V, T) == pytest.approx(m.sum() / AL.density, rel=0.01)  # it shrank as it set
    with pytest.raises(FieldError):
        U.solid_from_points(np.zeros((0, 3)), np.zeros(0), AL.density, "none")


@pytest.mark.serial
def test_gate_poured_aluminium_cools_and_sets_as_the_energy_balance_says():
    """A thin pool on a cold floor: Biot number 0.04, so the lumped answer holds; the pool sets when the heat
    the floor and walls draw has taken its superheat and latent heat."""
    import warp as wp

    from orrunfx.scene.scene import FluidBlock, Scene, Tank
    from orrunfx.solvers.sph_fluid import SPHFluidSolver

    sp, size, depth, hc, t0, ta = 0.006, 0.048, 0.012, 600.0, 1000.0, 293.15
    s = Scene()
    s.tank = Tank((0, 0, 0), (size, size, 0.1))
    s.fluids.append(FluidBlock("al", (0, 0, 0), (size, size, depth), spacing=sp, density=2375.0, viscosity=0.05,
                               material="aluminium", temperature=t0, convection=0.0, emissivity=0.0, contact=hc))
    f = SPHFluidSolver()
    f.build(s, "cpu")
    x = f.x.numpy()
    touching = sum(int((x[:, k] < 0.75 * sp).sum()) for k in range(3))
    touching += sum(int((size - x[:, k] < 0.75 * sp).sum()) for k in range(2))
    area, mass = touching * sp * sp, f.n * f.mass
    t1 = mass * AL.liquid_specific_heat / (hc * area) * math.log((t0 - ta) / (AL.melting_point - ta))
    t2 = mass * AL.latent_heat / (hc * area * (AL.melting_point - ta))
    fps = 24.0
    sub = max(1, math.ceil(1 / fps / f.max_dt))
    for _ in range(int((t1 + t2) * fps) + 1):
        for _ in range(sub):
            f.step(1 / fps / sub)
        f.end_frame(1 / fps)
    tf = f.freeze_times()
    assert np.median(tf) == pytest.approx(t1 + 0.5 * t2, rel=0.1)  # half has set when half the latent heat left
    assert abs(float(f.e.numpy().mean())) < 0.1 * AL.latent_heat  # the latent heat is gone by t1 + t2
    xs = f.x.numpy()
    for _ in range(sub * 6):  # set particles stay put
        f.step(1 / fps / sub)
    assert np.abs(f.x.numpy()[np.isfinite(tf)] - xs[np.isfinite(tf)]).max() == 0.0
    del wp


# -- nodes and commands -----------------------------------------------------------------------------------
def test_weld_morph_and_ice_nodes_play_over_the_shot():
    e = Engine()
    e.create_node("field_box", "base", {"size": [0.2, 0.2, 0.02]})
    e.create_node("field_box", "web", {"size": [0.02, 0.2, 0.1], "center": [0.0, 0.0, 0.0605]})
    e.create_node("field_weld", "weld", {"start": 1.0})
    e.connect("base", "field", "weld", "a")
    e.connect("web", "field", "weld", "b")
    g = G.Graph(e.scene.graph)
    before = g.evaluate("weld", frame=12)["field"]
    after = g.evaluate("weld", frame=72)["field"]
    assert before.nodes["weld"]["blend"] == "sharp"
    assert after.nodes["weld"]["radius"] == pytest.approx(U.weld_radius(1500, STEEL, 1500, STEEL, 2.0, 0.01), rel=1e-4)
    e.create_node("field_sphere", "ball", {"radius": 0.1})
    e.create_node("field_morph", "morph", {"amount": 0.5})
    e.connect("ball", "field", "morph", "a")
    e.connect("web", "field", "morph", "b")
    m = G.Graph(e.scene.graph).evaluate("morph")["field"]
    assert m.nodes["morph"]["kind"] == "morph" and m.nodes["morph"]["shift"] != 0.0
    e.create_node("field_ice", "ice", {"cell": 0.004})
    e.connect("base", "field", "ice", "field")
    g = G.Graph(e.scene.graph)
    assert g.evaluate("ice", frame=0)["field"].root == "base"  # nothing frozen yet
    iced = g.evaluate("ice", frame=24 * 60)["field"]
    assert "ice" in iced.tags


@pytest.mark.serial
def test_field_harden_from_sim_turns_the_set_liquid_into_a_part():
    e = Engine()
    e.set_tank([0, 0, 0], [0.048, 0.048, 0.1])
    e.create_object("fluid_block", "al", lo=[0, 0, 0], hi=[0.048, 0.048, 0.012], spacing=0.006, density=2375.0,
                    viscosity=0.05)
    e.set_node_param("al", "material", "aluminium")
    e.set_node_param("al", "temperature", 940.0)
    e.set_node_param("al", "contact", 20000.0)
    with pytest.raises(CommandError):
        e.field_harden_from_sim("al", 0.5)  # not a Field From Liquid node
    out = e.field_harden_from_sim(seconds=1.0)
    assert out["written"] and out["frozen"] > 0
    f = G.Graph(e.scene.graph).evaluate(out["node"], frame=24)["field"]
    V, T, _ = mesh(f, 96)
    assert pieces(V, T) >= 1 and closed(T)
    assert volume(V, T) == pytest.approx(out["frozen_kg"] / AL.density, rel=0.03)
    assert f.tags[out["node"]]["material"] == "aluminium"


def test_an_ice_coat_is_its_own_physical_part_and_the_part_under_it_keeps_its_shape():
    from orrunfx.fields.physical import part_field

    plate = FieldModel.build("plate", {"kind": "box", "size": [0.2, 0.2, 0.02]})
    plate = plate.tagged("plate", {"material": "steel", "form": "solid", "thickness": 0.0, "grain": [0, 0, 0]})
    f, _ = U.ice_coat(plate, "ice", 0.006, cell=0.002)
    steel, ice = part_field(f, "plate"), part_field(f, "ice")
    top = np.array([[0.0, 0.0, 0.013]])  # in the ice, 3 mm over the steel
    assert steel.distance(top)[0] == pytest.approx(0.003, abs=5e-4)  # the steel part has no ice on it
    assert ice.distance(top)[0] < 0 and ice.distance(np.zeros((1, 3)))[0] > 0  # the ice is the coat only
