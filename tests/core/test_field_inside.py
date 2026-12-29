# SPDX-License-Identifier: GPL-3.0-or-later
"""Inner structure of field parts (docs/FIELD_MODELING.md, FS5): rings and layers on every new face, rings that
guide wood cracks, hulls with ribs, rebar and cores as parts of their own."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.destruction.build import bonds_for, break_up, inside_of
from orrunfx.fields.inside import bond_stress, pattern_value

RES = 64


def _log(e: Engine, ring=0.008, radius=0.12, length=0.8, then=None) -> str:
    """An oak log lying along X with growth rings round its middle; ``then`` = a node wired after the rings."""
    e.create_node("field_cylinder", "log_shape", {"radius": radius, "height": length, "rotation": [0, 90, 0],
                                                  "center": [0, 0, 0.5]})
    e.create_node("field_material", "log", {"material": "oak"})
    e.connect("log_shape", "field", "log", "field")
    e.create_node("field_inside", "rings", {"kind": "rings", "spacing": ring})
    e.connect("log", "field", "rings", "field")
    if then:
        e.create_node(*then)
        e.connect("rings", "field", then[1], "field")
        return then[1]
    return "rings"


def _iso_error(V: np.ndarray, T: np.ndarray, value: np.ndarray, exact) -> tuple[float, int]:
    """Ring lines drawn from the per-point value (linear across each triangle, as the viewport and renders
    draw them): the largest gap, in ring numbers, between a drawn ring line and where the ring really is,
    and how many different rings were drawn."""
    worst, rings = 0.0, set()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = T[:, i], T[:, j]
        va, vb = value[a], value[b]
        ka, kb = np.floor(va), np.floor(vb)
        cross = ka != kb
        if not cross.any():
            continue
        k = np.maximum(ka, kb)[cross]  # the whole ring number between them
        t = (k - va[cross]) / (vb[cross] - va[cross])
        x = V[a[cross]] + t[:, None] * (V[b[cross]] - V[a[cross]])
        worst = max(worst, float(np.max(np.abs(exact(x) - k))))
        rings |= {int(q) for q in k}
    return worst, len(rings)


def test_a_log_broken_in_two_shows_its_rings_where_the_ring_field_says():
    e = Engine()
    name = _log(e)
    e.field_to_physical(name, resolution=RES, pieces=2)
    b = e.scene.breakables[-1]
    spec = inside_of(b)
    assert spec["kind"] == "rings" and spec["axis"] == pytest.approx([1, 0, 0], abs=1e-6)
    assert np.hypot(spec["origin"][1], spec["origin"][2] - 0.5) < 0.004  # the pith is the log's middle
    fr = break_up(b)
    assert len(fr.pieces) == 2
    (fc,) = fr.facets
    assert abs(fc.normal[0]) < 1e-6  # split along the grain, through the pith: half logs
    cell = 0.8 / RES
    for p in fr.pieces:
        V = p.vertices + p.centre
        T = p.faces[p.interior]
        val = pattern_value(spec, V)
        worst, rings = _iso_error(V, T, val, lambda x: pattern_value(spec, x))
        assert worst * spec["spacing"] <= cell  # every ring line within one cell of the ring field
        assert rings >= int(0.12 / 0.008) - 1  # and all of them show, pith to bark


def test_a_saw_cut_across_the_log_shows_rings_that_move_with_the_log():
    e = Engine()
    name = _log(e, then=("field_transform", "moved", {"translate": [0.3, 0.2, 0.1], "rotate": [0, 0, 90]}))
    e.create_node("field_half_space", "saw", {"rotation": [-90, 0, 0], "center": [0.3, 0.25, 0.6]})
    e.create_node("field_boolean", "cut", {"mode": "subtract"})
    e.connect(name, "field", "cut", "a")
    e.connect("saw", "field", "cut", "b")
    e.create_node("field_to_mesh", "mesh", {"resolution": 96})
    e.connect("cut", "field", "mesh", "field")
    g = e.geometry("mesh")
    V = np.asarray(g.P, float)
    ins = np.asarray(g.attrib("point", "inside")).ravel()
    # the log now lies along Y through (0.3, 0.2, 0.6): rings are the distance from that line
    def exact(x):
        return np.hypot(x[:, 0] - 0.3, x[:, 2] - 0.6) / 0.008
    on_cut = np.abs(V[:, 1] - 0.25) < 1e-6  # the saw's face: from the cut's own shape
    assert on_cut.sum() > 50
    assert np.allclose(ins[on_cut], exact(V[on_cut]), atol=1e-6)
    T = g.triangles()[0]
    flat = T[np.all(on_cut[T], axis=1)]
    worst, rings = _iso_error(V, flat, ins, exact)
    assert worst * 0.008 <= 0.8 * 1.2 / 96 and rings >= 13


def test_rings_guide_wood_cracks_along_rays_and_ring_boundaries():
    e = Engine()
    name = _log(e, ring=0.01)
    e.field_to_physical(name, resolution=RES, pieces=24)
    b = e.scene.breakables[-1]
    spec, fr = inside_of(b), break_up(b)
    o, a = np.asarray(spec["origin"]), np.asarray(spec["axis"])
    along, guided = 0.0, 0.0
    for fc in fr.facets:
        n = np.asarray(fc.normal)
        if abs(n @ a) > 0.5:  # across the grain: the log snapping, not splitting
            continue
        d = np.asarray(fc.centre) - o
        rad = d - (d @ a) * a
        rhat = rad / np.linalg.norm(rad)
        tang = np.cross(a, rhat)
        x = np.linalg.norm(rad) / spec["spacing"]
        radial = abs(n @ tang) > 0.97
        shake = abs(n @ rhat) > 0.9 and abs(x - round(x)) < 0.5 * (0.8 / RES) / spec["spacing"] + 0.15
        along += fc.area
        guided += fc.area * (radial or shake)
    assert along > 0 and guided / along >= 0.9
    bonds = bonds_for(b, fr, 0, None)
    from orrunfx.destruction.build import RADIAL_SPLIT, RING_SHAKE
    from orrunfx.destruction.materials import structural

    m = structural("oak")
    share = {round(bd.tension / (m.tensile * bd.area * b.strength), 4) for bd in bonds}
    assert round(RADIAL_SPLIT * m.cross_grain, 4) in share  # radial splits open first ...
    assert round(RING_SHAKE * m.cross_grain, 4) in share  # ... and ring shakes


def test_stone_layers_count_across_the_bedding():
    e = Engine()
    e.create_node("field_box", "slab_shape", {"size": [0.6, 0.4, 0.3], "center": [0, 0, 0.15]})
    e.create_node("field_material", "slab", {"material": "stone"})
    e.connect("slab_shape", "field", "slab", "field")
    e.create_node("field_inside", "beds", {"kind": "layers", "axis": [0, 0, 1], "spacing": 0.05})
    e.connect("slab", "field", "beds", "field")
    e.create_node("field_to_mesh", "mesh", {"resolution": 48})
    e.connect("beds", "field", "mesh", "field")
    g = e.geometry("mesh")
    V = np.asarray(g.P, float)
    assert np.allclose(np.asarray(g.attrib("point", "inside")).ravel(), (V[:, 2] - 0.15) / 0.05, atol=1e-6)


def _hull(e: Engine, spacing=0.1, wall=0.01, rib=0.008):
    e.create_node("field_box", "hull_shape", {"size": [1.0, 0.3, 0.2], "center": [0, 0, 0.2], "corner_radius": 0.03})
    e.create_node("field_material", "hull", {"material": "aluminium"})
    e.connect("hull_shape", "field", "hull", "field")
    e.create_node("field_inside", "frames", {"kind": "ribs", "spacing": spacing, "size": rib, "wall": wall})
    e.connect("hull", "field", "frames", "field")


def test_a_cut_hull_shows_its_ribs():
    e = Engine()
    _hull(e)
    f = e.field("frames")
    assert f.tags["hull"]["root"] == "frames"  # the hull part owns its ribs
    # cut away the top half: the cut faces cross the walls and every rib
    e.create_node("field_to_mesh", "mesh", {"resolution": 200, "bounds": "box", "bounds_min": [-0.6, -0.2, 0.05],
                                            "bounds_max": [0.6, 0.2, 0.2]})
    e.connect("frames", "field", "mesh", "field")
    g = e.geometry("mesh")
    V = np.asarray(g.P, float)
    T = g.vertex_point.reshape(-1, 3)  # triangles
    shape = np.asarray(g.attrib("prim", "shape")).ravel()
    part = np.asarray(g.attrib("prim", "part")).ravel()
    cen = V[T].mean(axis=1)
    cell = 1.2 / 200
    on_cut = np.abs(cen[:, 2] - 0.2) < 1e-6
    # inside the walls, the cut crosses solid only where a rib is: 9 ribs, 0.1 apart, centred along the hull,
    # each 8 mm thick, every one within one cell of its place
    inner = on_cut & (np.abs(cen[:, 1]) < 0.15 - 0.01 - 2 * cell) & (np.abs(cen[:, 0]) < 0.5 - 0.01 - 2 * cell)
    xs = cen[inner, 0]
    nearest = np.round(xs / 0.1)
    assert sorted(set(nearest.astype(int).tolist())) == list(range(-4, 5))
    assert np.all(np.abs(xs - 0.1 * nearest) <= 0.004 + cell)
    assert set(part[shape == "frames"]) == {"hull"}  # the ribs' own faces are the hull's metal
    # the inside is hollow between the ribs
    f = e.field("frames")
    assert f.distance(np.array([[0.05, 0.0, 0.2]]))[0] > 0  # between two ribs: air
    assert f.distance(np.array([[0.1, 0.0, 0.2]]))[0] < 0  # in a rib


def test_a_hull_with_no_ribs_is_a_hollow_chamber_and_bad_walls_are_refused():
    e = Engine()
    _hull(e, spacing=0.0)
    f = e.field("frames")
    assert f.distance(np.array([[0.1, 0.0, 0.2]]))[0] > 0
    assert f.distance(np.array([[0.1, 0.0, 0.105]]))[0] < 0  # the floor, 1 cm thick
    e.set_node_param("frames", "wall", 0.2)
    with pytest.raises(CommandError, match="as thick as the part"):
        e.field_to_physical("frames")


def test_rebar_bars_are_steel_parts_cast_into_the_concrete_with_their_bond():
    e = Engine()
    e.create_node("field_box", "beam_shape", {"size": [1.2, 0.2, 0.2], "center": [0, 0, 1.0]})
    e.create_node("field_material", "beam", {"material": "concrete"})
    e.connect("beam_shape", "field", "beam", "field")
    e.create_node("field_inside", "rebar", {"kind": "rebar", "spacing": 0.1, "size": 0.016, "wall": 0.03})
    e.connect("beam", "field", "rebar", "field")
    f = e.field("rebar")
    bars = sorted(q for q, t in f.tags.items() if "bar" in t)
    assert len(bars) == 4 and all(f.tags[q]["material"] == "steel" for q in bars)
    # each bar keeps its cover: 3 cm of concrete over the steel on every side and at the ends
    for q in bars:
        n = f.nodes[f.tags[q]["root"]]
        c = np.asarray(n["transform"]["translate"])
        side = 0.1 - (np.abs(c[1:] - [0.0, 1.0]) + 0.008)
        assert np.all(side == pytest.approx(0.03, abs=2e-3))
        assert 0.6 - 0.5 * n["height"] == pytest.approx(0.03, abs=2e-3)
    out = e.field_to_physical("rebar", resolution=96, pieces=24)
    assert {p["name"] for p in out["parts"]} >= {f"rebar_{q}" for q in bars}
    js = {j.name: j for j in e.scene.joints}
    j = js[f"rebar_{bars[0]}+beam"]
    length = f.tags[bars[0]]["bar"]["length"]
    assert j.kind == "fixed" and j.break_force == pytest.approx(bond_stress(3.0e7) * np.pi * 0.016 * length)
    assert bond_stress(3.0e7) == pytest.approx(13.69e6, rel=1e-3)  # fib MC2010, C30
    concrete = next(b for b in e.scene.breakables if b.material == "concrete")
    # the concrete has the bars' holes: nothing of it sits where the steel is
    from orrunfx.destruction.build import world_mesh
    from orrunfx.destruction.fracture import winding_inside

    V, F = world_mesh(concrete)
    axis = np.asarray(f.nodes[f.tags[bars[0]]["root"]]["transform"]["translate"])
    probe = axis + np.array([[x, 0, 0] for x in np.linspace(-0.5, 0.5, 11)])
    assert not winding_inside(probe, V, F).any()


def test_a_cable_core_is_its_own_part_and_shows_at_its_cut_ends():
    e = Engine()
    e.create_node("field_cylinder", "cable_shape", {"radius": 0.02, "height": 0.5})
    e.create_node("field_material", "jacket", {"material": "aluminium"})
    e.connect("cable_shape", "field", "jacket", "field")
    e.create_node("field_inside", "core", {"kind": "core", "size": 0.016, "material": "steel"})
    e.connect("jacket", "field", "core", "field")
    e.create_node("field_to_mesh", "mesh", {"resolution": 128})
    e.connect("core", "field", "mesh", "field")
    g = e.geometry("mesh")
    V = np.asarray(g.P, float)
    T = g.vertex_point.reshape(-1, 3)  # triangles
    mat = np.asarray(g.attrib("prim", "material")).ravel()
    cen = V[T].mean(axis=1)
    end = np.abs(cen[:, 2] - 0.25) < 1e-6
    r = np.hypot(cen[end, 0], cen[end, 1])
    assert np.all(mat[end][r < 0.008 - 0.002] == "steel")
    assert np.all(mat[end][r > 0.008 + 0.002] == "aluminium")


def test_rings_need_a_material_and_bad_insides_are_refused():
    e = Engine()
    e.create_node("field_box", "box", {"size": [0.3, 0.3, 0.3]})
    e.create_node("field_inside", "rings", {"kind": "rings"})
    e.connect("box", "field", "rings", "field")
    with pytest.raises(CommandError, match="Physical Material"):
        e.field_to_physical("rings")
    with pytest.raises(CommandError, match="spacing"):
        e.create_object("breakable", "bad", inside=json.dumps({"kind": "rings", "origin": [0, 0, 0],
                                                                "axis": [1, 0, 0], "spacing": 0}))


@pytest.mark.usefixtures("vulkan")
def test_usd_pieces_carry_the_ring_number(tmp_path):
    pxr = pytest.importorskip("pxr")
    e = Engine()
    spec = {"kind": "rings", "origin": [0, 0, 0], "axis": [1, 0, 0], "spacing": 0.01}
    e.create_object("breakable", "post", position=[0, 0, 0.5], half_extents=[0.4, 0.1, 0.1], material="oak",
                    pieces=4, grain=[1, 0, 0], inside=json.dumps(spec))
    e.start_recording()
    e.step(frames=1)
    out = e.export_cache(str(tmp_path / "c.usda"))
    stage = pxr.Usd.Stage.Open(out["path"])
    geo = next(p for p in stage.Traverse() if p.GetName() == "geo")
    vals = np.array(pxr.UsdGeom.PrimvarsAPI(geo).GetPrimvar("inside").Get())
    pts = np.array(pxr.UsdGeom.Mesh(geo).GetPointsAttr().Get())
    assert len(vals) == len(pts) and vals.max() > 5


def test_a_box_breakable_with_rings_through_it_splits_round_its_pith():
    e = Engine()
    spec = {"kind": "rings", "origin": [0, 0, 0], "axis": [1, 0, 0], "spacing": 0.01}
    e.create_object("breakable", "post", position=[0, 0, 0.5], half_extents=[0.4, 0.1, 0.1], material="oak",
                    pieces=12, inside=json.dumps(spec))
    b = e.scene.breakables[-1]
    fr = break_up(b)
    o = np.array([0.0, 0.0, 0.5])
    radial = [fc for fc in fr.facets if abs(fc.normal[0]) < 1e-6 and abs(np.asarray(fc.normal) @ (fc.centre - o)) < 1e-6]
    assert len(fr.pieces) >= 8 and len(radial) >= 6  # planes through the pith, all the way round
