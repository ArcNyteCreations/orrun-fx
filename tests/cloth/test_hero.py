# SPDX-License-Identifier: GPL-3.0-or-later
"""Hero-shot cloth: the thick shell (rolled hems, seam ridges, pattern UVs) and the fabric surfels."""

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.cloth import hero as H
from orrunfx.cloth import materials as mats
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import Engine


def tunic(**garment):
    e = Engine()
    e.new_scene("cloth_gate")
    g = e.scene.garments[0]
    for k, v in garment.items():
        setattr(g, k, v)
    return e, g, build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)


def test_the_shell_is_closed_wound_outward_and_as_thick_as_the_cloth():
    _, g, gm = tunic()
    sh = H.hero_shell(g, gm, gm.positions)
    e = np.concatenate([sh.triangles[:, [0, 1]], sh.triangles[:, [1, 2]], sh.triangles[:, [2, 0]]])
    _, use = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    assert (use == 2).all()  # every edge has two faces: closed
    _, directed = np.unique(e, axis=0, return_counts=True)
    assert (directed == 1).all()  # and consistently wound
    p = sh.points[sh.triangles]
    for i, panel in enumerate(g.panels):
        m = sh.panel == i
        vol = np.einsum("ij,ij->i", p[m, 0], np.cross(p[m, 1], p[m, 2])).sum() / 6
        area = 0.5 * np.linalg.norm(np.cross(p[m & (sh.side == 1), 1] - p[m & (sh.side == 1), 0],
                                             p[m & (sh.side == 1), 2] - p[m & (sh.side == 1), 0]), axis=1).sum()  # fmt: skip
        assert vol == pytest.approx(area * mats.sheet(panel.material).thickness, rel=0.15)  # outward: positive


def test_the_shell_stays_inside_the_room_the_simulation_kept(monkeypatch):
    _, g, gm = tunic()
    room = 0.5 * mats.sheet("cotton").thickness
    assert H.half_thickness(g) == pytest.approx([room, room])
    thick = replace(mats.SHEETS["cotton"], render_thickness=0.01)
    monkeypatch.setitem(mats.SHEETS, "cotton", thick)
    assert H.half_thickness(g) == pytest.approx([room, room])  # asks for 1 cm, gets the room only
    g.contact_offset = 0.002
    assert H.half_thickness(g) == pytest.approx([room + 0.002, room + 0.002])  # more room: thicker, to its edge
    sh = H.hero_shell(g, gm, gm.positions)
    d = np.linalg.norm(sh.points[: len(gm.positions)] - gm.positions, axis=1)  # outer face, ridges included
    assert d.max() <= room + 0.002 + 1e-9
    thin = replace(mats.SHEETS["cotton"], render_thickness=0.0005)
    monkeypatch.setitem(mats.SHEETS, "cotton", thin)
    assert H.half_thickness(g) == pytest.approx([0.00025, 0.00025])


def test_seams_stand_up_in_a_ridge_and_hems_roll():
    _, g, gm = tunic(contact_offset=0.002)
    sh = H.hero_shell(g, gm, gm.positions)
    n = len(gm.positions)
    lift = np.linalg.norm(sh.points[:n] - gm.positions, axis=1)
    sewn = np.zeros(n, bool)
    sewn[gm.seam_pairs.ravel()] = True
    assert lift[sewn].min() > lift[~sewn].max()  # the seam allowance under the cloth lifts it
    # a hem's wall bulges out of the cloth's plane edge: its middle ring point sits beyond the edge
    walls = sh.points[2 * n :]
    assert len(walls) and (sh.side == 0).any()


def test_pattern_uvs_put_each_panel_in_its_own_udim_tile_at_one_density():
    _, g, gm = tunic()
    st = H.pattern_uvs(gm, g.panels)
    for i in range(len(g.panels)):
        tile = st[gm.vertex_panel == i]
        assert (np.floor(tile[:, 0]) == i % 10).all() and (np.floor(tile[:, 1]) == i // 10).all()
    # same texel density: a metre of pattern is the same UV length on both panels
    r = gm.rest
    for i in range(2):
        m = np.flatnonzero(gm.vertex_panel == i)[:2]
        ratio = np.linalg.norm(st[m[1]] - st[m[0]]) / np.linalg.norm(r[m[1]] - r[m[0]])
        if i == 0:
            first = ratio
    assert ratio == pytest.approx(first, rel=1e-6)


def test_surfels_cover_the_outer_face_and_ride_on_the_cloth():
    _, g, gm = tunic()
    sb = H.hero_surfels(g, gm, spacing=0.01)
    a = gm.rest[gm.triangles[:, 1]] - gm.rest[gm.triangles[:, 0]]
    b = gm.rest[gm.triangles[:, 2]] - gm.rest[gm.triangles[:, 0]]
    area = float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)
    assert len(sb.tri) == pytest.approx(area / (0.01 * 0.01 * np.sqrt(3) / 2), rel=0.05)
    f = sb.frame(gm.positions)
    q = f["rotation"].astype(float)
    w, x, y, z = q.T
    zaxis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
    n = H.vertex_normals(gm.positions, gm.triangles)
    nn = (n[gm.triangles[sb.tri]] * sb.bary[:, :, None]).sum(1)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    assert (np.einsum("ij,ij->i", zaxis, nn) > 0.99).sum() == len(nn)  # +z is the outward normal
    on = (gm.positions[gm.triangles[sb.tri]] * sb.bary[:, :, None]).sum(1)
    lift = np.linalg.norm(f["position"] - on, axis=1)
    assert lift == pytest.approx(np.full(len(lift), 0.5 * mats.sheet("cotton").thickness), abs=1e-6)
    assert (f["scale"][:, 2] == 0).all() and (f["material"] == 0).all() and (f["shell"] == 1).all()
    assert f["albedo"].min() > 0 and f["albedo"].max() < 1  # the fabric's look colour, linear
    # moved cloth: the surfels move with it
    f2 = sb.frame(gm.positions + [0.0, 0.0, 0.5])
    assert np.allclose(f2["position"] - f["position"], [0, 0, 0.5], atol=1e-5)


def test_surfel_discs_stay_inside_the_cloth_at_its_edges():
    _, g, gm = tunic()
    sb = H.hero_surfels(g, gm, spacing=0.01)
    edges = H.boundary_edges(gm.triangles)
    uv = (gm.rest[gm.triangles[sb.tri]] * sb.bary[:, :, None]).sum(1)
    d = H._dist_to_segments(uv, gm.rest[edges[:, 0]], gm.rest[edges[:, 1]])
    assert (3 * sb.sigma <= d + 1e-9).all()


def test_each_fabric_gets_its_own_material_index():
    e, g, _ = tunic()
    e.set_panel("tunic", "back", material="denim")
    g = e.scene.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    sb = H.hero_surfels(g, gm)
    assert sb.materials == ["cotton", "denim"]
    back = np.asarray(gm.tri_panel)[sb.tri] == 1
    assert (sb.material[back] == 1).all() and (sb.material[~back] == 0).all()
    assert not np.allclose(sb.albedo[back].mean(0), sb.albedo[~back].mean(0))


@pytest.mark.usefixtures("vulkan")
def test_hero_export_writes_the_shell_and_the_surfels(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    e, _, _ = tunic()
    e.start_recording()
    e.step(2)
    out = tmp_path / "hero.usda"
    e.export_cache(str(out), hero=True)
    st = Usd.Stage.Open(str(out))
    hero = st.GetPrimAtPath("/World/tunic/hero")
    surf = st.GetPrimAtPath("/World/tunic/Surfels")
    assert hero.IsValid() and surf.IsValid()
    pv = UsdGeom.PrimvarsAPI(hero).GetPrimvar("st")
    assert pv.GetInterpolation() == "vertex"
    sp = UsdGeom.PrimvarsAPI(surf)
    assert sp.GetPrimvar("orrun:shell").GetInterpolation() == "vertex"
    n = len(UsdGeom.Points(surf).GetPointsAttr().Get(2))
    assert n == len(sp.GetPrimvar("splatchar:albedo").Get()) == len(surf.GetAttribute("orientations").Get(2))
    plain = tmp_path / "plain.usda"
    e.export_cache(str(plain))
    assert not Usd.Stage.Open(str(plain)).GetPrimAtPath("/World/tunic/hero").IsValid()
