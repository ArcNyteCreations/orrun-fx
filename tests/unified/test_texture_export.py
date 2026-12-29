# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture export (unified.texture_export): a brick store's tiles baked onto F6 quad-mesh UVs and written as glTF,
USD and MaterialX OpenPBR. Checked by reading the files back with the app's own glTF importer (colour.load_gltf,
materials.load_maps / shading_frames): the maps at random surface points must match what the store holds there."""

import dataclasses
import json

import numpy as np
import pytest
from orrunfx.fields.model import FieldModel
from orrunfx.unified import bricks as B
from orrunfx.unified import colour as C
from orrunfx.unified import materials as M
from orrunfx.unified import quadmesh as QM
from orrunfx.unified import texture_export as TE

from orrunfx.look.openpbr import OpenPBR, read_mtlx


def _colour(q):
    return np.stack([128 + 250 * q[:, 0], 128 + 300 * q[:, 1], 100 + 400 * q[:, 2]], 1)


def _bent(q, n):
    """A normal tilted by a ripple along x (unit, world)."""
    t = np.cross(n, [0.0, 0.0, 1.0]) + np.cross(n, [0.0, 1.0, 0.0])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    out = n + 0.35 * np.sin(14 * q[:, 0:1]) * t
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def prop(tmp_path_factory):
    m = FieldModel.build("box", {"kind": "box", "size": [0.6, 0.4, 0.3], "round": 0.05})
    lo, hi = m.bounds()
    st = B.BrickStore.from_field(m, float(np.max(hi - lo)) / 64)
    qm = QM.remesh(st, m, faces=800)
    # dense surface samples from the mesh, projected onto the field
    rng = np.random.default_rng(1)
    em = TE.export_mesh(qm)
    k = 400_000
    t = rng.integers(0, len(em.tris), k)
    r1, r2 = np.sqrt(rng.random(k)), rng.random(k)
    w = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
    p = np.einsum("nk,nkc->nc", w, em.P[em.tris[t]])
    for _ in range(3):
        p = p - st.distance(p)[:, None] * st.normal(p)
    n = st.normal(p)
    f = B.facing_of(n)
    st.bake_tiles(B.TileChannel("colour", "bc7", 8), p, f, _colour(p))
    st.bake_tiles(B.TileChannel("roughmetal", "bc5", 8, "linear"), p, f,
                  np.stack([40 + 400 * np.abs(p[:, 0]), 255 * (p[:, 2] > 0), np.zeros(len(p))], 1))
    nb = _bent(p, n)
    ax = np.array([[1, 2], [0, 2], [0, 1]])[f // 2]
    rr = np.arange(len(f))
    sgn = np.where(f % 2 == 0, 1.0, -1.0)
    na = np.stack([nb[rr, ax[:, 0]], nb[rr, ax[:, 1]], sgn * nb[rr, f // 2]], 1)
    st.bake_tiles(B.TileChannel("normal", "bc5", 8, "normal-axis", (128.0, 128.0, 255.0)), p, f, (na + 1) * 127.5)
    st.bake_tiles(B.TileChannel("emission", "f16", 8, "physical", (0.0, 0.0, 0.0)), p, f,
                  np.clip((p[:, 2:3] + 0.15) / 0.3, 0, 1) * [[2.0, 1.0, 0.5]])
    st.bake_tiles(B.TileChannel("openpbr_mask", "f16", 8, "physical", (1.0, 1.0, 0.0)), p, f,
                  np.stack([np.where(p[:, 0] > 0.25, 0.0, 1.0), np.full(len(p), 0.5), 2.0 * np.sin(10 * p[:, 1])], 1))
    out = TE.export(st, qm, tmp_path_factory.mktemp("export"), "box",
                    surface=OpenPBR(name="box", coat_weight=1.0, specular_ior=1.45), size=512)
    return st, qm, out


UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # the file is Y up, as glTF is; the store is Z up


def _points(path, k=20_000):
    parts = [dataclasses.replace(p, points=p.points @ UP) for p in C.load_gltf(path)]
    s = C.sample(parts, k, np.random.default_rng(2))
    return parts, s


def test_export_writes_every_format(prop):
    _st, _qm, out = prop
    for key in ("gltf", "usd", "mtlx"):
        assert out[key].exists(), key
    g = json.loads(out["gltf"].read_text())
    mat = g["materials"][0]
    assert {"KHR_materials_emissive_strength", "KHR_materials_clearcoat", "KHR_materials_ior"} <= set(g["extensionsUsed"])
    assert mat["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"]["index"] >= 0
    assert mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == pytest.approx(2.0, rel=0.03)
    assert mat["alphaMode"] == "BLEND" and "orrunfx_displacement" in mat["extras"]
    for name in ("box_base_color.png", "box_orm.png", "box_normal.png", "box_emission.png", "box_coat.png",
                 "box_height.png"):
        assert name in out["maps"], name
    (mx,) = read_mtlx(out["mtlx"])
    assert {"base_color", "specular_roughness", "base_metalness", "geometry_opacity", "coat_weight",
            "emission_color"} <= set(mx.textures)
    assert mx.surface.specular_ior == pytest.approx(1.45)
    text = out["mtlx"].read_text()
    assert "normalmap" in text and "displacementshader" in text and "srgb_texture" in text
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(str(out["usd"]))
    mesh = stage.GetPrimAtPath("/root/mesh")
    mat_u, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
    assert mat_u and mat_u.GetSurfaceOutput().HasConnectedSource()
    assert mat_u.GetSurfaceOutput("mtlx").HasConnectedSource()
    assert stage.GetPrimAtPath("/root/material/open_pbr").GetAttribute("info:id").Get() == \
        "ND_open_pbr_surface_surfaceshader"


def test_maps_hold_what_the_store_holds(prop):
    st, _qm, out = prop
    parts, s = _points(out["gltf"])
    n = st.normal(s.p)
    want = st.sample("colour", s.p, n)
    err = s.c - want
    psnr = 10 * np.log10(255**2 / np.mean(err**2))
    assert psnr > 36, psnr
    maps = M.load_maps(out["gltf"])
    orm = C.bilinear(maps["orm"][0].texture, s.uv)
    rm = st.sample("roughmetal", s.p, n)
    assert np.median(np.abs(orm[:, 1] - rm[:, 0])) < 2.0 and np.median(np.abs(orm[:, 2] - rm[:, 1])) < 2.0
    # normals: the tangent-space map, read in the importer's own frames, gives the store's normal
    nt = C.bilinear(maps["normal"][0].texture, s.uv) / 127.5 - 1.0
    fn, ft, fb = M.shading_frames(maps["normal"][0], s.tri, s.bary)
    got = (nt[:, :1] * ft + nt[:, 1:2] * fb + nt[:, 2:3] * fn) @ UP
    got /= np.linalg.norm(got, axis=1, keepdims=True)
    ref = TE.decode_normals(st, st.sample("normal", s.p, n), n)
    ang = np.degrees(np.arccos(np.clip((got * ref).sum(1), -1, 1)))
    assert np.median(ang) < 1.5 and np.percentile(ang, 95) < 6.0, (np.median(ang), np.percentile(ang, 95))
    tilt = np.degrees(np.arccos(np.clip((ref * n).sum(1), -1, 1)))
    assert np.median(tilt) > 5  # the ripple is there to get wrong


def test_float_maps_round_trip(prop):
    st, _qm, out = prop
    parts, s = _points(out["gltf"])
    folder = out["gltf"].parent
    n = st.normal(s.p)
    e = C.bilinear(C.read_image(folder / "box_emission.png"), s.uv) / 255.0
    e = np.where(e <= 0.04045, e / 12.92, ((e + 0.055) / 1.055) ** 2.4) * 2.0  # sRGB, times the strength
    ew = st.sample("emission", s.p, n)
    assert np.median(np.abs(e - ew)) < 0.02
    h16 = TE.read_png16(folder / "box_height.png").astype(np.float64)[..., None]
    g = json.loads(out["gltf"].read_text())["materials"][0]["extras"]["orrunfx_displacement"]
    h = C.bilinear(h16, s.uv)[:, 0] / 65535 * (g["max_mm"] - g["min_mm"]) + g["min_mm"]
    hw = st.sample("openpbr_mask", s.p, n)[:, 2]
    assert np.median(np.abs(h - hw)) < 0.03
