# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported skin keeps its pictures' full detail (docs/plans/import-skin-detail.md): a ball of 10 cm in two materials,
"Head" with pictures twice as fine as "Arm", and Character Creator's settings from a made-up .json."""

from __future__ import annotations

import json

import dressed_body as D
import numpy as np
import pytest
from orrunfx_testing import fbx
from scipy.spatial import KDTree

from orrunfx.character import body_look as BL
from orrunfx.character import cc_look as CC
from orrunfx.character import look_read as LR
from orrunfx.character import scan_skin as SS
from orrunfx.character import skin_detail as SD
from orrunfx.core import progress
from orrunfx.unified.texture_export import decode_normals

R = 0.05
NAMES = ("Std_Skin_Head", "Std_Skin_Arm")
FLAT = (128, 128, 255)


@pytest.fixture(scope="module", autouse=True)
def coarse_grid():
    old = SS._GRID
    SS._GRID = SS.skin_grid(n_melanin=22, n_blood=30)
    SD._table.cache_clear()
    yield
    SS._GRID = old
    SD._table.cache_clear()


def ball(n: int = 24):
    """(points, triangles, corner coordinates, material): a cube blown up to a ball, three sides a material."""
    g = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4)
    a, b = np.meshgrid(g, g, indexing="ij")
    at = np.stack(np.meshgrid(*[np.linspace(0, 1, n + 1)] * 2, indexing="ij"), -1).reshape(-1, 2)
    i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    t = np.concatenate([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
    v, f, uv = [], [], []
    for k in range(6):
        e, s = np.eye(3), 1 - 2 * (k % 2)
        p = s * e[k // 2] + a[..., None] * e[(k // 2 + 1) % 3] + b[..., None] * s * e[(k // 2 + 2) % 3]
        v.append((R * p / np.linalg.norm(p, axis=-1, keepdims=True)).reshape(-1, 3))
        f.append(t + k * (n + 1) ** 2)
        uv.append(((at * 0.96 + 0.02 + np.array([k % 3 % 2, k % 3 // 2])) / 2)[t])
    v = np.concatenate(v)
    _u, first, inv = np.unique(np.round(v * 1e7).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return v[first], inv.ravel()[np.concatenate(f)], np.concatenate(uv), np.repeat([0, 1], 3 * len(t))


def normals_of(size: int, period: float, tilt: float, along: int = 0) -> np.ndarray:
    """A normal map of ridges ``period`` texels apart, leaning at most ``tilt``."""
    x = np.mgrid[0:size, 0:size][1 - along]
    s = tilt * np.sin(2 * np.pi * (x + 0.5) / period)
    n = np.zeros((size, size, 3))
    n[..., along], n[..., 2] = s, np.sqrt(1 - s**2)
    return np.round((n + 1) * 127.5).astype(np.uint8)


def material(name: str, size: int, rough: bool = True, along: int = 0) -> LR.Material:
    y, x = np.mgrid[0:size, 0:size]
    k = 0.5 + 0.5 * np.sin(2 * np.pi * (x + 2 * y) / (size / 3))
    pale, tan = np.array([214, 172, 150.0]), np.array([176, 124, 98.0])
    r = np.round(255 * (0.4 + 0.2 * np.sin(2 * np.pi * y / (size / 8)))).astype(np.uint8)
    orm = np.stack([np.full_like(r, 255), r if rough else np.full_like(r, 200), np.zeros_like(r)], -1)
    return LR.Material(name, np.round(pale + k[..., None] * (tan - pale)).astype(np.uint8), orm,
                       np.full((4, 4), 255, np.uint8), normals_of(size, 8, 0.35, along), True, rough)  # fmt: skip


def bake(folder, skin_mm=BL.AUTO, rough=True, **more):
    v, f, uv, m = ball()
    look = LR.FileLook(m, uv, [material(n, s, rough, k) for k, (n, s) in enumerate(zip(NAMES, (1340, 670), strict=True))], [], **more)
    pkg = folder / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    return pkg, v, f, look, BL.bake(pkg, v, f, look, skin_mm)


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    return bake(tmp_path_factory.mktemp("ball"))


def spots(v, f, look, k: int, n: int = 6000):
    """Points on the triangles of material ``k``: (point, facing normal, the picture's right or, for the second material, its up, uv)."""
    rng = np.random.default_rng(k)
    t = rng.choice(np.nonzero(look.material == k)[0], n)
    w = 0.05 + 0.85 * rng.dirichlet([1, 1, 1], n)
    c, uv = v[f[t]], look.uv[t]
    g = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    along = (np.linalg.inv(uv[:, 1:] - uv[:, :1]) @ (c[:, 1:] - c[:, :1]))[:, k] * (1 - 2 * k)  # v runs down, green points up
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    return np.einsum("nk,nkd->nd", w, c), g, along, np.einsum("nk,nkd->nd", w, uv)


def at(img, uv):
    h, w = img.shape[:2]
    return img[(uv[:, 1] * h).astype(int), (uv[:, 0] * w).astype(int)].astype(float)


def lab_off(a, b):
    return np.linalg.norm(SS.srgb_to_lab(a) - SS.srgb_to_lab(b), axis=1)


def test_each_part_is_as_fine_as_its_pictures(baked):
    """D1, D2, D3."""
    pkg, v, f, look, report = baked
    got = BL.find(pkg, f)
    assert [p["name"] for p in got.doc["parts"]] == [f"skin {n}" for n in NAMES] and got.doc["version"] == 3
    assert got.exact == got.bare_shine == {p["name"] for p in got.doc["parts"]}
    assert any("Head at 0.12 mm" in n for n in report["notes"])
    for k, st in enumerate(got.stores()):
        mat = look.materials[k]
        p, g, along, uv = spots(v, f, look, k)
        assert lab_off(st.sample("colour", p)[:, :3], at(mat.colour, uv)).mean() < 1.0
        e, d = (st._own_sample(c, p, g, 0) for c in ("skin_epi", "skin_derm"))
        skin = np.stack([e[:, 0], e[:, 1], d[:, 0], d[:, 1], e[:, 2], d[:, 2]], 1)[:800]
        off = lab_off(SS.skin_colour(skin), at(mat.colour, uv)[:800]).mean()
        rough = np.abs(st._own_sample("roughmetal", p, g, 0)[:, 0] - at(mat.orm, uv)[:, 1]).mean()
        n = decode_normals(st, st._own_sample("normal", p, g, 0), g)
        smooth = p / np.linalg.norm(p, axis=1, keepdims=True)
        lean = ((n - smooth) * along).sum(1)
        kept = np.polyfit(at(mat.normal, uv)[:, k] / 127.5 - 1, lean, 1)[0]
        print(k, "skin dE", off, "roughness off", rough, "bump kept", kept)
        assert off < 3.0 and rough < 3.0 and 0.8 < kept < 1.1


def test_the_bake_says_how_far_it_is_and_stops_when_asked(tmp_path):
    heard = []
    (tmp_path / "all").mkdir()
    with progress.reporting(lambda done, total, name: heard.append((name, done, total))):
        bake(tmp_path / "all")
    names = list(dict.fromkeys(h[0] for h in heard))
    assert names[:4] == ["Holding touching skin apart", SS.FITTING, SS.STORING, SD.DETAIL] and names[-1] == "Saving the look"
    for name in names:
        done = [d for n, d, _t in heard if n == name]
        assert done == sorted(done) and all(d <= t for n, d, t in heard if n == name)
    (tmp_path / "cut").mkdir()
    heard.clear()
    with pytest.raises(progress.Stopped), progress.reporting(lambda *h: heard.append(h[2]), lambda: SD.DETAIL in heard):
        bake(tmp_path / "cut")
    assert not [x for x in (tmp_path / "cut").rglob("*") if "look" in x.name]


def test_the_parts_meet_without_a_gap(baked):
    """D4: at rest and squashed, every spot of the skin lies in exactly one part, which has its surface there."""
    shell = pytest.importorskip("orrunrender.shell")
    pkg, v, f, look, _r = baked
    got = BL.find(pkg, f)
    whole = got._shell(0, got.doc["parts"][0], shell.ShellMap)
    for posed in (v, v * [1.3, 0.8, 1.0] + 0.3 * v[:, [2, 0, 1]]):
        parts = got.posed_parts(posed, shell.ShellMap)
        assert sum(len(sh.tets) for *_x, sh in parts) == len(whole.tris)  # each triangle once
        edge = f[np.isin(f, np.intersect1d(f[look.material == 0], f[look.material == 1])).any(1)]
        w = np.random.default_rng(1).dirichlet([1, 1, 1], len(edge))
        q = np.einsum("nk,nkd->nd", w, v[edge])
        inside, near = np.zeros(len(q), int), np.zeros(len(q), bool)
        for _n, _k, st, sh in parts:
            face, at = sh.closest_on_rest(q)
            ok = np.isin(face, sh.tets_triangles())
            inside += ok
            near[ok] |= np.abs(st.distance(q[ok])) < 5e-4
            drawn = np.einsum("nk,nkd->nd", at, sh.posed[sh.tris[face]])[ok]
            assert np.linalg.norm(drawn - np.einsum("nk,nkd->nd", w, posed[edge])[ok], axis=1).max() < 3e-4
        assert (inside == 1).all() and near.all()


def test_sizes_that_are_asked_for(tmp_path):
    """D3, D6: a number is one store; without a roughness picture our own values stay, and more can be added."""
    pkg, _v, f, _look, _r = bake(tmp_path, 1.0, rough=False)
    got = BL.find(pkg, f)
    assert got.doc["version"] == 1 and [p["name"] for p in got.doc["parts"]] == ["skin"]
    st = got.stores()[0]
    pts = R * np.array([[0.6, 0.0, 0.8], [0.0, 0.6, 0.8], [0.6, 0.8, 0.0], [-0.6, 0.0, 0.8]])
    own = st.sample("roughmetal", pts)[:, 0]
    (tmp_path / "more").mkdir()
    pkg, _v, f, _look, _r = bake(tmp_path / "more", 1.0, rough=False, skin_roughness=0.1)
    got = BL.find(pkg, f)
    assert len(got.stores()) == 1
    assert np.abs(got.stores()[0].sample("roughmetal", pts)[:, 0] - own - 25.5).max() < 3


# -- Character Creator's settings -----------------------------------------------------------------------------------
def cc_file(folder, **values):
    size = 512
    D.write_png(folder / "n.png", normals_of(size, 64, 0.2))
    D.write_png(folder / "blend.png", normals_of(size, 32, 0.2, along=1))
    D.write_png(folder / "micro.png", normals_of(128, 32, 0.3))
    half = np.zeros((size, size, 3), np.uint8)
    half[:, size // 2 :] = 255
    D.write_png(folder / "mask.png", half)
    D.write_png(folder / "rough.png", np.full((size, size, 3), 128, np.uint8))
    D.write_png(folder / "Std_Skin_Head_NMUILMask.png", np.dstack([half[..., 0], *[np.zeros((size, size), np.uint8)] * 2]))
    put = {"MicroNormal Strength": 0.5, "MicroNormal Tiling": 4, "NormalMap Blend Strength": 0.5,
           "Original Roughness Strength": 0.8, "Micro Roughness Scale": 0.05, "Nose Roughness Scale": -0.1, **values}  # fmt: skip
    mat = {"Textures": {"Normal": {"Texture Path": "C:/maker/n.png", "Strength": 100},
                        "Roughness": {"Texture Path": "rough.png", "Strength": 100}},
           "Custom Shader": {"Image": {"MicroNormal": {"Texture Path": "micro.png"}, "NormalMap Blend": {"Texture Path": "blend.png"},
                                       "MicroNormalMask": {"Texture Path": "mask.png"}, "Nose Mouth UpperInnerLid Mask": {"Texture Path": "tex/Std_Skin_Head_NMUILMask.png"}},
                             "Variable": {k: [x] for k, x in put.items()}}}  # fmt: skip
    (folder / "girl.json").write_text(
        json.dumps({"girl": {"Object": {"girl": {"Meshes": {"body": {"Materials": {"Std Skin.Head": mat}}}}}}}))
    m = LR.Material("Std_Skin_Head", np.full((size, size, 3), 180, np.uint8), LR._orm(0.5, 0.0), np.full((4, 4), 255, np.uint8),
                    None, True)  # fmt: skip
    return LR.FileLook(np.zeros(1, int), np.zeros((1, 3, 2)), [m], [])


def slopes(img):
    n = img[256].astype(float) / 127.5 - 1
    return n[:, :2] / n[:, 2:]


def test_character_creators_maps_are_combined(tmp_path):
    """D5: strengths, tiling and mask of the micro-normal, the second normal map, roughness by area."""
    look = cc_file(tmp_path)
    CC.finish(look, tmp_path / "girl.fbx")
    m = look.materials[0]
    assert m.rough_mapped and m.normal.shape == (512, 512, 3)
    s = slopes(m.normal)
    main = slopes(normals_of(512, 64, 0.2))
    micro = s[:, 0] - main[:, 0]
    assert np.abs(micro[:250]).max() < 0.02  # masked out
    x = (np.arange(512) + 0.5) * 4 * 128 / 512  # four tiles across the picture
    want = 0.3 * np.sin(2 * np.pi * x / 32)
    assert np.abs(micro - 0.5 * want / np.sqrt(1 - want**2))[262:].max() < 0.03
    b = m.normal[:, 100].astype(float) / 127.5 - 1
    want = 0.2 * np.sin(2 * np.pi * (np.arange(512) + 0.5) / 32)
    assert np.abs(b[:, 1] / b[:, 2] - 0.5 * want / np.sqrt(1 - want**2)).max() < 0.02
    r = m.orm[256, :, 1] / 255
    k = CC.SKIN_ROUGHNESS_POWER
    assert abs(r[100] - (0.5 * 0.8 + 0.05) ** k) < 0.01 and abs(r[400] - (0.5 * 0.8 + 0.05 - 0.1) ** k) < 0.01
    assert any("micro-normal" in n and "girl.json" in n for n in look.notes)


def test_micro_bump_too_fine_for_the_picture_becomes_roughness(tmp_path):
    look, plain = (cc_file(tmp_path, **{"MicroNormal Tiling": 128}) for _ in range(2))
    CC.finish(look, tmp_path / "girl.fbx")
    CC.finish(plain, tmp_path / "girl.fbx", micro_bump=0.0)
    a, b = look.materials[0], plain.materials[0]
    assert np.abs(a.normal.astype(int) - b.normal).max() <= 2
    r, r0 = a.orm[256, 400, 1] / 255, b.orm[256, 400, 1] / 255
    s = 0.3 * np.sin(np.linspace(0, 2 * np.pi, 1000))
    lost = 0.25 * (s**2 / (1 - s**2)).mean() / 2  # half along each axis
    assert abs(r - (r0**4 + 2 * lost) ** 0.25) < 0.01 and a.orm[256, 100, 1] == b.orm[256, 100, 1]


def test_which_way_green_points():
    y, x = np.mgrid[0:256, 0:256]
    h = 3 * np.sin(x / 9 + y / 13) + 2 * np.sin(x / 17 - y / 7)
    down, right = np.gradient(h)
    n = np.stack([-right, down, np.ones_like(h)], -1)  # green up: against the rows
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    img = np.round((n + 1) * 127.5).astype(np.uint8)
    turned = img.copy()
    turned[..., 1] = 255 - turned[..., 1]
    assert CC.green_up(img) is True and CC.green_up(turned) is False
    assert CC.green_up(np.full((64, 64, 3), FLAT, np.uint8)) is None
    look = [LR.FileLook(np.zeros(1, int), np.zeros((1, 3, 2)), [LR.Material("a", img, img, img, i)]) for i in (img, turned)]
    CC.finish(look[0], "a.obj")
    CC.finish(look[1], "a.obj")
    assert look[0].materials[0].normal is img and np.abs(look[1].materials[0].normal.astype(int) - img).max() <= 2


def test_the_comparison_matches_cc4s_setup():
    """D8: lights and cameras where CC4 had them, round the point between the eyes."""
    import importlib.util
    from pathlib import Path

    from orrunfx.core.commands import Engine

    spec = importlib.util.spec_from_file_location("cc4_compare", Path(__file__).parents[2] / "examples/cc4_compare/compare.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    e = Engine()
    C.build(e, [0.0, -0.1, 1.6])
    look = e.get_lighting()
    key, fill = look["lights"]
    assert np.allclose(key["position"], [1.0, -1.6, 2.05]) and np.allclose(fill["position"], [-1.5, -1.6, 1.5])
    assert key["power"] == 4 * fill["power"] and key["size"] == fill["size"] == 1.0 and key["shape"] == "square"
    d = np.array([-1.0, 1.5, -0.55])
    assert np.allclose(key["direction"], d / np.linalg.norm(d)) and look["world"]["strength"] == 0.0
    assert C.FOV == pytest.approx(17.1, abs=0.05)
    assert C.VIEWS["cheek"] == ((-25.0, -48.0, -4.0), (-3.0, 0.0, -4.0), (1600, 1600))


@pytest.mark.parametrize("ext", [fbx()])
def test_the_json_beside_an_fbx_is_read(tmp_path, monkeypatch, ext):
    """An FBX is turned into USD in a folder of its own on the way; its .json and pictures stay where the user has them,
    and the file itself says only colour, normal map and one flat roughness."""
    from orrunfx import interchange as X
    from orrunfx.character import import_body as I
    from orrunfx.interchange import images
    from orrunfx.interchange import model as M

    cc_file(tmp_path)
    grey = np.full((512, 512, 4), 255, np.uint8)
    grey[..., :3] = 180
    n = np.dstack([normals_of(512, 64, 0.2), grey[..., 3]])
    d = M.Doc(materials=[M.Material("Std_Skin_Head", images={"colour": images.png(grey, "c"), "normal": images.png(n, "n")})])
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1.0]])
    d.add(M.Node("body", -1, np.eye(4), M.Mesh(p, np.array([4]), np.arange(4), p[:, [0, 2]], None, np.array([0]))))
    X.write(d, tmp_path / f"girl.{ext}")
    got = {}
    monkeypatch.setattr(I, "upright", lambda v, f, up, h: (v, {}))
    monkeypatch.setattr("orrunfx.character.core.bodyrig.inside_out", lambda p, f: False)
    monkeypatch.setattr(I, "build_character", lambda *a, **k: (None, {}))
    monkeypatch.setattr("orrunfx.character.core.package.publish", lambda *a, **k: type("P", (), {"path": tmp_path / "p.usda"}))
    monkeypatch.setattr(BL, "bake", lambda pkg, p, f, look, mm: got.update(look=look))
    report = I.import_package(tmp_path / f"girl.{ext}", "girl", tmp_path)[1]
    assert report["look"] is None, report
    m = got["look"].materials[0]
    assert m.name == "Std_Skin_Head" and m.mapped and m.rough_mapped
    assert any("girl.json" in n and "micro-normal" in n and "roughness" in n for n in got["look"].notes)
    r = m.orm[256, :, 1] / 255
    assert abs(r[100] - 0.45**CC.SKIN_ROUGHNESS_POWER) < 0.01 and abs(r[400] - 0.35**CC.SKIN_ROUGHNESS_POWER) < 0.01
    s, main = slopes(m.normal), slopes(normals_of(512, 64, 0.2))
    assert np.abs((s - main)[:250, 0]).max() < 0.02 and np.abs((s - main)[262:, 0]).max() > 0.1


def test_a_mask_without_a_fourth_channel_and_skin_outside_the_masks(tmp_path):
    look = cc_file(tmp_path, **{"InnerLid Roughness Scale": -0.5, "Unmasked Roughness Scale": 0.1})
    CC.finish(look, tmp_path / "girl.fbx", micro_bump=0.0)
    r = look.materials[0].orm[256, :, 1] / 255
    assert abs(r[100] - (0.45 + 0.1) ** CC.SKIN_ROUGHNESS_POWER) < 0.01 and abs(r[400] - (0.45 - 0.1) ** CC.SKIN_ROUGHNESS_POWER) < 0.01
    assert any("innerlid" in n for n in look.notes)


def test_hair_on_an_imported_skin_rides_its_triangles(baked):
    """Roots a little over and under the mesh, each kept by one part and moved with the skin; one off the skin is dropped."""
    shell = pytest.importorskip("orrunrender.shell")
    from orrunrender.strands import Strands

    from orrunfx.render.orrun import _posed_strands

    pkg, v, f, _look, _r = baked
    now = v * [1.2, 0.9, 1.0] + [0.1, 0.0, 0.3]
    k = np.arange(0, len(f), 37)
    n = v[f[k]].mean(1)
    up = n / np.linalg.norm(n, axis=1, keepdims=True)
    root = np.concatenate([n + up * np.where(k % 2, 3e-4, -3e-4)[:, None], n[:1] + 0.02 * up[:1]])
    pts = np.stack([root, root + 1e-3 * np.concatenate([up, up[:1]])], 1).reshape(-1, 3)
    m = len(root)
    total = 0
    for *_x, sh in BL.find(pkg, f).posed_parts(now, shell.ShellMap):
        s = Strands(pts.copy(), np.full(m, 2), np.full(2 * m, 1e-5))
        _posed_strands(s, sh)
        total += len(s.counts)
        d = KDTree(now[f].mean(1)).query(s.points[::2])[0]
        assert d.max() < 1e-3
    assert total == len(k)


def test_pieces_of_one_shell_survive_a_saved_scene(baked, tmp_path):
    pytest.importorskip("orrunrender.shell")
    from orrunrender.principled import Principled
    from orrunrender.scene import Scene
    from orrunrender.shell import ShellMap
    from orrunrender.skin import SkinParams

    from orrunfx.render.orrun import brickset_from_store

    pkg, v, f, _look, _r = baked
    sc = Scene()
    m = sc.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(), name="skin", bsdf=Principled())
    parts = BL.find(pkg, f).posed_parts(v * [1.2, 0.9, 1.0], ShellMap)
    for name, _k, st, sh in parts:
        sc.add_field(name, brickset_from_store(st, tiles=True), material=m, shell=sh)
    sc.save(tmp_path / "s.npz")
    got = [x.shell for x in Scene.load(tmp_path / "s.npz").fields]
    assert got[0].whole is got[1].whole and got[0].whole is not None
    for a, (*_x, b) in zip(got, parts, strict=True):
        assert np.array_equal(a.tets, b.tets) and a.trims == b.trims
        assert np.allclose(a.vertex_maps(), b.vertex_maps(), atol=1e-5)


def tga(img, top: bool = False, packed: bool = False) -> bytes:
    """(h, w, 3 or 4) uint8 as Character Creator writes a mask: 18 bytes, then blue, green, red, alpha; no footer."""
    h, w, n = img.shape
    rows = img if top else img[::-1]
    px = np.concatenate([rows[..., 2::-1], rows[..., 3:]], -1).reshape(-1, n)
    head = bytes([0, 0, 10 if packed else 2, *[0] * 9, w & 255, w >> 8, h & 255, h >> 8, 8 * n, 32 if top else 0])
    if not packed:
        return head + px.tobytes()
    runs = b"".join(bytes([129]) + a.tobytes() if (a == b).all() else bytes([1]) + a.tobytes() + b.tobytes()
                    for a, b in px.reshape(-1, 2, n))  # fmt: skip
    return head + runs


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("top", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_a_tga_without_a_footer_reads(tmp_path, n, top, packed):
    img = np.random.default_rng(1).integers(0, 256, (6, 300, n), np.uint8)
    img[:3] = img[:1, :1]
    p = tmp_path / "Std_Skin_Head_NMUILMask.tga"
    p.write_bytes(tga(img, top, packed))
    got = LR.read_rgba(p)
    assert np.array_equal(got[..., :n], img) and (n == 4 or (got[..., 3] == 255).all())
    p.write_bytes(tga(img, top, packed)[:-9])
    with pytest.raises(ValueError, match="can't be read"):
        LR.read_rgba(p)


def quads(places, size):
    """A square sheet of ``size`` at each place, all on the same whole picture."""
    c = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    v = np.concatenate([np.c_[c * size, np.zeros(4)] + p for p in places])
    f = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * k for k in range(len(places))])
    return v, f, np.concatenate([c[[[0, 1, 2], [0, 2, 3]]]] * len(places))


def test_a_spread_out_part_stays_within_the_renderers_levels():
    pytest.importorskip("orrunrender")
    from orrunrender.slang.renderer import MAX_LEVELS

    assert MAX_LEVELS == BL.MOST_LEVELS
    m = material("Std_Nails", 256)
    v, f, uv = quads([(0, 0, 0), (0.02, 0, 0), (1.2, 0, 0), (1.22, 0, 0), (0.6, 0, -1.2)], 0.01)  # two hands, a foot
    look = LR.FileLook(np.zeros(len(f), int), uv, [m], [])
    got = BL._bake_part(v, f, look, np.arange(len(f)), lambda _s: None)
    assert sorted(np.concatenate([s for _st, s in got])) == list(range(len(f))) and len(got) == 3
    for st, _s in got:
        assert len(st.levels) <= MAX_LEVELS and st.cell < 5.1e-5 + 1e-9
    # one long strip can't be cut: coarser cells, the same texels
    v, f, uv = quads([(0, 0, 0)], 1.0)
    v[:, 1] *= 0.002
    look = LR.FileLook(np.zeros(len(f), int), uv, [material("Std_Strip", 4096)], [])
    _maps, _t, cell = BL._part_maps(v, f, look, np.arange(2))
    ((st, _s),) = BL._bake_part(v, f, look, np.arange(2), lambda _s: None)
    r = st.tile_channels["colour"].r
    assert cell < BL._finest_cell(v[f]) and len(st.levels) <= MAX_LEVELS and r > 8
    assert st.cell * 8 / r <= cell * 1.01


def sheets(folder, **more):
    """An eye-named wall of 10 cm facing up, a lash card 1 cm over it (its left half a hole, its back a second card), and a
    cornea over the far half of both."""
    v, f, uv = quads([(-0.05, -0.05, 0), (-0.05, -0.05, 0.01), (-0.05, 0, 0.02)], 0.1)
    v[8:, 1] = np.where(v[8:, 1] > 0.01, 0.05, 0)
    uv[..., 1] = 1 - uv[..., 1]
    f, uv, of = np.concatenate([f, f[2:4, ::-1]]), np.concatenate([uv, uv[2:4, ::-1]]), np.array([0, 0, 1, 1, 2, 2, 1, 1])
    solid = np.full((4, 4), 255, np.uint8)
    hole = np.repeat(np.repeat(np.uint8([[0, 255]]), 32, 0), 16, 1)
    flat = lambda c: np.full((32, 32, 3), c, np.uint8)  # noqa: E731
    look = LR.FileLook(of, uv, [LR.Material("Std_Eye_R", flat((200, 40, 40)), LR._orm(0.6, 0.0), solid, None, True),
                                LR.Material("Std_Eyelash", flat((40, 200, 40)), LR._orm(0.6, 0.0), hole, None, True),
                                LR.Material("Std_Cornea_R", flat((255, 255, 255)), LR._orm(0.1, 0.0), solid, None, True)], [], **more)
    pkg = folder / "s_v001" / "s.usda"
    pkg.parent.mkdir()
    return pkg, v, f, look, BL.bake(pkg, v, f, look, BL.AUTO)


def test_see_through_parts_are_kept_and_follow_the_body(tmp_path):
    shell = pytest.importorskip("orrunrender.shell")
    pkg, v, f, _look, _made = sheets(tmp_path)
    got = BL.find(pkg, f)
    doc = got.doc
    assert [(p["name"], p["kind"]) for p in doc["parts"]] == [("Std_Eye_R", "part"), ("Std_Eyelash", "sheet"), ("Std_Cornea_R", "clear")]
    assert doc["version"] == 3 and not doc["notes"] and len(got.shown) == 2  # the live view keeps to the solid parts
    moved = v + np.array([0, 0, 0.3])
    parts = {p[0]: p for p in got.posed_parts(moved, shell.ShellMap)}
    pts, tris, normals, uv = parts["Std_Eyelash"][3]
    assert len(tris) == 2 and np.allclose(pts[:, 2], 0.31) and np.allclose(normals, (0, 0, 1))
    img = LR.read_rgba(parts["Std_Eyelash"][2]["picture"])
    assert np.allclose(uv[:, 0], (pts[:, 0] + 0.05) / 0.1, atol=1e-6) and img[5, 3, 3] == 0 and (img[5, 28] == (40, 200, 40, 255)).all()
    hidden = np.zeros(len(v), bool)
    hidden[4:8] = True
    assert "Std_Eyelash" not in {p[0] for p in got.posed_parts(moved, shell.ShellMap, hidden)}


def eye_under_a_film(folder, gap):
    """A white eye-named wall of 10 cm facing up, a cornea ``gap`` metres over its far half."""
    from types import SimpleNamespace

    from orrunfx.render import orrun as O

    v, f, uv = quads([(-0.05, -0.05, 0), (-0.05, -0.05, gap)], 0.1)
    v[4:, 1] = np.where(v[4:, 1] > 0.01, 0.05, 0)
    solid = np.full((4, 4), 255, np.uint8)
    flat = lambda c: np.full((32, 32, 3), c, np.uint8)  # noqa: E731
    look = LR.FileLook(np.array([0, 0, 1, 1]), uv, [LR.Material("Std_Eye_R", flat(230), LR._orm(0.6, 0.0), solid, None, True),
                                                    LR.Material("Std_Cornea_R", flat(255), LR._orm(0.1, 0.0), solid, None, True)], [])
    pkg = folder / "s_v001" / "s.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, v, f, look, BL.AUTO)
    b = O._Builder(O.Shot(scene=None, snap=SimpleNamespace(characters={"her": {"mesh": {"points": v, "triangles": f}, "look": BL.find(pkg, f)}})), 32, 32)
    O._characters(b)
    return b.sc


def test_a_ray_past_a_cornea_still_meets_the_eye_it_touches(tmp_path):
    """The moving view goes on a hundredth of a millimetre past a clear film: an eye that near lay in the gap, and the white
    of the eye was black."""
    pytest.importorskip("orrunrender")
    from orrunrender.slang.probe import Probe

    probe = Probe(eye_under_a_film(tmp_path, 5e-6), posed=True)
    start, down = [[-0.01, 0.03, -5e-6]], [[0.0, 0.0, -1.0]]  # 10 um on from the film: 5 um behind the eye
    assert np.isinf(probe.trace(start, down)[0][0])
    t = probe.trace(start, down, back=1e-5)[0][0]
    assert t == pytest.approx(-5e-6, abs=1e-6)


@pytest.mark.slow  # compiles the film renderer with a look: 4 min without a graphics card
def test_a_card_shows_its_picture_and_what_is_behind_it(tmp_path):
    from types import SimpleNamespace

    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Lamp
    from orrunrender.slang.aov import denoise_features
    from orrunrender.slang.film import FilmRenderer

    from orrunfx.render import look_scene
    from orrunfx.render import orrun as O

    pkg, v, f, _look, _doc = sheets(tmp_path)
    snap = SimpleNamespace(characters={"her": {"mesh": {"points": v, "triangles": f}, "look": BL.find(pkg, f)}})
    b = O._Builder(O.Shot(scene=None, snap=snap), 32, 32)
    O._characters(b)
    b.sc.camera = Camera(position=(0, 0, 0.5), target=(0, 0, 0), up=(0, 1, 0), fov_deg=10.0, width=32, height=32)
    b.sc.lamps.append(Lamp("point", 5.0, (1, 1, 1), (0.4, -0.3, 1.0), radius=0.05))
    look_scene.finish(b)
    b.sc.max_bounces = 1
    r = FilmRenderer(b.sc)
    x = np.asarray(r.render(32), float)[..., :3]
    albedo = np.asarray(denoise_features(r, 4)[0], float)
    r.close()
    left, right = x[4:28, 4:13].mean((0, 1)), x[4:28, 19:28].mean((0, 1))
    assert left[0] > 4 * left[1] and right[1] > 4 * right[0]  # the wall through the hole, the lashes beside it
    far, near = x[4:13, 4:13].mean((0, 1)), x[19:28, 4:13].mean((0, 1))
    assert 0.8 < far[0] / near[0] < 1.05  # a cornea is clear
    assert abs(albedo[24, 24] - albedo[24, 8]).max() < 0.02  # the denoiser is told of the wall, not of a card it can't read


@pytest.mark.slow  # compiles the film renderer with a look: 4 min without a graphics card
def test_a_black_pupil_stays_black_behind_the_shade(tmp_path):
    """The shade round the eyes takes light away and adds none: white behind it is tinted, black stays black."""
    from types import SimpleNamespace

    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Lamp
    from orrunrender.slang.film import FilmRenderer

    from orrunfx.render import look_scene
    from orrunfx.render import orrun as O

    v, f, uv = quads([(-0.05, -0.05, 0), (-0.05, -0.05, 0.01)], 0.1)
    uv[..., 1] = 1 - uv[..., 1]
    solid, wall = np.full((4, 4), 255, np.uint8), np.zeros((32, 32, 3), np.uint8)
    wall[:, 16:] = 230
    m = LR.Material("Std_Eye_Occlusion_R", np.full((4, 4, 3), 255, np.uint8), LR._orm(0.5, 0.0), np.zeros((4, 4), np.uint8), None, True)
    CC._eye_shadow(m, CC._settings({"Custom Shader": {"Variable": {"Shadow Color": [200, 60, 30], "Shadow Strength": 0.6, "Shadow Top": 1.0}}}))
    look = LR.FileLook(np.array([0, 0, 1, 1]), uv, [LR.Material("Std_Eye_R", wall, LR._orm(1.0, 0.0), solid, None, True), m], [])
    pkg = tmp_path / "s_v001" / "s.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, v, f, look, BL.AUTO)
    got = []
    for hide in (False, True):
        snap = SimpleNamespace(characters={"her": {"mesh": {"points": v, "triangles": f}, "look": BL.find(pkg, f)}})
        b = O._Builder(O.Shot(scene=None, snap=snap), 24, 24)
        O._characters(b)
        if hide:
            b.sc.meshes.pop()
        b.sc.camera = Camera(position=(0, 0, 0.5), target=(0, 0, 0), up=(0, 1, 0), fov_deg=8.0, width=24, height=24)
        b.sc.lamps.append(Lamp("point", 5.0, (1, 1, 1), (0.2, -0.3, 1.0), radius=0.05))
        look_scene.finish(b)
        b.sc.max_bounces = 0
        r = FilmRenderer(b.sc)
        got.append(np.asarray(r.render(32), float)[4:20, :, :3])
        r.close()
    (shaded, plain), black, white = got, np.s_[:, 3:9], np.s_[:, 15:21]
    assert (shaded[black] <= plain[black] + 1e-4).all()
    tint = shaded[white].mean((0, 1)) / plain[white].mean((0, 1))
    assert np.allclose(tint, 0.4 + 0.6 * np.array([200, 60, 30]) / 255, atol=0.05)


def test_cards_take_character_creators_colours(tmp_path):
    grey = np.full((8, 8, 3), 188, np.uint8)
    m = LR.Material("Std_Eyelash", grey, LR._orm(0.5, 0.0), np.full((8, 8), 255, np.uint8), None, True)
    CC._tint(m, CC._settings({"Diffuse Color": [149.94] * 3}))
    assert CC._tint(m, CC._settings({"Diffuse Color": [149.94] * 3})) == []  # once
    assert abs(int(m.colour[0, 0, 0]) - 110) <= 1  # multiplied as light, not as screen numbers
    says = CC._settings({"Custom Shader": {"Variable": {"ActiveChangeHairColor": 1, "UseRootTipColor": 1, "RootColor": [68, 34, 17],
                                                        "TipColor": [51, 23, 11], "_1st Dye Color": [200, 100, 50], "_1st Dye Strength": 0.5,
                                                        "_1st Dye Distribution from Grayscale": [100, 150, 200]}}})  # fmt: skip
    root = np.zeros((8, 8, 4), np.uint8)
    root[:, 4:] = 255
    m = LR.Material("Female_Brow", grey, LR._orm(0.5, 0.0), np.full((8, 8), 255, np.uint8), None, True)
    CC._card(m, says, lambda n: {"hairrootmap": root}.get(n))
    screen = lambda *c: 255 * LR._to_srgb(np.array(c) / 255)  # noqa: E731 (its shader takes them as light)
    assert np.abs(m.colour[0, 0] - screen(68, 34, 17)).max() <= 1 and np.abs(m.colour[0, 7] - screen(51, 23, 11)).max() <= 1
    m.colour = grey
    CC._card(m, says, lambda n: {"hairrootmap": root, "hairidmap": np.full((8, 8, 4), 150, np.uint8)}.get(n))
    assert np.abs(m.colour[0, 0] - screen(134, 67, 33.5)).max() <= 1  # half dyed where the strands' grey is the dye's
    # at full strength the picture's own light and dark is gone; what is left of the plain shine is the maker's number
    m.colour = np.tile(np.linspace(20, 250, 8).astype(np.uint8)[:, None, None], (1, 8, 3))
    says.values["hairspecularmapstrength"] = 0.1
    CC._card(m, says, lambda n: {"hairrootmap": root}.get(n))
    assert np.ptp(m.colour[:, 0].astype(int), 0).max() == 0 and abs(m.shine.mean() / 255 - 0.2) < 0.01
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]])
    look = LR.FileLook(np.zeros(1, int), np.array([[[0, 0], [1, 0], [0, 1.0]]]), [m], [])
    assert BL._sheet(v, np.array([[0, 1, 2]]), look, np.array([0]), tmp_path / "card.png")[1]["shine"] == pytest.approx(0.2, abs=0.01)


def test_the_eye_is_painted_as_its_shader_says(tmp_path):
    """The iris at the set size with its pupil, whites from their own picture, both brightened; what isn't used is named."""
    n = 512
    r = np.hypot(*np.meshgrid(*[(np.arange(n) + 0.5) / n - 0.5] * 2))
    eye = np.where(r[..., None] < 0.055, (5, 5, 5), np.where(r[..., None] < 0.1265, (60, 90, 120), (200, 180, 170))).astype(np.uint8)
    D.write_png(tmp_path / "eye.png", eye)
    D.write_png(tmp_path / "whites.png", np.full((n, n, 3), 150, np.uint8))
    says = {"Iris UV Radius": 0.21, "Pupil Scale": 0.955, "Limbus UV Width Color": 0.055, "Iris Color Brightness": 1.2,
            "ScleraBrightness": 1.15, "Iris Depth Scale": 0.9, "BlendMap2 Strength": 0.0, "padding Last": 0.0}  # fmt: skip
    cornea = {"Textures": {"Base Color": {"Texture Path": "eye.png"}},
              "Custom Shader": {"Image": {"Sclera": {"Texture Path": "whites.png"}, "EyeBlendMap2": {"Texture Path": "no.png"}}, "Variable": says}}
    (tmp_path / "girl.json").write_text(json.dumps({"girl": {"Materials": {"Std_Cornea_R": cornea, "Std_Eye_R": {"Textures": {}}}}}))
    mats = [LR.Material(k, eye.copy(), LR._orm(0.5, 0.0), np.full((4, 4), 255, np.uint8), None, True) for k in ("Std_Eye_R", "Std_Eye_L", "Std_Cornea_R")]
    look = LR.FileLook(np.zeros(1, int), np.zeros((1, 3, 2)), mats, [])
    CC.finish(look, tmp_path / "girl.fbx")
    line = mats[0].colour[n // 2, n // 2:].astype(int)
    at = (np.arange(n // 2) + 0.5) / n
    assert abs(at[np.argmax(line[:, 2] > 60)] - 0.076) < 0.003  # the pupil's edge
    assert abs(at[np.argmax(line[:, 0] > 110)] - 0.175) < 0.008  # half way to the whites
    light = lambda c: LR._to_linear(c / 255.0)  # noqa: E731
    assert np.allclose(light(line[at.searchsorted(0.12)]), 1.2 * light(np.array([60, 90, 120])), atol=0.01)
    assert np.allclose(light(line[-20]), 1.15 * light(np.array([150] * 3)), atol=0.01)
    assert np.array_equal(mats[1].colour, eye)
    left = next(x for x in look.notes if "not used (Std_Cornea_R)" in x)
    assert "Iris Depth Scale" in left and not any(x in left for x in ("Pupil Scale", "BlendMap2", "padding", "Sclera picture"))


def test_teeth_gums_and_tongue_take_their_brightness(tmp_path):
    mask = np.zeros((8, 8, 3), np.uint8)
    mask[:, :4] = 255  # white on the teeth
    D.write_png(tmp_path / "gums.png", mask)
    teeth = {"Custom Shader": {"Image": {"Gums Mask": {"Texture Path": "gums.png"}},
                               "Variable": {"Teeth Brightness": 0.7, "Teeth Desaturation": 0.0, "Gums Brightness": 0.9, "Gums Desaturation": 1.0}}}  # fmt: skip
    tongue = {"Custom Shader": {"Variable": {"_Brightness": 0.5, "_Desaturation": 0.0}}}
    (tmp_path / "girl.json").write_text(json.dumps({"girl": {"Materials": {"Std_Upper_Teeth": teeth, "Std_Tongue": tongue}}}))
    c = np.array([200, 120, 100])
    mats = [LR.Material(n, np.full((8, 8, 3), c, np.uint8), LR._orm(0.5, 0.0), np.full((4, 4), 255, np.uint8), None, True)
            for n in ("Std_Upper_Teeth", "Std_Tongue")]  # fmt: skip
    CC.finish(LR.FileLook(np.zeros(1, int), np.zeros((1, 3, 2)), mats, []), tmp_path / "girl.fbx")
    light = LR._to_linear(c / 255.0)
    assert np.allclose(LR._to_linear(mats[0].colour[0, 0] / 255.0), 0.7 * light, atol=0.005)
    assert np.allclose(LR._to_linear(mats[0].colour[0, 7] / 255.0), 0.9 * (light @ [0.2126, 0.7152, 0.0722]), atol=0.005)
    assert np.allclose(LR._to_linear(mats[1].colour[0, 0] / 255.0), 0.5 * light, atol=0.005)


def test_the_shade_round_the_eyes_comes_from_its_settings(tmp_path):
    says = {"Shadow Color": [85, 24, 14], "Shadow Strength": 0.1, "Shadow Top": 0.27, "Shadow Top Range": 1.0, "Shadow Bottom": 0.05,
            "Shadow Bottom Range": 0.3, "Shadow2 Color": [61, 21, 11], "Shadow2 Strength": 0.25, "Shadow2 Top": 0.15, "Shadow2 Top Range": 1.0}  # fmt: skip
    empty = np.zeros((4, 4), np.uint8)
    for strength in (1.0, 0.0):
        m = LR.Material("Std_Eye_Occlusion_R", np.full((4, 4, 3), 255, np.uint8), LR._orm(0.5, 0.0), empty, None, True)
        put = {k: x * strength if "Strength" in k else x for k, x in says.items()}
        (tmp_path / "girl.json").write_text(json.dumps({"girl": {"Materials": {m.name: {"Custom Shader": {"Variable": put}}}}}))
        CC.finish(LR.FileLook(np.zeros(1, int), np.zeros((1, 3, 2)), [m], []), tmp_path / "girl.fbx")
        if not strength:
            assert m.alpha.max() == 0  # nothing to see: not drawn
            continue
        assert m.shade  # a filter: it has no light of its own
        left = LR._to_linear(m.colour[:, 128] / 255.0) ** 2  # in and out
        both = 0.075 * np.array([85, 24, 14]) + 0.25 * np.array([61, 21, 11])  # the second lies over the first
        assert np.allclose(left[1], 0.9 * 0.75 + both / 255, atol=0.02)
        assert (left[1] < left[128]).all() and (left[128] < left[220]).all() and left[-1].sum() < left[220].sum()  # darkest under the upper lid
        assert left[1, 0] > left[1, 1] > left[1, 2]  # red-brown
        m.colour[:] = 255
        CC._eye_shadow(m, CC._settings({"Custom Shader": {"Variable": {**says, "Tear Duct Position": 0.8}}}))
        assert m.alpha[1, 200] > 70 and m.alpha[:, 232:].max() == 0  # none on the pink corner


def test_a_shine_mask_reaches_the_skins_tiles(tmp_path):
    """RLHead's specular mask: what it takes away is kept where a metal would be, and only for skin."""
    look = cc_file(tmp_path, _Specular=0.4)
    doc = json.loads((tmp_path / "girl.json").read_text())
    mat = doc["girl"]["Object"]["girl"]["Meshes"]["body"]["Materials"]["Std Skin.Head"]
    mat["Custom Shader"]["Image"]["Specular Mask"] = {"Texture Path": "spec.png"}
    D.write_png(tmp_path / "spec.png", np.full((64, 64, 3), 128, np.uint8))
    (tmp_path / "girl.json").write_text(json.dumps(doc))
    CC.finish(look, tmp_path / "girl.fbx")
    m = look.materials[0]
    assert abs(int(m.shine.max()) - 128 * 0.4 * CC.SHINE) <= 1 and m.orm[..., 2].max() == 0
    m.name, m.colour = NAMES[0], np.full((64, 64, 3), (200, 160, 140), np.uint8)
    p, f = ball()[:2]
    uv = np.zeros((len(f), 3, 2)) + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]
    pkg = tmp_path / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, p, f, LR.FileLook(np.zeros(len(f), int), uv, [m], []))
    st = BL.find(pkg, f).stores()[0]
    metal = st.tile_texels("roughmetal")[2][..., 1]
    assert abs(np.median(metal) - (255 - m.shine.max())) < 4


def two_balls(gap: float):
    """Two skin balls of 25 mm with ``gap`` metres between them, as closed lips have: (points, triangles)."""
    pytest.importorskip("orrunrender")
    from orrunrender.scene import uv_sphere

    v, f = uv_sphere((0.0, 0.0, 0.0), 0.025, rings=48, segments=96)
    v = np.asarray(v, float)[:, [2, 0, 1]]  # the poles, where triangles are finest, face each other
    up = np.array([0.025 + 0.5 * gap, 0.0, 0.0])
    return np.concatenate([v - up, v + up]), np.concatenate([f, np.asarray(f) + len(v)])


def test_nothing_shines_inside_the_mouth(tmp_path):
    """RLHead's cavity mask, whatever its size beside the specular mask's: dark in any of red, green and blue is a hollow."""
    look = cc_file(tmp_path, _Specular=0.4)
    doc = json.loads((tmp_path / "girl.json").read_text())
    said = doc["girl"]["Object"]["girl"]["Meshes"]["body"]["Materials"]["Std Skin.Head"]["Custom Shader"]["Image"]
    said["Specular Mask"], said["Mouth Cavity Mask and AO"] = {"Texture Path": "spec.png"}, {"Texture Path": "mouth.png"}
    D.write_png(tmp_path / "spec.png", np.full((64, 64, 3), 128, np.uint8))
    hollow = np.full((32, 32, 3), 255, np.uint8)
    hollow[:, :8, 1] = 0
    D.write_png(tmp_path / "mouth.png", hollow)
    (tmp_path / "girl.json").write_text(json.dumps(doc))
    CC.finish(look, tmp_path / "girl.fbx")
    shine = look.materials[0].shine
    assert shine.shape == (64, 64) and shine[:, :14].max() == 0 and abs(int(shine[0, 60]) - 128 * CC.SHINE * 0.4) <= 1


def test_touching_skin_is_held_apart():
    """Two surfaces 0.3 mm apart get room for the store's cells; skin further off stays where it is, to the bit."""
    from orrunfx.character.skin_apart import GAP, hold_apart

    p, f = two_balls(0.3e-3)
    rep = BL.welded(p)
    q = hold_apart(p, rep[f], 1e-3)[rep]
    half = len(p) // 2
    assert KDTree(p[:half]).query(p[half:])[0].min() < 0.4e-3
    assert KDTree(q[:half]).query(q[half:])[0].min() > 0.75 * GAP * 1e-3
    far = np.abs(p[:, 0]) > 0.04
    assert far.any() and np.array_equal(q[far], p[far])
    p, f = two_balls(8e-3)
    assert hold_apart(p, BL.welded(p)[f], 1e-3) is None


def test_closed_lips_keep_both_their_surfaces(tmp_path):
    """In the baked store each spot of both surfaces has the skin at its place: none is merged or torn."""
    p, f = two_balls(0.3e-3)
    look = LR.FileLook(np.zeros(len(f), int), np.zeros((len(f), 3, 2)) + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [material(NAMES[0], 64)], [])
    pkg = tmp_path / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, p, f, look)
    got = BL.find(pkg, f)
    c = p[f]
    on = np.nonzero((np.abs(c[..., 0]) < 1.5e-3).all(1) & (np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) > 0))[0]
    found = np.zeros(len(on), bool)
    for part, st in zip(got.doc["parts"], got.stores(), strict=True):
        back = got.baked(part)[f[on]].mean(1)
        n = np.cross(got.baked(part)[f[on, 1]] - got.baked(part)[f[on, 0]], got.baked(part)[f[on, 2]] - got.baked(part)[f[on, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        out, inn = st.distance(back + 0.5e-3 * n), st.distance(back - 0.5e-3 * n)
        found |= (out > 0.2e-3) & (inn < -0.2e-3)
    assert len(on) > 100 and found.mean() > 0.99


def mesh_hits(p, f, o, d):
    """Nearest crossing of each ray with the triangles, by brute force: (distance or inf, face normal)."""
    a, e1, e2 = p[f[:, 0]], p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    n = np.cross(e1, e2)
    t, k = np.full(len(o), np.inf), np.zeros(len(o), int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(len(o)):
            h = np.cross(d[i], e2)
            det = (e1 * h).sum(1)
            s = o[i] - a
            u = (s * h).sum(1) / det
            q = np.cross(s, e1)
            v = (q @ d[i]) / det
            x = np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9), (e2 * q).sum(1) / det, np.inf)
            x[~(x > 0)] = np.inf
            k[i] = x.argmin()
            t[i] = x[k[i]]
    return t, n[k] / np.linalg.norm(n[k], axis=1, keepdims=True)


def test_imported_skin_is_hit_where_its_mesh_is(tmp_path):
    """Lips 0.05 mm apart, posed: every ray meets the skin where the body's own triangles are, also in the seam."""
    pytest.importorskip("orrunrender")
    from orrunrender.principled import Principled
    from orrunrender.scene import Scene
    from orrunrender.shell import ShellMap
    from orrunrender.skin import SkinParams
    from orrunrender.slang.probe import Probe

    from orrunfx.render.orrun import brickset_from_store

    p, f = two_balls(0.05e-3)
    look = LR.FileLook(np.zeros(len(f), int), np.zeros((len(f), 3, 2)) + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [material(NAMES[0], 64)], [])
    look.materials[0].normal[:] = [128, 128, 255]
    pkg = tmp_path / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, p, f, look)
    c, s = np.cos(0.4), np.sin(0.4)
    now = (p * [1.0, 0.9, 1.1]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [0.3, 1.0, 1.5]
    got = BL.find(pkg, f)
    sc = Scene()
    m = sc.add_material(bsdf=Principled(), subsurface=1.0, skin=SkinParams())
    for name, _k, st, sh in got.posed_parts(now, ShellMap):
        assert sh.sheet
        sc.add_field(name, brickset_from_store(st, tiles=True), material=m, shell=sh)
    fine = sc.fields[0].shell
    rng = np.random.default_rng(1)
    at = now.mean(0) + rng.normal(size=(3000, 3)) * [[0.03, 0.03, 0.03]]
    at[:1500] = now.mean(0) + rng.normal(size=(1500, 3)) * 0.003  # the seam
    o = at + 0.3 * np.array([0.1, -1.0, 0.2]) + rng.normal(size=at.shape) * 0.05
    d = at - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o, d = o.astype(np.float32).astype(float), d.astype(np.float32).astype(float)
    want, n = mesh_hits(fine.posed, fine.tris, o, d)
    t, inst, normal = Probe(sc, posed=True).trace(o, d)
    hit = np.isfinite(want)
    assert hit.sum() > 1500
    assert (np.isfinite(t) != hit).mean() < 2e-3  # (an outline)
    both = hit & np.isfinite(t)
    assert np.abs(t - want)[both].max() < 1e-4 or np.mean(np.abs(t - want)[both] > 2e-6) < 2e-3
    assert np.median((normal * n).sum(1)[both]) > 0.99


def test_skin_run_into_skin_is_told_from_a_thin_edge():
    """Two balls 0.3 mm into each other are pulled apart; a disc 0.3 mm thick keeps its sides where they face, and gets thicker."""
    from orrunfx.character.skin_apart import hold_apart

    p, f = two_balls(-0.3e-3)
    rep = BL.welded(p)
    q = hold_apart(p, rep[f], 1e-3)[rep]
    half = len(p) // 2
    assert q[half:, 0].min() - q[:half, 0].max() > 2e-3
    v, f = two_balls(0.0)
    v = v[: len(v) // 2] - v[: len(v) // 2].mean(0)
    f = f[: len(f) // 2]
    v = v * [0.3e-3 / 0.05, 1.0, 1.0]  # a lens: x is its thin side
    rep = BL.welded(v)
    q = hold_apart(v, rep[f], 1e-3)[rep]
    mid = np.linalg.norm(v[:, 1:], axis=1) < 0.01
    x, x0 = q[mid, 0], v[mid, 0]
    assert (np.sign(x) == np.sign(x0))[np.abs(x0) > 1e-5].all() and np.ptp(x) > 2e-3


def test_a_body_too_fine_to_hold_apart_says_so(tmp_path, monkeypatch):
    from orrunfx.character import skin_apart as SA

    monkeypatch.setattr(SA, "MOST", 10)
    p, f = two_balls(0.3e-3)
    look = LR.FileLook(np.zeros(len(f), int), np.zeros((len(f), 3, 2)) + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [material(NAMES[0], 64)], [])
    pkg = tmp_path / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    assert any("touches skin" in n for n in BL.bake(pkg, p, f, look)["notes"])


def test_opacity_from_the_settings(tmp_path):
    """A card's cut-out comes from the picture's alpha when a colour picture is named, times what file and settings say."""
    y, x = np.mgrid[0:16, 0:16]
    cut = np.where(x % 4 < 2, 200, 0).astype(np.uint8)
    D.write_png(tmp_path / "hair.png", np.dstack([np.full((16, 16), c, np.uint8) for c in (60, 40, 20)] + [cut]))
    mat = {"Textures": {"Opacity": {"Texture Path": "hair.png"}}, "Opacity": 0.5}
    (tmp_path / "a.json").write_text(json.dumps({"a": {"Materials": {"Brow": mat}}}))
    flat = np.full((4, 4, 3), 90, np.uint8)
    for own, want in ((255, 100), (242, 190)):  # the file's own factor stands for the settings' where it has one
        m = LR.Material("Brow", flat, flat, np.full((4, 4), own, np.uint8), None, True)
        CC.finish(LR.FileLook(np.zeros(0, int), np.zeros((0, 3, 2)), [m], []), tmp_path / "a.fbx")
        assert m.alpha.shape == (16, 16) and m.alpha.min() == 0 and abs(int(m.alpha.max()) - want) <= 1


def test_roughness_kept_as_the_maker_asks(tmp_path):
    look = cc_file(tmp_path, **{"Keep Original Roughness": 1})
    CC.finish(look, tmp_path / "girl.fbx", micro_bump=0.0)
    assert np.abs(look.materials[0].orm[..., 1].astype(int) - 128).max() <= 1


@pytest.mark.slow  # compiles the film renderer with skin: 5 min without a graphics card
def test_an_eye_reaching_into_the_skin_leaves_no_mark(tmp_path):
    """A lid's hidden edge lies inside the eyeball: the light under the skin goes on as if the eye weren't there."""
    pytest.importorskip("orrunrender")
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene, uv_sphere
    from orrunrender.shell import ShellMap
    from orrunrender.skin import SkinParams
    from orrunrender.slang.film import FilmRenderer

    from orrunfx.render.orrun import brickset_from_store

    balls = [uv_sphere((0.0, 0.0, 0.0), r, rings=48, segments=96) for r in (0.008, 0.0077)]  # 0.3 mm under the skin
    p = np.concatenate([np.asarray(v, float) for v, _f in balls])
    f = np.concatenate([np.asarray(balls[0][1]), np.asarray(balls[1][1]) + len(balls[0][0])])
    of = np.repeat([0, 1], len(f) // 2)
    skin, eye = material(NAMES[0], 64), material("Std_Eye_R", 64)
    skin.colour[:], eye.colour[:] = (214, 172, 150), 10
    look = LR.FileLook(of, np.zeros((len(f), 3, 2)) + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], [skin, eye], [])
    pkg = tmp_path / "b_v001" / "b.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, p, f, look)
    got = BL.find(pkg, f)
    pics = []
    for with_eye in (False, True):
        sc = Scene(camera=Camera(position=(0, -0.2, 0), target=(0, 0, 0), up=(0, 0, 1), fov_deg=2.5, width=16, height=16), environment=(1.0, 1.0, 1.0))
        sc.max_bounces = 0
        for name, kind, st, sh in got.posed_parts(p, ShellMap):
            assert sh.sheet
            if kind == "skin":
                m = sc.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(exact=name in got.exact), bsdf=Principled(roughness=0.55))
            elif with_eye:
                m = sc.add_material(albedo=(0.05, 0.05, 0.05), bsdf=Principled(roughness=0.5))
            else:
                continue
            sc.add_field(name, brickset_from_store(st, tiles=True), material=m, shell=sh)
        assert len(sc.fields) == 1 + with_eye
        r = FilmRenderer(sc)
        pics.append(np.asarray(r.render(24), float)[..., :3].mean((0, 1)))
        r.close()
    print("with / without", pics[1] / pics[0])
    assert np.allclose(pics[1], pics[0], rtol=0.01)


@pytest.mark.slow  # compiles the film renderer with a look: 5 min without a graphics card
def test_a_clear_card_crossing_the_skin_draws_no_line(tmp_path):
    """A brow card's clear part dips into the forehead at a flat angle: what is within a hair behind it is still drawn."""
    from types import SimpleNamespace

    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Lamp, uv_sphere
    from orrunrender.slang.film import FilmRenderer

    from orrunfx.render import look_scene
    from orrunfx.render import orrun as O

    v, f = (np.asarray(a) for a in uv_sphere((0.0, 0.0, 0.0), 0.03, rings=192, segments=384))
    x, z = np.meshgrid(*[np.linspace(-1, 1, 41)] * 2)
    i = np.arange(41 * 41).reshape(41, 41)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    d = np.stack([0.3 * x, np.full_like(x, -1.0), 0.3 * z], -1).reshape(-1, 3)
    card = d / np.linalg.norm(d, axis=1, keepdims=True) * (0.03 + 1e-4 * x.reshape(-1, 1))  # from 0.1 mm inside to 0.1 mm outside
    p = np.concatenate([v, card])
    tris = np.concatenate([f, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) + len(v)])
    of = np.repeat([0, 1], [len(f), 2 * len(q)])
    uv = np.zeros((len(tris), 3, 2)) + [[0.1, 0.1], [0.2, 0.1], [0.1, 0.2]]
    uv[-40:] += [0.72, 0]  # one strip out of the picture has hair on it, or there'd be nothing to draw
    hair = np.zeros((32, 32), np.uint8)
    hair[:, 28:] = 255
    grey, solid = np.full((32, 32, 3), 200, np.uint8), np.full((4, 4), 255, np.uint8)
    look = LR.FileLook(of, uv, [LR.Material("Std_Eye_R", grey, LR._orm(1.0, 0.0), solid, None, True),
                                LR.Material("Female_Brow", grey, LR._orm(1.0, 0.0), hair, None, True)], [])  # fmt: skip
    pkg = tmp_path / "s_v001" / "s.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, p, tris, look, BL.AUTO)
    b = O._Builder(O.Shot(scene=None, snap=SimpleNamespace(characters={"her": {"mesh": {"points": p, "triangles": tris}, "look": BL.find(pkg, tris)}})), 64, 64)
    O._characters(b)
    assert len(b.sc.meshes) == 1
    b.sc.camera = Camera(position=(0, -1.1, 0), target=(0, 0, 0), up=(0, 0, 1), fov_deg=0.66, width=64, height=64)
    b.sc.lamps.append(Lamp("point", 9.0, (1, 1, 1), (0.15, -1.0, 0.2), radius=0.05))
    look_scene.finish(b)
    b.sc.max_bounces = 0
    r = FilmRenderer(b.sc)
    got = np.asarray(r.render(16), float)[..., 1]
    r.close()
    assert got.min() > 0.3 * np.median(got)


@pytest.mark.parametrize(("other", "left"), [("Brows_Transparency", []), ("Std_Eyelash", []), ("Std_Nails", [0.015, 0.0, -1.6])])
def test_a_body_with_hair_of_its_own_grows_none_from_dark_skin(monkeypatch, other, left):
    """A tear duct, the corners of the lips and the feet were taken for stubble, and painted brows got strokes on top."""
    from types import SimpleNamespace

    from orrunfx.character import scan_skin as SS

    eyes = np.array([0.0, -0.1, 1.6])
    marks = eyes + np.array([[0.03, 0.0, 0.015], [0.015, 0.0, 0.0], [0.1, 0.1, -1.6]])  # a brow, a tear duct, a foot
    st = SimpleNamespace(hair_cov=(marks, np.ones(3), 1e-6), scan_info={"eye_c": eyes})
    monkeypatch.setattr(BL, "_skin_maps", lambda *a: ({}, 0))
    monkeypatch.setattr(SS, "import_scan", lambda *a, **k: st)
    look = SimpleNamespace(materials=[SimpleNamespace(name="Std_Skin_Head", normal=None), SimpleNamespace(name=other, normal=None)],
                           material=np.zeros(3, int))  # fmt: skip
    got, _steps = BL._bake_skin(None, None, look, np.arange(3), 1.0, None)
    np.testing.assert_allclose(got.hair_cov[0][:, 2] - 1.6, left, atol=1e-9)
    assert len(got.hair_cov[1]) == len(left)


def test_a_grey_jpeg_with_a_few_tinted_pixels_is_still_an_opacity_picture():
    img = np.full((64, 64, 4), 255, np.uint8)
    img[..., :3] = 80
    img[5, 5, :3] = (80, 91, 82)
    assert (LR.solid_of(img)[10:] == 80).all()
    img[:32, :, 0] = 160  # a colour picture: its red says nothing
    assert (LR.solid_of(img) == 255).all()


def test_reading_and_combining_the_pictures_stops_when_asked(tmp_path):
    """The longest part of an import before the skin itself: it names its step, and Cancel is heard between pictures."""
    look = LR.FileLook(np.zeros(0, int), np.zeros((0, 3, 2)), [material(n, 16) for n in NAMES], [])
    heard = []
    with pytest.raises(progress.Stopped), progress.reporting(lambda *h: heard.append(h), lambda: len(heard) == 1):
        CC.finish(look, tmp_path / "b.obj")
    assert heard == [(0, 2, "Combining its pictures")]
    images = LR._Images(tmp_path)
    with pytest.raises(progress.Stopped), progress.reporting(None, lambda: True):
        images.file("skin.png")
    assert not images.notes
