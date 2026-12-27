# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported bodies keep their file's textures (docs/plans/import-body-textures.md): the readers, the bake against the
source texture, and the look following a pose into the renderer's scene and the live view."""

from __future__ import annotations

import json
import pickle
import shutil

import dressed_body as D
import numpy as np
import pytest
import test_import_body as T

from orrunfx.character import body_look as BL
from orrunfx.character import import_body as I
from orrunfx.character import look_read as LR
from orrunfx.character import scan_skin as SS

SKIN_MM = 4.0  # the made-up skin tone changes over tens of centimetres


@pytest.fixture(scope="module", autouse=True)
def coarse_grid():
    old = SS._GRID
    SS._GRID = SS.skin_grid(n_melanin=22, n_blood=30)
    yield
    SS._GRID = old


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    v, f = T.makehuman("woman")
    return D.write(tmp_path_factory.mktemp("dressed"), v, f)


@pytest.fixture(scope="module")
def baked(files, tmp_path_factory):
    """(package, points, triangles, the command's report)."""
    pkg = tmp_path_factory.mktemp("someone") / "someone_v001" / "someone.usda"
    pkg.parent.mkdir()
    v, f = T.makehuman("woman")
    return pkg, v, f, BL.bake(pkg, v, f, LR.read_look(files["obj"]), SKIN_MM)


def missing_share(st, sh) -> float:
    """Share of the shell's sheet, by area, that faces open air and has no baked surface between its two layers."""
    n = len(sh.rest)
    lay = [sh.rest_shell[k * n : (k + 1) * n][sh.tris].mean(1) for k in range(3)]
    path = [lay[0] * (1 - w) + lay[1] * w for w in np.linspace(0, 1, 9)]
    path += [lay[1] * (1 - w) + lay[2] * w for w in np.linspace(0, 1, 9)[1:]]
    d = np.array([st.distance(p) for p in path])
    met = ((d[:-1] < 0) & (d[1:] >= 0)).any(0)
    a = BL._areas(sh.rest, sh.tris)
    return float(a[~met & (d[-1] > 0)].sum() / a.sum())


def found(pkg, f) -> BL.BodyLook:
    look = BL.find(pkg, f)
    assert look is not None
    return look


def centres(v, f):
    return v[f].mean(1)


@pytest.mark.parametrize("kind", ["obj", "gltf", "usd"])
def test_every_format_gives_each_triangle_its_own_colour(files, kind):
    v, f = T.makehuman("woman")
    pts, tris = I.read_body(files[kind])
    p, _ = I.upright(pts, tris)
    look = LR.read_look(files[kind])
    assert len(look.material) == len(tris) == len(f) and not look.notes
    mid = centres(p, tris)
    want = {n: np.nonzero(D.dress(v, f)[0] == i)[0] for i, n in enumerate(D.dress(v, f)[1])}
    for i, m in enumerate(look.materials):
        sel = np.nonzero(look.material == i)[0]
        if not len(sel):
            continue
        assert len(sel) == len(want[m.name])
        got = BL._read(m.colour, look.uv[sel])[:, 0]
        src = D.colour_at(mid[sel], "skin" if m.name in ("Head", "Torso_Skin") else "part")
        assert np.abs(got - src).max() < 1.5, m.name
        assert m.orm[0, 0, 1] == (51 if m.name == "Buttons" else 153) and m.orm[0, 0, 2] == 0
        assert (m.alpha < 60).all() == (m.name == "Tearline")
    kinds, notes = BL.sort_parts(p, tris, look)
    got = {m.name: k for m, k in zip(look.materials, kinds, strict=True) if m.name}
    assert got == {"Head": "skin", "Torso_Skin": "skin", "Buttons": "part", "Tearline": "clear"}
    assert not any("Tearline" in n for n in notes) and any("Buttons" in n for n in notes)


def test_baked_colours_match_the_source_texture(baked):
    from orrunfx.character import skin_optics as SO

    pkg, v, f, report = baked
    assert report["parts"] == ["skin (skin)", "Buttons (part)", "Tearline (clear)"]
    look = found(pkg, f)
    skin, buttons, _tears = look.stores()
    m, _names = D.dress(v, f)
    mid = centres(v, f)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    body = np.nonzero(m < 2)[0][::7]
    want = D.colour_at(mid[body], "skin")
    off = np.abs(skin.sample("colour", mid[body], n[body])[:, :3] - want).mean(1)
    print("skin colour, of 255:", off.mean(), np.percentile(off, 99))
    assert off.mean() < 3.0  # T3
    epi, derm = (skin.sample(k, mid[body], n[body]) for k in ("skin_epi", "skin_derm"))
    P = np.c_[epi[:, 0], epi[:, 1], derm[:, 0], derm[:, 1], epi[:, 2], derm[:, 2]]
    de = np.linalg.norm(SO.lab(P) - SS.srgb_to_lab(want), axis=1)
    print("skin values as colour, dE:", de.mean(), np.percentile(de, 99))
    assert de.mean() < 3.0  # T4
    b = np.nonzero(m == 2)[0]
    off = np.abs(buttons.sample("colour", mid[b], n[b])[:, :3] - D.colour_at(mid[b], "part")).mean(1)
    print("part colour, of 255:", off.mean())
    assert off.mean() < 3.0
    rough = buttons.sample("roughmetal", mid[b], n[b])
    assert abs(rough[:, 0].mean() - 51) < 2 and rough[:, 1].max() < 2
    seen = np.unique(f[m < 2])
    off = np.abs(look.rgb[seen] - D.colour_at(v[seen], "skin")).mean(1)
    assert off.mean() < 3.0 and len(look.shown) == (m != 3).sum()  # the live view: colours, and no tear line


def test_the_look_follows_a_pose(baked):
    """A posed skin point finds its own rest point through the shell, so it keeps its colour; no pose is refused."""
    shell = pytest.importorskip("orrunrender.shell")
    pkg, v, f, _ = baked
    look = found(pkg, f)
    att, _r = T.rigged("woman")
    kept = []
    for name in ("elbow_90", "fist"):
        q = T.posed(att, T.owner_poses(att.skeleton)[name])
        parts = look.posed_parts(q, shell.ShellMap)
        assert [p[:2] for p in parts] == [("skin", "skin"), ("Buttons", "part"), ("Tearline", "clear")]
        sh = parts[0][3]
        kept.append(sh.rest_shell)
        assert sh.check()["inverted"] == 0
        t = sh.tris[::29]
        at = sh.posed[t].mean(1)
        back, rest = sh.to_rest(at), sh.rest[t].mean(1)
        ok = np.isfinite(back).all(1)
        away = np.linalg.norm(back[ok] - rest[ok], axis=1)
        off = np.abs(parts[0][2].sample("colour", back[ok]) - parts[0][2].sample("colour", rest[ok])).mean(1)
        # skin touching skin (lids, lips, toes) lies in two places of the shell at once, held apart at rest: either may answer
        again = np.linalg.norm(sh.to_posed(back[ok]) - at[ok], axis=1)
        print(name, "found", ok.mean(), "elsewhere", (away > 1e-4).mean(), "mm off p99", 1e3 * np.nanpercentile(again, 99), "colour off", off.mean())
        assert ok.mean() > 0.998 and (away > 1e-4).mean() < 0.03 and np.nanpercentile(again, 99) < 1e-4 and off.mean() < 0.5  # T5
    assert (look.folder / "shell0.npz").is_file()
    again = BL.BodyLook(look.folder).posed_parts(v, shell.ShellMap)
    assert np.array_equal(again[0][3].rest_shell, kept[0])


@pytest.mark.slow
def test_no_skin_is_missing(files, tmp_path):
    """At the size the app bakes, the baked surface lies inside its shell all over the body (a ray meets skin)."""
    shell = pytest.importorskip("orrunrender.shell")
    v, f = T.makehuman("woman")
    pkg = tmp_path / "p_v001" / "p.usda"
    pkg.parent.mkdir()
    BL.bake(pkg, v, f, LR.read_look(files["obj"]))
    _n, _k, st, sh = found(pkg, f).posed_parts(v, shell.ShellMap)[0]
    assert missing_share(st, sh) < 1e-3


def test_look_folder_and_damage(baked, tmp_path):
    pkg, _v, f, _ = baked
    root = tmp_path / "someone"
    shutil.copytree(pkg.parent, root / "someone_v001")
    first, second = root / "someone_v001" / "someone.usda", root / "someone_v002" / "someone.usda"
    second.parent.mkdir()
    look = found(first, f)
    assert pickle.loads(pickle.dumps(look)) is look and len(pickle.dumps(look)) < 1000  # frames carry the folder only
    assert BL.find(second, f) is None  # imported again without its look: another import's is not used
    with pytest.raises(ValueError, match="another mesh"):
        BL.find(first, f[:-1])
    assert BL.find(tmp_path / "gone" / "x.usda", f) is None and BL.find("", f) is None
    npz, doc = first.parent / "look" / "mesh.npz", first.parent / "look" / "look.json"
    hair = next(doc.parent.rglob("*tile_first*"))
    for file in (npz, hair):  # cut short, then put back
        whole = file.read_bytes()
        file.write_bytes(whole[: len(whole) // 2])
        BL._open.cache_clear()
        with pytest.raises(ValueError, match="damaged"):
            BL.find(first, f)
        assert BL.reopen(str(doc.parent)) is None
        file.write_bytes(whole)
    assert found(first, f)
    doc.write_text(json.dumps({**json.loads(doc.read_text()), "version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        BL.find(first, f)
    doc.write_text("[]")
    with pytest.raises(ValueError, match="damaged"):
        BL.find(first, f)
    shutil.rmtree(doc.parent)
    with pytest.raises(ValueError, match="missing"):
        BL.find(first, f)


def test_missing_and_palette_textures(tmp_path):
    """No texture found: the import says so. Triangles that each sit on one texel: their colours still arrive."""
    v, f = T.makehuman("woman")
    names = [LR.Material("Torso", LR._flat(0.8, 0.6, 0.5), LR._orm(0.5, 0.0), LR._flat(1.0), None, False)]
    look = LR.FileLook(np.zeros(len(f), int), np.zeros((len(f), 3, 2)), names, ["skin.png is not beside the file"])
    assert BL.bake(tmp_path / "p.usda", v, f, look) == {"parts": [], "notes": look.notes}
    grid = np.linspace(0, 1, 7)
    box = np.stack(np.meshgrid(grid, grid, [0.0], indexing="ij"), -1).reshape(-1, 3) * 0.06
    q = np.arange(49).reshape(7, 7)
    t = np.concatenate([np.c_[q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()],
                        np.c_[q[:-1, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()]])  # fmt: skip
    left = box[t].mean(1)[:, 0] < 0.03
    pal = np.zeros((8, 8, 3), np.uint8)
    pal[:, :4], pal[:, 4:] = (200, 30, 30), (30, 30, 200)
    uv = np.repeat(np.where(left[:, None], [[0.25, 0.5]], [[0.75, 0.5]])[:, None], 3, 1)
    shirt = LR.Material("Shirt", pal, LR._orm(0.5, 0.0), LR._flat(1.0), None, True)
    r = BL.bake(tmp_path / "p.usda", box, t, LR.FileLook(np.zeros(len(t), int), uv, [shirt], []))
    assert r is not None and r["parts"] == ["Shirt (part)"]
    st = found(tmp_path / "p.usda", t).stores()[0]
    mid = box[t].mean(1)
    clear = np.abs(mid[:, 0] - 0.03) > 0.008
    c = st.sample("colour", mid[clear], np.tile([0.0, 0, 1], (clear.sum(), 1)))[:, :3]
    want = np.where(left[clear, None], [[200, 30, 30]], [[30, 30, 200]])
    assert np.abs(c - want).max() < 3


@pytest.mark.parametrize(("name", "rgb", "kind", "says"), [
    ("Std_Skin_Head", (205, 160, 135), "skin", ""), ("Body", (60, 40, 30), "skin", "darker"),
    ("Body", (50, 33, 25), "skin", "darker"), ("Body", (230, 160, 150), "skin", ""),
    ("Seyed_Skin", (205, 160, 135), "skin", ""), ("Std_Nails", (205, 160, 135), "part", ""),
    ("Body", (60, 160, 70), "part", "no skin's"), ("Body", (90, 90, 90), "part", "no skin's"),
    ("Body", (40, 60, 160), "part", "no skin's"), ("Std_Eyelash", (58, 29, 21), "left out", "no opacity map"),
    ("Skin_Lashless", (205, 160, 135), "skin", "")])  # fmt: skip
def test_what_counts_as_skin(name, rgb, kind, says):
    """People of every tone are skin, painted bodies are not, and nails keep their own surface."""
    v, f = T.makehuman("woman")
    m = LR.Material(name, np.full((4, 4, 3), rgb, np.uint8), LR._orm(0.5, 0.0), LR._flat(1.0), None, True)
    kinds, notes = BL.sort_parts(v, f, LR.FileLook(np.zeros(len(f), int), np.zeros((len(f), 3, 2)), [m], []))
    assert kinds == [kind] and (says in " ".join(notes) if says else not notes)


def test_reader_oddities(tmp_path):
    """Missing maps, spaces and options in names, counting back, no coordinates: read or noted, never a crash."""
    img = np.zeros((4, 4, 3), np.uint8) + np.uint8([200, 100, 50])
    D.write_png(tmp_path / "a map.png", img)
    (tmp_path / "m.mtl").write_text("newmtl one\nKd 1 1 1\nmap_Kd -s 1 1 1 -bm 0.5 a map.png\nmap_Bump grey.png\n"
                                    "newmtl two\nKd 0.5 0.25 1\nNs 98\nmap_Kd //server/share/gone.png\n")  # fmt: skip
    D.write_png(tmp_path / "grey.png", np.full((4, 4, 3), 90, np.uint8))
    (tmp_path / "m.obj").write_text("mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                                    "usemtl one\nf -4/-4 -3/-3 -2/-2 -1/-1\nusemtl two\nf 1 2 3\n")  # fmt: skip
    r = LR.read_look(tmp_path / "m.obj")
    one, two = r.materials
    assert r.material.tolist() == [0, 0, 1] and one.mapped and not two.mapped
    assert (one.colour == img).all() and one.normal is None
    assert np.allclose(r.uv[1], [[0, 1], [1, 0], [0, 0]])  # the quad's second triangle, v turned down
    assert two.colour[0, 0].tolist() == [188, 137, 255] and two.orm[0, 0, 1] == round(255 * (2 / 100) ** 0.5)
    assert any("height map" in n for n in r.notes) and any("gone.png" in n for n in r.notes)


def test_colour_map_named_as_opacity_stays_solid(tmp_path):
    D.write_png(tmp_path / "skin.png", np.zeros((4, 4, 3), np.uint8) + np.uint8([200, 150, 120]))
    (tmp_path / "m.mtl").write_text("newmtl a\nmap_Kd skin.png\nmap_d skin.png\n")
    (tmp_path / "m.obj").write_text("mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nusemtl a\nf 1/1 2/1 3/1\n")
    assert (LR.read_look(tmp_path / "m.obj").materials[0].alpha == 255).all()


def test_usd_values_through_material_inputs(tmp_path):
    """Exporters publish a shader's values as inputs of the material: the reader follows them."""
    D.write_png(tmp_path / "a.png", np.zeros((4, 4, 3), np.uint8) + np.uint8([10, 200, 30]))
    (tmp_path / "m.usda").write_text("""#usda 1.0
(upAxis = "Z")
def Mesh "m" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    texCoord2f[] primvars:map1 = [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)] (interpolation = "vertex")
    rel material:binding = </mat>
}
def Material "mat" {
    string inputs:stName = "map1"
    float inputs:rough = 0.2
    asset inputs:img = @./a.png@
    token outputs:surface.connect = </mat/s.outputs:surface>
    def Shader "s" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </mat/t.outputs:rgb>
        float inputs:roughness.connect = </mat.inputs:rough>
        token outputs:surface
    }
    def Shader "t" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file.connect = </mat.inputs:img>
        float2 inputs:st.connect = </mat/r.outputs:result>
        float3 outputs:rgb
    }
    def Shader "r" {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname.connect = </mat.inputs:stName>
        float2 outputs:result
    }
}
""")
    r = LR.read_look(tmp_path / "m.usda")
    m = r.materials[0]
    assert m.mapped and m.colour[0, 0].tolist() == [10, 200, 30] and m.orm[0, 0, 1] == 51 and not r.notes
    assert np.allclose(r.uv[0], [[0.1, 0.8], [0.3, 0.6], [0.5, 0.4]])


def test_gltf_maps_with_other_coordinates_are_noted():
    tiled = {"index": 1, "extensions": {"KHR_texture_transform": {"scale": [10, 10]}}}
    m = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "normalTexture": tiled}
    assert LR._gltf_coords(m) == LR._gltf_place({"index": 0}) != LR._gltf_place(tiled)
    assert LR._gltf_coords({"normalTexture": tiled}) == LR._gltf_place(tiled)


def test_rig_is_the_same_with_and_without_the_look(files, tmp_path):
    from orrunfx.character.core.package import read_character

    got = [read_character(I.import_package(files["obj"], "p", tmp_path / str(k), look=k, skin_mm=SKIN_MM)[0])
           for k in (False, True)]  # fmt: skip
    for key in ("points", "face_counts", "face_indices", "joint_indices", "joint_weights"):
        a, b = (np.asarray(getattr(c.body, key)) for c in got)
        assert a.size and np.array_equal(a, b), key  # T1


def test_command_brings_the_look_into_the_scene(files, tmp_path, monkeypatch):
    """Import Body on a textured file: the frame carries the look, and the final render's scene draws it."""
    from orrunfx.core.commands import CommandError, Engine

    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path))
    e = Engine()
    with pytest.raises(CommandError, match="skin_mm"):
        e.import_body(str(files["obj"]), skin_mm=0.01)
    r = e.import_body(str(files["obj"]), name="someone", tier="far", skin_mm=SKIN_MM)
    assert r["look"]["parts"] == ["skin (skin)", "Buttons (part)", "Tearline (clear)"]
    v, f = T.makehuman("woman")
    from orrunfx.character.core.package import read_character

    ch = read_character(r["package"])
    assert np.abs(ch.body.points - v).max() < 1e-6 and (np.asarray(ch.body.face_indices).reshape(-1, 3) == f).all()  # T1
    e.build()
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    shot = O.shot_from_engine(e)
    entry = shot.snap.characters["someone"]
    assert entry["look"].live(entry["mesh"]["triangles"]).shape == ((D.dress(v, f)[0] != 3).sum(), 3)
    sc, notes = O.build_scene(shot, 64, 48)
    names = [x.name for x in sc.fields]
    assert names == ["someone.0.skin", "someone.1.Buttons"] and all(x.shell is not None for x in sc.fields)
    assert "someone" not in {x.name for x in sc.meshes}
    assert sc.materials[sc.fields[0].material].skin is not None
    e.character_hide("someone", marble={"amount": 1.0, "ember": 1.0})  # marble on its own skin, and its eyes glow
    e.build()
    marbled, said = O.build_scene(O.shot_from_engine(e), 64, 48)
    assert {x.name for x in marbled.meshes if ".ember" in x.name} == {"someone.ember0", "someone.ember1"}, said
    assert marbled.fields[0].shell is not None and marbled.fields[0].bricks is not sc.fields[0].bricks
    worn, look = O.shot_from_engine(e).snap.characters["someone"]["hide"], entry["look"]
    live = worn.skin_rgb(look.rgb, look.skin_points)
    assert 0 < look.skin_points.sum() < len(look.rest) and (live[~look.skin_points] == look.rgb[~look.skin_points]).all()
    assert (live != look.rgb)[look.skin_points].any()
    shutil.rmtree(entry["look"].folder)  # gone from under a running scene: the plain body, and a note
    entry["look"] = BL.BodyLook.__new__(BL.BodyLook)
    entry["look"].__dict__.update(folder=tmp_path / "x", doc={"parts": [{"store": "part0", "steps": 0, "name": "skin"}]},
                                  rest=v, arrays={}, _stores=None, _shells=None)  # fmt: skip
    sc, notes = O.build_scene(shot, 64, 48)
    assert "someone" in {x.name for x in sc.meshes} and any("without its textures" in n for n in notes)
