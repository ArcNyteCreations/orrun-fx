# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported bodies keep their file's textures (docs/plans/import-body-textures.md): the readers, the bake against the
source texture, and the look following a pose into the renderer's scene and the live view."""

from __future__ import annotations

import json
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
    assert got == {"Head": "skin", "Torso_Skin": "skin", "Buttons": "part", "Tearline": "left out"}
    assert any("Tearline" in n for n in notes) and any("Buttons" in n for n in notes)


def test_baked_colours_match_the_source_texture(baked):
    from orrunfx.character import skin_optics as SO

    pkg, v, f, report = baked
    assert report["parts"] == ["skin (skin)", "Buttons (part)"]
    look = found(pkg, f)
    skin, buttons = look.stores()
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
        assert [p[:2] for p in parts] == [("skin", "skin"), ("Buttons", "part")]
        sh = parts[0][3]
        kept.append(sh.rest_shell)
        assert sh.check()["inverted"] == 0
        t = sh.tris[::29]
        back, rest = sh.to_rest(sh.posed[t].mean(1)), sh.rest[t].mean(1)
        ok = np.isfinite(back).all(1)
        away = np.linalg.norm(back[ok] - rest[ok], axis=1)
        off = np.abs(parts[0][2].sample("colour", back[ok]) - parts[0][2].sample("colour", rest[ok])).mean(1)
        print(name, "found", ok.mean(), "mm away p99", 1e3 * np.percentile(away, 99), "colour off", off.mean())
        assert ok.mean() > 0.998 and np.percentile(away, 99) < 1e-4 and off.mean() < 0.5  # T5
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


def test_look_folder_versions_and_damage(baked, tmp_path):
    pkg, _v, f, _ = baked
    root = tmp_path / "someone"
    shutil.copytree(pkg.parent, root / "someone_v001")
    first, second = root / "someone_v001" / "someone.usda", root / "someone_v002" / "someone.usda"
    second.parent.mkdir()
    assert found(second, f).folder == first.parent / "look"  # published again: the same skin keeps its look
    assert BL.find(second, f[:-1]) is None  # another mesh does not get it
    assert BL.find(tmp_path / "gone" / "x.usda", f) is None and BL.find("", f) is None
    doc = first.parent / "look" / "look.json"
    doc.write_text(json.dumps({**json.loads(doc.read_text()), "version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        BL.find(first, f)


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


def test_command_brings_the_look_into_the_scene(files, tmp_path, monkeypatch):
    """Import Body on a textured file: the frame carries the look, and the final render's scene draws it."""
    from orrunfx.core.commands import CommandError, Engine

    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path))
    e = Engine()
    with pytest.raises(CommandError, match="skin_mm"):
        e.import_body(str(files["obj"]), skin_mm=0.01)
    r = e.import_body(str(files["obj"]), name="someone", tier="far", skin_mm=SKIN_MM)
    assert r["look"]["parts"] == ["skin (skin)", "Buttons (part)"]
    v, f = T.makehuman("woman")
    from splatchar.package import read_character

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
    shutil.rmtree(entry["look"].folder)  # gone from under a running scene: the plain body, and a note
    entry["look"] = BL.BodyLook.__new__(BL.BodyLook)
    entry["look"].__dict__.update(folder=tmp_path / "x", doc={"parts": [{"store": "part0", "steps": 0, "name": "skin"}]},
                                  rest=v, arrays={}, _stores=None, _shells=None)  # fmt: skip
    sc, notes = O.build_scene(shot, 64, 48)
    assert "someone" in {x.name for x in sc.meshes} and any("without its textures" in n for n in notes)
