# SPDX-License-Identifier: GPL-3.0-or-later
"""What other tools do with these files that a tidy test scene does not: mirrored and hidden parts, pictures of other kinds,
moved texture coordinates, instancer prototypes, files made of several files."""

import json
import struct
from dataclasses import replace

import numpy as np
import pytest

import shot
from orrunfx.core.commands import Engine
from orrunfx.core.file_nodes import doc_geometry
from orrunfx.interchange import images, props, read, write
from orrunfx.interchange import model as M
from orrunfx_testing import fbx


def crate(size=(1.0, 1.0, 1.0), at=(0, 0, 0)) -> M.Mesh:
    return replace(shot.box(size, at), material=None)


def volume(m: M.Mesh, p: np.ndarray) -> float:
    """Positive when the faces look out."""
    tri, _ = M.triangles(m.counts, m.indices)
    a, b, c = (p[np.asarray(m.indices)[tri[:, k]]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


@pytest.mark.parametrize("ext", ["usda", "abc", "glb", fbx()])
def test_a_mirrored_part_is_not_inside_out(tmp_path, ext):
    b = crate((0.1, 0.2, 0.3), (0.5, 0, 0))
    write(M.Doc([M.Node("left", -1, np.diag([-1.0, 1, 1, 1]), b)]), tmp_path / f"m.{ext}")
    d = read(tmp_path / f"m.{ext}")
    m = props.prop(d).nodes[0].data
    assert volume(m, m.points) == pytest.approx(0.006, rel=1e-4)
    assert m.points[:, 0].max() < 0
    g = doc_geometry(d, 0.0)
    faces = M.Mesh(g.P, np.diff(g.prim_start), g.vertex_point)
    assert volume(faces, np.asarray(g.P)) == pytest.approx(0.006, rel=1e-4)
    # the written normals and the faces agree
    a, b_, c = (np.asarray(g.P)[g.vertex_point[g.prim_start[:-1] + k]] for k in range(3))
    n = np.asarray(g.read("vertex", "N"))[g.prim_start[:-1]]
    assert (np.einsum("ij,ij->i", np.cross(b_ - a, c - a), n) > 0).all()


def test_a_picture_gltf_cannot_hold_is_turned_into_one_or_left_out(tmp_path):
    from PySide6.QtGui import QImage

    q = QImage(4, 4, QImage.Format.Format_RGB888)
    q.fill(0xFF3366)
    assert q.save(str(tmp_path / "d.bmp"))
    (tmp_path / "e.exr").write_bytes(b"\x76\x2f\x31\x01" + bytes(64))
    mats = [M.Material("a", images={"colour": M.Image("d.bmp", str(tmp_path / "d.bmp"))}),
            M.Material("b", images={"colour": M.Image("e.exr", str(tmp_path / "e.exr"))})]
    b = shot.box()
    d = M.Doc([M.Node("a", -1, np.eye(4), replace(b, material=np.zeros(6, int))),
               M.Node("b", -1, np.eye(4), replace(b, material=np.ones(6, int)))], mats)
    notes = write(d, tmp_path / "t.glb")
    assert len(notes) == 1 and "e.exr" in notes[0]
    got = read(tmp_path / "t.glb").materials
    assert tuple(images.pixels(got[0].images["colour"])[0, 0, :3]) == (0xFF, 0x33, 0x66) and not got[1].images
    write(props.prop(d), tmp_path / "p.glb")  # what Field Import reads


def _edit_glb(path, change):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + n])
    change(g)
    text = json.dumps(g).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + raw[20 + n:]
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body)


def test_moved_texture_coordinates_are_followed(tmp_path):
    px = np.full((4, 4, 4), 255, np.uint8)
    b = replace(shot.box(), material=np.zeros(6, int))
    d = M.Doc([M.Node("a", -1, np.eye(4), b)], [M.Material("a", images={"colour": images.png(px, "c")})])
    write(d, tmp_path / "t.glb")
    before = read(tmp_path / "t.glb").nodes[0].data.uv

    def change(g):
        g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = {
            "KHR_texture_transform": {"scale": [4, 2], "offset": [0.25, 0.5], "rotation": np.pi / 2}}
        g["materials"][0]["normalTexture"] = {"index": 0}
        g["extensionsUsed"] = g["extensionsRequired"] = ["KHR_texture_transform"]

    _edit_glb(tmp_path / "t.glb", change)
    got = read(tmp_path / "t.glb")
    u, v = before[:, 0], 1 - before[:, 1]
    assert np.allclose(got.nodes[0].data.uv, np.stack([2 * v + 0.25, 1 - (0.5 - 4 * u)], 1), atol=1e-6)
    assert any("different ways" in n for n in got.notes)


@pytest.mark.parametrize("ext", ["usda", "abc", "glb", fbx()])
def test_a_mesh_that_bends_does_not_keep_its_first_normals(tmp_path, ext):
    b = crate()
    n = np.repeat(np.eye(3)[[0, 0, 1, 1, 2, 2]], 4, 0)
    pts = np.stack([b.points, b.points * [1, 1, 2]])
    write(M.Doc([M.Node("a", -1, np.eye(4), replace(b, points=pts, normals=n))], frames=np.arange(2.0)), tmp_path / f"n.{ext}")
    d = read(tmp_path / f"n.{ext}")
    assert next(x.data for x in d.nodes if isinstance(x.data, M.Mesh)).normals is None


def test_hidden_parts_stay_out(tmp_path):
    from orrunfx.core import native

    write(M.Doc([M.Node("shown", -1, np.eye(4), crate()), M.Node("group"), M.Node("hull", 1, np.eye(4), crate())]),
          tmp_path / "h.fbx")
    raw = (tmp_path / "h.fbx").read_bytes()
    if not native.has("fbx_scene"):
        pytest.skip("reading FBX needs the compiled core")
    assert sum(isinstance(n.data, M.Mesh) for n in read(tmp_path / "h.fbx").nodes) == 2
    got = native._core.fbx_scene(raw, None, None)
    from orrunfx.interchange import fbx_in

    next(n for n in got["nodes"] if n["name"] == "group")["visible"] = False
    d = fbx_in._Reader(got, tmp_path / "h.fbx", False).doc
    assert [n.name for n in d.nodes if isinstance(n.data, M.Mesh)] == ["shown"] and "1 hidden object" in d.notes[-1]


def test_instancer_prototypes_are_not_shapes_of_their_own(tmp_path):
    pytest.importorskip("pxr")
    (tmp_path / "i.usda").write_text('''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def PointInstancer "trees"
    {
        rel prototypes = </World/trees/Prototypes/tree>
        int[] protoIndices = [0, 0]
        point3f[] positions = [(1, 0, 0), (2, 0, 0)]
        def Scope "Prototypes"
        {
            def Cube "tree"
            {
            }
        }
    }
    def Cube "rock"
    {
    }
}
''')
    d = read(tmp_path / "i.usda")
    assert sorted(type(n.data).__name__ for n in d.nodes if n.data is not None) == ["Mesh", "Points"]


def test_file_geometry_follows_the_layers_of_a_usd(tmp_path):
    pytest.importorskip("pxr")

    def save(x):
        write(M.Doc([M.Node("a", -1, shot.shift((x, 0, 0)), crate())]), tmp_path / "anim.usdc")

    save(0.0)
    (tmp_path / "shot.usda").write_text('#usda 1.0\n(\n    subLayers = [@./anim.usdc@]\n    defaultPrim = "Scene"\n'
                                        '    metersPerUnit = 1\n    upAxis = "Z"\n)\n')
    e = Engine()
    n = e.import_scene(str(tmp_path / "shot.usda"), kind="geometry")["node"]
    at = np.asarray(e.geometry(n).P)[:, 0].mean()
    key = e.node_key(n, 0.0, e.scene.graph)
    save(5.0)
    assert e.node_key(n, 0.0, e.scene.graph) != key
    assert np.asarray(e.geometry(n).P)[:, 0].mean() - at == pytest.approx(5.0, abs=1e-5)


@pytest.mark.parametrize("ext", ["usda", "abc"])
def test_materials_of_a_mesh_whose_faces_change(tmp_path, ext):
    a, b = (replace(shot.box(), material=np.zeros(6, int)) for _ in range(2))
    b = replace(b, counts=b.counts[:5], indices=b.indices[:20], uv=None if b.uv is None else b.uv[:20], material=b.material[:5])
    mats = [M.Material("red", (0.8, 0.1, 0.1)), M.Material("blue")]
    notes = write(M.Doc([M.Node("w", -1, np.eye(4), M.MeshFrames([a, b]))], mats, np.arange(2.0)), tmp_path / f"c.{ext}")
    if ext == "abc":
        assert any("which material" in n for n in notes)
        return
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(str(tmp_path / "c.usda"))
    prim = next(p for p in stage.Traverse() if p.GetTypeName() == "Mesh")
    assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim().GetName() == "red" and not notes
    b.material[:] = 1
    notes = write(M.Doc([M.Node("w", -1, np.eye(4), M.MeshFrames([a, b]))], mats, np.arange(2.0)), tmp_path / f"c.{ext}")
    assert any("which material" in n for n in notes)


def _mixed(tmp_path):
    """A file with a painted, a glowing and a textured part, loose points and a curve, and the scene that shows it."""
    b = shot.box()
    mats = [M.Material("steel", (0.6, 0.2, 0.1), 1.0, 0.25), M.Material("lamp", (0.1, 0.1, 0.1), 0.0, 0.4, 1.0, (2.0, 1.0, 0.0)),
            M.Material("cloth", (1.0, 1.0, 1.0), 0.0, 0.9, 0.5, images={"colour": images.png(np.full((4, 4, 4), 99, np.uint8), "c.png")})]
    d = M.Doc([M.Node("a", -1, np.eye(4), b), M.Node("b", -1, shot.shift((2, 0, 0)), replace(b, material=np.full(6, 2))),
               M.Node("dust", -1, np.eye(4), M.Points(np.eye(3) * 3, 0.02)),
               M.Node("wire", -1, np.eye(4), M.Curves(np.eye(3) * 4, np.array([3]), 0.01))], mats)
    write(d, tmp_path / "mixed.usda")
    e = Engine()
    out = e.import_scene(str(tmp_path / "mixed.usda"), kind="geometry")
    return d, e, out


def test_a_file_exported_again_keeps_everything(tmp_path):
    pytest.importorskip("pxr")
    d, e, out = _mixed(tmp_path)
    assert any("textures" in n for n in out["notes"])
    e.export_scene(str(tmp_path / "again.usdc"))
    got = read(tmp_path / "again.usdc")
    kinds = sorted(type(n.data).__name__ for n in got.nodes if n.data is not None and not isinstance(n.data, M.Camera))
    assert kinds == ["Curves", "Mesh", "Points"]
    dots = next(n.data for n in got.nodes if isinstance(n.data, M.Points))
    assert np.allclose(dots.points, np.eye(3) * 3) and np.allclose(dots.widths, 0.02)
    by_name = {m.name: m for m in got.materials}
    assert set(by_name) == {"steel", "lamp", "cloth"}
    for m in d.materials:
        g = by_name[m.name]
        assert (*g.colour, g.metallic, g.roughness, g.opacity, *g.emission) == pytest.approx(
            (*m.colour, m.metallic, m.roughness, m.opacity, *m.emission), abs=1e-5), m.name
    assert (images.pixels(by_name["cloth"].images["colour"]) == 99).all()
    fbx_out = e.export_scene(str(tmp_path / "again.fbx"))
    assert not any("points" in n or "lines" in n for n in fbx_out["objects"]) and len(fbx_out["notes"]) >= 2


def test_a_file_renders_in_its_own_materials(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    _, e, out = _mixed(tmp_path)
    sc, _notes = O.build_scene(O.shot_from_engine(e), 16, 16)
    seen = {m.name.rsplit(".", 1)[-1]: sc.materials[m.material] for m in sc.meshes if m.name.startswith(out["node"])}
    assert set(seen) == {"steel", "lamp", "cloth"}
    steel = seen["steel"]
    fx = O.shot_from_engine(e).effects
    assert len(fx) == 1 and fx[0][0] == out["node"]  # its loose points and curves are drawn from here
    assert steel.albedo == pytest.approx((0.6, 0.2, 0.1), abs=1e-4)
    assert (steel.bsdf.metallic, steel.bsdf.roughness) == pytest.approx((1.0, 0.25))
    assert seen["cloth"].opacity == pytest.approx(0.5) and steel.opacity == 1.0
    assert seen["lamp"].emission == pytest.approx((2.0, 1.0, 0.0), abs=1e-4)


def test_a_fast_turn_keeps_its_size_between_frames():
    m = np.stack([shot.turn(2, 0.0), shot.turn(2, 90.0) @ np.diag([1, 2, 1, 1.0])])
    half = M.Doc([M.Node("a", -1, m, shot.box())], frames=np.arange(2.0)).at(0.5).nodes[0].matrix
    assert np.allclose(half, shot.turn(2, 45.0) @ np.diag([1, 1.5, 1, 1.0]))
    flip = np.diag([-1.0, 1, 1, 1])
    assert np.allclose(M.between(flip, shot.turn(2, 90.0) @ flip, 0.5), shot.turn(2, 45.0) @ flip)
