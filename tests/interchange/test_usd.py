# SPDX-License-Identifier: GPL-3.0-or-later
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx.interchange import images, usd_io
from orrunfx.interchange import model as M


@pytest.mark.parametrize("ext", ["usda", "usdc", "usd"])
def test_round_trip(tmp_path, ext):
    a = shot.make()
    assert usd_io.write(a, tmp_path / f"s.{ext}") == []
    assert [p.name for p in tmp_path.iterdir()] == [f"s.{ext}"]
    b = usd_io.read(tmp_path / f"s.{ext}")
    assert b.fps == 24 and np.allclose(b.frames, a.frames) and b.notes == []
    assert {n.name for n in a.nodes} == {n.name for n in b.nodes}
    for name in ("crate", "flag", "arm"):
        ma, mb = (d.nodes[shot.by_name(d, name)].data for d in (a, b))
        assert np.array_equal(ma.counts, mb.counts) and np.array_equal(ma.indices, mb.indices)
        assert np.abs(shot.corners(a, name) - shot.corners(b, name)).max() < 1e-6
    ma, mb = (d.nodes[shot.by_name(d, "crate")].data for d in (a, b))
    assert np.abs(ma.uv - mb.uv).max() < 1e-7 and np.abs(ma.normals - mb.normals).max() < 1e-6
    assert [b.materials[k].name for k in mb.material] == [a.materials[k].name for k in ma.material]
    ca, cb = shot.by_name(a, "shot_cam"), shot.by_name(b, "shot_cam")
    la, lb = a.nodes[ca].data, b.nodes[cb].data
    assert np.abs(a.world(ca) - b.world(cb)).max() < 1e-9 and np.abs(la.fov_y() - lb.fov_y()).max() < 1e-7
    assert np.allclose(la.focal, lb.focal) and lb.width == pytest.approx(36)
    sa, sb = (d.nodes[shot.by_name(d, "arm_rig")].data for d in (a, b))
    assert sb.names == sa.names and np.array_equal(sa.parents, sb.parents) and np.abs(sa.bind - sb.bind).max() < 1e-9
    got = {m.name: m for m in b.materials}
    for x in a.materials:
        assert got[x.name].colour == pytest.approx(x.colour) and got[x.name].metallic == pytest.approx(x.metallic)
        assert got[x.name].roughness == pytest.approx(x.roughness)


def test_pixar_poses_the_arm_the_same(tmp_path):
    """UsdSkel's own skinning of what we wrote, not our reading of it."""
    from pxr import Usd, UsdGeom, UsdSkel

    a = shot.make()
    usd_io.write(a, tmp_path / "s.usda")
    stage = Usd.Stage.Open(str(tmp_path / "s.usda"))
    UsdSkel.BakeSkinning(stage.Traverse())
    arm = next(p for p in stage.Traverse() if p.GetName() == "arm")
    truth = a.world_points(shot.by_name(a, "arm"))
    for f, t in enumerate(a.frames):
        w = np.array(UsdGeom.Xformable(arm).ComputeLocalToWorldTransform(t)).T
        assert np.abs(M.moved(w, np.array(UsdGeom.Mesh(arm).GetPointsAttr().Get(t))) - truth[f]).max() < 1e-5


def test_what_changes_in_number_keeps_every_frame(tmp_path):
    rng = np.random.default_rng(2)
    a = M.Doc(frames=np.arange(3.0) + 10, fps=30.0)
    drops = [rng.random((n, 3)) for n in (4, 0, 7)]
    a.add(M.Node("spray", -1, np.eye(4), M.Points(drops, 0.02)))
    boxes = [shot.box((1, 1, k + 1.0)) for k in range(3)]
    boxes[1] = M.Mesh(np.eye(3), np.array([3]), np.arange(3), np.zeros((3, 2)), np.ones((3, 3)))
    a.add(M.Node("water", -1, np.eye(4), M.MeshFrames(boxes)))
    a.add(M.Node("hair", -1, np.eye(4), M.Curves(rng.random((3, 5, 3)), np.array([2, 3]), 0.004)))
    usd_io.write(a, tmp_path / "s.usdc")
    b = usd_io.read(tmp_path / "s.usdc")
    spray, water, hair = (b.nodes[shot.by_name(b, n)].data for n in ("spray", "water", "hair"))
    for x, y in zip(drops, spray.points, strict=True):
        assert x.shape == y.shape and np.allclose(x, y, atol=1e-6)
    for x, y in zip(boxes, water.frames, strict=True):
        assert np.array_equal(x.indices, y.indices) and np.allclose(x.points, y.points, atol=1e-6)
    assert np.allclose(hair.points, a.nodes[2].data.points, atol=1e-6) and spray.widths == pytest.approx(0.02)


def test_centimetres_y_up_and_left_handed(tmp_path):
    (tmp_path / "s.usda").write_text("""#usda 1.0
( upAxis = "Y"
  metersPerUnit = 0.01 )
def Mesh "tri" {
    uniform token orientation = "leftHanded"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 200, 0)]
    texCoord2f[] primvars:uv = [(0, 0), (1, 0), (0, 1)] ( interpolation = "vertex" )
}
""")
    d = usd_io.read(tmp_path / "s.usda")
    p = shot.corners(d, "tri")[0]
    assert np.allclose(p, [[0, 0, 2], [1, 0, 0], [0, 0, 0]])
    assert np.allclose(d.nodes[0].data.uv, [[0, 1], [1, 0], [0, 0]])


def test_textures_go_beside_the_file(tmp_path):
    pix = np.random.default_rng(1).integers(0, 256, (4, 6, 4), np.uint8)
    pix[..., 3] = 255
    a = shot.make(1)
    a.materials[0].images = {k: images.png(pix, k) for k in ("colour", "metal_rough", "normal", "emission")}
    usd_io.write(a, tmp_path / "s.usda")
    got = next(m for m in usd_io.read(tmp_path / "s.usda").materials if m.name == "red paint")
    assert set(got.images) == {"colour", "metal_rough", "normal", "emission"}
    assert all(np.array_equal(images.pixels(im), pix) for im in got.images.values())


def test_broken_files_say_so(tmp_path):
    usd_io.write(shot.make(), tmp_path / "s.usdc")
    raw = (tmp_path / "s.usdc").read_bytes()
    bad = tmp_path / "bad.usdc"
    for n in (0, 10, len(raw) // 2):
        bad.write_bytes(raw[:n])
        with pytest.raises(M.InterchangeError):
            usd_io.read(bad)
    (tmp_path / "x.usda").write_text("#usda 1.0\ndef Mesh \"m\" {\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0,1,9]\n"
                                    " point3f[] points = [(0,0,0)]\n}\n")
    with pytest.raises(M.InterchangeError, match="do not fit"):
        usd_io.read(tmp_path / "x.usda")
