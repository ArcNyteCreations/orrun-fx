# SPDX-License-Identifier: GPL-3.0-or-later
"""Files of other tools in and out of a scene: describe_file, import_scene, export_scene, File Geometry, the camera."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx_testing import fbx
from orrunfx import interchange as X
from orrunfx.core import render_camera as RC
from orrunfx.core import simcache
from orrunfx.core.commands import CommandError, Engine
from orrunfx.interchange import model as M


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def _sim(e, frames=4):
    e.set_tank(lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.0])
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 0.4], half_extents=[0.1, 0.2, 0.1])
    e.create_object("metal_sheet", "flag", position=[0.5, 0.0, 0.8], size=[0.4, 0.3], welded="none")
    e.create_object("fluid_block", "water", lo=[-0.9, -0.9, 0.0], hi=[-0.5, -0.5, 0.3], spacing=0.05)
    e.start_recording()
    e.step(frames)


def _node(d, name):
    return next(i for i, n in enumerate(d.nodes) if n.name == name)


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("ext", ["usdc", "abc", "glb", fbx()])
def test_a_recorded_sim_goes_out_as_it_was_recorded(engine, tmp_path, ext):
    _sim(engine)
    out = engine.export_scene(str(tmp_path / f"s.{ext}"))
    assert (out["start"], out["end"]) == (0, 4) and out["bytes"] > 0
    d = X.read(tmp_path / f"s.{ext}")
    rec = engine.recorder.frames
    if ext in ("usdc", "abc"):
        assert np.allclose(d.frames, range(5))
    box = next(i for i, n in enumerate(d.nodes) if n.name == "geo" or (n.name == "crate" and n.data is not None))
    w = np.broadcast_to(d.world(box), (5, 4, 4))
    p = np.stack([M.moved(m, d.nodes[box].data.points) for m in w])
    assert np.abs(p.mean(1) - [f["bodies"][0][:3] for f in rec]).max() < 1e-5
    sheet = d.world_points(_node(d, "flag"))
    want = np.stack([f["sheets"]["flag"] for f in rec])
    if ext in ("usdc", "abc"):
        assert np.abs(sheet - want).max() < 1e-6
        water = d.nodes[_node(d, "water")].data
        assert all(np.abs(a - f["points"]).max() < 1e-6 for a, f in zip(water.points, rec, strict=True))
    else:  # these split points by corner, so the order is not the recorder's: same place at every frame
        assert np.abs(sheet.min(1) - want.min(1)).max() < 1e-5 and np.abs(sheet.max(1) - want.max(1)).max() < 1e-5


@pytest.mark.parametrize("ext", ["usdc", "abc", "glb", fbx()])
def test_recorded_cloth_goes_out_as_it_was_recorded(engine, tmp_path, ext):
    engine.create_object("strap", "belt", start=[0.11, 0, 1], end=[0.3, 0, 1], material="leather")
    engine.start_recording()
    engine.step(3)
    engine.export_scene(str(tmp_path / f"s.{ext}"))
    d = X.read(tmp_path / f"s.{ext}")
    want = np.stack([f["cloth"]["belt"] for f in engine.recorder.frames])
    assert np.abs(want[-1] - want[0]).max() > 1e-3  # it falls
    got = [d.world_points(i) for i, n in enumerate(d.nodes) if isinstance(n.data, M.Mesh)]
    got = next(g for g in got if g.ndim == 3 and abs(np.ptp(g[0], 0) - np.ptp(want[0], 0)).max() < 1e-4)
    if ext in ("usdc", "abc"):
        assert np.abs(got - want).max() < 1e-6
    else:  # points split at corners: the same places, frame by frame
        from scipy.spatial import cKDTree

        for a, b in zip(got, want, strict=True):
            assert max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) < 1e-5


@pytest.mark.usefixtures("vulkan")
def test_only_some_frames_and_plain_refusals(engine, tmp_path):
    _sim(engine)
    out = engine.export_scene(str(tmp_path / "s.abc"), start=1, end=3)
    assert (out["start"], out["end"]) == (1, 3)
    for kw, why in (({"start": 2, "end": 9}, "not all recorded"), ({"start": 3, "end": 1}, "before start")):
        with pytest.raises(CommandError, match=why):
            engine.export_scene(str(tmp_path / "x.abc"), **kw)
    with pytest.raises(CommandError, match="must end in"):
        engine.export_scene(str(tmp_path / "x.obj"))
    with pytest.raises(CommandError, match="nothing to export"):
        Engine().export_scene(str(tmp_path / "x.abc"))
    with pytest.raises(CommandError):
        engine.describe_file(str(tmp_path / "none.fbx"))
    assert not (tmp_path / "x.abc").exists()


@pytest.mark.parametrize("ext", ["usdc", "abc", "glb", fbx()])
def test_a_moving_file_comes_in_and_moves(engine, tmp_path, ext):
    a = shot.make()
    p = tmp_path / f"s.{ext}"
    X.write(a, p)
    told = engine.describe_file(str(p))
    assert told["moves"] and {"mesh", "camera"} <= {o["kind"] for o in told["objects"]}
    undo = len(engine._undo)
    out = engine.import_scene(str(p))
    assert len(engine._undo) == undo + 1 and out["kind"] == "geometry" and out["camera"] == "shot_cam"
    d = X.read(p, fps=24)
    for f in (d.frames[0], d.frames[2], d.frames[-1] + 50):
        geo = engine.geometry(out["node"], frame=float(f))
        s = d.at(float(f))
        want = np.concatenate([s.world_points(i) for i, n in enumerate(s.nodes) if isinstance(n.data, M.Mesh)])
        assert np.abs(geo.P - want).max() < 1e-9
        assert geo.has_attrib("vertex", "uv") and "crate" in set(geo.read("prim", "name").reshape(-1))
    # the camera: where the file's own one stands, at a frame between two keys too
    cam = _node(d, "shot_cam")
    for k in (0, 3):
        got = RC.camera_at(engine.scene, float(d.frames[k]))
        assert np.abs(np.array(got["eye"]) - d.world(cam)[k][:3, 3]).max() < 1e-5
        assert np.abs(RC.matrix_of(got)[:3, :3] - M.rigid(d.world(cam))[k][:3, :3]).max() < 1e-5
    engine.undo()
    assert engine.scene.render.camera is None and engine.scene.anim is None and out["node"] not in engine.scene.graph["nodes"]


def test_the_camera_goes_out_as_it_came_in(engine, tmp_path):
    a = shot.make()
    X.write(a, tmp_path / "in.usdc")
    engine.import_scene(str(tmp_path / "in.usdc"), kind="camera")
    engine.set_render_settings(width=1920, height=1080)
    engine.export_scene(str(tmp_path / "out.usdc"), start=int(a.frames[0]), end=int(a.frames[-1]))
    b = X.read(tmp_path / "out.usdc")
    ia, ib = _node(a, "shot_cam"), _node(b, "render_camera")
    assert np.abs(M.rigid(a.world(ia)) - b.world(ib)).max() < 1e-6
    ca, cb = a.nodes[ia].data, b.nodes[ib].data
    assert np.allclose(np.asarray(ca.focal) / ca.width, np.asarray(cb.focal) / cb.width, rtol=1e-6)


@pytest.mark.usefixtures("vulkan")
def test_a_camera_move_never_runs_a_sim_again(engine, tmp_path):
    _sim(engine, 2)
    before, sim = simcache.sim_key(engine.scene), engine.sim
    X.write(shot.make(), tmp_path / "in.usdc")
    engine.import_scene(str(tmp_path / "in.usdc"), kind="camera")
    assert RC.moves(engine.scene) and engine.sim is sim and simcache.sim_key(engine.scene) == before
    p = tmp_path / "s.orrun"
    engine.save_scene(str(p))
    e = Engine()
    e.load_scene(str(p))
    assert RC.camera_at(e.scene, 3.5) == RC.camera_at(engine.scene, 3.5)
    engine.set_render_settings(camera={"eye": [2, 2, 1], "target": [0, 0, 0]})  # a camera set by hand stands still
    assert not RC.moves(engine.scene)


@pytest.mark.parametrize("ext", ["abc", "usda", fbx()])
def test_a_still_prop_becomes_a_field(engine, tmp_path, monkeypatch, ext):
    pytest.importorskip("splatchar")
    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "cache"))
    d = M.Doc(materials=[M.Material("red", (0.8, 0.05, 0.05))])
    b = shot.box((0.1, 0.1, 0.1))
    b.material = np.zeros(len(b.counts), int)
    b.uv = None
    d.add(M.Node("prop", -1, np.eye(4), b))
    lo, hi = b.points.min(0), b.points.max(0)
    X.write(d, tmp_path / f"p.{ext}")
    out = engine.import_scene(str(tmp_path / f"p.{ext}"), name=f"prop_{ext}")
    assert out["kind"] == "field"
    f = engine.field(out["node"])
    mid = 0.5 * (lo + hi)
    q = np.array([mid, [mid[0], mid[1], hi[2]], [mid[0], mid[1], hi[2] + 0.05]])
    got = f.distance(q)
    assert got[0] < -0.02 and abs(got[1]) < 2e-3 and abs(got[2] - 0.05) < 2e-3


def test_names_scale_offset_and_speed_of_file_geometry(engine, tmp_path):
    a = shot.make()
    X.write(a, tmp_path / "s.usdc")
    n = engine.import_scene(str(tmp_path / "s.usdc"), offset=10, scale=2.0)["node"]
    f0 = float(a.frames[2])
    engine.set_node_param(n, "objects", "fl*")
    geo = engine.geometry(n, frame=f0 + 10)
    assert np.abs(geo.P - 2.0 * a.world_points(_node(a, "flag"))[2]).max() < 1e-6
    engine.set_node_param(n, "speed", 0.0)
    assert np.abs(engine.geometry(n, frame=99.0).P - 2.0 * a.world_points(_node(a, "flag"))[0]).max() < 1e-6
    with pytest.raises(CommandError, match="nothing in the file"):
        engine.set_node_param(n, "objects", "nobody")
        engine.geometry(n, frame=1.0)


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("ext", ["usdc", "abc"])
def test_one_recorded_frame_keeps_its_number(engine, tmp_path, ext):
    _sim(engine, 3)
    out = engine.export_scene(str(tmp_path / f"s.{ext}"), start=2, end=2)
    d = X.read(tmp_path / f"s.{ext}")
    assert (out["start"], out["end"]) == (2, 2) and (ext == "abc" or np.allclose(d.frames, [2]))
    assert np.abs(d.world_points(_node(d, "flag")) - engine.recorder.frames[2]["sheets"]["flag"]).max() < 1e-6


def test_export_loads_only_the_frames_it_writes(engine, tmp_path, monkeypatch):
    from orrunfx.core import cache

    engine.set_tank(lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.0])
    engine.create_object("metal_sheet", "flag", position=[0.5, 0.0, 0.8], size=[0.4, 0.3], welded="none")
    engine.start_recording(str(tmp_path / "take.orc"))
    engine.step(8)
    loaded, load = set(), cache._DiskFrames.__getitem__
    monkeypatch.setattr(cache._DiskFrames, "__getitem__", lambda self, i: (loaded.add(i), load(self, i))[1])
    engine.export_scene(str(tmp_path / "s.abc"), start=3, end=4)
    assert loaded and loaded <= {3, 4}


def test_sizes_of_points_go_out():
    from orrunfx.core.geometry import Geometry
    from orrunfx.interchange import gather

    g = Geometry.from_points(np.eye(3))
    g.set_attrib("point", "pscale", np.array([0.01, 0.02, 0.03], np.float32))
    assert np.allclose(gather.shapes_of(g, [])["dots"].widths, [0.02, 0.04, 0.06])


@pytest.mark.usefixtures("vulkan")
def test_keying_the_camera_by_hand_never_runs_a_sim_again(engine):
    _sim(engine, 2)
    sim = engine.sim
    engine.anim_set_key(RC.PATHS[0], 1.0, [2.0, -2.0, 1.0])
    assert engine.sim is sim


def test_node_materials_and_copies_go_with_a_files_own_materials(engine, tmp_path):
    from orrunfx.core import looks as L
    from orrunfx.core import values as V
    from orrunfx.core.look_nodes import put
    from orrunfx.interchange.gather import shapes_of
    from orrunfx.render import orrun as O

    a = M.Doc([M.Node("crate", -1, np.eye(4), shot.box())], shot.make().materials)
    X.write(a, tmp_path / "c.usdc")
    n = "crate"
    engine.create_node("file_geometry", n, {"path": str(tmp_path / "c.usdc")})
    geo = engine.geometry(n).copy()
    red = np.array(["red" in str(x) for x in geo.read("prim", "file_material")])
    assert red.sum() == 3
    geo.set_attrib("prim", "mine", (~red).astype(float))
    glow = L.Shader(emit=V.to(0.9, 3))
    put(geo, L.dump(glow), V.attr("mine", 1))

    s = O.Shot(scene=engine.scene, camera=O.ShotCamera((0, -4, 0), (0, 0, 0), fov=0.4))
    O.geometry_items(s, "crate", geo)
    assert len(s.meshes) == 2 and sum(len(m.triangles) for m in s.meshes) == 12
    nodes, plain = sorted(s.meshes, key=lambda m: not m.look)
    assert nodes.look and not plain.look and np.allclose(plain.colour, (0.8, 0.1, 0.05), atol=1e-3)
    assert plain.values["roughness"] == pytest.approx(0.4, abs=1e-3)

    mats: list = []
    got = shapes_of(geo, mats)["mesh"]
    assert np.allclose(mats[got.material[red][0]].colour, (0.8, 0.1, 0.05), atol=1e-3)
    assert mats[got.material[~red][0]].name.startswith("nodes_")

    engine.create_node("instance_on_points", "copies", {})
    engine.connect(n, "geometry", "copies", "points")
    engine.connect(n, "geometry", "copies", "things")
    engine.set_node_flag("copies", "display")
    engine.export_scene(str(tmp_path / "copies.usdc"), start=1, end=1)
    d = X.read(tmp_path / "copies.usdc")
    faces = [len(x.data.counts) for x in d.nodes if isinstance(x.data, M.Mesh)]
    assert sum(faces) == 6 * engine.geometry(n).count("point")
