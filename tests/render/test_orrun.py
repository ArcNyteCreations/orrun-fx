# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx.render.orrun: an Orrun FX shot read as an orrunrender Scene (final renders, PRE_RELEASE 2.7), and the
render settings / render_final commands."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.render_commands import parse_frames
from orrunfx.render import orrun as O


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    e.set_render_settings(floor=True)
    e.set_tank(lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.0])
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 0.4], half_extents=[0.1, 0.2, 0.1])
    e.create_object("metal_sheet", "flag", position=[0.5, 0.0, 0.8], size=[0.4, 0.3], welded="none")
    return e


def _by_name(sc):
    return {m.name: m for m in sc.meshes}


def test_boxes_sheets_floor_and_sky(engine):
    engine.build()
    sc, notes = O.build_scene(O.shot_from_engine(engine), 64, 48)
    meshes = _by_name(sc)
    crate = meshes["crate"]
    v = np.asarray(crate.vertices)
    assert np.allclose(v.min(0), [-0.1, -0.2, 0.3]) and np.allclose(v.max(0), [0.1, 0.2, 0.5])  # its half extents
    assert "flag" in meshes and any("floor" in n for n in meshes)
    assert "tank" in meshes and sc.materials[meshes["tank"].material].bsdf.thin_walled  # the tank as thin glass
    assert sc.sky is not None and sc.lamps  # the studio look: a gradient world is a real sky, its lamps come along
    shot = O.shot_from_engine(engine)
    shot.hidden = frozenset({"crate"})
    sc2, _ = O.build_scene(shot, 64, 48)
    assert "crate" not in _by_name(sc2) and len(sc2.meshes) == len(sc.meshes) - 1
    shot.fields.append(O.FieldItem("hills", parts=[], land=True))  # terrain is its own floor
    assert not any("floor" in m.name for m in O.build_scene(shot, 64, 48)[0].meshes)
    shot.fields.pop()
    shot.ground = None
    sc3, _ = O.build_scene(shot, 64, 48)
    assert not any("floor" in m.name for m in sc3.meshes)
    assert isinstance(notes, list)


def test_camera_follows_the_shot(engine):
    engine.build()
    shot = O.shot_from_engine(engine, camera=O.ShotCamera((3.0, -2.0, 1.5), (0.0, 0.0, 0.4), fov=np.radians(30)))
    sc, _ = O.build_scene(shot, 200, 100)
    cam = sc.camera
    assert (cam.width, cam.height) == (200, 100) and np.allclose(cam.position, (3.0, -2.0, 1.5))
    hfov = 2 * np.degrees(np.arctan(np.tan(np.radians(15)) * 2.0))  # vertical 30 degrees at 2:1
    assert cam.fov_deg == pytest.approx(hfov, rel=1e-6)


def test_frames_paths_and_settings_checks(engine):
    assert parse_frames("1-5x2 9,3") == [1, 3, 5, 9]
    assert O.frame_path("renders/shot_####.exr", 12) == "renders/shot_0012.exr"
    home = Path.home()
    assert O.output_paths("r/a.exr", 3) == (str(home / "r/a.exr"), str(home / "r/a.png"))  # one frame: as named
    base = Path("/x")  # Path joins with the platform's separator (backslashes on Windows)
    want = (str(base / "r/a_0003.exr"), str(base / "r/a_0003.png"))
    assert O.output_paths("r/a.exr", 3, many=True, base="/x") == want
    exr, png = O.output_paths("/abs/b_#.png", 7)
    assert exr is None and Path(png) == Path("/abs/b_7.png")
    n = len(engine._undo)
    engine.set_render_settings(spp=256)  # nothing changes: no undo step
    assert len(engine._undo) == n
    assert engine.get_render_settings()["spp"] == 256
    engine.set_render_settings(spp=8, camera={"eye": [2, 2, 1], "target": [0, 0, 0], "fov": 35})
    assert engine.get_render_settings()["spp"] == 8
    for bad in ({"spp": 0}, {"output": "a.xyz"}, {"camera": {"eye": [0, 0, 0], "target": [0, 0, 0]}},
                {"camera": {"eye": [1, 0, 0], "target": [0, 0, 0], "fov": 200}}, {"denoise": 1}):
        with pytest.raises(CommandError):
            engine.set_render_settings(**bad)
    engine.undo()
    assert engine.get_render_settings()["spp"] == 256 and engine.get_render_settings()["camera"] is None


def test_render_final_writes_frames(engine, tmp_path):
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    engine.set_render_settings(width=40, height=24, spp=2, denoise=False, output=str(tmp_path / "s_##.exr"))
    out = engine.render_final(frames="1-2")
    assert out["frames"] == [1, 2] and (out["width"], out["height"]) == (40, 24)
    for f in (1, 2):
        assert (tmp_path / f"s_{f:02d}.exr").exists() and (tmp_path / f"s_{f:02d}.png").exists()
    with pytest.raises(CommandError, match="before the current frame"):  # never clears the recorded frames
        engine.render_final(frames="1")


def test_motion_blur_and_colour_settings(engine):
    from orrunfx.core.render_commands import RENDER_DISPLAYS, RENDER_VIEWS
    from orrunrender import ocio

    assert RENDER_VIEWS == ocio.VIEWS and RENDER_DISPLAYS == tuple(ocio.DISPLAYS)
    s = engine.get_render_settings()
    assert (s["motion_blur"], s["shutter"], s["view"], s["display"]) == (False, 0.5, "AgX", "sRGB")
    engine.set_render_settings(motion_blur=True, shutter=1.0, view="ACES 2.0", display="Display P3")
    for bad in ({"shutter": 0}, {"shutter": 3.0}, {"view": "Filmic"}, {"display": "Rec.2020"}, {"motion_blur": 1}):
        with pytest.raises(CommandError):
            engine.set_render_settings(**bad)


def test_falling_crate_gets_motion_keys(engine):
    engine.build()
    engine.step(3)
    from orrunfx.core.snapshot import snapshot

    prev = snapshot(engine, full=True)
    engine.step(1)
    shot = O.shot_from_engine(engine)
    engine.step(1)
    nxt = snapshot(engine, full=True)
    sc, notes = O.build_motion_scene(shot, 64, 48, 0.5, prev, nxt)
    crate = _by_name(sc)["crate"]
    assert sc.shutter == 0.5 and crate.vertices_prev is not None and crate.vertices_next is not None
    # falling: a frame ago it was higher, a frame on it is lower
    assert crate.vertices_prev[:, 2].mean() > crate.vertices[:, 2].mean() > crate.vertices_next[:, 2].mean()
    still, _ = O.build_motion_scene(shot, 64, 48, 0.0, prev, nxt)
    assert still.shutter == 0.0 and _by_name(still)["crate"].vertices_prev is None


def test_render_final_blur_keys_and_sim_frame(engine, tmp_path, monkeypatch):
    """Every frame of a blurred animation gets the frame before and after (the first too), and the sim ends
    on the last frame rendered, so that frame can be rendered again."""
    seen = []

    def build(shot, w, h, shutter, prev, nxt, position=0.0):
        seen.append((shot.frame, prev is not None, nxt is not None))
        return O.build_scene(shot, w, h)

    monkeypatch.setattr(O, "build_motion_scene", build)
    monkeypatch.setattr(O, "render_scene", lambda *a, **k: {"seconds": 0.0, "notes": [], "png": "x.png", "denoised": False})
    engine.set_render_settings(width=16, height=16, spp=1, denoise=False, motion_blur=True,
                               output=str(tmp_path / "k_##.png"))
    engine.render_final(frames="1-3")
    assert seen == [(1, True, True), (2, True, True), (3, True, True)]
    assert engine.sim.frame == 3
    engine.render_final(frames="3")
    assert seen[-1] == (3, True, True) and engine.sim.frame == 3


def test_render_final_with_motion_blur(engine, tmp_path):
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    engine.set_render_settings(width=40, height=24, spp=2, denoise=False, motion_blur=True, view="ACES 2.0",
                               output=str(tmp_path / "m_##.png"))
    out = engine.render_final(frames="3")
    assert out["frames"] == [3] and (tmp_path / "m_03.png").exists()


def test_still_scene_builds_once_for_motion_blur(engine, monkeypatch):
    """Where nothing is simulated only the camera can move, so the sides of the shutter are not built."""
    engine.build()
    a, b = (O.ShotCamera((x, -2.0, 1.5), (0.0, 0.0, 0.4), fov=0.6) for x in (3.0, 3.2))
    shot = O.shot_from_engine(engine, camera=a)
    shot.cameras = {shot.frame - 1: a, shot.frame + 1: b}
    built, build = [], O.build_scene
    monkeypatch.setattr(O, "build_scene", lambda *x: built.append(1) or build(*x))
    sc, notes = O.build_motion_scene(shot, 64, 48, 0.5, shot.snap, shot.snap)
    assert len(built) == 1 and sc.shutter == 0.5
    assert np.allclose(sc.camera_prev.position, a.eye) and np.allclose(sc.camera_next.position, b.eye)
    assert not any("changed shape" in n for n in notes)


def test_one_renderer_for_pictures_that_differ_in_their_camera():
    made, shut = [], []

    class R:
        def __init__(self, same):
            self.same, self.name = same, len(made)
            made.append(self)

        def look_from(self, scene):
            return scene in self.same

        def close(self):
            shut.append(self.name)

    kept = O.Kept()
    a = kept.renderer("a", False, False, lambda: R({"b"}))
    kept.done()
    assert not shut and kept.renderer("b", False, False, None) is a and kept.used == 1
    kept.done()
    c = kept.renderer("c", False, False, lambda: R({"d"}))  # something else changed: from here on each has its own
    assert shut == [0] and not a.__dict__ and c is made[1]
    kept.done()
    assert shut == [0, 1]
    assert kept.renderer("d", False, False, lambda: R(set())) is made[2]
    kept.close()
    assert shut == [0, 1, 2] and not made[2].__dict__


def test_old_scene_opens_with_blur_off_and_agx():
    """Format 13 files (before motion blur and colour) open with blur off and AgX on sRGB (format 14)."""
    e = Engine()
    e.load_scene(str(Path(__file__).resolve().parents[1] / "data" / "scenes" / "format13-prop-crate.orrun"))
    rs = e.scene.render
    assert (rs.motion_blur, rs.shutter, rs.view, rs.display) == (False, 0.5, "AgX", "sRGB")


def test_displayed_faces_keep_the_materials_they_are_tagged_with():
    from orrunfx.core.geometry import Geometry

    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    g = Geometry.from_polys(P, [[0, 1, 2], [0, 2, 3]])
    tri, prim = g.triangles()
    assert [m.material for m in O._by_material("a", P, tri, g, prim)] == ["plastic"]
    g.set_attrib("prim", "material", ["steel", ""])
    out = {m.material: m for m in O._by_material("a", P, tri, g, prim)}
    assert set(out) == {"steel", "plastic"} and all(len(m.triangles) == 1 for m in out.values())
    assert set(np.ravel(out["steel"].triangles)) == {0, 1, 2}


def test_the_sea_is_drawn_smooth_and_keeps_it_in_a_file(vulkan, tmp_path):
    """The sea's sheet carries normals (without them the film shows every triangle), also once saved and read back."""
    from orrunfx.scene.scene import LiquidBody

    e = Engine()
    e.new_scene()
    e.scene.add(LiquidBody("bay", lo=(-1, -1, -1), hi=(1, 1, 0), cell=0.25, ground=False, ocean_wind=11.0, ocean_fetch=8000.0))
    e._invalidate()
    e.step(1)
    sc, _ = O.build_scene(O.shot_from_engine(e), 64, 48)
    sea = _by_name(sc)["bay::sea"]
    assert sea.normals.shape == np.shape(sea.vertices) and np.median(sea.normals[:, 2]) > 0.9
    sc.save(tmp_path / "sea.npz")
    again = _by_name(type(sc).load(tmp_path / "sea.npz"))["bay::sea"]
    assert np.array_equal(again.normals, sea.normals)


def test_an_empty_frame_does_not_stop_an_animation(tmp_path):
    """Without a floor a frame can show nothing (the thing isn't there yet): its picture is the sky. One frame alone says so."""
    pytest.importorskip("slangpy")
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    e = Engine()
    e.new_scene()
    e.set_render_settings(width=16, height=16, spp=1, denoise=False, output=str(tmp_path / "f_####.exr"),
                          camera={"eye": [2, 2, 1], "target": [0, 0, 0], "fov": 35})
    with pytest.raises(CommandError, match="nothing to render"):
        e.render_final(frames="1")
    e.render_final(frames="1-2")
    assert (tmp_path / "f_0001.png").exists() and (tmp_path / "f_0002.png").exists()


def test_the_pictures_of_a_render_share_one_graphics_device(vulkan, engine, tmp_path, monkeypatch):
    """One device for all of a render's pictures, each picture's own things freed as it ends, the device closed at the end."""
    import weakref

    import orrunrender.slang as S

    made, cards = [], set()

    class Seen(S.FilmRenderer):
        def __init__(self, *a, **k):
            assert not any(r() is not None and r().__dict__ for r in made)  # the picture before holds nothing any more
            super().__init__(*a, **k)
            made.append(weakref.ref(self))
            cards.add(id(self.dev))

    monkeypatch.setattr(S, "FilmRenderer", Seen)
    engine.set_render_settings(width=16, height=16, spp=1, denoise=False, output=str(tmp_path / "k_##.png"))
    engine.render_final(frames="1-2")
    assert len(made) == 2 and len(cards) == 1 and O._CARD is None


def test_motion_blur_follows_a_moved_field():
    e = Engine()
    fps = e.scene.settings.fps
    e.create_node("field_box", name="hull")
    r = e.animate_move("hull", by=[10, 0, 0], seconds=1, ease="steady")
    e.set_node_flag(r["node"], "display")
    shot = O.shot_from_engine(e, frame=int(fps / 2), field_cells=32)
    scene, _ = O.build_motion_scene(shot, 64, 36, 0.5)
    f = scene.fields[0]
    steps = [f.matrix_next[0, 3] - f.matrix[0, 3], f.matrix[0, 3] - f.matrix_prev[0, 3]]
    assert np.allclose(steps, 10 / fps, atol=1e-6)
