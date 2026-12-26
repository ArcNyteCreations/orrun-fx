# SPDX-License-Identifier: GPL-3.0-or-later
"""The Blender side: build and render a real cache. Needs Blender as a Python module (pip install bpy);
CI runs it in its own job (tests.yml, "Blender render"). Elsewhere it is skipped."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.core.cache import CacheRecorder  # noqa: E402
from orrunfx.render import blender_scene as bs  # noqa: E402
from orrunfx.scene.scene import LiquidBody, RigidBox, Scene, Tank  # noqa: E402


class FakeSim:
    def __init__(self, scene):
        self.scene, self.frame = scene, 0
        g = np.mgrid[0.1:0.5:0.05, 0.1:0.3:0.05, 0.02:0.15:0.05].reshape(3, -1).T.astype(np.float32)
        fluid = type("F", (), {"positions": lambda s: g + np.float32(0.01 * self.frame),
                                "flags": lambda s: np.zeros(len(g), np.uint32)})()
        rigid = type("R", (), {"body_transforms": lambda s: np.array(
            [[0.3, 0.2, 0.4 - 0.02 * self.frame, 0, 0, 0, 1], [0.15, 0.1, 0.1, 0, 0, 0.38268, 0.92388]], np.float32)})()
        self.solvers = {"rigid": rigid, "liquid": fluid}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    s = Scene(tank=Tank((0, 0, 0), (0.6, 0.4, 0.5)))
    s.rigid_boxes += [RigidBox("crate", (0.3, 0.2, 0.4), (0.05, 0.05, 0.05)), RigidBox("plank", (0.15, 0.1, 0.1), (0.08, 0.02, 0.02))]
    s.liquid_bodies.append(LiquidBody("water", lo=(0, 0, 0), hi=(0.6, 0.4, 0.2), cell=0.05))
    sim, rec = FakeSim(s), CacheRecorder()
    for f in range(4):
        sim.frame = f
        rec.record(sim)
    path = tmp_path_factory.mktemp("c") / "shot.usda"
    rec.write_usda(path, s)
    return path


@pytest.mark.parametrize("text,expected", [
    ("all", [0, 1, 2, 3]), ("2", [2]), ("1-3", [1, 2, 3]), ("0-3x2", [0, 2]), ("3 1,1 9", [3, 1]),
])
def test_parse_frames(text, expected):
    assert bs.parse_frames(text, 0, 3) == expected


def test_build_and_render(cache, tmp_path):
    a = bs.args(["--cache", str(cache), "--out", str(tmp_path / "f_####"), "--frames", "2", "--samples", "4",
                 "--res", "64x36", "--device", "CPU", "--blend", str(tmp_path / "s.blend")])  # fmt: skip
    info = bs.build(a)
    assert (info["start"], info["end"], info["frames"]) == (0, 3, [2])
    assert info["fluids"] == 1 and info["boxes"] == 2 and info["device"] == "CPU"
    names = {o.name for o in bpy.data.objects}
    assert {"GlassFloor", "Floor", "Backdrop", "Camera", "Key"} <= names
    tank = next(o for o in bpy.data.objects if o.name.split(".")[0] == "tank")
    assert tank.hide_render  # the guide cube is rebuilt as glass, not rendered
    floor = bpy.data.objects["GlassFloor"]
    assert floor.dimensions.x == pytest.approx(0.6 + 2 * bs.GLASS_T, abs=1e-4)
    water = next(o for o in bpy.data.objects if o.type == "POINTCLOUD")
    bpy.context.scene.frame_set(2)
    geo = water.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    assert geo.mesh is not None and len(geo.mesh.vertices) > 100  # the points became a surface
    written = bs.render(a, info["frames"])
    assert written == [str(tmp_path / "f_0002.png")] and (tmp_path / "f_0002.png").stat().st_size > 1000
    assert (tmp_path / "s.blend").is_file()


def test_cache_without_tank_frames_the_fluid(tmp_path):
    s = Scene(tank=None)
    s.liquid_bodies.append(LiquidBody("water", lo=(0, 0, 0), hi=(0.6, 0.4, 0.2), cell=0.05))
    sim, rec = FakeSim(s), CacheRecorder()
    sim.solvers.pop("rigid")
    rec.record(sim)
    rec.write_usda(tmp_path / "n.usda", s)
    info = bs.build(bs.args(["--cache", str(tmp_path / "n.usda"), "--out", str(tmp_path / "o"), "--device", "CPU"]))
    assert info["boxes"] == 0
    lo = bpy.data.objects["GlassFloor"].location
    assert 0.25 < lo.x < 0.35  # centred on the fluid's own bounds


def test_look_replaces_the_studio_lights_and_world(cache, tmp_path):
    """--look: the render uses the viewport's own sun, sky gradient, exposure and view."""
    from orrunfx.look import Light, studio_look

    look = studio_look()
    look.lights.append(Light("rim", "spot", power=300.0, position=(1, 1, 2), direction=(-1, -1, -2), spot_angle=40))
    path = tmp_path / "look.json"
    look.to_json(path)
    a = bs.args(["--cache", str(cache), "--out", str(tmp_path / "l_####"), "--frames", "1", "--samples", "2",
                 "--res", "48x27", "--device", "CPU", "--look", str(path)])  # fmt: skip
    info = bs.build(a)
    assert info["look"] == {"lights": 2, "world": "gradient"}
    lamps = {o.name: o for o in bpy.data.objects if o.type == "LIGHT"}
    assert set(lamps) == {"key", "rim"}  # the studio's own area key is gone
    key = lamps["key"]
    assert key.data.type == "SUN" and key.data.energy == pytest.approx(3.2)
    from mathutils import Vector

    down = key.rotation_euler.to_matrix() @ Vector((0, 0, -1))  # a lamp shines down its own -Z
    d = np.asarray(look.key().direction)
    assert tuple(down) == pytest.approx(tuple(d / np.linalg.norm(d)), abs=1e-4)
    assert lamps["rim"].data.type == "SPOT" and lamps["rim"].data.spot_size == pytest.approx(np.radians(40))
    scn = bpy.context.scene
    assert scn.view_settings.view_transform == "AgX"
    assert 2 ** scn.view_settings.exposure == pytest.approx(1.25, abs=1e-3)
    assert scn.world.name.startswith("Look")
    assert bs.render(a, info["frames"])[0].endswith("l_0001.png")


def test_look_material_matches_principled_v2():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(bs.__file__).parent))
    import blender_look

    from orrunfx.look import material

    skin = material("skin")
    m = blender_look.material(skin.__dict__)
    b = m.node_tree.nodes["Principled BSDF"]
    assert tuple(b.inputs["Base Color"].default_value)[:3] == pytest.approx(skin.base_color)
    assert b.inputs["Subsurface Weight"].default_value == 1.0 and b.subsurface_method == "RANDOM_WALK"
