# SPDX-License-Identifier: GPL-3.0-or-later
"""A look's night sky in Blender: a picture for what is seen, sun lamps for the light (render/blender.py with_night)."""

import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.look import Look, Moon, Night
from orrunfx.render import blender


@pytest.fixture(autouse=True)
def _renderer(monkeypatch):
    """The Blender job installs only the app: the night's maths is plain numpy, so its source is enough."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "experimental" / "orrun-render" / "src"))


def _look(tmp_path):
    lk = Look(night=Night(moons=[Moon("a", azimuth=0.0, elevation=30.0, size=20.0, phase=0.5, surface="smooth", light=0.4)]))
    path = tmp_path / "look.json"
    lk.to_json(path)
    return path


def test_the_look_gets_a_picture_and_the_moons_lamp(tmp_path):
    out = blender.with_night(str(_look(tmp_path)), tmp_path, 1024)
    d = json.loads(open(out).read())
    p = d["night_picture"]
    img = np.fromfile(p["path"], "<f4").reshape(p["height"], p["width"], 3)
    assert img.max() > 0.01 and np.isfinite(img).all()
    assert [x for x in d["lights"] if "a" in x["name"] and x["power"] == pytest.approx(0.4)]


def test_a_look_without_a_night_is_left_alone(tmp_path):
    path = tmp_path / "look.json"
    Look().to_json(path)
    assert blender.with_night(str(path), tmp_path) == str(path)


def test_blender_draws_the_moon_where_it_stands(tmp_path):
    bpy = pytest.importorskip("bpy")
    import sys

    from mathutils import Vector

    sys.path.insert(0, str(Path(blender.__file__).parent))
    import blender_look

    out = blender.with_night(str(_look(tmp_path)), tmp_path, 1024)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    look = blender_look.read(out)
    blender_look.world(look)
    from orrunrender import night

    toward = Vector(night.direction(0.0, 30.0))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.angle = 1.2
    cam.rotation_euler = toward.to_track_quat("-Z", "Y").to_euler()
    scn = bpy.context.scene
    scn.collection.objects.link(cam)
    scn.camera = cam
    scn.render.engine, scn.cycles.samples, scn.cycles.device = "CYCLES", 4, "CPU"
    scn.render.resolution_x = scn.render.resolution_y = 64
    scn.render.image_settings.file_format = "PNG"
    scn.view_settings.view_transform = "Standard"
    scn.view_settings.exposure = 3.0
    scn.render.filepath = str(tmp_path / "m.png")
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(tmp_path / "m.png"))
    px = np.array(img.pixels[:]).reshape(64, 64, 4)[..., :3].mean(-1)
    y, x = np.nonzero(px > 0.5 * px.max())
    assert abs(x.mean() - 31.5) < 3 and abs(y.mean() - 31.5) < 3 and len(x) > 50
