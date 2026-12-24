"""The film camera and the visibility settings against Cycles itself, on small scenes (cycles_film_camera.py). Needs a
Python with bpy: ORRUNFX_BLENDER_PYTHON=/path/to/python."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orrunrender import controls as C
from orrunrender import lens as L
from orrunrender.scene import Camera, Lamp, Material, Mesh, Principled, Scene, Visibility

BLENDER = os.environ.get("ORRUNFX_BLENDER_PYTHON", "")
pytestmark = pytest.mark.skipif(not BLENDER, reason="no Blender Python (ORRUNFX_BLENDER_PYTHON)")
N = 48


@pytest.fixture(scope="module")
def cycles(tmp_path_factory):
    f = tmp_path_factory.mktemp("cycles") / "ref.npz"
    subprocess.run([BLENDER, str(Path(__file__).with_name("cycles_film_camera.py")), str(f)], check=True, timeout=600,
                   capture_output=True)
    return dict(np.load(f))


def film(scene, spp):
    from orrunrender.slang.film import FilmRenderer

    r = FilmRenderer(scene)
    try:
        return np.asarray(r.render(spp), float), r.alpha()
    finally:
        r.close()


def quad(name, pts, m, **k):
    return Mesh(name, np.asarray(pts, float), np.array([[0, 1, 2], [0, 2, 3]]), m, **k)


def camera(w=N, h=N, **k):
    return Camera(position=(0, 0, 0), target=(0, 1, 0), width=w, height=h, **k)


@pytest.mark.parametrize("kind", ["equirectangular", "cube_face", "mirror_ball", "fisheye", "fisheye_equisolid",
                                  "fisheye_polynomial", "cylindrical"])
def test_panoramas(cycles, kind):
    from test_film_camera import compass

    kw = {"fisheye": {"fisheye_fov": 170}, "fisheye_equisolid": {"fisheye_fov": 180, "fisheye_mm": 10.5}}.get(kind, {})
    got, _ = film(Scene(camera=camera(film=L.CameraFilm(kind=kind, filter_width=0.01, **kw)), env_map=compass()), 1)
    ref = cycles["pano_" + kind][..., :3]
    both = (ref.max(-1) > 0) & (got.max(-1) > 0)
    assert (both == (ref.max(-1) > 0)).mean() > 0.98 and both.mean() > 0.5
    assert np.percentile(np.abs(got - ref)[both], 99) < 0.02


@pytest.mark.parametrize("kind,width", [("box", 1.0), ("gaussian", 1.5), ("blackman_harris", 1.5)])
def test_pixel_filter(cycles, kind, width):
    s = Scene(camera=camera(8, 8, fov_deg=90, film=L.CameraFilm(filter=kind, filter_width=width)), max_bounces=0,
              materials=[Material(emission=(1, 1, 1))], meshes=[quad("half", [[0, 1, -9], [9, 1, -9], [9, 1, 9], [0, 1, 9]], 0)])
    assert np.abs(film(s, 1024)[0][..., 0].mean(0) - cycles["filter_" + kind][..., 0].mean(0)).max() < 0.015


@pytest.mark.parametrize("pos", ["START", "CENTER", "END", "ROLL"])
def test_shutter(cycles, pos):
    v = np.array([[-0.1, 4, -9], [0.1, 4, -9], [0.1, 4, 9], [-0.1, 4, 9.0]])
    dx = np.array([1.0, 0, 0])
    fl = L.CameraFilm(rolling="top_bottom", rolling_share=0.1) if pos == "ROLL" else None
    s = Scene(camera=camera(64, 32, fov_deg=53.13, film=fl), max_bounces=0, materials=[Material(emission=(1, 1, 1))],
              meshes=[quad("bar", v, 0, vertices_prev=v - dx, vertices_next=v + dx)], shutter=1.0,
              shutter_position={"START": 1, "END": -1}.get(pos, 0))
    got, ref = film(s, 256)[0][..., 0], cycles["shutter_" + pos][..., 0]
    assert np.abs(got - ref).mean() < 0.012 and np.abs(got.mean(0) - ref.mean(0)).max() < 0.02


@pytest.mark.parametrize("blades,turn,ratio", [(0, 0.0, 1.0), (5, 0.3, 1.0), (3, 0.0, 2.0)])
def test_blur_shape(cycles, blades, turn, ratio):
    s = Scene(camera=camera(fov_deg=20, fstop=0.1, focus_distance=4.0, film=L.CameraFilm(
        blades=blades, blade_rotation=math.degrees(turn), ratio=ratio, filter_width=0.999)), max_bounces=0,
        materials=[Material(emission=(100.0,) * 3)],
        meshes=[quad("dot", [[-0.05, 8, -0.05], [0.05, 8, -0.05], [0.05, 8, 0.05], [-0.05, 8, 0.05]], 0)])
    got, ref = film(s, 1024)[0][..., 0], cycles[f"bokeh_{blades}"][..., 0]
    assert got.sum() == pytest.approx(ref.sum(), rel=0.03)
    k = 3  # blocks of 3 x 3 pixels: the shape, without the noise
    a, b = (i.reshape(N // k, k, N // k, k).mean((1, 3)) for i in (got, ref))
    assert np.abs(a - b).mean() < 0.02 * b[b > 0].mean() and np.abs(a - b).max() < 0.4 * b.max()


@pytest.mark.parametrize("name", ["plain", "no_diffuse", "no_shadow", "holdout", "catcher", "catcher_sky", "one_bounce"])
def test_scene(cycles, name):
    a, b = math.radians(-40), math.radians(20)  # the sun's rotation, x then y
    q = np.array([math.cos(b / 2) * math.cos(a / 2), math.cos(b / 2) * math.sin(a / 2), math.sin(b / 2) * math.cos(a / 2),
                  -math.sin(b / 2) * math.sin(a / 2)])
    t = math.radians(52)
    look = np.array([0, math.sin(t), -math.cos(t)])
    card = {"no_diffuse": Visibility(diffuse=False), "no_shadow": Visibility(shadow=False),
            "holdout": Visibility(holdout=True)}.get(name)
    ground = Visibility(catcher=True) if name.startswith("catcher") else None
    ctl = {"holdout": C.Controls(transparent=True), "catcher": C.Controls(transparent=True),
           "one_bounce": C.Controls(diffuse=0)}.get(name)
    s = Scene(camera=Camera(position=(0, -5, 4), target=tuple(np.array([0, -5, 4]) + look), width=N, height=N, fov_deg=45),
              environment=(0.3, 0.35, 0.4), max_bounces=8, controls=ctl, lamps=[Lamp(kind="sun", power=2.0, angle=0.05, rotation=tuple(q))],
              materials=[Material(albedo=(0.6,) * 3, seen=ground), Material(albedo=(0.9, 0.2, 0.1), seen=card),
                         Material(albedo=(0.9,) * 3, bsdf=Principled(metallic=1.0, roughness=0.2))])
    s.meshes = [quad("floor", [[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], 0),
                quad("card", [[-0.8, 0.5, 0], [0.8, 0.5, 0], [0.8, 0.5, 1.6], [-0.8, 0.5, 1.6]], 1),
                quad("metal", [[-2, 1.5, 0], [-1, 0.5, 0], [-1, 0.5, 1.5], [-2, 1.5, 1.5]], 2)]
    img, alpha = film(s, 512)
    ref = cycles["scene_" + name]
    assert np.abs(img - ref[..., :3]).mean() < 0.012, np.abs(img - ref[..., :3]).mean((0, 1))
    assert img.mean() == pytest.approx(ref[..., :3].mean(), rel=0.02)
    assert np.abs(alpha - ref[..., 3]).mean() < 0.012
