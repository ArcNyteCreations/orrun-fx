"""R3: random-walk subsurface scattering on meshes and through closed shells of splat surfels."""

import numpy as np
import pytest

from orrunrender import Camera, Scene
from orrunrender.bench.scenes import sphere_surfels
from orrunrender.scene import uv_sphere

ALBEDO = (0.8, 0.45, 0.2)
RADIUS = (0.3, 0.12, 0.06)


def sky_scene(res=24, env=1.0) -> Scene:
    return Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=res, height=res),
                 environment=(env, env, env), max_bounces=16)


def mesh_sphere(scene, albedo=ALBEDO, radius=RADIUS, weight=1.0, rough=1.0, rings=32):
    m = scene.add_material(albedo=albedo, subsurface=weight, subsurface_radius=radius, subsurface_roughness=rough)
    scene.add_mesh("s", *uv_sphere((0, 0, 0), 0.7, rings, 2 * rings), m)
    return scene


def test_scene_round_trip_keeps_subsurface(tmp_path):
    s = mesh_sphere(sky_scene(8), weight=0.7, rough=0.3)
    g = sphere_surfels((0, 0, 0), 0.5, 50, ALBEDO)
    g.subsurface[:] = 0.5
    g.subsurface_radius[:] = RADIUS
    g.subsurface_ior = 1.33
    s.add_gaussians(g)
    s.save(tmp_path / "scene")
    t = Scene.load(tmp_path / "scene")
    m = t.materials[-1]
    assert (m.subsurface, m.subsurface_roughness, m.subsurface_radius) == (0.7, 0.3, RADIUS)
    assert np.allclose(t.gaussians.subsurface, 0.5) and np.allclose(t.gaussians.subsurface_radius, RADIUS)
    assert t.gaussians.subsurface_ior == pytest.approx(1.33)


def test_bad_subsurface_values_are_refused():
    s = Scene()
    with pytest.raises(ValueError):
        s.add_material(subsurface=1.5)
    with pytest.raises(ValueError):
        s.add_material(subsurface=1.0, subsurface_radius=(0.0, 0.1, 0.1))
