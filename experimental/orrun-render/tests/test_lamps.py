"""Lamps phase: Blender's point, spot, area and sun lamps, in Cycles' units and conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender.bench import scenes as S
from orrunrender.look import apply_look, lamp_from_look
from orrunrender.render import Renderer
from orrunrender.scene import Camera, Lamp, Scene, quad, quat_shining

DEV = "cpu"
ALBEDO = 0.5


def floor_scene(target=(0.0, 0.0, 0.0)) -> Scene:
    """A grey floor seen from far off-axis through a narrow lens, so the image is one floor point."""
    t = np.asarray(target, dtype=np.float64)
    cam = Camera(position=tuple(t + (3.0, -3.0, 5.0)), target=tuple(t), fov_deg=0.2, width=8, height=8)
    s = Scene(camera=cam, max_bounces=1)
    s.materials = []
    m = s.add_material((ALBEDO,) * 3)
    s.add_mesh("floor", *quad((-20, -20, 0), (40, 0, 0), (0, 40, 0)), m)
    return s


def radiance_of(s: Scene, spp: int = 256) -> float:
    return float(Renderer(s, device=DEV).render(spp).mean())


def lambert(e: float) -> float:
    return ALBEDO / math.pi * e


@pytest.mark.parametrize("kind", ["point", "ellipse", "sun"])
def test_lamp_irradiance_matches_analytic(kind):
    """Floor irradiance under each lamp equals the closed form (sphere: P / 4 pi d^2, disc on axis:
    P / pi (h^2 + R^2), sun: its strength), so power and radiance follow Cycles' definitions."""
    s = floor_scene()
    p, h = 100.0, 2.0
    if kind == "point":
        s.add_lamp("point", power=p, position=(0, 0, h), radius=0.05)
        e = p / (4 * math.pi * h * h)
    elif kind == "ellipse":
        s.add_lamp("area", power=p, position=(0, 0, h), size=(0.6, 0.6), shape="ellipse")
        e = p / (math.pi * (h * h + 0.09))
    else:
        s.add_lamp("sun", power=3.0, angle=math.radians(2.0))
        e = 3.0
    assert radiance_of(s) == pytest.approx(lambert(e), rel=0.015)


@pytest.mark.parametrize("deg", [18.0, 25.0, 28.0, 36.0])
def test_spot_cone_matches_cycles_formula(deg):
    """Cycles' spot falloff: smoothstep((cos angle - cos half size) / ((1 - cos half size) * blend))."""
    h, p, size, blend = 2.0, 100.0, math.radians(60), 0.5
    rho = h * math.tan(math.radians(deg))
    s = floor_scene(target=(rho, 0.0, 0.0))
    s.add_lamp("spot", power=p, position=(0, 0, h), radius=0.01, spot_size=size, spot_blend=blend)
    ch = math.cos(size / 2)
    t = min(max((math.cos(math.radians(deg)) - ch) / ((1 - ch) * blend), 0.0), 1.0)
    r2 = h * h + rho * rho
    e = p / (4 * math.pi) * t * t * (3 - 2 * t) * (h / math.sqrt(r2)) / r2
    assert radiance_of(s) == pytest.approx(lambert(e), rel=0.02, abs=1e-4)


def test_area_lamp_is_one_sided_and_casts_no_shadow():
    """An area lamp shines from its front only, and (as in Cycles) lamps neither block rays nor cast
    shadows: a sun still lights the floor fully under an upward-facing area lamp."""
    s = floor_scene()
    s.add_lamp("area", power=500.0, position=(0, 0, 1.0), size=(0.5, 0.5), rotation=quat_shining((0, 0, 1)))
    assert radiance_of(s, 32) < 1e-6
    s.add_lamp("sun", power=2.0, angle=math.radians(1.0))
    assert radiance_of(s) == pytest.approx(lambert(2.0), rel=0.01)


def test_lamp_round_trip_and_lightgroups(tmp_path):
    s = S.lamps(16, 12)
    s.lamps[0].lightgroup = "key"
    s.save(tmp_path / "l")
    t = Scene.load(tmp_path / "l")
    assert [(la.kind, la.name) for la in t.lamps] == [(la.kind, la.name) for la in s.lamps]
    assert t.lamps[1].size == s.lamps[1].size and t.lamps[4].angle == pytest.approx(s.lamps[4].angle)
    assert "key" in t.light_groups()
    with pytest.raises(ValueError):
        t.add_lamp("sun")  # one sun only
    with pytest.raises(ValueError):
        Lamp("torch")


def test_spectral_lamps_match_rgb():
    s = S.lamps(24, 16)
    rgb = Renderer(s, device=DEV).render(64)
    xyz = Renderer(s, device=DEV, spectral=True).render(64)
    assert np.isfinite(rgb).all() and np.isfinite(xyz).all()
    np.testing.assert_allclose(xyz.mean((0, 1)), rgb.mean((0, 1)), rtol=0.05)


def test_look_lights_become_lamps():
    li = {"name": "rim", "kind": "spot", "power": 250.0, "color": (1.0, 0.5, 0.25), "position": (1, 2, 3),
          "direction": (0.0, -1.0, -1.0), "size": 0.2, "spot_angle": 30.0, "spot_blend": 0.4}
    la = lamp_from_look(li)
    assert (la.kind, la.power, la.radius, la.name) == ("spot", 250.0, 0.2, "rim")
    assert la.spot_size == pytest.approx(math.radians(30.0))
    np.testing.assert_allclose(la.direction, np.array([0.0, -1.0, -1.0]) / math.sqrt(2), atol=1e-9)
    sun = lamp_from_look({"kind": "sun", "size": 2.0, "direction": (0.3, 0.2, -1.0)})
    assert sun.angle == pytest.approx(math.radians(2.0))
    s = Scene()
    _, notes = apply_look(s, {"lights": [li, {"kind": "area", "size": 0.5}]})
    assert [x.kind for x in s.lamps] == ["spot", "area"] and s.lamps[1].size == (0.5, 0.5)
    assert not any("lamp" in n for n in notes)


@pytest.mark.cycles
def test_lamps_agree_with_cycles():
    """The lamps scene (spot, rectangle, ellipse, point, sun) within 1.5% of Cycles."""
    pytest.importorskip("bpy")
    from orrunrender.bench import cycles

    s = S.lamps(72, 48)
    ref = cycles.render(s, spp=1024, device="CPU", seed=1).image
    img = Renderer(s, device=DEV).render(1024, seed=1)
    np.testing.assert_allclose(img.mean((0, 1)), ref.mean((0, 1)), rtol=0.015)


def test_renderer_follows_the_callers_camera():
    """N8: with lamps the Renderer uploads a copy of the scene; moving the caller's camera must still move
    the view (the real-time harness orbits ``scene.camera``; the lamps scene kept its first view)."""
    s = S.lamps(24, 16)
    r = Renderer(s, device=DEV, cache=True)
    s.camera = Camera(position=(3.0, -6.0, 1.6), target=(0, 0, 0.55), width=24, height=16, fov_deg=55)
    assert r.scene.camera is s.camera and r.scene is not s
    moved = r.render(4, seed=1)
    fresh = Renderer(s, device=DEV, cache=True).render(4, seed=1)
    assert np.allclose(moved, fresh)
