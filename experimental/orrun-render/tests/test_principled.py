"""Principled BSDF v2 (orrunrender.principled), the look/ adapter and the cloth surfel reader."""

from __future__ import annotations

import numpy as np
import pytest

from orrunrender import principled as P
from orrunrender.bench import scenes as S
from orrunrender.look import apply_look, material_from_look
from orrunrender.scene import Gaussians, Scene

DEV = "cpu"


def test_tables_are_cycles_size():
    t = P.tables()
    assert t.size == 1024 + 32 + 2 * (32768 + 1024) + 2 * 32768 + 3072
    assert np.isfinite(t).all()


def test_scene_round_trip(tmp_path):
    s = S.materials(16, 16)
    g = Gaussians([[0, 0, 1]], [[0.1, 0.1, 0.0]], [[1, 0, 0, 0]], [1.0], [[0.5, 0.5, 0.5]], material=[2], shell=[1])
    s.add_gaussians(g)
    s.save(tmp_path / "m")
    t = Scene.load(tmp_path / "m")
    assert [m.bsdf for m in t.materials] == [m.bsdf for m in s.materials]
    assert t.gaussians.material.tolist() == [2] and t.gaussians.shell.tolist() == [1]


def test_material_from_look_dict():
    d = {"name": "silk", "base_color": (0.5, 0.4, 0.3), "roughness": 0.35, "sheen_weight": 0.3,
         "subsurface_weight": 0.2, "subsurface_radius": (1.0, 0.5, 0.25), "subsurface_scale": 0.01,
         "emission_color": (1.0, 0.5, 0.0), "emission_strength": 2.0, "metallic": 0.0, "coat_weight": 0.0}
    m = material_from_look(d)
    assert m.albedo == (0.5, 0.4, 0.3) and m.name == "silk"
    assert m.bsdf.sheen_weight == 0.3 and m.bsdf.roughness == 0.35
    assert m.subsurface == 0.2 and m.subsurface_radius == pytest.approx((0.01, 0.005, 0.0025))
    assert m.emission == (2.0, 1.0, 0.0)
    aces = material_from_look({**d, "base_color": (0.613097 * 0.5 + 0.339523 * 0.5 + 0.047379 * 0.5,
                                                    0.5, 0.5)}, "ACEScg")
    assert aces.albedo[1] == pytest.approx(aces.albedo[2], abs=1e-6)


def test_apply_look_reports_what_it_skips():
    s = Scene()
    look = {"working_space": "Rec709", "materials": {"denim": {"base_color": (0.1, 0.2, 0.4)}},
            "world": {"kind": "const", "color": (0.2, 0.2, 0.2), "strength": 2.0},
            "lights": [{"name": "key", "kind": "sun"}], "exposure": 0.3}
    idx, notes = apply_look(s, look, ["denim", "wool"])
    assert s.materials[idx["denim"]].albedo == (0.1, 0.2, 0.4)
    assert s.environment == pytest.approx((0.4, 0.4, 0.4))
    assert any("wool" in n for n in notes) and any("exposure" in n for n in notes)
    assert [la.kind for la in s.lamps] == ["sun"]  # lamps map since the lamps phase


def test_apply_look_with_orrunfx_look():
    look_mod = pytest.importorskip("orrunfx.look")
    s = Scene()
    idx, _ = apply_look(s, look_mod.studio_look(), ["denim", "gold", "nothing_like_this"])
    assert s.materials[idx["gold"]].bsdf.metallic == 1.0
    assert s.materials[idx["denim"]].bsdf.sheen_weight > 0
    assert s.materials[idx["nothing_like_this"]].albedo == pytest.approx((0.5, 0.5, 0.5))
    assert s.lamps and s.lamps[0].kind == "sun"


USDA = """#usda 1.0
(
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "shirt"
    {
        def Points "Surfels" (
            customData = {string orrunfx = "cloth_surfels"; string kernel = "surfel"; string[] materials = ["denim", "silk"]}
        )
        {
            point3f[] points.timeSamples = {
                1: [(0, 0, 1), (0.02, 0, 1), (0.04, 0, 1)],
                2: [(0, 0, 1.1), (0.02, 0, 1.1), (0.04, 0, 1.1)],
            }
            quatf[] orientations.timeSamples = {
                1: [(1, 0, 0, 0), (1, 0, 0, 0), (0.7071068, 0.7071068, 0, 0)],
            }
            float3[] scales = [(0.01, 0.01, 0), (0.01, 0.01, 0), (0.01, 0.01, 0)]
            float[] widths = [0.06, 0.06, 0.06]
            float[] opacities = [1, 1, 1]
            color3f[] primvars:splatchar:albedo = [(0.1, 0.2, 0.4), (0.1, 0.2, 0.4), (0.8, 0.7, 0.6)] (interpolation = "vertex")
            float[] primvars:splatchar:roughness = [0.9, 0.9, 0.35] (interpolation = "vertex")
            int[] primvars:orrun:material = [0, 0, 1] (interpolation = "vertex")
            int[] primvars:orrun:shell = [1, 1, 0] (interpolation = "vertex")
        }
    }
}
"""


