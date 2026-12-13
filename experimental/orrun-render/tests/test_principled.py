"""Principled BSDF v2 (orrunrender.principled), the look/ adapter and the cloth surfel reader."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from orrunrender import principled as P
from orrunrender.bench import scenes as S
from orrunrender.look import apply_look, material_from_look, read_cloth_surfels
from orrunrender.render import Renderer
from orrunrender.scene import Gaussians, Scene

DEV = "cpu"


@wp.kernel
def _albedo_kernel(m: P.PMat, base: wp.vec4, cos_i: float, back: int, tab: wp.array(dtype=float), n_s: int,
                   out_s: wp.array(dtype=wp.vec4), out_u: wp.array(dtype=wp.vec4)):
    t = wp.tid()
    rng = wp.rand_init(4321, t)
    n = wp.vec3(0.0, 0.0, 1.0)
    wi = wp.vec3(wp.sqrt(1.0 - cos_i * cos_i), 0.0, cos_i)
    c = P.closures_setup(m, base, wp.vec4(1.0), wp.vec4(1.0), wp.vec4(1.0), 0.0, n, wi, back, tab)
    acc = wp.vec4(0.0)
    accu = wp.vec4(0.0)
    for _i in range(n_s):
        s = P.closures_sample(c, wp.vec4(wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng)))
        if s.ok == 1:
            acc += s.w
        z = 1.0 - 2.0 * wp.randf(rng)
        r = wp.sqrt(wp.max(1.0 - z * z, 0.0))
        ph = 6.283185307 * wp.randf(rng)
        e = P.closures_eval(c, wp.vec3(r * wp.cos(ph), r * wp.sin(ph), z))
        accu += e.f * (4.0 * 3.14159265)
    out_s[t] = acc / float(n_s)
    out_u[t] = accu / float(n_s)


def _albedo(p: P.Principled, base=(1.0, 1.0, 1.0), cos_i=0.7, back=0, n=256, s=256):
    tab = wp.array(P.tables(), dtype=float, device=DEV)
    a = wp.zeros(n, dtype=wp.vec4, device=DEV)
    b = wp.zeros(n, dtype=wp.vec4, device=DEV)
    wp.launch(_albedo_kernel, n, inputs=[P.pmat(p), wp.vec4(*base, sum(base) / 3), cos_i, back, tab, s, a, b],
              device=DEV)
    return a.numpy().mean(0)[:3], b.numpy().mean(0)[:3]


def test_tables_are_cycles_size():
    t = P.tables()
    assert t.size == 1024 + 32 + 2 * (32768 + 1024) + 2 * 32768 + 3072
    assert np.isfinite(t).all()


@pytest.mark.parametrize("p", [P.Principled(metallic=1.0, roughness=r) for r in (0.2, 0.6, 1.0)]
                         + [P.Principled(transmission_weight=1.0, roughness=r) for r in (0.3, 0.8)]
                         + [P.Principled(roughness=0.4), P.Principled(coat_weight=1.0),
                            P.Principled(sheen_weight=1.0, roughness=0.6)])
@pytest.mark.parametrize("cos_i", [0.9, 0.4])
def test_white_lobes_keep_energy(p, cos_i):
    """Multiple-scattering compensation: every white Principled surface returns all light (Cycles' design)."""
    s, _ = _albedo(p, cos_i=cos_i)
    assert s == pytest.approx(1.0, abs=0.006)


@pytest.mark.parametrize("p", [P.Principled(metallic=1.0, roughness=0.6), P.Principled(roughness=0.7),
                               P.Principled(transmission_weight=1.0, roughness=0.8),
                               P.Principled(sheen_weight=1.0, roughness=0.8)])
def test_evaluation_matches_sampling(p):
    """What light sampling sees (eval over the sphere) equals what BSDF sampling carries. For rough glass this
    needs the refraction validity check Cycles lacks (its eval overcounts by up to 40%)."""
    s, u = _albedo(p, base=(0.8, 0.5, 0.3), cos_i=0.4, n=512, s=512)
    np.testing.assert_allclose(u, s, rtol=0.03)


def test_glass_from_inside_keeps_energy():
    s, _ = _albedo(P.Principled(transmission_weight=1.0, roughness=0.3), back=1)
    assert s == pytest.approx(1.0, abs=0.006)


@pytest.mark.parametrize("kind", sorted(S.PRINCIPLED_FURNACE))
def test_full_renderer_furnace(kind):
    img = Renderer(S.furnace(kind, 1.0, 24, 24), device=DEV).render(96)
    assert np.abs(img.mean() - 1.0) < 0.005


def test_spectral_principled_renders():
    s = S.materials(24, 16)
    rgb = Renderer(s, device=DEV).render(64)
    xyz = Renderer(s, device=DEV, spectral=True).render(64)
    assert np.isfinite(rgb).all() and np.isfinite(xyz).all()
    np.testing.assert_allclose(xyz.mean((0, 1)), rgb.mean((0, 1)), rtol=0.1)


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


def test_read_cloth_surfels(tmp_path):
    pytest.importorskip("pxr")
    path = tmp_path / "cloth.usda"
    path.write_text(USDA)
    g = read_cloth_surfels(path)
    assert len(g) == 3 and g.is_surfel.all()
    np.testing.assert_allclose(g.positions[1], [0.02, 0, 1])
    assert g.shell.tolist() == [1, 1, 0] and (g.material == -1).all()
    s = Scene()
    g = read_cloth_surfels(path, look={"materials": {"denim": {"roughness": 0.9, "sheen_weight": 0.5},
                                                     "silk": {"roughness": 0.35}}}, frame=2, scene=s)
    np.testing.assert_allclose(g.positions[0], [0, 0, 1.1])
    assert [s.materials[i].name for i in g.material] == ["denim", "denim", "silk"]
    s.add_gaussians(g)
    s.camera.position, s.camera.target, s.camera.width, s.camera.height = (0, -1, 1), (0.02, 0, 1), 16, 16
    s.environment = (1.0, 1.0, 1.0)
    img = Renderer(s, device=DEV).render(8)
    assert np.isfinite(img).all()


@pytest.mark.cycles
def test_materials_agree_with_cycles():
    """Each ball's mean colour within 1.5% of Cycles' Principled BSDF (Filter Glossy off)."""
    pytest.importorskip("bpy")
    from orrunrender.bench import cycles

    s = S.materials(96, 64)
    ref = cycles.render(s, spp=1024, device="CPU", seed=1).image
    img = Renderer(s, device=DEV).render(1024, seed=1)
    assert np.abs(img.mean((0, 1)) / ref.mean((0, 1)) - 1).max() < 0.01
    for k in range(5):
        x0 = int(round((k - 2) * 1.3 / 6.5 / (2 * np.tan(np.radians(27.5))) * 96 + 48))
        cols = slice(x0 - 4, x0 + 4)
        a, b = img[22:44, cols].mean((0, 1)), ref[22:44, cols].mean((0, 1))
        np.testing.assert_allclose(a, b, rtol=0.015, err_msg=f"ball {k}")
