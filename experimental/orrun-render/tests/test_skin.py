"""N1: biophysical spectral skin. Melanin and blood set the colour; the walk uses measured absorption and
scattering (Jacques 1998, Prahl haemoglobin, Donner & Jensen 2006 pheomelanin) instead of a picked
albedo and radius."""

from dataclasses import replace

import numpy as np
import pytest

from orrunrender import Camera, Renderer, Scene
from orrunrender import skin
from orrunrender.bench.scenes import skin_slab as slab_scene
from orrunrender.scene import Gaussians, box, uv_sphere
from orrunrender.spectral import reflectance_to_srgb

FAIR = skin.PRESETS["fair"]


# --- the published formulas -------------------------------------------------------------------------

def test_published_spot_values():
    # Jacques 1998: eumelanin ~ 230 cm^-1 at 694 nm (ruby laser); 10% melanin epidermis ~ 23 cm^-1 there
    assert skin.mua_eumelanin(694.0) == pytest.approx(230, rel=0.02)
    epi = skin.coefficients(skin.SkinParams(melanin=0.1, eumelanin=1.0), np.array([694.0]))["mua_epi"][0] / 100
    assert epi == pytest.approx(23.2, rel=0.03)
    # baseline skin: 0.244 + 85.3 exp(-(nm - 154) / 66.2)
    assert skin.mua_baseline(500.0) == pytest.approx(0.244 + 85.3 * np.exp(-346 / 66.2))
    # Prahl molar extinction at 550 nm (HbO2 43016, Hb 53412) -> whole blood at 150 g/L
    assert skin.mua_blood(550.0, 1.0) == pytest.approx(2.303 * 43016 * 150 / 64500, rel=1e-3)
    assert skin.mua_blood(550.0, 0.0) == pytest.approx(2.303 * 53412 * 150 / 64500, rel=1e-3)
    # red light: deoxygenated blood absorbs far more than oxygenated (why low oxygen looks blue)
    assert skin.mua_blood(660.0, 0.0) > 5 * skin.mua_blood(660.0, 1.0)


def test_tables_match_coefficients():
    t = skin.tables(unit_scale=0.01)
    assert t.shape == (471, 6)
    c = skin.coefficients(FAIR, skin.LAMBDA, unit_scale=0.01)
    epi = FAIR.melanin * (FAIR.eumelanin * t[:, 1] + (1 - FAIR.eumelanin) * t[:, 2]) + (1 - FAIR.melanin) * t[:, 0]
    assert np.allclose(epi, c["mua_epi"], rtol=1e-5)
    assert c["epidermis"] == pytest.approx(0.006)  # 60 um in centimetre units


# --- the walk against an independent Monte Carlo -----------------------------------------------------

def slab_reflectance(p: skin.SkinParams, nm: float, n=60000, seed=1) -> float:
    """Plain numpy Monte Carlo of the same model, written independently of the renderer: a light ray
    straight into a half-space, epidermis absorption on the way in and out, isotropic scattering below."""
    c = skin.coefficients(p, np.array([nm]))
    st = c["mua_derm"][0] + c["musp_derm"][0]
    a = c["musp_derm"][0] / st
    e = c["mua_epi"][0] * c["epidermis"]
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    dz = -np.ones(n)
    w = np.full(n, np.exp(-e))
    out = np.zeros(n)
    alive = np.arange(n)
    for _ in range(3000):
        if not len(alive):
            break
        zn = z[alive] + rng.exponential(1 / st, len(alive)) * dz[alive]
        ex = zn > 0
        i = alive[ex]
        out[i] = w[i] * np.exp(-e / np.maximum(np.abs(dz[i]), 0.2))
        alive = alive[~ex]
        z[alive] = zn[~ex]
        w[alive] *= a
        dz[alive] = rng.random(len(alive)) * 2 - 1
    return float(out.mean())


@pytest.mark.parametrize("name", ["fair", "dark"])
def test_rgb_walk_matches_monte_carlo(device, name):
    p = skin.PRESETS[name]
    ours = Renderer(slab_scene(p), device=device).render(256).reshape(-1, 3).mean(0)
    ref = np.array([slab_reflectance(p, nm) for nm in (625.0, 535.0, 445.0)])
    assert np.allclose(ours, ref, rtol=0.03, atol=0.002), (ours, ref)


def test_spectral_walk_matches_monte_carlo(device):
    coarse = np.arange(360.0, 831.0, 20.0)
    spec = np.interp(skin.LAMBDA, coarse, [slab_reflectance(FAIR, nm, n=15000) for nm in coarse])
    ref = reflectance_to_srgb(spec)
    ours = Renderer(slab_scene(FAIR), device=device, spectral=True).render(1024).reshape(-1, 3).mean(0)
    assert np.allclose(ours, ref, rtol=0.03, atol=0.003), (ours, ref)


# --- how real skin behaves ---------------------------------------------------------------------------

def sphere_colour(p: skin.SkinParams, device, spectral=True, spp=256) -> np.ndarray:
    s = Scene(camera=Camera(position=(0, -0.4, 0), target=(0, 0, 0), fov_deg=30, width=12, height=12),
              environment=(1, 1, 1), max_bounces=8)
    m = s.add_material(subsurface=1.0, skin=p)
    s.add_mesh("s", *uv_sphere((0, 0, 0), 0.05, 16, 32), m)
    img = Renderer(s, device=device, spectral=spectral).render(spp)
    return img[4:8, 4:8].reshape(-1, 3).mean(0)


def test_skin_tones_order_and_hue(device):
    """Lighter presets are brighter, and every tone is warm (red > green > blue) like real skin."""
    cols = [sphere_colour(skin.PRESETS[k], device, spectral=False, spp=128)
            for k in ("very_fair", "fair", "medium", "dark", "very_dark")]
    lum = [c @ (0.2126, 0.7152, 0.0722) for c in cols]
    assert all(a > b for a, b in zip(lum, lum[1:])), lum
    assert all(c[0] > c[1] > c[2] for c in cols), cols


def test_blanching_loses_red(device):
    """Pressing blood out of the skin (blanching) makes it paler and less red."""
    normal = sphere_colour(FAIR, device)
    pale = sphere_colour(replace(FAIR, blood=0.001), device)
    assert pale[1] / pale[0] > normal[1] / normal[0] * 1.05


def test_low_oxygen_turns_blue(device):
    """Cyanosis: deoxygenated blood absorbs red, so blue/red rises."""
    normal = sphere_colour(replace(FAIR, blood=0.02), device)
    cyan = sphere_colour(replace(FAIR, blood=0.02, oxygenation=0.2), device)
    assert cyan[2] / cyan[0] > normal[2] / normal[0] * 1.05


def test_backlit_skin_glows_red(device):
    """Light through a 4 mm skin flap (an ear) comes out much redder than light reflected off it."""
    s = Scene(camera=Camera(position=(0, 0, -0.05), target=(0, 0, 0), up=(0, 1, 0), fov_deg=5, width=6, height=6),
              environment=(0, 0, 0), max_bounces=8)
    m = s.add_material(subsurface=1.0, skin=FAIR)
    light = s.add_material(emission=(1, 1, 1))
    s.add_mesh("flap", *box((-0.05, -0.05, 0.0), (0.05, 0.05, 0.004)), m)
    s.add_mesh("lamp", *box((-0.2, -0.2, 0.05), (0.2, 0.2, 0.06)), light)
    through = Renderer(s, device=device).render(512).reshape(-1, 3).mean(0)
    reflected = sphere_colour(FAIR, device, spectral=False)
    assert through[0] > 0
    assert through[1] / through[0] < 0.5 * reflected[1] / reflected[0], (through, reflected)


def test_splat_skin_matches_mesh_skin(device):
    """Per-Gaussian skin on a surfel shell scatters like the same skin on a mesh. (Discs much wider than
    a mean free path sag below the curved surface and read a few percent bright: 4000 discs of 2 mm on
    this 5 cm ball are +4% in green, 16000 are within 3%.)"""
    from orrunrender.bench.scenes import sphere_surfels

    def scene():
        return Scene(camera=Camera(position=(0, -0.4, 0), target=(0, 0, 0), fov_deg=30, width=12, height=12),
                     environment=(1, 1, 1), max_bounces=8)

    ref = sphere_colour(FAIR, device, spectral=False, spp=2048)
    s = scene()
    g = sphere_surfels((0, 0, 0), 0.05, 16000, (1, 1, 1))
    g.subsurface[:] = 1.0
    g.skin = np.tile(FAIR.as_array(), (len(g), 1))
    s.add_gaussians(g)
    ours = Renderer(s, device=device).render(1024)[4:8, 4:8].reshape(-1, 3).mean(0)
    assert np.allclose(ours, ref, rtol=0.04), (ours, ref)


# --- scene plumbing ----------------------------------------------------------------------------------

def test_skin_saves_and_loads(tmp_path):
    s = slab_scene(FAIR)
    s.unit_scale = 0.01
    g = Gaussians(np.zeros((2, 3)), np.full((2, 3), 0.1), [[1, 0, 0, 0]] * 2, [1, 1], [[1, 1, 1]] * 2,
                  skin=[FAIR.as_array(), [np.nan] * 6])
    s.add_gaussians(g)
    s.save(tmp_path / "s")
    t = Scene.load(tmp_path / "s")
    assert t.materials[1].skin == FAIR
    assert t.unit_scale == 0.01
    assert np.allclose(t.gaussians.skin[0], FAIR.as_array())
    assert np.isnan(t.gaussians.skin[1]).all()


def test_skin_validation():
    s = Scene()
    with pytest.raises(ValueError):
        s.add_material(subsurface=1.0, skin=skin.SkinParams(melanin=1.5))
    with pytest.raises(ValueError):
        Gaussians(np.zeros((1, 3)), np.full((1, 3), 0.1), [[1, 0, 0, 0]], [1], [[1, 1, 1]],
                  skin=[[0.1, 0.5, 0.01, 0.8, -1.0, 1.0]])
