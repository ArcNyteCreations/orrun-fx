"""N1: biophysical spectral skin. Melanin and blood set the colour; the walk uses measured absorption and
scattering (Jacques 1998, Prahl haemoglobin, Donner & Jensen 2006 pheomelanin) instead of a picked
albedo and radius."""


import numpy as np
import pytest

from orrunrender import Scene
from orrunrender import skin
from orrunrender.bench.scenes import skin_slab as slab_scene
from orrunrender.scene import Gaussians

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


# --- how real skin behaves ---------------------------------------------------------------------------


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
