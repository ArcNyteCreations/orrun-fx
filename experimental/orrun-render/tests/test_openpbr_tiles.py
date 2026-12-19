"""OpenPBR inputs the base tiles don't carry, as float tile channels on a store (field_tiles.PHYSICAL): emission,
geometry opacity and coat weight, rendered in film mode (RGB and spectral) against what they must give."""

from dataclasses import replace

import numpy as np
import pytest

from orrunrender import Camera, Scene
from orrunrender import field_tiles as FT
from orrunrender.bench import scenes as S
from orrunrender.principled import Principled


def _film(scene, spp, **kw):
    pytest.importorskip("slangpy")
    from orrunrender.slang.film import FilmRenderer

    try:
        return FilmRenderer(scene, "vulkan", **kw).render(spp, seed=3)
    except RuntimeError as e:  # no Vulkan device here
        pytest.skip(str(e))


def _ball(env, albedo=(0.0, 0.0, 0.0), bsdf=None, **tiles):
    s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=24, height=24),
              environment=env, max_bounces=8)
    m = s.add_material(albedo=albedo, bsdf=bsdf)
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    p, n = FT.surface_samples(bs, 1)
    for name, val in tiles.items():
        FT.bake(bs, FT.TileChannel(name, "f16", 8, "physical", tuple(val)),
                lambda q, _n, v=val: np.tile(v, (len(q), 1)), p, n)
    s.add_field("ball", bs, m)
    return s


def _mid(img):
    return img[9:15, 9:15, :3].reshape(-1, 3).mean(0)


def test_physical_channels_are_float_only():
    with pytest.raises(ValueError, match="physical tiles"):
        FT.TileChannel("emission", "bc7", 8, "physical")
    with pytest.raises(ValueError, match="must be physical"):
        FT.TileChannel("emission", "f16", 8, "skin")


@pytest.mark.parametrize("spectral", [False, True])
def test_emission_tiles_glow_their_rgb(spectral):
    e = (0.5, 1.0, 2.0)
    img = _film(_ball((0.0, 0.0, 0.0), emission=e), 16, spectral=spectral)
    # a black ball in a black world: the camera sees exactly the tile's radiance (spectral: the hero-wavelength
    # estimate of the D65-based spectrum, to its noise)
    assert _mid(img) == pytest.approx(e, rel=0.04 if spectral else 1e-3)
    assert img[0, 0, :3].max() == 0.0


def test_opacity_tiles_cut_out():
    op = 0.25
    img = _film(_ball((1.0, 1.0, 1.0), openpbr_mask=(op, 1.0, 0.0)), 256)
    # a black ball, 1 - opacity of the light through its front and again through its back
    assert _mid(img) == pytest.approx([(1 - op) ** 2] * 3, abs=0.03)
    solid = _film(_ball((1.0, 1.0, 1.0)), 16)
    assert _mid(solid).max() < 1e-3


def test_coat_weight_tiles_scale_the_coat():
    def bsdf(coat):
        return Principled(roughness=0.6, coat_weight=coat, coat_roughness=0.02)

    env = (1.0, 0.9, 0.8)
    coated = _mid(_film(_ball(env, (0.2, 0.3, 0.6), bsdf(1.0)), 64))
    bare = _mid(_film(_ball(env, (0.2, 0.3, 0.6), bsdf(0.0)), 64))
    off = _mid(_film(_ball(env, (0.2, 0.3, 0.6), bsdf(1.0), openpbr_mask=(1.0, 0.0, 0.0)), 64))
    on = _mid(_film(_ball(env, (0.2, 0.3, 0.6), bsdf(1.0), openpbr_mask=(1.0, 1.0, 0.0)), 64))
    assert np.abs(coated - bare).max() > 0.01  # the coat shows
    assert off == pytest.approx(bare, abs=0.004)
    assert on == pytest.approx(coated, abs=0.004)


def test_height_bends_the_normals():
    """A height ripple (mm) in the mask tiles bends the normals as its gradient says (the slope the normal tiles get)."""
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    p, n = FT.surface_samples(bs, 1)
    amp, k, mm_unit = 0.4, 6.0, 10.0  # 0.4 mm ripple, 6 rad per unit, 1 unit = 1 cm

    FT.bake(bs, FT.TileChannel("openpbr_mask", "f16", 8, "physical", (1.0, 1.0, 0.0)),
            lambda q, _n: np.stack([np.ones(len(q)), np.ones(len(q)), amp * np.sin(k * q[:, 0])], 1), p, n,
            fit_for="bilinear")
    sel = np.abs(n[:, 1]) > 0.9  # the +-y caps: the ripple runs across them
    got = FT.height_normals(bs, p[sel], n[sel], mm_unit)
    g = np.zeros((sel.sum(), 3))
    g[:, 0] = amp * k * np.cos(k * p[sel, 0]) / mm_unit
    g -= (g * n[sel]).sum(1, keepdims=True) * n[sel]
    want = n[sel] - g
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((got * want).sum(1), -1, 1)))
    tilt = np.degrees(np.arccos(np.clip((want * n[sel]).sum(1), -1, 1)))
    assert tilt.max() > 10  # the ripple tilts the normals a lot
    assert np.median(ang) < 1.0 and np.percentile(ang, 95) < 3.0


def test_material_opacity_weights_the_surface():
    """A half-opaque grey plane in a white world shows half its own shading and half the world behind it (a cut-out
    weighted by 1 / opacity alone would show its full shading plus the world: 1.0 here)."""
    s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=20, width=16, height=16),
              environment=(1.0, 1.0, 1.0), max_bounces=4)
    m = s.add_material(albedo=(0.5, 0.5, 0.5), bsdf=Principled(roughness=1.0, specular_ior_level=0.0))
    s.materials[m] = replace(s.materials[m], opacity=0.5)
    v = np.array([[-2, 0, -2], [2, 0, -2], [2, 0, 2], [-2, 0, 2]], np.float64)
    s.add_mesh("plane", v, np.array([[0, 1, 2], [0, 2, 3]]), m)
    assert _mid(_film(s, 256)) == pytest.approx([0.75] * 3, abs=0.03)
