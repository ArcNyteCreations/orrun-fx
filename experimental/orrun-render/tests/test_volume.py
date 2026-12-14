"""FR6 volumes: Principled Volume (Cycles' model) over sparse 8^3 leaf grids, by delta / ratio tracking.

Each check has a closed form: Beer-Lambert through a cube, per-channel absorption colour, a white furnace,
blackbody emission (luminance and colour as Cycles), single scattering of a sun with the HG phase."""
import math

import numpy as np
import pytest

from orrunrender import spectral as sp
from orrunrender.render import Renderer
from orrunrender.scene import Camera, Scene
from orrunrender.volume import Grid, Volume, pyro_volume


def cube(val, n=2, vs=0.0625):
    """n^3 leaves of constant ``val``, a cube of side n * 8 * vs centred on the origin."""
    tiles = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    side = n * 8 * vs
    return Grid(tiles, np.full((len(tiles), 8, 8, 8), val, np.float32), vs, (-side / 2 + vs / 2,) * 3)


def look(vol, env=(0.0, 0.0, 0.0), sun=None):
    sc = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=10, width=8, height=8))
    sc.materials[0].albedo = (0, 0, 0)
    sc.environment = env
    sc.add_volume(vol)
    if sun is not None:  # shining along -X (rotated about Y), so the view sees it scattered at 90 degrees
        sc.add_lamp("sun", power=sun, rotation=(math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0), angle=0.01)
    return sc


def centre(sc, spectral, spp):
    img = Renderer(sc, device="cpu", spectral=spectral).render(spp)
    return img[3:5, 3:5].reshape(-1, 3).mean(0)


@pytest.mark.parametrize("spectral", [False, True])
def test_beer_lambert(spectral):
    got = centre(look(Volume(cube(1.0), color=(0, 0, 0)), env=(1, 1, 1)), spectral, 1024)
    assert np.allclose(got, math.exp(-1.0), atol=0.03)


def test_absorption_colour_per_channel():
    ac = np.array([0.25, 0.04, 0.81])
    got = centre(look(Volume(cube(2.0), color=(0, 0, 0), absorption_color=tuple(ac)), env=(1, 1, 1)), False, 1024)
    assert np.allclose(got, np.exp(-2.0 * (1 - np.sqrt(ac))), atol=0.03)


@pytest.mark.parametrize("spectral", [False, True])
def test_white_furnace(spectral):
    got = centre(look(Volume(cube(3.0), color=(1, 1, 1), anisotropy=0.3), env=(0.5, 0.5, 0.5)), spectral, 512)
    assert np.allclose(got, 0.5, atol=0.025)  # 8 bounces keep all but a little of it


@pytest.mark.parametrize("spectral", [False, True])
def test_blackbody_emission_matches_cycles(spectral):
    t = 1500.0
    vol = Volume(cube(0.0), color=(0.5, 0.5, 0.5), blackbody=2.0, temperature=t)
    inten = 5.670373e-14 / math.pi * (1 + 2.0 * (t ** 4 - 1))  # per metre, 1 m of fire
    want = sp.blackbody_srgb(t, inten)
    got = centre(look(vol), spectral, 256)
    assert np.allclose(got, want, rtol=0.02, atol=2e-3 * want.max())


@pytest.mark.parametrize("spectral", [False, True])
def test_sun_single_scattering(spectral):
    s, g, e = 0.02, 0.3, 100.0
    got = centre(look(Volume(cube(s), color=(1, 1, 1), anisotropy=g), sun=e), spectral, 16384)
    p = (1 - g * g) / (4 * math.pi * (1 + g * g) ** 1.5)
    want = s * e * p * math.exp(-s * 0.5) * (1 - math.exp(-s)) / s  # thin: multiple scattering < 1%
    assert np.allclose(got, want, rtol=0.06)


def test_pyro_look_and_save_round_trip(tmp_path):
    d = cube(0.5)
    grids = {"density": {"tiles": d.tiles, "blocks": d.blocks, "voxel_size": d.voxel_size,
                         "translation": d.translation},
             "temperature": {"tiles": d.tiles, "blocks": d.blocks * 0 + 900.0, "voxel_size": d.voxel_size,
                             "translation": d.translation},
             "flame": {"tiles": d.tiles, "blocks": d.blocks * 0 + 0.2, "voxel_size": d.voxel_size,
                       "translation": d.translation}}
    vol = pyro_volume(grids, ambient=300.0)
    assert vol.color == (0.46, 0.43, 0.40) and vol.anisotropy == 0.3 and vol.density_scale == 6.0
    assert vol.blackbody == 6.0 and vol.temperature == 300.0
    sc = look(vol)
    with pytest.raises(ValueError):
        sc.add_volume(vol)  # one per scene
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    v2 = back.volumes[0]
    assert np.array_equal(v2.flame.blocks, vol.flame.blocks) and v2.blackbody == vol.blackbody
    a = Renderer(sc, device="cpu").render(16, seed=3)
    b = Renderer(back, device="cpu").render(16, seed=3)
    assert np.array_equal(a, b) and a.max() > 0  # 1200 K fire glows


def test_grids_must_share_the_lattice():
    d = cube(1.0)
    with pytest.raises(ValueError):
        Volume(d, flame=Grid(d.tiles, d.blocks, d.voxel_size * 2, d.translation))


@pytest.mark.parametrize("spectral", [False, True])
def test_volume_light_passes_add_up(spectral):
    vol = Volume(cube(0.5), color=(0.8, 0.8, 0.8), blackbody=0.5, temperature=1200.0)
    sc = look(vol, env=(0.2, 0.2, 0.2), sun=20.0)
    r = Renderer(sc, device="cpu", spectral=spectral, passes=True)
    img = r.render(64)
    lp = r.light_passes()
    assert np.allclose(sum(lp.values()), img, atol=1e-4 * max(img.max(), 1.0))
    assert lp["volume_direct"].max() > 0 and lp["volume_indirect"].max() > 0 and lp["emit"].max() > 0
    assert all(lp[k].max() == 0 for k in ("diff_direct", "gloss_direct", "trans_direct"))


def test_transparent_alpha_counts_smoke():
    from orrunrender.aov import render_layers
    sc = look(Volume(cube(2.0), color=(0.5, 0.5, 0.5)), env=(1, 1, 1))
    lay = render_layers(sc, 64, transparent=True)
    a = lay.passes["Combined"][0][..., 3]
    assert a[3:5, 3:5].mean() == pytest.approx(1 - math.exp(-2.0), abs=0.05)  # no surface: alpha = smoke opacity
