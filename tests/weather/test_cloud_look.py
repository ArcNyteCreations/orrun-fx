# SPDX-License-Identifier: GPL-3.0-or-later
"""How clouds are drawn (weather/look.py, app/vk/shaders/gas_view.slang): the added detail keeps the water,
and the viewport's cloud is as bright as a path-traced one."""

import cloud_reference as ref  # beside this file
import numpy as np
import pytest

from orrunfx.weather import look


FRONT, BACK, SIDE, HEAD_ON = (0.3, -1, 0.6), (-0.35, 1, 0.45), (1, -0.15, 0.5), (0, -1, 0.02)


def _fine_total(d):
    return float(np.asarray(d, np.float64).sum()) / 8.0


def test_detail_moves_water_only_a_few_voxels():
    from scipy.ndimage import uniform_filter

    a = np.pad(ref.blob(20.0), 6)
    f = look.refine(a, 0.6, (3, -5, 7), 1, (0.3, 1.7, 0.0))  # (the default detail)
    assert _fine_total(f) == pytest.approx(float(a.sum()), rel=0.03)
    was, now = uniform_filter(a, 9), uniform_filter(look._means(f), 9)
    assert np.abs(now - was).max() < 0.12 * was.max()
    plain = look.refine(a, 0.0, (3, -5, 7), 1, (0, 0, 0))
    edge = (plain > 0.1 * a.max()) & (plain < 0.6 * a.max())
    assert (f - plain)[edge].std() > 0.15 * a.max()  # and there is detail


def test_leaves_refine_as_the_whole_box_does():
    a = np.zeros((96, 96, 64), np.float32)
    b = ref.blob(20.0)
    a[20 : 20 + b.shape[0], 28 : 28 + b.shape[1], 12 : 12 + b.shape[2]] = b[:76, :68, :52]
    v = look.sparse(a, (-16, 40, 8), 1.0, (0.0, 0.0, 0.0))
    t, d = look.refine_leaves(v["tiles"], v["density"], 0.7, 3, (0.4, 0.0, 0.0))
    whole = look.refine(np.where(a > look.THIN, a, 0.0), 0.7, (-16, 40, 8), 3, (0.4, 0.0, 0.0))
    w = look.sparse(whole, (-32, 80, 16), 0.5, (0.0, 0.0, 0.0))
    k, q = np.lexsort(t.T), np.lexsort(w["tiles"].T)
    np.testing.assert_array_equal(t[k], w["tiles"][q])
    even = _fine_total(d) / _fine_total(whole)  # (one factor evens out the total)
    np.testing.assert_allclose(d[k], even * w["density"][q], rtol=1e-3, atol=1e-4)
    assert _fine_total(d) == pytest.approx(float(a.sum()), rel=1e-4)


def test_detail_drifts_with_the_wind():
    a = np.ones((16, 16, 16), np.float32)
    f0 = look.refine(a, 0.6, (0, 0, 0), 2, (0, 0, 0))
    f1 = look.refine(a, 0.6, (0, 0, 0), 2, (3, 0, 0))
    np.testing.assert_allclose(f1[8:14, 4:12, 4:12], f0[2:8, 4:12, 4:12], rtol=1e-4)


def test_what_falls_is_drawn_in_streaks_along_the_wind():
    a = np.ones((48, 48, 48), np.float32)
    sky = look.Sky(wind=(1.0, 0.0, 0.0))
    f = look.refine(a, 1.0, (0, 0, 0), 4, (0, 0, 0), 0, np.ones_like(a), sky)[12:-12, 12:-12, 12:-12]
    b = look._tile_noise(4)

    def change(x, axis):
        return float(np.abs(np.diff(x, axis=axis)).mean())

    assert change(f, 0) < 0.6 * change(f, 1)  # smooth along, streaky across
    assert abs(change(b, 0) / change(b, 1) - 1.0) < 0.2  # billows have no direction


def test_the_underside_of_a_cloud_stays_flat():
    a = np.zeros((40, 40, 30), np.float32)
    a[4:-4, 4:-4, 8:26] = 1.0
    rough = [np.argmax(look.refine(a, 0.8, (0, 0, 0), 1, (0, 0, 0), 0, None, s)[20:60, 20:60] > 0.4, axis=2).std()
             for s in (None, look.Sky(base=8.0, flat=8.0))]
    assert rough[1] < 0.5 * rough[0]


def test_sparse_puts_voxels_where_they_were():
    box = np.zeros((5, 6, 7), np.float32)
    box[2, 3, 4] = 0.5
    v = look.sparse(box, (-3, 9, 6), 2.0, (10.0, 0.0, 0.0))
    r, i, j, k = np.argwhere(v["density"] > 0)[0]
    p = (v["tiles"][r] * 8 + (i, j, k)) * v["voxel_size"] + v["translation"]
    np.testing.assert_allclose(p, (10 + 2 * (-1 + 0.5), 2 * 12.5, 2 * 10.5))


def test_viewport_and_film_agree_on_the_medium():
    pytest.importorskip("orrunrender")
    from orrunfx.app.vk.gas_volume import look_medium

    scale, g = look_medium("cloud")
    assert g == look.G_DRAWN and scale == pytest.approx(1.0)


@pytest.fixture(scope="module")
def view():
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    import slangpy as spy

    from orrunfx.app.vk.gas_volume import GasVolumePass
    from orrunfx.app.vk.geometry import look_at, perspective
    from orrunfx.app.vk.raster import vk_proj

    dev = spy.create_device(type=spy.DeviceType.vulkan)
    U = spy.TextureUsage

    def draw(vol, sun, key, sky, px=16, flash=()):
        dst = dev.create_texture(format=spy.Format.rgba32_float, width=px, height=px,
                                 usage=U.unordered_access | U.shader_resource | U.copy_source)
        dst.copy_from_numpy(np.zeros((px, px, 4), np.float32))
        dep = dev.create_texture(format=spy.Format.r32_float, width=px, height=px, usage=U.shader_resource)
        dep.copy_from_numpy(np.ones((px, px), np.float32))
        eye = np.array(ref.EYE)
        inv = np.linalg.inv(vk_proj(perspective(np.radians(60), 1.0, 0.05, 10.0)) @ look_at(eye, eye + (0, 1.0, 0)))
        enc = dev.create_command_encoder()
        GasVolumePass(dev).draw(enc, vol, dst, dep, (0, 0, px, px), inv, eye, np.asarray(sun) / np.linalg.norm(sun),
                                (key,) * 3, (sky,) * 3, linear=True, floor=(0, 0, 0), flash=flash)
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        return dst.to_numpy()[..., 0]

    return draw


@pytest.mark.parametrize("sun, key, sky", [(SIDE, np.pi, 0.3), (FRONT, 0.0, 1.0)])
def test_the_viewport_cloud_under_a_sky_is_as_bright_as_a_path_traced_one(view, sun, key, sky):
    a = ref.blob(20.0)
    got = view(look.sparse(a, (0, 0, 0), ref.VS, (0, 0, 0)), sun, key, sky).mean()
    want = ref.render(a, sun, key, sky).mean()
    assert got == pytest.approx(want, rel=0.10)


@pytest.mark.parametrize("sun, key, sky", [(FRONT, np.pi, 0.0), (BACK, np.pi, 0.0)])
def test_a_dark_cloud_is_as_dark_as_a_path_traced_one(view, sun, key, sky):
    a, dark = ref.blob(60.0), 0.04
    vol = look.sparse(a, (0, 0, 0), ref.VS, (0, 0, 0))
    white, got = (view({**vol, "dark": k}, sun, key, sky).mean() for k in (0.0, dark))
    assert got == pytest.approx(ref.render(a, sun, key, sky, spp=8, dark=dark).mean(), rel=0.2)
    assert got < 0.8 * white


@pytest.fixture(scope="module")
def film(view):
    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Material, Scene
    from orrunrender.slang import FilmRenderer
    from orrunrender.volume import CLOUD_BOUNCES, pyro_volume

    from orrunfx.render.orrun import volume_grids

    done = {}

    def draw(tau, sun):
        if (tau, sun) not in done:
            z = np.asarray(sun, float) / np.linalg.norm(sun)
            q = np.array([1.0 + z[2], *np.cross([0.0, 0.0, 1.0], z)])
            sc = Scene(camera=Camera(ref.EYE, (0.5, 1.0, 0.5), fov_deg=60.0, width=16, height=16), materials=[Material()],
                       environment=(0.0, 0.0, 0.0), max_bounces=CLOUD_BOUNCES)
            vol = look.sparse(ref.blob(tau), (0, 0, 0), ref.VS, (0, 0, 0))
            sc.add_volume(pyro_volume(volume_grids(vol), 293.15, look="cloud"))
            sc.add_lamp("sun", power=np.pi, rotation=tuple(q / np.linalg.norm(q)))  # a white card facing it: radiance 1
            with FilmRenderer(sc, "vulkan") as r:
                done[tau, sun] = np.asarray(r.render(512, seed=1))[..., 0]
        return done[tau, sun]

    return draw


@pytest.mark.parametrize("tau", [20.0, 60.0])
@pytest.mark.parametrize("sun", [FRONT, HEAD_ON, SIDE, BACK])
def test_viewport_and_film_draw_a_sunlit_cloud_alike(view, film, tau, sun):
    got = view(look.sparse(ref.blob(tau), (0, 0, 0), ref.VS, (0, 0, 0)), sun, np.pi, 0.0).mean()
    assert got == pytest.approx(film(tau, sun).mean(), rel=0.10)


@pytest.mark.parametrize("tau", [20.0, 60.0])
def test_a_flash_inside_a_cloud_glows_alike_in_viewport_and_film(view, tau):
    """Lightning: a lamp in the middle of the cloud, and nothing else."""
    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Lamp, Material, Scene
    from orrunrender.slang import FilmRenderer
    from orrunrender.volume import CLOUD_BOUNCES, pyro_volume

    from orrunfx.render.orrun import volume_grids

    vol = look.sparse(ref.blob(tau), (0, 0, 0), ref.VS, (0, 0, 0))
    got = view(vol, SIDE, 0.0, 0.0, flash=[((0.5, 0.5, 0.5), 50.0)]).mean()
    sc = Scene(camera=Camera(ref.EYE, (0.5, 1.0, 0.5), fov_deg=60.0, width=16, height=16), materials=[Material()],
               environment=(0.0, 0.0, 0.0), max_bounces=CLOUD_BOUNCES)
    sc.add_volume(pyro_volume(volume_grids(vol), 293.15, look="cloud"))
    sc.lamps.append(Lamp("point", 50.0, (0.8, 0.8, 0.8), (0.5, 0.5, 0.5), radius=0.01))
    with FilmRenderer(sc, "vulkan") as r:
        want = np.asarray(r.render(256, seed=1))[..., 0].mean()
    assert got == pytest.approx(want, rel=0.2)


def test_film_loses_no_light_in_a_thick_cloud(film):
    """Against the numpy path tracer (384 samples a pixel, a minute's work: its answer is written down)."""
    assert film(60.0, FRONT).mean() == pytest.approx(0.0968, rel=0.05)


def test_the_sunlit_side_of_a_thick_cloud_is_nearly_white(view, film):
    """At least 0.7 of a white card facing the sun, seen from the sun's side."""
    vol = look.sparse(ref.blob(200.0), (0, 0, 0), ref.VS, (0, 0, 0))
    for img in (view(vol, HEAD_ON, np.pi, 0.0), film(200.0, HEAD_ON)):
        assert 0.7 < img[6:10, 6:10].mean() < 1.0
