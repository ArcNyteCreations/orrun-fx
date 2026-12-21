# SPDX-License-Identifier: GPL-3.0-or-later
"""How clouds are drawn (weather/look.py, app/vk/shaders/gas_view.slang): the added detail keeps each voxel's water,
and the viewport's cloud is as bright as a path-traced one."""

import cloud_reference as ref  # beside this file
import numpy as np
import pytest

from orrunfx.weather import look


FRONT, BACK, SIDE = (0.3, -1, 0.6), (-0.35, 1, 0.45), (1, -0.15, 0.5)


def test_detail_keeps_the_water_of_every_voxel():
    a = ref.blob(20.0)[:, :, :32]
    f = look.refine(a, 0.8, (3, -5, 7), 1, (0.3, 1.7, 0.0))
    np.testing.assert_allclose(look._means(f), a, rtol=1e-3, atol=1e-6)
    plain = look.refine(a, 0.0, (3, -5, 7), 1, (0, 0, 0))
    assert (f - plain)[a.max() * 0.5 < plain].std() > 0.1 * a.max()  # and there is detail


def test_detail_drifts_with_the_wind():
    a = np.ones((16, 16, 16), np.float32)
    f0 = look.refine(a, 0.6, (0, 0, 0), 2, (0, 0, 0))
    f1 = look.refine(a, 0.6, (0, 0, 0), 2, (3, 0, 0))
    np.testing.assert_allclose(f1[8:14, 4:12, 4:12], f0[2:8, 4:12, 4:12], rtol=1e-4)


def test_sparse_puts_voxels_where_they_were():
    box = np.zeros((5, 6, 7), np.float32)
    box[2, 3, 4] = 0.5
    v = look.sparse(box, (-3, 9, 6), 2.0, (10.0, 0.0, 0.0))
    r, i, j, k = np.argwhere(v["density"] > 0)[0]
    p = (v["tiles"][r] * 8 + (i, j, k)) * v["voxel_size"] + v["translation"]
    np.testing.assert_allclose(p, (10 + 2 * (-1 + 0.5), 2 * 12.5, 2 * 10.5))


def test_viewport_and_film_agree_on_the_medium():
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

    def draw(vol, sun, key, sky, px=16):
        dst = dev.create_texture(format=spy.Format.rgba32_float, width=px, height=px,
                                 usage=U.unordered_access | U.shader_resource | U.copy_source)
        dst.copy_from_numpy(np.zeros((px, px, 4), np.float32))
        dep = dev.create_texture(format=spy.Format.r32_float, width=px, height=px, usage=U.shader_resource)
        dep.copy_from_numpy(np.ones((px, px), np.float32))
        eye = np.array(ref.EYE)
        inv = np.linalg.inv(vk_proj(perspective(np.radians(60), 1.0, 0.05, 10.0)) @ look_at(eye, eye + (0, 1.0, 0)))
        enc = dev.create_command_encoder()
        GasVolumePass(dev).draw(enc, vol, dst, dep, (0, 0, px, px), inv, eye, np.asarray(sun) / np.linalg.norm(sun),
                                (key,) * 3, (sky,) * 3, linear=True, floor=(0, 0, 0))
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        return dst.to_numpy()[..., 0]

    return draw


@pytest.mark.parametrize("sun, key, sky", [(FRONT, np.pi, 0.0), (BACK, np.pi, 0.0), (SIDE, np.pi, 0.3), (FRONT, 0.0, 1.0)])
def test_the_viewport_cloud_is_as_bright_as_a_path_traced_one(view, sun, key, sky):
    a = ref.blob(20.0)
    got = view(look.sparse(a, (0, 0, 0), ref.VS, (0, 0, 0)), sun, key, sky).mean()
    want = ref.render(a, sun, key, sky).mean()
    assert got == pytest.approx(want, rel=0.12)
