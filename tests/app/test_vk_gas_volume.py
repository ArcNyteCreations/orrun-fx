# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire drawn as a volume in the Vulkan viewport (app/vk/gas_volume.py, shaders/gas_view.slang): Beer-Lambert
through a uniform slab, the scene's depth hides what is behind it, and the viewport draws the snapshot's gas."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.app.vk.gas_volume import DENSITY_SCALE, SOOT, ABSORPTION_COLOR, leaf_table  # noqa: E402


def _device():
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    import slangpy as spy

    return spy, spy.create_device(type=spy.DeviceType.vulkan)


def _slab(rho: float, n: int = 4, vs: float = 0.02):
    tiles = np.array([(x, y, z) for x in range(n) for y in range(n) for z in range(n)], np.int32)
    return {"tiles": tiles, "voxel_size": vs, "translation": (0.5 * vs,) * 3, "ambient": 293.15,
            "density": np.full((len(tiles), 8, 8, 8), rho, np.float16)}


def _march(spy, dev, vol, n_px=32, depth=None, eye=(0.32, -1.0, 0.32)):
    from orrunfx.app.vk.gas_volume import GasVolumePass
    from orrunfx.app.vk.geometry import look_at, perspective
    from orrunfx.app.vk.raster import vk_proj

    U = spy.TextureUsage
    dst = dev.create_texture(format=spy.Format.rgba32_float, width=n_px, height=n_px,
                             usage=U.unordered_access | U.shader_resource | U.copy_source)
    dst.copy_from_numpy(np.ones((n_px, n_px, 4), np.float32))
    dep = dev.create_texture(format=spy.Format.r32_float, width=n_px, height=n_px, usage=U.shader_resource)
    dep.copy_from_numpy(np.ones((n_px, n_px), np.float32) if depth is None else depth.astype(np.float32))
    eye = np.array(eye, float)
    view = look_at(eye, eye + (0.0, 1.0, 0.0))
    proj = perspective(np.radians(4.0), 1.0, 0.05, 10.0)
    p = GasVolumePass(dev)
    enc = dev.create_command_encoder()
    p.draw(enc, vol, dst, dep, (0, 0, n_px, n_px), np.linalg.inv(vk_proj(proj) @ view), eye, (0, 0, 1), (0, 0, 0),
           (0, 0, 0), linear=True)
    dev.submit_command_buffer(enc.finish())
    dev.wait()
    return dst.to_numpy()[..., :3], (view, proj)


def test_leaf_table_finds_every_leaf():
    tiles = np.array([[2, -1, 0], [3, 0, 1], [2, 0, 0]])
    leaf, lo, dim = leaf_table(tiles)
    assert tuple(lo) == (2, -1, 0) and tuple(dim) == (2, 2, 2)
    for row, t in enumerate(tiles):
        i = t - lo
        assert leaf[(i[2] * dim[1] + i[1]) * dim[0] + i[0]] == row
    assert (leaf >= 0).sum() == 3


def test_a_uniform_slab_attenuates_as_beer_lambert():
    """No light: the background seen through 32 voxels of uniform smoke keeps exp(-sigma_t L) (Principled Volume's
    extinction: colour + (1 - colour) max(1 - sqrt(absorption colour), 0), per unit density and metre)."""
    spy, dev = _device()
    rho = 0.4
    got, _ = _march(spy, dev, _slab(rho))
    kab = max(1.0 - ABSORPTION_COLOR ** 0.5, 0.0)
    ext = np.array(SOOT) + (1.0 - np.array(SOOT)) * kab
    # the slab's far faces fade over the last half voxel (trilinear reads past its leaves): 32 - 0.5 voxels deep
    want = np.exp(-DENSITY_SCALE * rho * ext * 31.5 * 0.02)
    c = got[14:18, 14:18].reshape(-1, 3).mean(0)
    np.testing.assert_allclose(c, want, rtol=0.03)


def test_the_scene_depth_hides_smoke_behind_it():
    spy, dev = _device()
    depth = np.ones((32, 32), np.float32)
    depth[:, :16] = 0.0  # a wall at the near plane over the left half
    got, _ = _march(spy, dev, _slab(0.4), depth=depth)
    assert np.allclose(got[:, :15], 1.0)
    assert got[:, 17:].max() < 0.9


def test_viewport_draws_the_snapshot_gas_as_a_volume():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841
    spy, dev = _device()
    from orrunfx.app.vk.viewport import VulkanViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.scene import Scene

    vp = VulkanViewport()
    vp.resize(160, 120)
    vp.show()
    vp.set_scene(Scene())
    vp.camera.target = np.array([0.32, 0.32, 0.32])
    vp.camera.distance = 2.0
    vp.set_shading("solid")

    def shot(vol):
        vp.set_snapshot(Snapshot(0, 0.0, gas_volume=vol, gas_points=np.zeros((0, 3), np.float32),
                                 gas_density=np.zeros(0, np.float32), gas_heat=np.zeros(0, np.float32)))
        from PySide6.QtGui import QImage

        img = vp.render_to_image().convertToFormat(QImage.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        return a[:, : img.width() * 3].reshape(img.height(), img.width(), 3).astype(int)

    empty, smoky = shot(None), shot(_slab(1.0))
    changed = np.abs(smoky - empty).max(-1) > 8
    assert 0.02 < changed.mean() < 0.6  # a cube of smoke in the middle, not the whole view
    vp.show_particles = False  # the view's "particles" switch hides gas too
    assert np.abs(shot(_slab(1.0)) - empty).max() <= 2
