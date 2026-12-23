# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire drawn as a volume in the Vulkan viewport (app/vk/gas_volume.py, shaders/gas_view.slang): Beer-Lambert
through a uniform slab, the scene's depth hides what is behind it, the gas shadows the scene, the "smoke" look is
lit about as brightly as the floor beside it, fire lights the smoke round it, and the viewport draws the
snapshot's gas."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.app.vk.gas_volume import DENSITY_SCALE, ground_radiance, leaf_table, look_colours  # noqa: E402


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


def _march(spy, dev, vol, n_px=32, depth=None, eye=(0.32, -1.0, 0.32), fov=4.0, key_dir=(0, 0, 1), key=0.0, sky=0.0,
           background=1.0):
    from orrunfx.app.vk.gas_volume import GasVolumePass
    from orrunfx.app.vk.geometry import look_at, perspective
    from orrunfx.app.vk.raster import vk_proj

    U = spy.TextureUsage
    dst = dev.create_texture(format=spy.Format.rgba32_float, width=n_px, height=n_px,
                             usage=U.unordered_access | U.shader_resource | U.copy_source)
    dst.copy_from_numpy(np.full((n_px, n_px, 4), background, np.float32))
    dep = dev.create_texture(format=spy.Format.r32_float, width=n_px, height=n_px, usage=U.shader_resource)
    dep.copy_from_numpy(np.ones((n_px, n_px), np.float32) if depth is None else depth.astype(np.float32))
    eye = np.array(eye, float)
    view = look_at(eye, eye + (0.0, 1.0, 0.0))
    proj = perspective(np.radians(fov), 1.0, 0.05, 10.0)
    p = GasVolumePass(dev)
    enc = dev.create_command_encoder()
    p.draw(enc, vol, dst, dep, (0, 0, n_px, n_px), np.linalg.inv(vk_proj(proj) @ view), eye, key_dir, (key,) * 3,
           (sky,) * 3, linear=True)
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
    col, kab, _ = look_colours("soot")
    ext = np.array(col) + (1.0 - np.array(col)) * np.array(kab)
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


def _wall_depth(n_px, eye, fov, y_wall):
    """Depth (0..1) of a wall at y = y_wall seen from ``eye`` looking along +y (``_march``'s camera)."""
    from orrunfx.app.vk.geometry import look_at, perspective
    from orrunfx.app.vk.raster import vk_proj

    eye = np.array(eye, float)
    vp = vk_proj(perspective(np.radians(fov), 1.0, 0.05, 10.0)) @ look_at(eye, eye + (0.0, 1.0, 0.0))
    inv = np.linalg.inv(vp)
    out = np.ones((n_px, n_px), np.float32)
    xs = np.zeros((n_px, n_px))
    for j in range(n_px):
        for i in range(n_px):
            ndc = ((i + 0.5) / n_px * 2 - 1, 1 - (j + 0.5) / n_px * 2)
            far = inv @ np.array([*ndc, 1.0, 1.0])
            d = far[:3] / far[3] - eye
            w = eye + d * (y_wall - eye[1]) / d[1]
            c = vp @ np.array([*w, 1.0])
            out[j, i] = c[2] / c[3]
            xs[j, i] = w[0]
    return out, xs


def test_the_gas_shadows_the_scene_behind_it():
    """A wall behind the smoke, lit from the side: where the wall's way to the light crosses the smoke it darkens by
    the key light's share (Sola's look gate: by 15% or more where tau > 1); where it doesn't, it is untouched."""
    spy, dev = _device()
    eye, fov, n = (0.32, -1.0, 0.32), 60.0, 32
    depth, xs = _wall_depth(n, eye, fov, 1.0)
    key_dir = np.array([-2.0, -1.0, 0.5]) / np.sqrt(5.25)
    kw = dict(n_px=n, depth=depth, eye=eye, fov=fov, key_dir=key_dir, key=3.0, sky=0.1)
    shaded, _ = _march(spy, dev, _slab(1.0), **kw)
    _, share = ground_radiance((0.5,) * 3, (3.0,) * 3, key_dir, (0.1,) * 3)
    rows = slice(n // 2 - 2, n // 2 + 2)  # the slab's height band on the wall
    # wall points whose way to the light crosses the slab (x in its shadow) but whose view ray misses it
    in_shadow = (xs[rows] > 1.0) & (xs[rows] < 1.4)
    clear = xs[rows] < -0.4
    s = shaded[rows].mean(-1)
    assert in_shadow.any() and clear.any()
    assert s[in_shadow].max() < 1.0 - 0.15  # (the slab's edge lets some light through)
    assert s[in_shadow].min() == pytest.approx(1.0 - share, abs=0.03)  # behind the thick part: the key's share off
    np.testing.assert_allclose(s[clear], 1.0, atol=1e-4)  # the wall's own colour (1) where nothing shadows it


def _look(vol, look):
    return {**vol, "look": look}


def test_smoke_look_is_lit_about_as_brightly_as_the_floor():
    """The judges' finding: albedo-0.5 soot under the studio key came out 5-6x darker than the floor beside it. The
    "smoke" look (albedo ~0.9, ground bounce, sky from the whole sphere) is at least half the floor's radiance."""
    spy, dev = _device()
    key_dir = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)  # 45 degrees up, behind the camera's right
    kw = dict(key_dir=key_dir, key=3.2, sky=0.24, background=0.0)
    floor, _ = ground_radiance((0.5,) * 3, (3.2,) * 3, key_dir, (0.24,) * 3)
    smoke = _march(spy, dev, _look(_slab(1.0), "smoke"), **kw)[0][12:20, 12:20].mean()
    soot = _march(spy, dev, _look(_slab(1.0), "soot"), **kw)[0][12:20, 12:20].mean()
    assert look_colours("smoke")[2] > 0.85 and look_colours("soot")[2] < 0.55
    assert smoke > 0.5 * np.mean(floor), (smoke, floor)
    assert smoke > 1.5 * soot


def test_fire_lights_the_smoke_round_it():
    """Smoke above a flame layer glows with the fire's light (no key or sky): the march sees only the smoke above
    the flame, which is black without the glow term."""
    spy, dev = _device()
    vol = _slab(0.3)
    tiles = vol["tiles"]
    temp = np.zeros((len(tiles), 8, 8, 8), np.float16)
    flame = np.zeros_like(temp)
    low = tiles[:, 2] == 0
    temp[low] = 1200.0
    flame[low] = 1.0
    hot = {**vol, "temperature": temp, "flame": flame}
    cold = {**vol, "temperature": np.zeros_like(temp), "flame": np.zeros_like(temp)}
    # a narrow camera looking along +y at z 0.25-0.31: the flame layer (z < 0.16) is out of view
    kw = dict(eye=(0.32, -1.0, 0.28), fov=4.0, background=0.0)
    glow = _march(spy, dev, hot, **kw)[0]
    dark = _march(spy, dev, cold, **kw)[0]
    assert dark.max() < 1e-6
    assert glow.mean() > 1e-3 and glow[..., 0].mean() > glow[..., 2].mean()  # warm


def test_flame_brightness_scales_the_glow_in_the_viewport_and_finals():
    """The Gas Domain's flame brightness multiplies the fire's light, in the viewport's march and in the volume the
    final renders draw; a volume without one draws as it always did."""
    spy, dev = _device()
    vol = _slab(0.0)
    hot = {**vol, "temperature": np.full(vol["density"].shape, 1200.0, np.float16),
           "flame": np.full(vol["density"].shape, 0.01, np.float16)}

    def glow(v):
        return _march(spy, dev, v, background=0.0)[0][12:20, 12:20].mean()

    one = glow(hot)
    assert one > 0.0
    assert glow({**hot, "flame_brightness": 1.0}) == pytest.approx(one, rel=1e-6)
    assert glow({**hot, "flame_brightness": 40.0}) == pytest.approx(40.0 * one, rel=1e-3)

    pytest.importorskip("orrunrender.volume")
    from types import SimpleNamespace

    from orrunfx.render import orrun
    from orrunfx.scene.scene import GasDomain, Scene

    for brightness in (1.0, 40.0):
        dom = GasDomain("fire", flame_brightness=brightness)
        shot = SimpleNamespace(gas_grids=None, gas_volume=hot, gas_vdb=None, scene=Scene(gas_domains=[dom]), hidden=(),
                               snap=None)
        added = []
        builder = SimpleNamespace(shot=shot, notes=[], _grow=lambda box: None,
                                  sc=SimpleNamespace(volumes=[], add_volume=added.append))
        builder.room = lambda: True
        builder.volume = lambda *args: orrun._Builder.volume(builder, *args)
        orrun._gas(builder)  # what a final render draws
        assert added[0].blackbody == pytest.approx(6.0 * brightness)


def test_tint_and_thickness_change_the_drawn_gas():
    spy, dev = _device()
    vol = _slab(0.0)
    shape = vol["density"].shape
    for fire, flame in (("flame", 0.01), ("soot", 0.5)):
        hot = {**vol, "temperature": np.full(shape, 1200.0, np.float16), "flame": np.full(shape, flame, np.float16), "fire": fire}
        one = _march(spy, dev, hot, background=0.0)[0][12:20, 12:20].mean((0, 1))[:3]
        dyed = _march(spy, dev, {**hot, "flame_tint": (0.5, 1.0, 0.0)}, background=0.0)[0][12:20, 12:20].mean((0, 1))[:3]
        assert dyed == pytest.approx(one * (0.5, 1.0, 0.0), rel=1e-3, abs=1e-6)
    thick, thin = _slab(0.6), {**_slab(0.3), "smoke_opacity": 2.0}
    assert _march(spy, dev, thin)[0] == pytest.approx(_march(spy, dev, thick)[0], rel=1e-2, abs=1e-3)


def _soot_slab(kelvin: float, ppm: float):
    vol = _slab(0.0)
    shape = vol["density"].shape
    return {**vol, "temperature": np.full(shape, kelvin - 293.15, np.float32), "flame": np.full(shape, ppm, np.float32),
            "fire": "soot"}


def _opaque_share(ppm: float) -> float:
    from orrunrender.volume import SOOT_K

    return 1.0 - np.exp(-SOOT_K * ppm * 31.5 * 0.02)


@pytest.mark.parametrize("kelvin", [1480.0, 1850.0])
def test_soot_glows_by_plancks_law_and_hides_what_is_behind_it(kelvin):
    """A fire that burned with oxygen: a sheet of soot shines its opacity times a black body's visible light (its
    luminance from the CIE curve), and takes the same share off the background."""
    from orrunrender import spectral as sp
    from orrunrender.volume import FIRE_EXPOSURE

    spy, dev = _device()
    ppm = 0.1
    vol = _soot_slab(kelvin, ppm)
    dark = _march(spy, dev, vol, background=0.0)[0][14:18, 14:18].reshape(-1, 3).mean(0)
    lit = _march(spy, dev, vol, background=1.0)[0][14:18, 14:18].reshape(-1, 3).mean(0)
    want = FIRE_EXPOSURE * sp.blackbody_norm(1800.0) / sp.blackbody_norm(kelvin) * _opaque_share(ppm)
    assert float(dark @ (0.2126, 0.7152, 0.0722)) == pytest.approx(want, rel=0.05)
    np.testing.assert_allclose(lit - dark, 1.0 - _opaque_share(ppm), atol=0.02 + 2e-3 * want)
