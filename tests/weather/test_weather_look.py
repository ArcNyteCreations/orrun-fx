# SPDX-License-Identifier: GPL-3.0-or-later
"""How weather is drawn (docs/WEATHER.md "What you see"; plan gates B2 and C1): wet surfaces, layers of snow beside a
drop, the sun behind clouds, drops in the viewport and in a film shot."""

from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.weather import falling as FL
from orrunfx.weather import ground as G
from orrunfx.weather import look


def _device():
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")


def _weather(**kw):
    n = 32
    base = dict(name="weather", rain=0.0, snow=0.0, wind=(1.0, 0.0), time=0.5, seed=0, lo_xy=(-1.6, -1.6), cell=0.1,
                height=np.zeros((n, n), np.float32), wet=np.zeros((n, n), np.float32), flat=True, snow_out=0.0,
                snow_look=((0.9, 0.9, 0.95), (0.8, 0.85, 0.9), 0.8, {"mottle": (0.1, 0.2)}))
    return {**base, **kw}


def _snap(w, **kw):
    return SimpleNamespace(weather=w, mpm={}, mpm_surfaces={}, liquid_surfaces={}, **kw)


def test_wet_surfaces_darken_and_smooth_with_the_water():
    a = np.array([0.05, 0.2, 0.5, 0.9])
    w = [G.wet_albedo(a, k, 0.9) for k in (0.0, 0.3, 0.6, 1.0)]
    np.testing.assert_array_equal(w[0], a)
    assert all((hi > lo).all() for hi, lo in zip(w, w[1:], strict=False))
    # measured wet over dry for sand, soil and concrete is about a half to two thirds (Lekner and Dorf 1988)
    assert 0.5 < w[3][1] / a[1] < 0.67 and w[3][3] / a[3] > w[3][0] / a[0]
    np.testing.assert_array_equal(G.wet_albedo(a, 1.0, 0.1), a)  # polished: already as dark as wet
    assert G.wet_rough(0.9, 1.0) == pytest.approx(G.WET_ROUGH) and G.wet_rough(0.1, 1.0) == pytest.approx(0.1)


def test_film_draws_wet_ground_as_dark_as_the_formula_and_keeps_covered_ground_dry():
    _device()
    from orrunrender.scene import Camera, Material, Scene, WetMap
    from orrunrender.slang import FilmRenderer

    def picture(wet):
        s = Scene(camera=Camera((0.0, 0.0, 4.0), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=30.0, width=16, height=16),
                  materials=[Material(albedo=(0.2, 0.4, 0.6))], environment=(1.0, 1.0, 1.0), wet=wet, max_bounces=2)
        s.add_mesh("floor", [[-9, -9, 0], [9, -9, 0], [9, 9, 0], [-9, 9, 0]], [[0, 1, 2], [0, 2, 3]])
        return np.asarray(FilmRenderer(s, "vulkan").render(4, seed=1))[..., :3]

    dry = picture(None)
    np.testing.assert_allclose(dry.mean((0, 1)), (0.2, 0.4, 0.6), rtol=0.02)
    h = np.zeros((40, 40), np.float32)
    h[:, :20] = 1.0  # something stands over the half x < 0
    got = picture(WetMap(h, np.full((40, 40), 0.7, np.float32), (-2.0, -2.0), 0.1))
    np.testing.assert_allclose(got[:, :7].mean((0, 1)), (0.2, 0.4, 0.6), rtol=0.02)
    np.testing.assert_allclose(got[:, 9:].mean((0, 1)), G.wet_albedo((0.2, 0.4, 0.6), 0.7, 1.0), rtol=0.02)


def test_snow_on_a_table_and_the_floor_leaves_the_drop_between_them_clear():
    g = G.Ground(np.zeros((60, 60)), G.GroundSettings(cell=0.05))
    h = np.zeros((60, 60))
    h[20:40, 20:40] = 1.0
    g = G.Ground(h, G.GroundSettings(cell=0.05))
    g.start(0.0, 0.06)
    st = G.snow_store(g, (0.0, 0.0))
    p = np.random.default_rng(0).uniform([0.2, 0.2, -0.3], [2.8, 2.8, 1.4], (200_000, 3))
    p = p[(p[:, 2] < 0.94) & (p[:, 2] > 0.1)]
    assert st.sample_sdf(p).min() > 0.0  # nothing hangs between floor and table top
    for q, want in (((1.5, 1.5, 1.03), True), ((0.5, 0.5, 0.03), True), ((1.5, 1.5, 1.1), False), ((1.5, 1.5, 0.03), False)):
        assert (st.sample_sdf(np.array([q]))[0] < 0.0) == want, q


def test_the_sun_behind_a_cloud():
    box = np.full((16, 16, 16), 0.01, np.float32)  # 160 m of 0.01 / m
    v = look.sparse(box, (0, 0, 0), 10.0, (0.0, 0.0, 500.0))
    assert look.transmittance(v, (80.0, 80.0, 0.0), (0, 0, 1)) == pytest.approx(np.exp(-1.6), rel=0.02)
    assert look.transmittance(v, (80.0, 80.0, 0.0), (0, 0, -1)) == 1.0
    assert look.transmittance(v, (400.0, 80.0, 0.0), (0, 0, 1)) == 1.0
    s = np.sqrt(0.5)
    assert look.transmittance(v, (-500.0, 80.0, 0.0), (s, 0, s)) == pytest.approx(np.exp(-1.6 / s), rel=0.05)


def test_a_film_shot_gets_drops_that_move_haze_and_wet_ground():
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    h = np.zeros((32, 32), np.float32)
    h[8:24, 8:24] = 2.0  # a roof over the middle
    w = _weather(rain=20.0, height=h, wet=np.ones((32, 32), np.float32))
    shot = O.Shot(scene=None, snap=_snap(w), camera=O.ShotCamera((0.0, -1.4, 1.0), (0.0, 1.0, 1.0)))
    sc, notes = O.build_scene(shot, 64, 36)
    m, splash = [m for m in sc.meshes if m.name.startswith("weather.rain")]
    assert np.array_equal(m.vertices_next, m.vertices_prev)  # a streak is its own blur
    v = m.vertices
    long = np.ptp(v.reshape(-1, 12, 3), axis=1)
    assert (long[:, 2] > 1.5 * O.RAIN_STREAK).all() and np.allclose(long[:, 0], O.RAIN_STREAK, atol=0.012)
    assert ((splash.vertices[:, 2] < 0.15) | (splash.vertices[:, 2] > 1.95)).all()
    assert len(v) and not ((np.abs(v[:, :2]) < 0.75).all(1) & (v[:, 2] < 1.8)).any()  # none under the roof
    assert sc.wet is not None and len(sc.volumes) == 1
    hidden, _ = O.build_scene(O.with_settings(shot, hidden=frozenset({"weather"})), 64, 36)
    assert not hidden.meshes and not hidden.volumes and hidden.wet is None


def test_the_film_shot_draws_the_clouds_and_the_snow_beyond_the_patch():
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    vol = look.sparse(np.full((16, 16, 16), 0.02, np.float32), (0, 0, 40), 50.0, (0.0, 0.0, 0.0))
    shot = O.Shot(scene=None, snap=_snap(_weather(snow=2.0, snow_out=0.1)), cloud_volume=vol,
                  camera=O.ShotCamera((0.0, -3.0, 1.0), (0.0, 0.0, 0.5)))
    sc, _ = O.build_scene(shot, 64, 36)
    assert [v.look for v in sc.volumes] == ["cloud"]
    beyond = next(m for m in sc.meshes if "beyond" in m.name).vertices
    # just under the simulated snow's top, and a little way in under its rim, so no crack shows between them
    assert (beyond[:, 2] < 0.1).all() and np.allclose(beyond[:, 2], 0.1, rtol=0.03)
    assert not ((np.abs(beyond[:, :2]) < 1.59 - 2.0 * _weather()["cell"]).all(1)).any()


@pytest.fixture(scope="module")
def lit():
    """Lit pictures of the bare floor under a given weather."""
    _device()
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import VulkanViewport

    v = VulkanViewport()
    v.shading, v.show_grid = "lit", False
    v.camera.target, v.camera.distance, v.camera.pitch = np.array([0.0, 0.0, 0.0]), 2.0, 1.2

    def picture(w, **kw):
        v.snapshot = SimpleNamespace(**{**{k: None for k in ("points", "gas_points", "bodies")}, **vars(_snap(w, **kw))})
        img = v.render_to_image(96, 64).convertToFormat(__import__("PySide6.QtGui", fromlist=["QImage"]).QImage.Format.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(64, img.bytesPerLine())[:, :288].reshape(64, 96, 3)
        return a.astype(float)

    yield SimpleNamespace(v=v, picture=picture, app=app)


def test_lit_shows_wet_ground_rain_and_hides_them_with_the_weather(lit):
    n = np.ones((32, 32), np.float32)
    dry, wet = lit.picture(_weather()), lit.picture(_weather(wet=n))
    assert wet.mean() < 0.9 * dry.mean()
    rain = lit.picture(_weather(rain=60.0, wet=n))
    assert np.abs(rain - wet).max() > 8.0
    np.testing.assert_array_equal(rain, lit.picture(_weather(rain=60.0, wet=n)))  # same frame, same drops
    lit.v.hidden = {"weather"}
    try:
        np.testing.assert_array_equal(lit.picture(_weather(rain=60.0, wet=n)), dry)
    finally:
        lit.v.hidden = set()


def test_view_cone_covers_the_corners():
    assert FL.view_cone(np.radians(90.0), 1.0) == pytest.approx(np.arctan(np.sqrt(2.0)))
