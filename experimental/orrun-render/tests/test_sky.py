"""The gradient world (scene.Sky, orrunfx.look.World kind "gradient"): the Look maps to it, it saves and loads, and
camera rays that miss see exactly its radiance in film mode (RGB and spectral) and in the FR1 core / viewport."""
from __future__ import annotations

import numpy as np
import pytest

from orrunrender.look import apply_look
from orrunrender.scene import Camera, Scene, Sky

SKY = Sky((0.20, 0.35, 0.80), (0.60, 0.55, 0.50), (0.08, 0.06, 0.05))


def test_sky_formula_matches_cycles_gradient():
    up, flat, down = SKY.radiance([[0, 0, 1], [1, 0, 0], [0, 0, -1]])
    assert up == pytest.approx(SKY.zenith) and flat == pytest.approx(SKY.horizon) and down == pytest.approx(SKY.ground)
    mid = SKY.radiance([[0, np.sqrt(0.75), 0.5]])[0]
    a = 0.5 ** 0.6
    assert mid == pytest.approx(a * np.array(SKY.zenith) + (1 - a) * np.array(SKY.horizon))
    # the average is the sphere's mean (Monte Carlo over uniform directions)
    rng = np.random.default_rng(1)
    d = rng.normal(size=(400_000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert SKY.radiance(d).mean(0) == pytest.approx(SKY.average(), rel=5e-3)


def test_look_gradient_world_is_a_sky(tmp_path):
    look = {"world": {"kind": "gradient", "zenith": (0.1, 0.2, 0.3), "horizon": (0.3, 0.3, 0.3),
                      "ground": (0.05, 0.05, 0.05), "strength": 2.0}}
    s = Scene()
    _, notes = apply_look(s, look)
    assert not [n for n in notes if "world" in n]
    assert s.sky.zenith == pytest.approx((0.2, 0.4, 0.6)) and s.sky.ground == pytest.approx((0.1, 0.1, 0.1))
    assert s.environment == pytest.approx(s.sky.average())
    s.add_mesh("tri", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    s.save(tmp_path / "sc")
    back = Scene.load(tmp_path / "sc")
    assert back.sky == s.sky


# -- on the GPU (lavapipe in CI) --------------------------------------------------------------------------------------
spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")
W = H = 24


def _scene(field: bool) -> Scene:
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0.1), fov_deg=120, width=W, height=H), sky=SKY)
    if field:  # the FR1 core takes field instances only: one tiny sphere far behind the camera
        from orrunrender.bench.field import u0_bricks

        m = np.diag([1e-3, 1e-3, 1e-3, 1.0])
        m[:3, 3] = (0.0, -50.0, 0.0)
        s.add_field("away", u0_bricks("hard"), matrix=m)
    else:
        s.add_mesh("away", [[0, -50, 0], [0.01, -50, 0], [0, -50, 0.01]], [[0, 1, 2]])
    return s


def _expected(cam: Camera) -> np.ndarray:
    """Each pixel's mean sky radiance over its area (8 x 8 sub-samples, as the renderer's jittered samples)."""
    _, right, up, fwd = cam.basis()
    t = np.tan(np.radians(cam.fov_deg) / 2)
    k = (np.arange(8) + 0.5) / 8
    px = (np.arange(W)[:, None] + k).ravel()
    py = (np.arange(H)[:, None] + k).ravel()
    sx = px / W * 2 - 1
    sy = 1 - py / H * 2
    d = fwd + right * (sx[None, :, None] * t) + up * (sy[:, None, None] * t * H / W)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return SKY.radiance(d.reshape(-1, 3)).reshape(H, 8, W, 8, 3).mean((1, 3))


@gpu
@pytest.mark.parametrize("spectral", [False, True])
def test_film_sees_the_sky(spectral):
    from orrunrender.slang import FilmRenderer

    s = _scene(field=False)
    with FilmRenderer(s, "vulkan", spectral=spectral) as r:
        r.render(64, seed=2)
        img = r.image("srgb")
    exp = _expected(s.camera)
    err = np.abs(img - exp) / exp.max(-1, keepdims=True)
    assert np.percentile(err, 99) < (0.03 if spectral else 0.015), np.percentile(err, 99)


@gpu
def test_core_sees_the_sky():
    from orrunrender.slang import SlangRenderer

    s = _scene(field=True)
    with SlangRenderer(s, "vulkan", still=True) as r:
        img = r.render(64, seed=2)
    exp = _expected(s.camera)
    err = np.abs(img - exp) / exp.max(-1, keepdims=True)
    assert np.percentile(err, 99) < 0.015, np.percentile(err, 99)
