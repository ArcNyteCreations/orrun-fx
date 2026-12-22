"""HDRI worlds (scene.EnvMap, orrunrender.envmap) and the thin-lens camera in film mode.

Gates (all automated, lavapipe in CI): the .hdr reader and Cycles' equirectangular convention; camera rays that miss
see the map's radiance; light from the map with next-event sampling matches the analytic irradiance on a Lambertian
plane and BSDF-only sampling, with far less noise; depth of field: in focus stays sharp, out of focus blurs by the
thin-lens circle of confusion (pbrt-v4 PerspectiveCamera)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender import envmap
from orrunrender.scene import Camera, EnvMap, Scene


def _write_hdr(path, img: np.ndarray, rle: bool) -> None:
    """A minimal RGBE writer (flat, or new-style RLE with literal and run packets) for the reader's test."""
    h, w = img.shape[:2]
    m = img.max(-1)
    e = np.where(m > 1e-32, np.floor(np.log2(np.maximum(m, 1e-32))) + 1, 0).astype(np.int32)
    scale = np.where(m > 1e-32, 256.0 / np.ldexp(1.0, e), 0.0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(img * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, e + 128, 0)
    out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode())
    for y in range(h):
        if not rle:
            out += rgbe[y].tobytes()
            continue
        out += bytes([2, 2, w >> 8, w & 255])
        for c in range(4):
            row = rgbe[y, :, c]
            out += bytes([128 + 3, row[0]])  # a run of 3 (the test image repeats its first texel three times)
            rest = row[3:]
            for i in range(0, len(rest), 128):
                chunk = rest[i:i + 128]
                out += bytes([len(chunk)]) + chunk.tobytes()
    path.write_bytes(bytes(out))


def _test_image() -> np.ndarray:
    rng = np.random.default_rng(3)
    img = rng.uniform(0.01, 4.0, (8, 16, 3)).astype(np.float32)
    img[:, 1:3] = img[:, :1]  # three equal texels per row for the run packet
    return img


@pytest.mark.parametrize("rle", [False, True])
def test_hdr_reader(tmp_path, rle):
    img = _test_image()
    _write_hdr(tmp_path / "a.hdr", img, rle)
    back = envmap.read_hdr(tmp_path / "a.hdr")
    assert back.shape == img.shape
    assert (np.abs(back - img) <= img.max(-1, keepdims=True) / 100).all()  # RGBE: 8 bits under the largest channel
    em = EnvMap.load(tmp_path / "a.hdr", strength=2.0, rotation_deg=30.0)
    assert em.image.shape == (8, 16, 3) and em.strength == 2.0


def test_cycles_equirect_convention():
    # Cycles direction_to_equirectangular, as Blender 5.0 renders it (bpy, measured 2026-12-21: a map of four
    # coloured quarters seen along each axis): +X looks at the image centre, +Y a quarter to the left, +Z the top row
    uv = envmap.directions_to_uv([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
    assert uv[0] == pytest.approx([0.5, 0.5]) and uv[1] == pytest.approx([0.25, 0.5])
    assert uv[2][1] == pytest.approx(1.0) and uv[3][0] % 1.0 == pytest.approx(0.0, abs=1e-9)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(1000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    for rot in (0.0, 37.0):
        assert np.allclose(envmap.uv_to_directions(envmap.directions_to_uv(d, rot), rot), d, atol=1e-9)
    # a Mapping node's +90 degree Z rotation turns the direction first: +X then sees what +Y saw (measured in bpy)
    assert envmap.directions_to_uv([[1, 0, 0]], 90.0)[0] == pytest.approx([0.25, 0.5])


def test_distribution_is_a_pdf_over_the_sphere():
    img = _test_image()
    img[2, 5] = 500.0
    dens, marg, cond = envmap.distribution(img)
    rng = np.random.default_rng(1)
    d = rng.normal(size=(400_000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    uv = envmap.directions_to_uv(d)
    h, w = dens.shape
    ix = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
    iy = np.clip((uv[:, 1] * h).astype(int), 0, h - 1)
    pdf = dens[iy, ix] / (2 * math.pi ** 2 * np.sqrt(1 - d[:, 2] ** 2))
    assert (pdf * 4 * math.pi).mean() == pytest.approx(1.0, rel=0.02)
    assert marg[0] == 0 and marg[-1] == 1 and (np.diff(marg) >= 0).all() and (cond[:, -1] == 1).all()


def test_env_map_saves_and_loads(tmp_path):
    s = Scene()
    s.set_env_map(EnvMap(_test_image(), 1.5, 20.0))
    assert s.environment == pytest.approx(s.env_map.average())
    s.camera.fstop, s.camera.focus_distance = 2.8, 0.3
    s.add_mesh("tri", [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    s.save(tmp_path / "sc")
    back = Scene.load(tmp_path / "sc")
    assert np.array_equal(back.env_map.image, s.env_map.image) and back.env_map.rotation_deg == 20.0
    assert back.camera.fstop == 2.8 and back.camera.focus_distance == 0.3


def test_lens_follows_blender():
    cam = Camera(position=(0, 0, 0), target=(0, 2, 0), fov_deg=2 * math.degrees(math.atan(18 / 100)), fstop=8.0)
    assert cam.focal_mm() == pytest.approx(100.0)  # 36 mm sensor, 100 mm lens
    r, focus = cam.lens(unit_scale=1.0)
    assert r == pytest.approx(0.1 / 16) and focus == pytest.approx(2.0)
    assert cam.lens(unit_scale=1e-3)[0] == pytest.approx(0.1 / 16 * 1e3)  # millimetre scene units


# -- on the GPU (lavapipe in CI) --------------------------------------------------------------------------------------
spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")


def _peaked_map() -> np.ndarray:
    """A dim coloured sky with a small hot patch up high (a sun-like source the BSDF rays rarely find)."""
    h, w = 32, 64
    v = (h - 1 - np.arange(h) + 0.5) / h  # top row first
    img = np.empty((h, w, 3), np.float32)
    img[:] = np.stack([0.15 + 0.1 * v, 0.2 + 0.1 * v, 0.3 + 0.2 * v], -1)[:, None, :]
    img[5:7, 40:42] = (300.0, 260.0, 200.0)
    return img


@gpu
@pytest.mark.parametrize("spectral", [False, True])
def test_film_sees_the_env_map(spectral):
    from orrunrender.slang import FilmRenderer

    W = H = 24
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0.1), fov_deg=120, width=W, height=H))
    s.add_mesh("away", [[0, -50, 0], [0.01, -50, 0], [0, -50, 0.01]], [[0, 1, 2]])
    img = _peaked_map()
    img[5:7, 40:42] = 2.0  # no hot patch here: a smooth map, so a pixel's mean is well estimated
    s.set_env_map(EnvMap(img, 1.3, 25.0))
    with FilmRenderer(s, "vulkan", spectral=spectral) as r:
        r.render(64, seed=2)
        out = r.image("srgb")
    _, right, up, fwd = s.camera.basis()
    t = math.tan(math.radians(120) / 2)
    k = (np.arange(8) + 0.5) / 8
    sx = ((np.arange(W)[:, None] + k).ravel()) / W * 2 - 1
    sy = 1 - ((np.arange(H)[:, None] + k).ravel()) / H * 2
    d = fwd + right * (sx[None, :, None] * t) + up * (sy[:, None, None] * t)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    exp = s.env_map.radiance(d.reshape(-1, 3)).reshape(H, 8, W, 8, 3).mean((1, 3))
    err = np.abs(out - exp) / exp.max(-1, keepdims=True)
    assert np.percentile(err, 99) < (0.04 if spectral else 0.02), np.percentile(err, 99)


def _plane_scene(n: int = 16) -> Scene:
    """A Lambertian plane (albedo 0.5) seen from above: every pixel's expected radiance is albedo / pi x irradiance."""
    s = Scene(camera=Camera(position=(0, 0, 1), target=(0, 0, 0), up=(0, 1, 0), fov_deg=30, width=n, height=n),
              max_bounces=1)
    mi = s.add_material(albedo=(0.5, 0.5, 0.5))
    s.add_mesh("plane", [[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], [[0, 1, 2], [0, 2, 3]], mi)
    s.set_env_map(EnvMap(_peaked_map(), 1.0, 0.0))
    return s


def _irradiance(em: EnvMap) -> np.ndarray:
    """E = integral over the upper hemisphere of L cos(theta), on a fine (u, v) grid of the shader's bilinear map."""
    nu, nv = 1024, 512
    u = (np.arange(nu) + 0.5) / nu
    v = 0.5 + (np.arange(nv) + 0.5) / nv * 0.5
    uu, vv = np.meshgrid(u, v)
    uv = np.stack([uu.ravel(), vv.ravel()], 1)
    d = envmap.uv_to_directions(uv, em.rotation_deg)
    L = envmap.bilinear(em.image[::-1], uv) * em.strength
    lat = (uv[:, 1] - 0.5) * math.pi
    dw = 2 * math.pi ** 2 * np.cos(lat) / (nu * nv * 2)  # 2 pi^2 cos(lat) du dv; v spans half
    return (L * (d[:, 2] * dw)[:, None]).sum(0)


@gpu
def test_env_light_sampling_is_unbiased_and_less_noisy():
    from orrunrender.slang import FilmRenderer

    s = _plane_scene()
    expect = 0.5 / math.pi * _irradiance(s.env_map)

    class BsdfOnly(FilmRenderer):
        env_nee = False

    out = {}
    for nee, cls in ((True, FilmRenderer), (False, BsdfOnly)):
        with cls(s, "vulkan") as r:
            r.render(64 if nee else 256, seed=4)
            out[nee] = r.image("srgb")
    m_nee, m_bsdf = out[True].reshape(-1, 3).mean(0), out[False].reshape(-1, 3).mean(0)
    assert m_nee == pytest.approx(expect, rel=0.03), (m_nee, expect)
    assert m_bsdf == pytest.approx(expect, rel=0.15), (m_bsdf, expect)
    sd_nee, sd_bsdf = out[True].std(), out[False].std() * 2  # x2: the reference ran 4x the samples
    assert sd_nee < 0.3 * sd_bsdf, (sd_nee, sd_bsdf)


def _edge_scene(z_edge: float, focus: float, fstop: float, n: int = 64) -> Scene:
    """A camera at the origin looking down +Y at an emissive half-plane (x < 0) at depth z_edge, black world."""
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), fov_deg=10, width=n, height=8, fstop=fstop,
                            focus_distance=focus), environment=(0.0, 0.0, 0.0), max_bounces=0)
    mi = s.add_material(albedo=(0, 0, 0), emission=(1.0, 1.0, 1.0))
    s.add_mesh("edge", [[-50, z_edge, -50], [0, z_edge, -50], [0, z_edge, 50], [-50, z_edge, 50]], [[0, 1, 2], [0, 2, 3]],
               mi)
    return s


def _edge_width(img: np.ndarray) -> float:
    """10-90% width of the left-to-right edge, in pixels (row mean, linear interpolation)."""
    p = img[..., 0].mean(0)
    p = (p - p.min()) / (p.max() - p.min())
    x = np.arange(len(p)) + 0.5
    lo = np.interp(-0.9, -p, x)  # p falls from 1 to 0
    hi = np.interp(-0.1, -p, x)
    return hi - lo


def _disc_edge_width(radius_px: float) -> float:
    """10-90% width of a step blurred by a uniform disc of this radius plus a pixel box (numeric)."""
    rng = np.random.default_rng(0)
    k = 400_000
    r = radius_px * np.sqrt(rng.random(k))
    a = 2 * math.pi * rng.random(k)
    xs = r * np.cos(a) + rng.random(k) - 0.5
    q10, q90 = np.quantile(xs, [0.1, 0.9])
    return q90 - q10


@gpu
def test_depth_of_field_matches_the_thin_lens():
    from orrunrender.slang import FilmRenderer

    n = 64
    z, fstop = 1.0, 2.0
    widths = {}
    for focus in (1.0, 0.8):
        s = _edge_scene(z, focus, fstop, n)
        with FilmRenderer(s, "vulkan") as r:
            r.render(256, seed=1)
            widths[focus] = _edge_width(r.image("srgb"))
    lens_r, _ = s.camera.lens()
    tan_half = math.tan(math.radians(10) / 2)
    coc_px = lens_r * abs(1 / 0.8 - 1 / z) * n / (2 * tan_half)  # blur disc radius on the image, in pixels
    assert widths[1.0] < 1.2, widths
    assert widths[0.8] == pytest.approx(_disc_edge_width(coc_px), rel=0.12), (widths, coc_px)
