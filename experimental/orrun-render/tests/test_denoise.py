"""N6 denoiser: the cached frame's G-buffer, reprojection and the filter on tiny images (CPU)."""

import copy
import math

import numpy as np
import pytest

from orrunrender import metrics as M
from orrunrender import realtime as RT
from orrunrender.bench import scenes as S
from orrunrender.denoise import Denoiser
from orrunrender.render import Renderer


def _scene(name, w, h):
    sc = S.SCENES[name]()
    sc.camera = copy.copy(sc.camera)
    sc.camera.width, sc.camera.height = w, h
    return sc


@pytest.fixture(scope="module")
def cornell_r(device):
    r = Renderer(_scene("cornell", 32, 24), device=device, cache=True)
    for _ in range(16):
        r.update_cache(1)
    return r


def test_gbuffer_written_by_cached_frame(cornell_r):
    r = cornell_r
    r.reset()
    r.render(1, seed=1, chunk=1, _image=False)
    nrm = r.gbuf.nrm.numpy().reshape(r.height, r.width, 3)
    alb = r.gbuf.alb.numpy().reshape(r.height, r.width, 3)
    pos = r.gbuf.pos.numpy().reshape(r.height, r.width, 3)
    hit = np.linalg.norm(nrm, axis=-1) > 0.5
    assert hit.mean() > 0.9  # the closed box fills the view
    assert np.allclose(np.linalg.norm(nrm[hit], axis=-1), 1.0, atol=1e-3)
    cam = np.asarray(r.scene.camera.position)
    toward = cam - pos[hit]
    assert (np.einsum("ij,ij->i", nrm[hit], toward) > 0).mean() > 0.99  # normals face the camera
    albs = np.array([np.asarray(m.albedo, dtype=float) for m in r.scene.materials] + [np.ones(3)])
    dist = np.abs(alb[hit][:, None, :] - albs[None]).max(-1).min(-1)
    assert dist.max() < 1e-4  # material albedos (one for the lamp)
    # the plain (unbiased) kernel does not touch it, and a renderer without cache has none
    assert not Renderer(_scene("cornell", 8, 8), device=r.device.alias).gbuf.on


def test_still_camera_history_averages_frames(cornell_r):
    r = cornell_r
    dn = Denoiser(r, passes=0, hot=0.0)
    frames = []
    for k in range(4):
        r.reset()
        r.render(1, seed=100 + k, chunk=1, _image=False)
        frames.append(r.accum.numpy().reshape(r.height, r.width, 3).astype(np.float64))
        out = dn()
    hl = dn.h_len.numpy().reshape(r.height, r.width)
    assert np.median(hl) == 4.0
    hit = np.linalg.norm(r.gbuf.nrm.numpy(), axis=-1).reshape(r.height, r.width) > 0.5
    # a still camera reprojects onto itself: the output is the plain mean of the four frames
    assert np.allclose(out[hit & (hl == 4)], np.mean(frames, 0)[hit & (hl == 4)], rtol=1e-3, atol=1e-5)


def test_moving_camera_keeps_history_and_denoises(device):
    sc = _scene("cornell", 48, 32)
    ref = RT._converged(sc, sc.camera, 256, device)
    r = Renderer(sc, device=device, cache=True)
    for _ in range(16):
        r.update_cache(1)
    dn = Denoiser(r)
    cams = RT.orbit(sc.camera, 13, 4.0)
    for k, cam in enumerate(cams):
        r.scene.camera = cam
        r.reset()
        r.update_cache(1)
        r.render(1, seed=k, chunk=1, _image=False)
        out = dn()
    raw = r.image()
    hl = dn.h_len.numpy()
    assert np.mean(hl > 4) > 0.8  # a small orbit step keeps most of the history
    assert np.all(np.isfinite(out)) and out.min() >= 0.0
    # the last orbit frame is the scene camera turned by 2 degrees: close enough to compare noise
    assert M.relmse(out, ref) < 0.5 * M.relmse(raw, ref)
    assert abs(out.mean() / ref.mean() - 1.0) < 0.1  # the filter moves light around, it doesn't make it


def test_auto_passes_grow_with_resolution(device):
    small = Denoiser(Renderer(_scene("cornell", 24, 135), device=device, cache=True))
    big = Denoiser(Renderer(_scene("cornell", 8, 1080), device=device, cache=True))
    assert small.passes == 2 and big.passes > small.passes


def test_denoiser_needs_cache(device):
    with pytest.raises(ValueError):
        Denoiser(Renderer(_scene("cornell", 8, 8), device=device))


def test_measure_with_denoise(device):
    rep = RT.measure(S.cornell(), "cornell", 24, 16, frames=3, scored_frames=2, converged_spp=64, still_frames=0,
                     device=device, cache=True, denoise=True, lead_in=2)
    d = rep.as_dict()
    assert rep.scene == "cornell +cache +denoise" and len(d["frame_ms"]) == 3
    md = RT.report_md([rep])
    assert "not run" in md and "First frame after a cut" in md
    with pytest.raises(ValueError):
        RT.measure(S.cornell(), "cornell", 8, 8, frames=1, device=device, denoise=True)
    assert math.isfinite(rep.median_ms)


def test_sky_does_not_take_a_lamps_history(device):
    """N8: a lamp in view that leaves a pixel hands it to the sky with no history: sky and lamp pixels
    both have no normal, and the sky used to keep the lamp's light for many frames."""
    import types

    import warp as wp

    from orrunrender.scene import Camera

    w = h = 4
    npix = w * h
    dev = wp.get_device(device)
    cam = Camera(position=(0.0, -5.0, 0.0), target=(0.0, 0.0, 0.0), width=w, height=h, fov_deg=40)
    pos0, right, up, fwd = (np.asarray(v, dtype=float) for v in cam.basis())
    tan = math.tan(math.radians(cam.fov_deg) / 2)
    dirs = []
    for py in range(h):
        for px in range(w):
            sx, sy = (px + 0.5) / w * 2 - 1, (1 - (py + 0.5) / h * 2) * h / w
            d = fwd + sx * tan * right + sy * tan * up
            dirs.append(d / np.linalg.norm(d))
    dirs = np.array(dirs)
    gb = types.SimpleNamespace(on=1, pos=wp.zeros(npix, dtype=wp.vec3, device=dev),
                               nrm=wp.zeros(npix, dtype=wp.vec3, device=dev), alb=wp.zeros(npix, dtype=wp.vec3, device=dev))
    r = types.SimpleNamespace(device=dev, width=w, height=h, gbuf=gb, samples=1, scene=types.SimpleNamespace(camera=cam),
                              accum=wp.zeros(npix, dtype=wp.vec3, device=dev))
    dn = Denoiser(r, passes=0, hot=0.0)
    lamp = 5  # one pixel: a lamp 5 units away on frame 0, sky after
    for frame in range(2):
        pos = pos0 + dirs * 1.0e6
        light = np.full((npix, 3), 0.1)
        if frame == 0:
            pos[lamp] = pos0 + dirs[lamp] * 5.0
            light[lamp] = 50.0
        gb.pos.assign(pos.astype(np.float32))
        gb.alb.assign(np.ones((npix, 3), np.float32))
        r.accum.assign(light.astype(np.float32))
        out = dn().reshape(npix, 3)
    assert np.allclose(out, 0.1, atol=1e-4)  # was ~25 at the lamp's pixel (half the history)
    assert dn.h_len.numpy()[lamp] == 1.0 and dn.h_len.numpy()[0] == 2.0  # sky elsewhere keeps its history


def test_sky_through_a_splats_soft_edge_moves_with_the_splats(device):
    """N10: the sky seen through the faint edge of translucent splats (coverage under a half) keeps their
    light, so its G-buffer position is theirs, not the sky's: reprojected as far-away sky, the denoiser's
    history dragged the hybrid scene's sheet edge 20 px across the sky (its worst moving frame)."""
    from orrunrender.scene import Camera, Gaussians, Scene, quad, quat_from_axis_angle

    s = Scene(camera=Camera(position=(0.0, -3.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=30, width=32, height=16),
              max_bounces=2)
    light = s.add_material((0.0, 0.0, 0.0), emission=(5.0, 5.0, 5.0))
    s.add_mesh("light", *quad((-0.5, -2.0, 1.5), (1, 0, 0), (0, 1, 0)), light)  # out of view, lights the disc
    rot = quat_from_axis_angle((1, 0, 0), math.pi / 2)[None]
    s.add_gaussians(Gaussians(np.array([[0.0, 0.0, 0.0]]), np.array([[0.15, 0.15, 0.0]]), rot,
                              np.array([0.9]), np.array([[0.5, 0.8, 0.5]])))
    r = Renderer(s, device=device, cache=True)
    for _ in range(4):
        r.update_cache(1)
    r.reset()
    r.render(1, seed=3, chunk=1, _image=False)
    pos = r.gbuf.pos.numpy()
    nrm = r.gbuf.nrm.numpy()
    img = r.accum.numpy()
    edge = (np.abs(nrm).sum(1) == 0) & (img.sum(1) > 0)  # misses that still carry the disc's light
    assert edge.sum() > 4
    assert np.all(np.abs(pos[edge][:, 1]) < 0.05)  # on the disc's plane (y = 0), not 1e6 away
    sky = (np.abs(nrm).sum(1) == 0) & (img.sum(1) == 0)
    assert sky.sum() > 4 and np.all(np.linalg.norm(pos[sky], axis=1) > 1e5)
