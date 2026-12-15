"""FR4 on Slang (the real-time viewport frame) against the Warp renderer's FR4 on CPU, on Mesa lavapipe: the cache
layout on brick facings is the same, the cache learns the same light, the denoised 1-spp frame is as close to the
converged picture as Warp's, AgX matches display.py, and a moving instance gets the right motion vectors."""
from __future__ import annotations

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001  (no Vulkan driver at all, not even lavapipe)
        return False


pytestmark = pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")

FRAMES = 30


def _scene(size=48):
    from orrunrender.bench.field import scene_for, u0_bricks

    return scene_for("hard", size, "diffuse", bricks=u0_bricks("hard"))


@pytest.fixture(scope="module")
def pair():
    from orrunrender.denoise import Denoiser
    from orrunrender.render import Renderer

    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = _scene()
    rf = RealtimeFrame(SlangRenderer(sc, "vulkan"))
    w = Renderer(sc, device="cpu", cache=True)
    dn = Denoiser(w)
    for f in range(FRAMES):
        rf.frame()
        w.update_cache()
        w.reset()
        w.render(1, seed=f, chunk=1, _image=False)
        wi = dn()
    ref = SlangRenderer(sc, "vulkan").render(256, seed=7)
    return rf, w, wi, ref


def test_cache_layout_matches_warp(pair):
    rf, w, _, _ = pair
    fc = w.cache.field
    assert (rf.layout.res, rf.layout.n_entries, rf.layout.n_samples) == (fc.res, fc.n_entries, fc.n_samples)


def test_cache_learns_the_same_light(pair):
    rf, w, _, _ = pair
    d = w.cache.data
    n = w.cache.field.n_entries
    ew = d.e.numpy()[2 * d.f_base:2 * (d.f_base + n)][0::2]
    cw = d.cnt.numpy()[2 * d.f_base:2 * (d.f_base + n)][0::2]
    es = rf.cache_irradiance()
    m = (cw > 0) & (es[:, 3] > 0)
    assert m.sum() > 0.4 * n
    rel = np.abs(es[m, :3].mean(0) - ew[m].mean(0)) / ew[m].mean(0)
    assert rel.max() < 0.01, rel


def test_denoised_frame_as_close_to_converged_as_warp(pair):
    rf, _, wi, ref = pair
    si = rf.linear()
    assert abs(si.mean() - wi.mean()) / wi.mean() < 0.01
    es = np.abs(si - ref).mean() / ref.mean()
    ew = np.abs(wi - ref).mean() / ref.mean()
    assert es < 1.2 * ew + 0.002, (es, ew)


def test_agx_display_matches_numpy(pair):
    from orrunrender.display import to_display8

    rf, _, _, _ = pair
    want = to_display8(rf.linear())
    got = rf.image()[..., :3]
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_moving_instance_motion_vectors():
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = _scene(40)
    rf = RealtimeFrame(SlangRenderer(sc, "vulkan"))
    for _ in range(4):
        rf.frame()
    m = np.array(rf.r.inst_mats[0], np.float64)
    shift = np.array([0.05, 0.0, 0.0])
    m2 = m.copy()
    m2[:, 3] += shift
    rf.move_instance(0, m2)
    rf.frame()
    mv = rf.motion()
    ins = rf.rt_bufs["gb_ins"].to_numpy().view(np.int32).reshape(mv.shape[:2])
    pos = rf.rt_bufs["gb_pos"].to_numpy().view(np.float32).reshape(*mv.shape[:2], 4)[..., :3]
    cam = sc.camera
    p0, right, up, fwd = (np.asarray(v, np.float64) for v in cam.basis())
    th = np.tan(np.radians(cam.fov_deg) / 2)
    h, w = mv.shape[:2]

    def px(x):
        v = x - p0
        z = v @ fwd
        return np.stack([((v @ right) / (z * th) + 1) * 0.5 * w - 0.5,
                         (1 - (v @ up) / (z * th * h / w)) * 0.5 * h - 0.5], -1)

    on = ins == 0
    assert on.sum() > 50
    want = px(pos[on] - shift) - px(pos[on])
    assert np.abs(mv[on] - want).max() < 0.05
    # the next frame, with no new motion, has none
    rf.frame()
    assert np.abs(rf.motion()[rf.rt_bufs["gb_ins"].to_numpy().view(np.int32).reshape(h, w) == 0]).max() < 1e-3
