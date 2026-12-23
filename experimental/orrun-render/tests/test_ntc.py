"""Neural texture low-memory tier (orrunrender/slang/ntc.py) on Mesa lavapipe: the Slang bake trains, the trainer's
network and the renderer's decoder (field.slang tile_read with NTC_MODE, plain loops: lavapipe has no cooperative
vectors) both match the numpy reference decoder, the neighbour tiles match nb_tile, the tier frees the texel
buffers, and a neural render stays close to the full-tile one. Quality, speed and the cooperative-vector decoder
are gated on the 4090 (tools/slang/bench.py ``ntc``)."""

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

SMALL = {"steps": 400, "batch": 4096}  # a smoke bake: the 4090 gate runs the full schedule


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("ntc")
    old = os.environ.get("ORRUN_NTC_CACHE")
    os.environ["ORRUN_NTC_CACHE"] = str(d)
    yield d
    if old is None:
        os.environ.pop("ORRUN_NTC_CACHE", None)
    else:
        os.environ["ORRUN_NTC_CACHE"] = old


@pytest.fixture(scope="module")
def scene(cache):
    from orrunrender.bench import field_materials as FM
    from orrunrender.bench.field import u0_bricks

    return FM.shot_scene([("hard", FM.bake_all(u0_bricks("hard")), None)], 48, (1.3, -1.1, 0.9), (0, 0, 0))


@pytest.fixture(scope="module")
def baked(scene):
    from orrunrender.slang import ntc as N
    from orrunrender.slang.renderer import make_device

    bs = scene.fields[0].bricks
    dev = make_device("vulkan")
    try:
        model = N.model_for(bs, dev, N.TrainSettings(**SMALL))
    finally:
        dev.close()
    return bs, model


def test_bake_learns(baked):
    _, model = baked
    assert model.bytes_per_texel() == pytest.approx(0.875)
    assert model.info["psnr_colour"] > 26.0, model.info  # a 400-step bake (the full one: 4090 gate)
    assert model.info["psnr_normal"] > 21.0, model.info


def test_trainer_matches_reference(baked):
    from orrunrender.slang import ntc as N
    from orrunrender.slang.renderer import make_device

    bs, model = baked
    nbt = N.neighbour_table(bs)
    dev = make_device("vulkan")
    try:
        gpu = N.decode_gpu(dev, model, nbt)
    finally:
        dev.close()
    i = np.random.default_rng(1).integers(0, len(gpu), 3000)
    t, uv = N.texel_uv(model.r, i)
    assert np.abs(gpu[i] - N.decode_reference(model, nbt, t, uv)).max() < 1e-5


def test_renderer_reads_match_reference(scene, baked):
    """field.slang's neural tile_read (every channel, any in-tile point, across brick borders) and nb_tile against
    the numpy decoder and neighbour table."""
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang import ntc as N

    bs, model = baked
    rows, fs = N.tile_list(bs)
    nbt = N.neighbour_table(bs)
    rng = np.random.default_rng(2)
    m = 2000
    t = rng.integers(0, model.ntiles, m)
    uv = rng.random((m, 2))
    uv[:200] = np.where(rng.random((200, 2)) < 0.5, 0.01, 0.99)  # near the borders: neighbour tiles
    ch = rng.integers(0, 4, m)
    with SlangRenderer(scene, "vulkan", textures="neural", ntc_settings=N.TrainSettings(**SMALL)) as r:
        assert r.ntc_mode == 1 and len(r.ntc_models) == 1
        dev = r.dev
        prog = r.load_program("ntc_check.slang", ["ntc_check"])
        k = dev.create_compute_kernel(prog)
        qa = np.stack([np.zeros(m), ch, rows[t], t], 1).astype(np.int32)
        qb = np.stack([fs[t], uv[:, 0], uv[:, 1], np.zeros(m)], 1).astype(np.float32)

        def buf(a):
            return dev.create_buffer(usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                                     data=np.ascontiguousarray(a).reshape(-1).view(np.uint8))

        out, nb = buf(np.zeros((m, 4), np.float32)), buf(np.zeros(m * 9, np.int32))
        k.dispatch([m, 1, 1], vars={"R": r.res, "q_a": buf(qa), "q_b": buf(qb), "q_out": out, "q_nb": nb, "q_n": m})
        got = out.to_numpy().view(np.float32).reshape(m, 4)[:, :3]
        got_nb = nb.to_numpy().view(np.int32).reshape(m, 9)
    assert np.array_equal(got_nb, nbt[t])
    ref = N.decode_reference(model, nbt, t, uv)
    want = np.zeros((m, 3))
    for c in range(4):
        s = ch == c
        if c == 0:
            want[s] = ref[s, 0:3] * 255.0
        elif c == 1:
            want[s, :2] = ref[s, 3:5]
        elif c == 2:
            want[s, 0] = ref[s, 5]
        else:
            xy = 2.0 * ref[s, 6:8] - 1.0
            want[s, :2] = xy
            want[s, 2] = np.sqrt(np.clip(1.0 - (xy * xy).sum(1), 0.0, None))
    scale = np.where(ch == 0, 255.0, 1.0)[:, None]
    assert (np.abs(got - want) / scale).max() < 2e-4


def test_neural_tier_frees_texels_and_renders_close(scene, baked):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang import ntc as N

    _, model = baked
    with SlangRenderer(scene, "vulkan", still=True) as r:
        full, full_bytes = r.render(8, seed=3), r.nbytes
    with SlangRenderer(scene, "vulkan", still=True, textures="neural", ntc_settings=N.TrainSettings(**SMALL)) as r:
        neural, neural_bytes = r.render(8, seed=3), r.nbytes
    texels = model.ntiles * model.r ** 2
    # the texel buffers (14 bytes a texel; this store has no occlusion tiles: 12) gave way to the model
    assert full_bytes - neural_bytes >= texels * 12 - model.nbytes() - 64
    assert float(np.abs(full - neural).mean()) < 0.02
    assert float(np.abs(full.mean() - neural.mean())) < 0.01


def test_auto_takes_cached_models_only(scene, baked, tmp_path, monkeypatch):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang import ntc as N
    from orrunrender.slang.warm import wants_neural  # the helper process must compile the tier the view will use

    s = N.TrainSettings(**SMALL)
    assert wants_neural(scene, "neural") and not wants_neural(scene, "full") and not wants_neural(scene)
    assert wants_neural(scene, "auto", 0, s)
    with SlangRenderer(scene, "vulkan", textures="auto", texture_budget=0, ntc_settings=s) as r:
        assert len(r.ntc_models) == 1 and not r.ntc_wanted
    with SlangRenderer(scene, "vulkan", textures="auto", ntc_settings=s) as r:  # under the 2 GB default
        assert not r.ntc_models and not r.ntc_wanted and r.ntc_mode == 0
    monkeypatch.setenv("ORRUN_NTC_CACHE", str(tmp_path))  # nothing cached: full tiles, the store wants a bake
    assert not wants_neural(scene, "auto", 0, s)
    with SlangRenderer(scene, "vulkan", textures="auto", texture_budget=0, ntc_settings=s) as r:
        assert not r.ntc_models and len(r.ntc_wanted) == 1


def test_spectral_film_refuses_neural(scene):
    from orrunrender.slang import FilmRenderer

    with pytest.raises(ValueError, match="spectral"):
        FilmRenderer(scene, "vulkan", spectral=True, textures="neural")


def test_viewport_neural(scene, baked):
    """The real-time viewport (light cache sampling + update programs) on the neural tier: same picture as on full
    tiles, near enough."""
    from orrunrender.slang import ntc as N
    from orrunrender.slang.viewport import SlangViewport

    imgs = []
    for kw in ({}, {"textures": "neural", "ntc_settings": N.TrainSettings(**SMALL)}):
        vp = SlangViewport(scene, api="vulkan", warm=2, renderer_kw=kw)
        assert vp.r.ntc_mode == (1 if kw else 0)
        for _ in range(8):
            vp.frame()
        imgs.append(vp.linear())
    a, b = imgs
    assert float(np.abs(a - b).mean()) < 0.03 * float(a.mean()) + 0.005
