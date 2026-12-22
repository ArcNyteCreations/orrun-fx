"""SlangViewport.retile: painted tiles go into the renderer that is up. The picture after it is the one a new renderer of
the painted scene draws, and anything but tiles is refused with nothing changed."""
from __future__ import annotations

import copy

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


def _tiled(size=48, seed=0, tiles=None, base=None):
    """The hard test object with raw colour, roughness + metal and emission tiles; ``tiles``: only these are new."""
    from orrunrender.bench.field import scene_for, u0_bricks
    from orrunrender.field_tiles import TileChannel
    from orrunrender.principled import Principled

    bs = copy.deepcopy(u0_bricks("hard"))
    sc = scene_for("hard", size, "diffuse", bricks=bs)
    sc.materials = [type(m)(albedo=(0.5, 0.5, 0.5), bsdf=Principled()) for m in sc.materials]
    lv = bs.levels[0]
    n = len(lv)
    lv.facing = np.full(n, 63, np.uint8)
    lv.tile_first = (np.arange(n) * 6).astype(np.uint32)
    rng = np.random.default_rng(seed)
    bs.channels = {k: TileChannel(k, "raw", 4, enc, width=3) for k, enc in (("colour", "srgb"), ("roughmetal", "linear"))}
    lv.tiles = {}
    for k in bs.channels:
        v = np.repeat(rng.integers(20, 235, (6 * n, 1, 3)), 16, 1).astype(np.uint8)
        if base is not None:
            keep = np.asarray(base.levels[0].tiles[k]).reshape(6 * n, 16, 3).copy()
            keep[tiles] = v[tiles]
            v = keep
        lv.tiles[k] = v.reshape(6 * n, -1)
    lv.__dict__.pop("_decoded", None)
    return sc, bs


def _frames(sv, k=3):
    sv._budget = lambda ms: None  # the light cache's rays follow the frame time: the same for both here
    for _ in range(k):
        sv.frame()
    return np.asarray(sv.linear()).copy()


def test_a_painted_scene_in_place_is_a_new_renderers_picture():
    from orrunrender.slang.viewport import SlangViewport

    a, bs = _tiled(size=24)
    n = 6 * len(bs.levels[0])
    b, _ = _tiled(size=24, seed=1, tiles=np.arange(n // 3, n // 2), base=bs)
    sv = SlangViewport(a, warm=0)
    first = _frames(sv)
    r = sv.r
    assert sv.retile(b, warm=0) and sv.r is r
    got = _frames(sv)
    new = SlangViewport(b, warm=0)
    for k in ("g_tex_col", "g_tex_rm"):
        assert np.array_equal(sv.r.bufs[k].to_numpy(), new.r.bufs[k].to_numpy())
    assert np.abs(got - first).max() > 0.02  # the paint shows
    assert np.abs(got - _frames(new)).max() <= 1e-5
    assert sv.retile(a, warm=0)  # and back: undo
    assert np.abs(_frames(sv) - first).max() <= 1e-5


def test_ten_strokes_in_place_are_a_new_renderers_picture():
    """Gate L2 (docs/plans/painter-2.md): nothing adds up over many strokes."""
    from orrunrender.slang.viewport import SlangViewport

    sc, bs = _tiled(size=24)
    n = 6 * len(bs.levels[0])
    sv = SlangViewport(sc, warm=0)
    for k in range(10):
        sc, bs = _tiled(size=24, seed=k + 1, tiles=np.arange(k * n // 10, (k + 1) * n // 10), base=bs)
        assert sv.retile(sc, warm=0)
        _frames(sv, 1)
    assert sv.retile(sc, warm=0)  # its frames start again, as the new one's do
    assert np.abs(_frames(sv) - _frames(SlangViewport(sc, warm=0))).max() <= 1e-5


def test_retile_refuses_what_is_not_tiles():
    from orrunrender.slang.viewport import SlangViewport

    a, bs = _tiled(size=16)
    sv = SlangViewport(a, warm=0)
    moved = copy.copy(a)
    moved.fields = [copy.copy(f) for f in a.fields]
    moved.fields[0].matrix = np.asarray(a.fields[0].matrix) + 0.01
    lit = copy.copy(a)
    lit.environment = (0.1, 0.2, 0.3)
    bent, bb = _tiled(size=16)
    bb.levels[0].sdf = np.asarray(bb.levels[0].sdf).copy()
    bb.levels[0].sdf[0, 0] ^= 1
    fewer, fb = _tiled(size=16)
    del fb.channels["roughmetal"], fb.levels[0].tiles["roughmetal"]
    for sc in (moved, lit, bent, fewer):
        assert not sv.retile(sc)
    assert sv.retile(a)
