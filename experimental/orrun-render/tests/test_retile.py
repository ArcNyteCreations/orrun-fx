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


def _at(sc, r: int, seed: int, names=("colour", "roughmetal", "emission")):
    """``sc`` with other tiles, ``r`` texels a side, on the same bricks and facings."""
    from orrunrender.field_tiles import TileChannel

    out = copy.copy(sc)
    out.fields = [copy.copy(f) for f in sc.fields]
    bs = out.fields[0].bricks = copy.copy(sc.fields[0].bricks)
    bs.levels = [copy.copy(lv) for lv in bs.levels]
    lv = bs.levels[0]
    lv.__dict__.pop("_decoded", None)
    rng = np.random.default_rng(seed)
    n = int(lv.ntiles)
    enc = {"colour": ("raw", "srgb"), "roughmetal": ("raw", "linear"), "emission": ("f16", "physical")}
    bs.channels = {k: TileChannel(k, enc[k][0], r, enc[k][1], width=3) for k in names}
    from orrunrender.field_tiles import f16_encode

    lv.tiles = {k: rng.integers(20, 235, (n, r * r * 3)).astype(np.uint8) if k != "emission" else
                f16_encode(rng.uniform(0, 0.4, (n * (r // 4) ** 2, 4, 4, 3))) for k in names}
    return out


def test_a_quick_picture_and_back_are_new_renderers_pictures():
    """Coarser tiles shown in the renderer that is up, a second time, and then finer ones (docs/plans/painter-instant.md)."""
    from orrunrender.slang.viewport import SlangViewport

    sc, _ = _tiled(size=24)
    fine, quick, other, last = _at(sc, 16, 1), _at(sc, 8, 2), _at(sc, 8, 3), _at(sc, 16, 4)
    sv = SlangViewport(fine, warm=0, renderer_kw={"room": True})
    r = sv.r
    first = _frames(sv)
    assert np.abs(first - _frames(SlangViewport(fine, warm=0))).max() <= 1e-5  # the room changes nothing
    for s, ahead in ((quick, True), (other, False), (last, True), (quick, True), (fine, False), (last, False)):
        assert sv.retile(s, warm=0, plan=sv.plan_retile(s) if ahead else None) and sv.r is r
        assert np.abs(_frames(sv) - _frames(SlangViewport(s, warm=0))).max() <= 1e-5


def test_a_plan_made_for_an_earlier_picture_is_made_again():
    from orrunrender.slang.viewport import SlangViewport

    sc, _ = _tiled(size=16)
    a, b, c = _at(sc, 16, 1), _at(sc, 8, 2), _at(sc, 16, 3)
    sv = SlangViewport(a, warm=0, renderer_kw={"room": True})
    plan = sv.plan_retile(c)
    assert sv.retile(b, warm=0) and sv.retile(c, warm=0, plan=plan)
    assert np.abs(_frames(sv) - _frames(SlangViewport(c, warm=0))).max() <= 1e-5


def test_a_channel_this_core_does_not_draw_never_needs_a_new_renderer():
    from orrunrender.slang.viewport import SlangViewport

    sc, _ = _tiled(size=16)
    plain = ("colour", "roughmetal")
    sv = SlangViewport(_at(sc, 16, 1, plain), warm=0, renderer_kw={"room": True})
    for s in (_at(sc, 8, 2), _at(sc, 16, 2), _at(sc, 16, 5, plain)):
        assert sv.retile(s, warm=0)
        assert np.abs(_frames(sv) - _frames(SlangViewport(s, warm=0))).max() <= 1e-5


def test_float_channels_have_room_too():
    """A scene with skin draws glow and anisotropy from the tiles: they follow, and one the fine tiles lack waits for them."""
    from orrunrender.slang.viewport import SlangViewport

    sc, _ = _tiled(size=16)
    sc.materials = [type(m)(albedo=(0.5, 0.5, 0.5), bsdf=m.bsdf, subsurface=0.3) for m in sc.materials]
    fine, quick = _at(sc, 16, 1), _at(sc, 8, 2)
    sv = SlangViewport(fine, warm=0, renderer_kw={"room": True})
    assert sv.r._fr6 is not None
    for s in (quick, _at(sc, 16, 3), quick, fine):
        assert sv.retile(s, warm=0)
        assert np.abs(_frames(sv) - _frames(SlangViewport(s, warm=0))).max() <= 1e-5
    plain = SlangViewport(_at(sc, 16, 1, ("colour", "roughmetal")), warm=0, renderer_kw={"room": True})
    assert plain.retile(quick, warm=0) and not plain.retile(fine, warm=0)


def test_without_room_coarser_tiles_are_refused():
    from orrunrender.slang.viewport import SlangViewport

    sc, _ = _tiled(size=16)
    sv = SlangViewport(_at(sc, 16, 1), warm=0)
    assert not sv.retile(_at(sc, 8, 2), warm=0)


def test_the_film_preview_waits_for_the_fine_tiles():
    """Its last picture has the paint from before: it must not come back over a quick one."""
    from orrunrender.slang.viewport import FILM_AFTER, SlangViewport

    class Film:
        scenes, wanted, alive, busy = 0, 0, True, False

        def set_scene(self, _s):
            self.scenes += 1

        def stop(self):
            pass

        def want(self, _c):
            self.wanted += 1

        def latest(self, _c):
            return None

        def close(self):
            pass

    sc, _ = _tiled()
    film = Film()
    sv = SlangViewport(_at(sc, 16, 1), warm=0, renderer_kw={"room": True}, film_preview=film)
    n = film.scenes
    assert sv.retile(_at(sc, 8, 2), warm=0, film=False)
    sv._film_due = None
    _frames(sv, FILM_AFTER + 3)
    assert (film.scenes, film.wanted) == (n, 0)
    assert sv.retile(_at(sc, 16, 3), warm=0)
    sv._film_due = 0.0
    _frames(sv, FILM_AFTER + 3)
    assert film.scenes == n + 1 and film.wanted
