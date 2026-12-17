"""The real-time core (SlangRenderer: pt.slang, rt.slang, rt_update.slang, restir.slang) with mesh triangles,
emissive triangles and point/spot/area lamps, on Mesa lavapipe, against film mode (FilmRenderer, its own kernel and
sample streams): its still render converges to the same picture, the viewport's moving frame (light cache + ReSTIR
DI + denoiser) holds the same light, and ReSTIR leaves far less noise than plain light-tree sampling."""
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


def _err(a, ref) -> float:
    return float(np.abs(a - ref).mean() / ref.mean())


@pytest.fixture(scope="module")
def live():
    from orrunrender.bench.scenes import live_lights
    from orrunrender.slang import FilmRenderer, SlangRenderer

    sc = live_lights(32)
    with FilmRenderer(sc, "vulkan") as f:
        film = f.render(256, seed=5)
    with FilmRenderer(sc, "vulkan") as f:
        film2 = f.render(256, seed=9)
    with SlangRenderer(sc, "vulkan") as r:
        still = r.render(256, seed=3)
    return sc, film, film2, still


def test_still_render_matches_film_mode(live):
    """Field and mesh hits, the emissive strip, a point and a rectangle lamp and the sun: same light as film mode,
    differences within film mode's own noise between two seeds."""
    _, film, film2, still = live
    assert abs(still.mean() - film.mean()) / film.mean() < 0.01
    floor = _err(film2, film)
    assert _err(still, film) < 1.15 * floor, (_err(still, film), floor)


def test_lamps_scene_matches_film_mode():
    """Blender's four lamp kinds over Principled balls (light tree past 64 emitting triangles)."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer, SlangRenderer

    sc = S.lamps(32, 24, 4)
    with SlangRenderer(sc, "vulkan") as r:
        s = r.render(64, seed=3)
    with FilmRenderer(sc, "vulkan") as f:
        a, b = f.render(64, seed=5), None
    with FilmRenderer(sc, "vulkan") as f:
        b = f.render(64, seed=9)
    assert abs(s.mean() - a.mean()) / a.mean() < 0.015
    assert _err(s, a) < 1.15 * _err(b, a), (_err(s, a), _err(b, a))


def _moving(sc, restir: bool, ref):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    with SlangRenderer(sc, "vulkan") as r:
        rf = RealtimeFrame(r, restir=restir)
        rf.frame()
        first = (_err(rf.noisy(), ref), _err(rf.linear(), ref))
        for _ in range(FRAMES - 1):
            rf.frame()
        out = (first, _err(rf.linear(), ref), float(rf.linear().mean()), rf.restir)
    return out


def test_moving_frame_holds_the_lamps_light_and_restir_cuts_noise(live):
    sc, film, _, _ = live
    (n_rs, d_rs), last_rs, mean_rs, on = _moving(sc, True, film)
    (n_pl, d_pl), last_pl, _, _ = _moving(sc, False, film)
    assert on == 1
    # the cache + ReSTIR frame keeps the light (ReSTIR's 1/M reuse may shade a little low at shadow edges)
    assert abs(mean_rs - film.mean()) / film.mean() < 0.03, (mean_rs, film.mean())
    # one frame: ReSTIR's noise well under plain light-tree NEE's, before and after the denoiser
    assert n_rs < 0.6 * n_pl, (n_rs, n_pl)
    assert d_rs < 0.7 * d_pl, (d_rs, d_pl)
    assert last_rs <= last_pl, (last_rs, last_pl)
