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
def live(view_dev):
    from orrunrender.bench.scenes import live_lights
    from orrunrender.slang import FilmRenderer, SlangRenderer

    sc = live_lights(32)
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        film = f.render(256, seed=5)
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        film2 = f.render(256, seed=9)
    with SlangRenderer(sc, "vulkan", device=view_dev) as r:
        still = r.render(256, seed=3)
    return sc, film, film2, still


def test_still_render_matches_film_mode(live):
    """Field and mesh hits, the emissive strip, a point and a rectangle lamp and the sun: same light as film mode,
    differences within film mode's own noise between two seeds."""
    _, film, film2, still = live
    assert abs(still.mean() - film.mean()) / film.mean() < 0.01
    floor = _err(film2, film)
    assert _err(still, film) < 1.15 * floor, (_err(still, film), floor)


def test_lamps_scene_matches_film_mode(view_dev):
    """Blender's four lamp kinds over Principled balls (light tree past 64 emitting triangles)."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer, SlangRenderer

    sc = S.lamps(32, 24, 4)
    with SlangRenderer(sc, "vulkan", device=view_dev) as r:
        s = r.render(64, seed=3)
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        a, b = f.render(64, seed=5), None
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        b = f.render(64, seed=9)
    assert abs(s.mean() - a.mean()) / a.mean() < 0.015
    assert _err(s, a) < 1.15 * _err(b, a), (_err(s, a), _err(b, a))


def _moving(sc, restir: bool, ref, view_dev):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    with SlangRenderer(sc, "vulkan", device=view_dev) as r:
        rf = RealtimeFrame(r, restir=restir)
        rf.frame()
        first = (_err(rf.noisy(), ref), _err(rf.linear(), ref))
        for _ in range(FRAMES - 1):
            rf.frame()
        out = (first, _err(rf.linear(), ref), float(rf.linear().mean()), rf.restir)
    return out


def test_moving_frame_holds_the_lamps_light_and_restir_cuts_noise(live, view_dev):
    sc, film, _, _ = live
    (n_rs, d_rs), last_rs, mean_rs, on = _moving(sc, True, film, view_dev)
    (n_pl, d_pl), last_pl, _, _ = _moving(sc, False, film, view_dev)
    assert on == 1
    # the cache + ReSTIR frame keeps the light (ReSTIR's 1/M reuse may shade a little low at shadow edges)
    assert abs(mean_rs - film.mean()) / film.mean() < 0.03, (mean_rs, film.mean())
    # one frame: ReSTIR's noise well under plain light-tree NEE's, before and after the denoiser
    assert n_rs < 0.6 * n_pl, (n_rs, n_pl)
    assert d_rs < 0.7 * d_pl, (d_rs, d_pl)
    assert last_rs <= last_pl, (last_rs, last_pl)


def test_skin_tiles_by_diffusion_match_the_random_walk(view_dev):
    """Biophysical skin per surface (FR6 skin tiles: dark skin over a fair-skin material) on a 7 mm-radius field ball
    under a white sky: the real-time core's Burley diffusion (diffusion.slang) against film mode's random walk, still
    and in the moving viewport frame. (Plain subsurface materials whose radius is a sizeable part of the object let
    light through, which diffusion can't: thin parts render darker live than in film mode.)"""
    from orrunrender import field_tiles as FT
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import PRESETS_V1 as PRESETS  # the real-time diffusion models the absorbing epidermis only
    from orrunrender.slang import FilmRenderer, SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=32, height=32),
              environment=(1.0, 1.0, 1.0), max_bounces=16)
    s.unit_scale = 0.01
    # KNOWN GAP (issue filed with this change): with the default "layered" skin the film walk scatters in the
    # epidermis (an epi_slab of rc/tc/rd/td) and diffusion.slang's epidermis() only absorbs, so the live view reads
    # redder-darker than film: (0.337, 0.156, 0.108) against (0.390, 0.245, 0.182) on this ball. This test holds
    # the two to each other under the model diffusion implements.
    s.skin_model = "absorbing"
    m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"])
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    p, n = FT.surface_samples(bs, 1)
    t = PRESETS["dark"]
    for name, v in (("skin_epi", (t.melanin, t.eumelanin, t.epidermis_mm)),
                    ("skin_derm", (t.blood, t.oxygenation, t.scatter))):
        FT.bake(bs, FT.TileChannel(name, "f16", 8, "skin", v), lambda q, _n, v=v: np.tile(v, (len(q), 1)), p, n)
    s.add_field("ball", bs, m)
    with FilmRenderer(s, "vulkan", device=view_dev) as f:
        film = f.render(64, seed=5)
    with SlangRenderer(s, "vulkan", device=view_dev) as r:
        still = r.render(64, seed=3)
        rf = RealtimeFrame(r)
        live = []
        for k in range(30):  # 392 ball pixels: one denoised frame swings a few percent, their mean doesn't
            rf.frame()
            if k >= 10:
                live.append(rf.linear())
        live = np.mean(live, 0)
    ball = film.mean(-1) < 0.99
    want = film[ball].mean(0)
    assert np.abs(still[ball].mean(0) / want - 1.0).max() < 0.04, (still[ball].mean(0), want)
    assert np.abs(live[ball].mean(0) / want - 1.0).max() < 0.05, (live[ball].mean(0), want)


def test_core_scene_cuts_only_what_the_core_cant_draw():
    """``core_scene``: a glowing field drawn unlit (meshes sharing its material stay lit), heroes plain, volumes
    out, with notes; the scene handed in is unchanged."""
    from dataclasses import replace

    from orrunrender.bench.scenes import live_lights
    from orrunrender.slang.renderer import core_scene

    sc = live_lights(16)
    glow = next(i for i, m in enumerate(sc.materials) if m.is_emissive)
    sc.fields = [replace(sc.fields[0], material=glow, priority=2)]
    sc.volumes = ["smoke"]
    core, notes = core_scene(sc)
    assert core.volumes == [] and sc.volumes == ["smoke"]
    assert core.fields[0].priority == 0 and sc.fields[0].priority == 2
    assert not core.materials[core.fields[0].material].is_emissive and core.materials[glow].is_emissive
    assert len(notes) == 3
    assert core_scene(live_lights(16))[1] == []  # nothing to cut


def test_viewport_takes_a_new_shot():
    """SlangViewport.set_scene: a fields-only view swaps to the whole shot (meshes, lamps) at its size and keeps
    drawing; the lamps' light shows up."""
    from orrunrender.bench.scenes import live_lights
    from orrunrender.slang.viewport import SlangViewport

    full = live_lights(32, sun=False)
    bare = live_lights(32, sun=False)
    bare.meshes, bare.lamps = [], []
    bare.environment = (0.3, 0.3, 0.3)
    v = SlangViewport(bare, warm=2, lod=False)
    try:
        for _ in range(3):
            v.frame()
        before = v.linear().copy()
        v.set_scene(full)
        assert (v.width, v.height) == (32, 32)
        for _ in range(6):
            v.frame()
        after = v.linear()
        assert np.isfinite(after).all()
        # another scene, not the old frames, with its lamps in it (the two pictures' means are only 0.019 apart)
        assert np.abs(after - before).mean() > 0.1 and after.max() > 1.0 > before.max()
    finally:
        v.close()


def test_thin_glass_panes_match_film_mode(view_dev):
    """A tank of thin glass panes (OpenPBR thin_walled, the app's fluid tank) around the object: light passes the
    panes straight, tinted, on path and shadow rays alike, as in film mode; no solid glass block."""
    from orrunrender.bench.scenes import box, live_lights
    from orrunrender.principled import Principled
    from orrunrender.slang import FilmRenderer, SlangRenderer

    sc = live_lights(32)
    pane = sc.add_material((0.85, 0.95, 0.9), name="tank",
                           bsdf=Principled(roughness=0.02, transmission_weight=1.0, thin_walled=True))
    sc.add_mesh("tank", *box((-0.6, -0.6, -0.49), (0.6, 0.6, 0.7)), pane)
    with SlangRenderer(sc, "vulkan", device=view_dev) as r:
        assert r.flags["g_thin"] == 1
        s = r.render(128, seed=3)
        from orrunrender.slang.realtime import RealtimeFrame

        rf = RealtimeFrame(r)
        live = []
        for i in range(FRAMES):  # the moving frame: light cache rays pass the panes too
            rf.frame()
            if i >= 10:
                live.append(rf.linear().mean())
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        a = f.render(128, seed=5)
    with FilmRenderer(sc, "vulkan", device=view_dev) as f:
        b = f.render(128, seed=9)
    assert abs(s.mean() - a.mean()) / a.mean() < 0.02, (s.mean(), a.mean())
    assert _err(s, a) < 1.2 * _err(b, a), (_err(s, a), _err(b, a))
    assert abs(float(np.mean(live)) - a.mean()) / a.mean() < 0.05, (float(np.mean(live)), a.mean())
