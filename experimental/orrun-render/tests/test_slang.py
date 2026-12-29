"""Software fallback correctness: the Slang renderer on Mesa lavapipe (CPU Vulkan) against the retired Warp
renderer's frozen CPU pictures (tests/warp_ref.py), same seed. Runs on a hosted Linux job (no GPU). Lavapipe is the shipped software fallback, so the same
shaders must give the same pictures there."""
from __future__ import annotations

import os

import numpy as np
import pytest
from warp_ref import warp_ref, warp_img

spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001  (no Vulkan driver at all, not even lavapipe)
        return False


pytestmark = pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")


def _warp(scene, spp, kw):
    """What render.py's Renderer on the CPU gave (frozen: tests/warp_ref.py)."""
    def make():
        from orrunrender.render import Renderer

        return Renderer(scene, device="cpu", **kw).render(spp, seed=3)
    return make


def _pair(key, scene, spp=16, **kw):
    from orrunrender.slang import SlangRenderer

    w = warp_img(key, _warp(scene, spp, kw))
    with SlangRenderer(scene, "vulkan", still=True, **kw) as r:  # the full program gives the same bits (test_full_program.py)
        s = r.render(spp, seed=3)
    return w, s


def _fr1(mat):
    from orrunrender.bench.field import scene_for, u0_bricks

    return scene_for("hard", 48, mat, bricks=u0_bricks("hard"))


@pytest.mark.parametrize("mat", ["diffuse", "glossy"])
def test_fr1_matches_warp(mat):
    w, s = _pair(f"fr1_{mat}", _fr1(mat))
    assert w.shape == s.shape
    assert abs(float(w.mean()) - float(s.mean())) < 1e-4
    # same sample streams: all but a few tie-break pixels agree
    assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < 0.005


def test_tiles_match_warp():
    from orrunrender.bench import field_materials as FM
    from orrunrender.bench.field import u0_bricks

    sc = FM.shot_scene([("hard", FM.bake_all(u0_bricks("hard")), None)], 48, (1.3, -1.1, 0.9), (0, 0, 0))
    for filt in ("bilinear", "catmull-rom"):
        w, s = _pair(f"fr2_tiles_{filt}", sc, 8, field_filter=filt)
        assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < 0.005, filt


def test_render_picture_rebuilds_after_device_drop(monkeypatch):
    import orrunrender.slang as SR
    from orrunrender.slang import renderer

    monkeypatch.setattr(renderer, "_DEVICES", {})  # drops a device of its own, not the one other tests share (view_dev)
    sc = _fr1("diffuse")
    a = SR.render_picture(sc, spp=4, api="vulkan")
    SR.drop_device("vulkan")
    b = SR.render_picture(sc, spp=4, api="vulkan")
    SR.drop_device("vulkan")
    assert np.array_equal(a, b)


def _still_scenes():
    from orrunrender.bench.slang_scenes import groom_sun
    from orrunrender.skin import SkinParams

    skin = _fr1("diffuse")
    skin.materials[0].subsurface, skin.materials[0].skin = 1.0, SkinParams()
    return {"diffuse": (_fr1("diffuse"), ""), "glossy": (_fr1("glossy"), "PT_PRINCIPLED"), "skin": (skin, "PT_SSS"),
            "hair": (groom_sun(300, 48, 48), "PT_STRANDS"), "thin": (_plate_scene("thin"), "PT_PRINCIPLED PT_THIN")}


def test_a_still_keeps_the_code_its_scene_uses():
    import orrunrender.slang as SR

    for name, (scene, uses) in _still_scenes().items():
        on = {k for k, v in SR.SlangRenderer(scene, still=True).still_switches().items() if v}
        assert on == set(uses.split()), name


# -- FR8 strands (hair) ----------------------------------------------------------------------------------------
def _close(w, s, frac=0.01, mean=2e-4):
    assert w.shape == s.shape
    assert abs(float(w.mean()) - float(s.mean())) < mean * max(1.0, float(w.mean()))
    # same sample streams: all but a few tie-break pixels (fibre edges, float order) agree
    assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < frac


def test_hair_furnace_matches_warp():
    from orrunrender.bench.slang_scenes import white_tuft

    w, s = _pair("fr8_hair_furnace", white_tuft(32, 32), 8)
    _close(w, s)
    assert abs(float(s.mean()) - 1.0) < 0.02  # white fibres in a white furnace give the sky back


def test_groom_on_field_matches_warp():
    from orrunrender.bench.slang_scenes import groom_sun

    w, s = _pair("fr8_groom", groom_sun(300, 48, 48), 8)
    _close(w, s)


def test_vellus_macro_matches_warp():
    from orrunrender.bench.slang_scenes import vellus_macro

    w, s = _pair("fr8_vellus", vellus_macro(64, 48, vellus=800, cell=0.5e-3), 8)
    _close(w, s)


def test_strands_only_scene():
    from orrunrender.bench.slang_scenes import white_tuft
    from orrunrender.slang import SlangRenderer

    sc = white_tuft(16, 16)
    sc.strands[0].hair[:, 0] = 0.9  # dark fibres: the tuft shows against the sky
    img = SlangRenderer(sc, "vulkan", still=True).render(4, seed=1)
    assert np.isfinite(img).all() and float(img.min()) < 0.5



def test_renderer_frees_the_device_it_made():
    """SlangPy keeps a device alive until it is closed: a renderer that only dropped it leaked ~0.5 GB each (the
    lavapipe CI job ran out of memory; the 4090 bench slowed 100x as VRAM filled)."""
    import gc

    from orrunrender.bench.slang_scenes import white_tuft
    from orrunrender.slang import SlangRenderer, make_device

    sc = white_tuft(8, 8)
    gc.collect()
    before = len(spy.Device.get_created_devices())
    SlangRenderer(sc, "vulkan", still=True).render(1, seed=1)
    gc.collect()
    with SlangRenderer(sc, "vulkan", still=True) as r:
        r.render(1, seed=1)
    assert len(spy.Device.get_created_devices()) == before
    dev = make_device("vulkan")
    try:
        SlangRenderer(sc, "vulkan", device=dev).close()
        assert dev in spy.Device.get_created_devices()  # a device passed in stays open
    finally:
        dev.close()

# -- FR9 posed bodies through shell maps ----------------------------------------------------------------------
@pytest.mark.parametrize("glossy", [False, True])
def test_posed_finger_matches_warp(glossy):
    from orrunrender.bench.slang_scenes import posed_finger

    sc, _sh, _v = posed_finger(48, 48, cell=1e-3, glossy=glossy)
    w, s = _pair(f"fr9_finger_{'glossy' if glossy else 'diffuse'}", sc, 8)
    _close(w, s, frac=0.005)
    assert float((np.abs(w - np.asarray(sc.environment)).max(-1) > 1e-3).mean()) > 0.1  # the finger is in frame


def test_pose_shell_follows_warp():
    from orrunrender.bench import scenes as SC
    from orrunrender.bench.slang_scenes import posed_finger
    from orrunrender.slang import SlangRenderer

    sc, _sh, v = posed_finger(40, 40, angle=20.0, cell=1e-3)
    pose = SC.bend(v, 70.0, 0.01)

    def make():
        from orrunrender.render import Renderer

        wr = Renderer(sc, device="cpu")
        wr.pose_shell(0, pose)
        return wr.render(4, seed=3)

    sr = SlangRenderer(sc, "vulkan", still=True)
    a = sr.render(4, seed=3)
    w = warp_img("fr9_pose_shell", make)  # (capturing poses the shared shell map: after the rest-pose render)
    sr.pose_shell(0, pose)
    s = sr.render(4, seed=3)
    _close(w, s, frac=0.005)
    assert float(np.abs(s - a).max()) > 0.1  # the finger moved


def test_backend_prefers_hardware_then_lavapipe():
    from orrunrender.slang.backend import MESA_VENDOR, choose

    lava = ("llvmpipe (LLVM 20.1.2, 256 bits)", MESA_VENDOR, [1] * 16)
    gpu = ("NVIDIA GeForce RTX 4090", 0x10DE, [2] * 16)
    assert choose([lava, gpu]).kind == "vulkan" and choose([lava, gpu]).adapter.startswith("NVIDIA")
    assert choose([lava]).kind == "lavapipe"
    assert choose([lava, gpu], force="lavapipe").kind == "lavapipe"
    assert choose([]).kind == "none" and not choose([]).usable
    assert choose([gpu], force="none").kind == "none"


def test_add_lavapipe_driver_appends_icd(tmp_path):
    from orrunrender.slang.backend import add_lavapipe_driver

    icd = tmp_path / "lvp_icd.x86_64.json"
    icd.write_text("{}")
    env = {"ORRUNFX_LAVAPIPE_ICD": str(icd), "VK_ADD_DRIVER_FILES": "other.json"}
    assert add_lavapipe_driver(env) and env["VK_ADD_DRIVER_FILES"].split(os.pathsep) == ["other.json", str(icd)]
    assert add_lavapipe_driver(env) and env["VK_ADD_DRIVER_FILES"].count(str(icd)) == 1
    assert not add_lavapipe_driver({})


def test_shared_device_picks_lavapipe_here():
    from orrunrender.slang import pick_backend

    b = pick_backend()
    assert b.usable, b.reason


# -- film mode (FilmRenderer): render.py's film path, same seed, same sample streams -----------------------------------
def _film(key, scene, spp=4, tie=0.005, **kw):
    from orrunrender.slang import FilmRenderer

    w = warp_img(key, _warp(scene, spp, kw))
    s = FilmRenderer(scene, "vulkan", **kw).render(spp, seed=3)
    assert w.shape == s.shape
    assert abs(float(w.mean()) - float(s.mean())) < 2e-3 * max(float(w.mean()), 1e-3)
    # all but a few tie-break pixels agree
    assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < tie
    return w, s


# FR8 hair and FR9 posed bodies in film mode: the Warp renderer drew them in its film kernel (render.py HAIR, shells in
# trace), so the frozen FR8/FR9 pictures are film mode's oracle too
def _film_vs(key, scene, spp=8):
    from orrunrender.slang import FilmRenderer

    w = warp_img(key, _warp(scene, spp, {}))
    with FilmRenderer(scene, "vulkan") as r:
        s = r.render(spp, seed=3)
    return w, s


@pytest.mark.parametrize("case", ["furnace", "groom", "vellus"])
def test_film_hair_matches_warp(case):
    from orrunrender.bench import slang_scenes as SS

    key, sc = {"furnace": ("fr8_hair_furnace", lambda: SS.white_tuft(32, 32)),
               "groom": ("fr8_groom", lambda: SS.groom_sun(300, 48, 48)),
               "vellus": ("fr8_vellus", lambda: SS.vellus_macro(64, 48, vellus=800, cell=0.5e-3))}[case]
    w, s = _film_vs(key, sc())
    _close(w, s)


@pytest.mark.parametrize("glossy", [False, True])
def test_film_posed_finger_matches_warp(glossy):
    from orrunrender.bench.slang_scenes import posed_finger

    sc, _sh, _v = posed_finger(48, 48, cell=1e-3, glossy=glossy)
    w, s = _film_vs(f"fr9_finger_{'glossy' if glossy else 'diffuse'}", sc)
    _close(w, s, frac=0.005)


def test_film_pose_shell_follows_warp():
    from orrunrender.bench import scenes as SC
    from orrunrender.bench.slang_scenes import posed_finger
    from orrunrender.slang import FilmRenderer

    sc, _sh, v = posed_finger(40, 40, angle=20.0, cell=1e-3)
    pose = SC.bend(v, 70.0, 0.01)
    with FilmRenderer(sc, "vulkan") as r:
        a = r.render(4, seed=3)
        w = warp_img("fr9_pose_shell", None)  # frozen by test_pose_shell_follows_warp
        r.pose_shell(0, pose)
        s = r.render(4, seed=3)
    _close(w, s, frac=0.005)
    assert float(np.abs(s - a).max()) > 0.1  # the finger moved


# (A test here compiles its programs one after another on one core, minutes each on lavapipe: a new program is better a
# test of its own, which pytest-xdist runs beside the others.)
def test_film_hair_with_lamps_passes_and_spectral():
    """The FR7 finger macro's parts together: vellus on a skin field under an area key (a mesh lamp: light tree + MIS
    over the Huang lobes), light passes adding up, the hair a glossy closure; spectral (hero wavelengths, melanin
    power laws) agrees with RGB within noise."""
    from orrunrender.bench import scenes as SC
    from orrunrender.slang import FilmRenderer

    sc = SC.finger_macro(width=48, height=32, vellus=400, cell=0.5e-3)
    bare = SC.finger_macro(width=48, height=32, vellus=0, cell=0.5e-3)
    with FilmRenderer(sc, "vulkan", passes=True) as r:
        r.render(16, seed=3)
        img = r.image()
        lp = r.light_passes()
    with FilmRenderer(bare, "vulkan") as r:
        r.render(16, seed=3)
        no_hair = r.image()
    assert np.isfinite(img).all()
    assert float(np.abs(img - no_hair).max(-1).mean()) > 1e-3  # the fibres show
    assert np.allclose(sum(lp.values()), img[..., :3], atol=1e-4)  # the light passes add up to the picture
    assert float(lp["gloss_direct"].sum()) > 0.0  # the skin here is diffuse: gloss is the hair's (a glossy closure)
    with FilmRenderer(sc, "vulkan", spectral=True) as r:
        r.render(64, seed=3)
        spec = r.image()
    assert np.isfinite(spec).all()
    assert abs(float(spec.mean()) - float(img.mean())) < 0.1 * float(img.mean())


def test_film_denoiser_guides_see_the_fibres():
    """The finger macro's guides: the render layers' and the film kernel's own."""
    from orrunrender.bench import scenes as SC
    from orrunrender.slang import FilmRenderer
    from orrunrender.slang.aov import render_layers

    sc = SC.finger_macro(width=48, height=32, vellus=400, cell=0.5e-3)
    bare = SC.finger_macro(width=48, height=32, vellus=0, cell=0.5e-3)
    lay = render_layers(sc, 1, seed=3)
    lay0 = render_layers(bare, 1, seed=3)
    on_hair = np.abs(lay["Normal"] - lay0["Normal"]).max(-1) > 0.1
    assert on_hair.any()  # the guides see the fibres
    assert float(np.asarray(lay["AO"])[on_hair].mean()) > 0.1  # and AO rays leave them (not black)
    assert float(np.asarray(lay["GlossCol"])[on_hair].mean()) > 0.0  # their colour is a glossy closure's
    with FilmRenderer(sc, "vulkan", guides=True) as r:  # the film kernel's own guides (the preview's) too
        r.render(4, seed=3)
        _alb, nrm = r.guides()
    assert float(np.abs(nrm[on_hair]).sum(-1).mean()) > 0.5


def test_film_meshes_and_emissive_light():
    from orrunrender.bench import scenes as S

    _film("film_cornell", S.cornell(32, 32, 4))


SPOT_TIE = 0.035  # share of pixels that may differ from Warp in the lamps scene


def test_film_lamps_and_principled():
    """Point, spot, rectangle, ellipse and sun over Principled balls; past 64 emitting triangles NEE walks the light
    tree, where acos/asin rounding can send a few paths to another light (unbiased): hence the looser tie share. The
    spot's soft edge follows Cycles since #587 (the angle of the ray, not from the lamp's centre), which Warp's picture
    does not have: 2.9 % of the pixels differ, 1.1 % with Warp's rule put back (2026-12-23, issue 624)."""
    from orrunrender.bench import scenes as S

    _film("film_lamps", S.lamps(48, 32, 4), tie=SPOT_TIE)


def _sky(res=24):
    from orrunrender.scene import Camera, Scene

    return Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=res, height=res),
                 environment=(1.0, 1.0, 1.0), max_bounces=16)


def test_film_field_subsurface():
    from orrunrender.bench import scenes as S

    s = _sky()
    m = s.add_material(albedo=(0.8, 0.45, 0.2), subsurface=1.0, subsurface_radius=(0.3, 0.12, 0.06))
    s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 24), m)
    _film("film_field_sss", s)


def _skin_tiles_scene():
    """A fair-skin material under dark-skin tiles (FR6 per-surface skin, f16 tiles)."""
    from orrunrender import field_tiles as FT
    from orrunrender.bench import scenes as S
    from orrunrender.skin import PRESETS_V1 as PRESETS  # the frozen references use the absorbing skin

    s = _sky()
    s.unit_scale = 0.01
    s.skin_model = "absorbing"
    m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"])
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    p, n = FT.surface_samples(bs, 1)
    t = PRESETS["dark"]
    for name, v in (("skin_epi", (t.melanin, t.eumelanin, t.epidermis_mm)),
                    ("skin_derm", (t.blood, t.oxygenation, t.scatter))):
        FT.bake(bs, FT.TileChannel(name, "f16", 8, "skin", v), lambda q, _n, v=v: np.tile(v, (len(q), 1)), p, n)
    s.add_field("ball", bs, m)
    return s


def test_film_skin_tiles():
    _film("film_skin_tiles", _skin_tiles_scene())


def test_film_walk_guard_keeps_the_picture(monkeypatch):
    """Windows' subsurface walk guard (Russian roulette from step 32, cap 96; FilmRenderer.walk_guard): single walks
    no longer run long enough to trip the GPU timeout, and the picture keeps its mean (roulette is unbiased; the cap
    cuts ~1e-3 of the long walks). A deep, long-walking subsurface ball: the guard engages (pixels change)."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    from orrunrender.skin import PRESETS_V1 as PRESETS

    s = _sky(32)  # the skin ball of _skin_tiles_scene: walks of 64+ steps in ~5% of pixels
    s.unit_scale = 0.01
    s.skin_model = "absorbing"
    s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 16), s.add_material(albedo=(0.8, 0.6, 0.5),
                                                                                  skin=PRESETS["fair"]))
    monkeypatch.setattr(FilmRenderer, "walk_guard", False)  # the program is linked when the renderer is made
    off = FilmRenderer(s, "vulkan")
    monkeypatch.setattr(FilmRenderer, "walk_guard", True)
    on = FilmRenderer(s, "vulkan", device=off.dev)
    a, b = off.render(64, seed=5), on.render(64, seed=5)
    ball = (slice(10, 22), slice(10, 22))
    assert np.abs(a - b).max() > 1e-3  # the guard changed some walks
    assert np.allclose(a[ball].mean((0, 1)), b[ball].mean((0, 1)), rtol=0.02)
    print("walk guard ball means", a[ball].mean((0, 1)), b[ball].mean((0, 1)))


def test_film_recipe_relief():
    """Hit-time detail relief (ridges, pores, relief, tension; C2 creases and relief-coupled skin colour) on a 4 mm
    ball seen up close."""
    from orrunrender import field_tiles as FT
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene

    bs = S.field_sphere((0, 0, 0), 4.0, 0.25)
    p, n = FT.surface_samples(bs, 1)
    tip = np.array([0.0, -4.0, 1.0])
    FT.bake(bs, FT.TileChannel("ridge_phase", "r32f", 8, "recipe", (0.0,)),
            lambda q, _n: (np.linalg.norm(q - tip, axis=1) / 0.45)[:, None], p, n, fit_for="bilinear")
    for name, val in (("ridge_depth", [0.08]), ("pores", [400, 0.12]), ("relief", [0.04, 0.5]),
                      ("tension_dir", [0.6, 0.0])):
        FT.bake(bs, FT.TileChannel(name, "raw", 8, "recipe", tuple(val), width=len(val)),
                lambda q, _n, v=val: np.tile(v, (len(q), 1)), p, n)
    s = Scene(camera=Camera(position=(0, -12, 1.0), target=(0, 0, 0.5), fov_deg=12, width=32, height=32),
              environment=(0.8, 0.8, 0.8), max_bounces=3)
    s.unit_scale = 1e-3
    s.add_field("ball", bs, s.add_material(albedo=(0.7, 0.5, 0.4)))
    _film("film_relief", s)
    # C2: a crease across the lit face, and skin whose colour follows the relief (recipe.colour_coupling)
    x = np.linspace(-2.5, 2.5, 9)
    z = 0.4 + 0.3 * x
    bs.recipe_creases = {"points": np.stack([x, -np.sqrt(16.0 - x * x - z * z), z], 1), "start": [0],
                         "depth_mm": np.full(9, 0.06), "width_mm": np.linspace(0.2, 0.4, 9)}
    from orrunrender.skin import PRESETS_V1 as PRESETS  # the frozen references use the absorbing skin

    s.materials[-1].skin = PRESETS["fair"]
    s.skin_model = "absorbing"
    from orrunrender.slang import FilmRenderer

    FilmRenderer.walk_relief = "exact"  # the Warp reference marches all of the relief in the subsurface walk
    try:
        _w, exact = _film("film_relief_crease_skin", s)
    finally:
        FilmRenderer.walk_relief = "fast"
    fast = FilmRenderer(s, "vulkan").render(4, seed=3)  # the default: ridges and creases only there, coarser
    # paths part ways once a walk step lands elsewhere, so at 4 spp only the mean is close (4090, grown fingertip at
    # 256 spp: furrow contrast within 0.1%, picture MAE 7e-4)
    assert abs(float(fast.mean()) - float(exact.mean())) < 0.03 * float(exact.mean())


def _film_glowing_gas(key, scene, **kw):
    """The frozen pictures find glowing gas by its rays alone, so that is what is held against them sample by sample.
    Light samples for the gas (FilmRenderer.gas_light, the default) draw other random numbers: same brightness."""
    from orrunrender.slang import FilmRenderer

    was, means = FilmRenderer.gas_light, {}
    try:
        for light in (False, True):
            FilmRenderer.gas_light = light
            if not light:
                _film(key, scene, **kw)
            r = FilmRenderer(scene, "vulkan", **kw)
            means[light] = r.render(1024, seed=5).mean((0, 1))
            assert r.vol_light == light
    finally:
        FilmRenderer.gas_light = was
    assert means[True] == pytest.approx(means[False], rel=1e-3)


def test_film_volume():
    from orrunrender.scene import Camera, Scene
    from orrunrender.volume import Grid, Volume

    tiles = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    g = Grid(tiles, np.full((8, 8, 8, 8), 0.5, np.float32), 0.0625, (-0.5 + 0.03125,) * 3)
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=30, width=24, height=24))
    s.materials[0].albedo = (0, 0, 0)
    s.environment = (0.2, 0.2, 0.2)
    s.add_volume(Volume(g, color=(0.8, 0.7, 0.6), blackbody=0.5, temperature=1200.0))
    _film_glowing_gas("film_volume", s)


@pytest.mark.parametrize(("kelvin", "spectral", "volumes"), [(1480.0, False, 1), (1850.0, False, 1), (1480.0, True, 1),
                                                             (1850.0, True, 1), (1850.0, False, 2)])
def test_film_soot_glows_by_plancks_law(kelvin, spectral, volumes):
    """A fire that burned with oxygen (Volume.soot): a slab of soot shines its opacity times a black body's visible
    light, what the viewport's march draws (tests/app/test_vk_gas_volume.py has the same numbers)."""
    from orrunrender import spectral as sp
    from orrunrender import volume as V
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer

    tiles = np.array([(x, y, z) for x in range(4) for y in range(4) for z in range(4)])
    grid = lambda v: V.Grid(tiles, np.full((64, 8, 8, 8), v, np.float32), 0.02, (0.01,) * 3)  # noqa: E731
    s = Scene(camera=Camera(position=(0.32, -1.0, 0.32), target=(0.32, 0, 0.32), fov_deg=4, width=16, height=16))
    s.environment = (0.0, 0.0, 0.0)
    s.add_volume(V.pyro_volume({"density": grid(0.0), "temperature": grid(kelvin - 293.15), "flame": grid(0.1)}, 293.15,
                               fire="soot"))
    if volumes == 2:  # the walk through several volumes (vol_run_many): a wisp of smoke out of sight
        s.add_volume(V.pyro_volume({"density": V.Grid(tiles[:1], np.ones((1, 8, 8, 8), np.float32), 0.02, (5.0, 0.0, 0.0))}, 293.15))
    with FilmRenderer(s, "vulkan", spectral=spectral) as r:
        rgb = np.asarray(r.render(256, seed=3))[..., :3].reshape(-1, 3).mean(0)
    want = V.FIRE_EXPOSURE * sp.blackbody_norm(1800.0) / sp.blackbody_norm(kelvin) * (1 - np.exp(-V.SOOT_K * 0.1 * 0.63))
    assert float(rgb @ (0.2126, 0.7152, 0.0722)) == pytest.approx(want, rel=0.05)


def test_film_hero_instances():
    """A finer hero ball over a body ball's top cap, blended across its cover box's band (bricks version 2)."""
    from orrunrender import field_store as FS
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene

    asm = FS.Store("asm", None, {}, refs=[FS.Store("body", S.field_sphere((0, 0, 0), 1.0, 0.05), {}),
                                          FS.Store("hand", S.field_sphere((0, 0, 0), 1.06, 0.02), {})],
                   inst_ref=np.array([0, 1]), inst_xf=np.tile(np.eye(4)[:3], (2, 1, 1)), inst_priority=np.array([0, 1]),
                   inst_cover=np.array([[0.0] * 6, [-0.6, 0.5, -0.6, 0.6, 1.3, 0.6]]), inst_band=np.array([0.0, 0.15]))
    s = Scene(camera=Camera(position=(0, 4, 0.2), target=(0, 0, 0.2), fov_deg=35, width=32, height=32))
    s.environment = (1.0, 1.0, 1.0)
    asm.add_to(s)
    w, _ = _film("film_heroes", s)
    assert (w.max(-1) < 0.95).mean() > 0.2  # the ball is in view


def test_film_shadow_rays_see_hero_bands():
    """A shadow ray is blocked wherever a nearest-hit ray finds a surface, inside a hero's blend band too (the band
    march used to leave the shadow query unblocked there: light leaked through a hero's band)."""
    from orrunrender import field_store as FS
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang.probe import Probe

    asm = FS.Store("asm", None, {}, refs=[FS.Store("body", S.field_sphere((0, 0, 0), 1.0, 0.05), {}),
                                          FS.Store("hand", S.field_sphere((0, 0, 0), 1.06, 0.02), {})],
                   inst_ref=np.array([0, 1]), inst_xf=np.tile(np.eye(4)[:3], (2, 1, 1)), inst_priority=np.array([0, 1]),
                   inst_cover=np.array([[0.0] * 6, [-0.6, 0.5, -0.6, 0.6, 1.3, 0.6]]), inst_band=np.array([0.0, 0.15]))
    s = Scene(camera=Camera(width=1, height=1))
    asm.add_to(s)
    rng = np.random.default_rng(5)
    # rays from outside aimed at the hero's cover box, its band faces included
    tgt = rng.uniform([-0.6, -0.6, 0.5], [0.6, 0.6, 1.3], (4000, 3))
    d = rng.normal(size=(4000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = tgt - 3.0 * d
    pr = Probe(s)
    t, _inst, _n = pr.trace(o, d, 1e-4, 10.0)
    hit = np.isfinite(t)
    assert hit.sum() > 1000
    blocked = pr.blocked(o, d, 1e-4, 10.0)
    assert blocked[hit].all(), f"{int((~blocked[hit]).sum())} shadow rays pass a surface the nearest-hit ray found"
    assert not blocked[~hit].any()


def test_film_render_layers_match_warp():
    """Blender's passes (orrunrender.aov.render_layers) from the Slang film path: data passes and Cryptomatte exact,
    light passes within the light-tree tie share, and they still add up to Combined."""
    import json

    from orrunrender.bench import scenes as S

    from orrunrender.slang.aov import render_layers

    sc = S.lamps(48, 32, 3)

    def make():
        from orrunrender.aov import render_layers as warp_layers

        a = warp_layers(sc, 4, seed=3, device="cpu")
        out = {f"p_{k}": v[0] for k, v in a.passes.items()}
        for k, (ranks, manifest) in a.crypto.items():
            out[f"c_{k}"] = ranks
            out[f"m_{k}"] = np.array(json.dumps(manifest, sort_keys=True))
        return out
    a = warp_ref("film_render_layers", make)
    b = render_layers(sc, 4, seed=3)
    assert {k[2:] for k in a if k.startswith("p_")} == set(b.passes.keys())
    for k in ("Depth", "Normal", "Position", "AO", "DiffCol", "GlossCol", "TransCol", "Vector"):
        assert np.allclose(a[f"p_{k}"], b[k], atol=1e-4), k
    for k in (k[2:] for k in a if k.startswith("c_")):
        assert np.array_equal(a[f"c_{k}"], b.crypto[k][0]), k
        assert json.loads(str(a[f"m_{k}"])) == b.crypto[k][1], k
    for k in ("Combined", "DiffDir", "DiffInd", "GlossDir", "GlossInd"):
        assert float((np.abs(a[f"p_{k}"] - b[k]).max(-1) > 1e-3).mean()) < SPOT_TIE, k
    lp = b
    total = sum(lp[f"{c}Col"] * (lp[f"{c}Dir"] + lp[f"{c}Ind"]) for c in ("Diff", "Gloss", "Trans"))
    total = total + lp["VolumeDir"] + lp["VolumeInd"] + lp["Emit"] + lp["Env"]
    assert np.allclose(total, lp["Combined"][..., :3], atol=1e-4)


@pytest.mark.parametrize("case", ["materials", "skin_tiles", "volume"])
def test_film_spectral(case):
    """Hero-wavelength spectral film (the skin reference): uplifted materials, D65/blackbody emitters, skin tiles
    with per-wavelength skin coefficients, and a blackbody volume, all on the same streams as render_spectral_kernel."""
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene
    from orrunrender.volume import Grid, Volume

    if case == "materials":
        _film("film_spectral_materials", S.materials(48, 32, 4), spectral=True)
        return
    if case == "skin_tiles":
        _film("film_spectral_skin_tiles", _skin_tiles_scene(), spectral=True)
        return
    tiles = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    g = Grid(tiles, np.full((8, 8, 8, 8), 0.5, np.float32), 0.0625, (-0.5 + 0.03125,) * 3)
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=30, width=24, height=24))
    s.materials[0].albedo = (0, 0, 0)
    s.environment = (0.2, 0.2, 0.2)
    s.add_volume(Volume(g, color=(0.8, 0.7, 0.6), blackbody=0.5, temperature=1200.0))
    _film_glowing_gas("film_spectral_volume", s, spectral=True)


def _plate_scene(plate: str):
    """A white floor under a sun, seen from above, with a 2 cm clear plate 0.3 m over it (none, solid, thin-walled)."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene

    s = Scene(camera=Camera(position=(0, -1.5, 3.0), target=(0, 0, 0), fov_deg=20, width=32, height=32),
              environment=(0.0, 0.0, 0.0), max_bounces=8)
    s.add_lamp("sun", power=3.0)
    floor = s.add_material(albedo=(0.8, 0.8, 0.8))
    s.add_mesh("floor", np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], float),
               np.array([[0, 1, 2], [0, 2, 3]]), floor)
    if plate != "none":
        glass = s.add_material(albedo=(1.0, 1.0, 1.0), bsdf=Principled(
            transmission_weight=1.0, roughness=0.05, ior=1.55, thin_walled=plate == "thin"))
        c = np.array([[x, y, z] for z in (0.3, 0.32) for y in (-0.6, 0.6) for x in (-0.6, 0.6)], float)
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        s.add_mesh("plate", c, np.array([t for a, b, cc, d in q for t in ((a, b, cc), (a, cc, d))]), glass)
    return s


def test_film_thin_walled_plate_lets_the_sun_through():
    """OpenPBR thin_walled: a clear plate over a floor casts a solid dielectric's dark shadow (its light only comes as
    caustics, which a sun's NEE can't find) unless it is thin-walled; then the floor under it gets nearly all the sun
    (two Fresnel losses on the camera ray, two on the shadow ray: about 0.83)."""
    from orrunrender.slang import FilmRenderer

    mid = (slice(12, 20), slice(12, 20))
    img = {k: FilmRenderer(_plate_scene(k), "vulkan").render(16, seed=3)[mid].mean() for k in ("none", "solid", "thin")}
    assert img["solid"] < 0.3 * img["none"]
    assert 0.7 * img["none"] < img["thin"] < 1.0 * img["none"]


def test_a_clear_film_shows_a_lamp_without_speckle():
    """A cornea over an eye: every camera ray that meets the film sees the lamp in it, weighed by the reflection, not
    the few that happen to be picked for reflecting. So two renders agree and the highlight has its full strength."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Lamp, Scene
    from orrunrender.slang import FilmRenderer

    s = Scene(Camera((0, 0, 1), (0, 0, 0), up=(0, 1, 0), fov_deg=8, width=16, height=16))
    s.environment, s.max_bounces = (0.0, 0.0, 0.0), 0
    q = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    t = np.array([[0, 1, 2], [0, 2, 3]])
    s.add_mesh("under", q - [0, 0, 0.1], t, s.add_material(albedo=(0.0, 0.0, 0.0)))
    film = Principled(roughness=0.0, ior=1.376, transmission_weight=1.0, thin_walled=True)
    s.add_mesh("film", q, t, s.add_material(albedo=(1.0, 1.0, 1.0), bsdf=film))
    s.lamps.append(Lamp("area", power=10.0, position=(0, 0, 2), size=(2.0, 2.0)))
    r = FilmRenderer(s, "vulkan")
    a, b = (np.asarray(r.render(16, seed=k), float)[..., 1] for k in (1, 2))
    radiance = 10.0 / (np.pi * 4.0)
    f = ((1.376 - 1) / (1.376 + 1)) ** 2
    assert abs((a + b).mean() / 2 / (radiance * f) - 1) < 0.08
    assert np.abs(a - b).mean() < 0.4 * a.mean()  # (picked by chance alone it is over 1)


def test_film_sliced_dispatches_match_one_submission():
    """Windows (TDR) path: one sample over slices of the frame, each its own submission, or several samples a
    dispatch once frames are quick; the picture is the same as the one-submission render, pixel for pixel."""
    from orrunrender.slang import FilmRenderer

    ref = FilmRenderer(_plate_scene("thin"), "vulkan")
    ref.slice_s = 0.0
    want = ref.render(6, seed=3)
    small = FilmRenderer(_plate_scene("thin"), "vulkan", device=ref.dev)
    small.slice_s, small._slice, small.slice_depth = 1.0e-9, (100, 1), 3  # 64-pixel slices, 3 queued
    assert np.allclose(small.render(6, seed=3), want, rtol=1e-4, atol=1e-6)  # sums in another order
    assert small._slice == (64, 1)
    big = FilmRenderer(_plate_scene("thin"), "vulkan", device=ref.dev)
    big.slice_s = 60.0  # whole frames, then up to chunk samples a dispatch
    assert np.allclose(big.render(6, seed=3, chunk=4), want, rtol=1e-4, atol=1e-6)
    assert big._slice == (32 * 32, 4)


def test_film_two_renderers_one_process_with_sliced_guide_pass():
    """The grown-body runs lost the GPU making a second view in one process (docs/plans/film-second-render-tdr.md):
    the denoiser's guide pass was one long submission (Windows timeout). Now it is sliced like the beauty (same
    guides as one submission), and a second renderer made after the first's close() renders the same picture."""
    from orrunrender import oidn
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer
    from orrunrender.slang.aov import denoise_features

    scene = S.cornell(32, 32, 4)
    r1 = FilmRenderer(scene, "vulkan")  # its own device, closed below
    r1.slice_s = 0.0
    want = r1.render(4, seed=2)
    ref_a, ref_n = denoise_features(r1, 6)  # one submission (chunk 16)
    r1.slice_s, r1.slice_min, r1.slice_depth = 1.0e-9, 64, 2  # 64-pixel slices: 16 a sample, 2 queued
    alb, nrm = denoise_features(r1, 6)
    assert np.allclose(alb, ref_a, rtol=1e-4, atol=1e-6) and np.allclose(nrm, ref_n, rtol=1e-4, atol=1e-6)
    assert 0.0 < r1.slice_max_s and r1._learnt["aov"] == (64, 1)
    r1.close()
    r2 = FilmRenderer(scene, "vulkan")
    try:
        r2.slice_s, r2.slice_min = 1.0e-9, 64
        assert np.allclose(r2.render(4, seed=2), want, rtol=1e-4, atol=1e-6)
        if oidn.available():
            den = r2.denoised("srgb", guide_spp=4)
            assert den.shape == want.shape and np.isfinite(den).all() and den.mean() > 0.2 * want.mean()
    finally:
        r2.close()


def test_film_guides_from_its_own_samples_match_the_first_hit_pass():
    """guides=True: the film samples' own first hits make the denoiser's guides (the preview needs no first-hit
    program); they match aov.denoise_features' (other sample positions, so only to noise) and clear with the frame."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer
    from orrunrender.slang.aov import denoise_features

    r = FilmRenderer(S.cornell(48, 48, 4), "vulkan", guides=True)
    try:
        r.render(32, seed=1, _image=False)
        alb, nrm = r.guides()
        ref_a, ref_n = denoise_features(r, 32)
        assert alb.shape == nrm.shape == (48, 48, 3)
        assert np.abs(alb - ref_a).mean() < 0.02 and abs(float(alb.mean() - ref_a.mean())) < 0.01
        assert np.abs(nrm - ref_n).mean() < 0.03
        r.reset()
        r.render(1, seed=2, _image=False)
        assert np.isclose(np.asarray(r.guides()[0]).mean(), alb.mean(), rtol=0.1)  # a fresh mean, not a sum
    finally:
        r.close()


def test_film_guides_look_through_clear_glass_and_into_mirrors():
    """The denoiser is told what is seen through glass and in a mirror, not that a pane is in the way: a red wall behind a
    clear plate and a green one in a mirror are red and green in the guides, with those walls' normals. Frosted glass
    shows no picture, so there the guide is the glass."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer

    def guides(rough, metal, thin=False):
        s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=20, width=16, height=16),
                  environment=(0.5, 0.5, 0.5), max_bounces=8)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        s.add_mesh("red", np.array([[-3, 2, -3], [3, 2, -3], [3, 2, 3], [-3, 2, 3]], float), f, s.add_material(albedo=(0.8, 0.1, 0.1)))
        s.add_mesh("green", np.array([[-9, -9, -9], [9, -9, -9], [9, -9, 9], [-9, -9, 9]], float), f, s.add_material(albedo=(0.1, 0.8, 0.1)))
        pane = s.add_material(albedo=(1.0, 1.0, 1.0), bsdf=Principled(metallic=1.0, roughness=rough) if metal else
                              Principled(transmission_weight=1.0, roughness=rough, ior=1.5, thin_walled=thin))
        c = np.array([[x, y, z] for z in (-1, 1) for y in (-0.1, 0) for x in (-1, 1)], float)
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        s.add_mesh("pane", c, np.array([t for a, b, cc, d in q for t in ((a, b, cc), (a, cc, d))]), pane)
        with FilmRenderer(s, "vulkan", guides=True) as r:
            r.render(64, seed=3, _image=False)
            alb, nrm = r.guides()
        return alb[4:12, 4:12].mean((0, 1)), nrm[4:12, 4:12].mean((0, 1))

    red, facing = guides(0.0, False)
    assert red[0] > 0.6 and red[1] < 0.25  # (a few percent is the green wall, mirrored in the pane)
    assert facing[1] < -0.8
    window, facing = guides(0.0, False, thin=True)
    assert window[0] > 0.6 and window[1] < 0.25 and facing[1] < -0.8, (window, facing)
    green, away = guides(0.0, True)
    assert np.allclose(green, (0.1, 0.8, 0.1), atol=0.05)
    assert away[1] > 0.95  # the mirrored wall faces the other way from the mirror
    frosted, _ = guides(0.5, False)
    assert frosted.min() > 0.8


def test_oidn_cleans_noisy_guides_first():
    """``prefilter="accurate"``: noise in the guides stays out of the picture, where trusting them prints it."""
    from orrunrender import oidn

    if not oidn.available():
        if os.environ.get("ORRUNFX_REQUIRE_OIDN"):
            pytest.fail(f"CI must install the oidn component: {oidn.why_not()}")
        pytest.skip(oidn.why_not() or "no Open Image Denoise")
    rng = np.random.default_rng(1)
    want = np.full((96, 96, 3), 0.2)
    want[:, 48:] = 0.6
    noisy = [np.clip(want + rng.normal(0.0, 0.15, want.shape), 0.0, 1.0).astype(np.float32) for _ in range(2)]
    nrm = np.zeros((96, 96, 3), np.float32)
    err = {k: np.abs(oidn.denoise(noisy[0], noisy[1], nrm, prefilter=k) - want).mean() for k in ("accurate", "none")}
    assert err["accurate"] < 0.5 * err["none"], err
    with pytest.raises(ValueError, match="prefilter"):
        oidn.denoise(noisy[0], prefilter="some")


def test_film_denoised_with_oidn_is_nearer_the_converged_picture():
    """Film mode's denoiser (Open Image Denoise, the ``oidn`` component; CI installs it): 4 spp denoised is much
    nearer a 256 spp render than 4 spp raw, keeps the mean (no energy lost), and its guides are sane."""
    from orrunrender import oidn
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    if not oidn.available():
        if os.environ.get("ORRUNFX_REQUIRE_OIDN"):  # renderer-tests installs the component and sets this
            pytest.fail(f"CI must install the oidn component: {oidn.why_not()}")
        pytest.skip(oidn.why_not() or "no Open Image Denoise")
    ref = FilmRenderer(S.cornell(96, 96, 4), "vulkan")
    want = ref.render(256, seed=1).astype(np.float64)
    r = FilmRenderer(S.cornell(96, 96, 4), "vulkan", device=ref.dev)
    raw = r.render(4, seed=2).astype(np.float64)
    den = r.denoised().astype(np.float64)
    alb, nrm = r._guides
    assert alb.shape == nrm.shape == (96, 96, 3) and 0.0 <= alb.min() and alb.max() <= 1.0
    assert np.abs(np.linalg.norm(nrm, axis=-1)).max() <= 1.0 + 1e-4
    e_raw, e_den = np.abs(raw - want).mean(), np.abs(den - want).mean()
    assert e_den < 0.6 * e_raw, (e_raw, e_den)  # measured 0.48; the 256 spp reference's own noise is ~0.2 of raw
    assert abs(den.mean() - want.mean()) < 0.05 * want.mean()


def test_film_skin_with_principled_walks():
    """Skin with a Principled BSDF must take the skin walk, not the bsdf's subsurface share (0 by default): it renders
    like the same skin without a bsdf (plus a dim specular), not as a flat Lambert surface of the albedo."""
    from orrunrender.bench import scenes as S
    from orrunrender.principled import Principled
    from orrunrender.skin import PRESETS
    from orrunrender.slang import FilmRenderer

    def ball(skin, bsdf):
        s = _sky()
        s.unit_scale = 0.01
        s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 16),
                    s.add_material(albedo=(0.8, 0.6, 0.5), skin=skin, bsdf=bsdf))
        with FilmRenderer(s, "vulkan") as r:
            return r.render(16, seed=3)

    no_spec = Principled(roughness=0.5, specular_ior_level=0.0)
    skin, both, flat = ball(PRESETS["fair"], None), ball(PRESETS["fair"], no_spec), ball(None, no_spec)
    yy, xx = np.mgrid[:24, :24]
    on = (yy - 11.5) ** 2 + (xx - 11.5) ** 2 < 6.0**2  # the middle of the ball, away from the sky
    assert abs(float(both[on].mean()) - float(skin[on].mean())) < 0.03 * float(skin[on].mean())
    assert float(np.abs(both[on] - flat[on]).mean()) > 0.05 * float(flat[on].mean())


def test_film_absorbing_solid_follows_beer_lambert():
    """Principled.absorption: light crossing 1 m of a clear solid (index nearly 1: no bending, no Fresnel) of
    absorption (2, 0.5, 0) per metre keeps exp(-2), exp(-0.5), 1 of the white sky behind it (Beer-Lambert)."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer

    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=10, width=16, height=16),
              environment=(1.0, 1.0, 1.0), max_bounces=8)
    clear = s.add_material(albedo=(1.0, 1.0, 1.0), bsdf=Principled(
        transmission_weight=1.0, roughness=0.0, ior=1.0001, absorption=(2.0, 0.5, 0.0)))
    c = np.array([[x, y, z] for z in (-1, 1) for y in (-0.5, 0.5) for x in (-1, 1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    s.add_mesh("slab", c, np.array([t for a, b, cc, d in q for t in ((a, b, cc), (a, cc, d))]), clear)
    img = FilmRenderer(s, "vulkan").render(8, seed=1)[4:12, 4:12].reshape(-1, 3).mean(0)
    assert np.allclose(img, np.exp([-2.0, -0.5, 0.0]), rtol=0.03), img
    spec = FilmRenderer(s, "vulkan", spectral=True).render(64, seed=1)[4:12, 4:12].reshape(-1, 3).mean(0)
    assert spec[0] < 0.5 * spec[1] < 0.5 * spec[2], spec  # spectral too: red goes first, blue stays


def _film_variant(scene, spp=4, **attrs):
    from orrunrender.slang import FilmRenderer

    with type("Variant", (FilmRenderer,), attrs)(scene, "vulkan") as r:
        return r.render(spp, seed=3)


def test_film_ray_tracing_pipeline_and_walk_loop_keep_the_picture():
    """Film v2: the kernel through the ray-tracing pipeline (film_rt) and the subsurface walk's tight step loop
    change how the GPU runs it, not the numbers: same picture as the compute kernel stepping the walk one state at
    a time, on a subsurface skin ball."""
    from orrunrender.bench import scenes as S
    from orrunrender.skin import PRESETS

    s = _sky(16)
    s.unit_scale = 0.01
    s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 12),
                s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"]))
    rt = _film_variant(s, film_rt=1, walk_loop=True)
    old = _film_variant(s, film_rt=0, walk_loop=False)
    assert float(rt.mean()) > 0.05
    assert np.array_equal(rt, old)


def test_a_card_lying_in_the_skin_leaves_no_mark():
    """A brow card that dips into the skin is no wall for the light under it (it took the red away: blue-green marks)."""
    from orrunrender.bench import scenes as S
    from orrunrender.skin import PRESETS

    got = []
    for card in (False, True):
        s = _sky(16)
        s.unit_scale = 0.01
        s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 12), s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"]))
        if card:  # upright sheets through the ball, up to 0.15 mm under its surface
            a = np.linspace(-0.2, 0.2, 9)
            v = np.array([[x, y, z] for x in a for y, z in ((-0.62, -0.2), (0.62, -0.2), (0.62, 0.2), (-0.62, 0.2))])
            f = np.array([[4 * k + i for i in t] for k in range(len(a)) for t in ((0, 1, 2), (0, 2, 3))])
            s.add_mesh("card", v, f, s.add_material(albedo=(0.05, 0.03, 0.02)))
        got.append(_film_variant(s, spp=32))
    print("with / without", got[1].mean((0, 1)) / got[0].mean((0, 1)))
    assert np.allclose(got[1].mean((0, 1)), got[0].mean((0, 1)), rtol=0.01)


def test_film_clamping_limits_light_per_sample():
    """Render settings' clamping (Cycles' Light Paths > Clamping): an indirect limit lowers a lit Cornell box's
    bounce light, a direct limit its first-hit light too, and limits above every sample change nothing."""
    from orrunrender.bench import scenes as S

    sc = S.cornell(16, 16, 4)
    free = _film_variant(sc)
    assert np.array_equal(free, _film_variant(sc, clamp_direct=1.0e9, clamp_indirect=1.0e9))
    ind = _film_variant(sc, clamp_indirect=0.02)
    both = _film_variant(sc, clamp_direct=0.02, clamp_indirect=0.02)
    assert float(both.mean()) < float(ind.mean()) < float(free.mean())


def test_film_adaptive_sampling_stops_clean_pixels():
    """Render settings' adaptive sampling (Cycles' Noise Threshold / Min Samples): clean pixels stop early, every
    pixel keeps at least min samples, the picture stays the plain render's within noise, and a threshold nothing
    meets gives the plain render (same samples; sums in other chunks)."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    sc = S.cornell(16, 16, 4)
    plain = _film_variant(sc, spp=32)
    same = _film_variant(sc, spp=32, adaptive_threshold=1.0e-9, adaptive_min_samples=8)
    assert np.allclose(same, plain, rtol=1e-5, atol=1e-7)  # sums in other chunks
    attrs = {"adaptive_threshold": 0.2, "adaptive_min_samples": 8, "adaptive_step": 4}
    with type("Variant", (FilmRenderer,), attrs)(sc, "vulkan") as r:
        img = r.render(32, seed=3)
        n = r.sample_counts()
    assert n.min() >= 8 and n.max() == 32 and n.mean() < 31.0, (n.min(), n.mean())
    assert np.isfinite(img).all()
    assert abs(float(img.mean()) - float(plain.mean())) < 0.05 * float(plain.mean())


@pytest.mark.parametrize("thin", [False, True])
def test_film_glass_samples_go_to_the_glass_alone(thin):
    """Render settings' Glass Samples: only the pixels whose camera saw glass (and the 2 around them) get the extra
    samples; the rest keep the plain render's bits, and a stopped render's state goes on to the same bits."""
    from orrunrender.bench import scenes as S
    from orrunrender.principled import Principled
    from orrunrender.scene import Material, Mesh
    from orrunrender.slang import FilmRenderer

    sc = S.cornell(32, 32, 4)
    pane = np.array([[-0.3, -0.5, -0.3], [0.3, -0.5, -0.3], [0.3, -0.5, 0.3], [-0.3, -0.5, 0.3]], float)
    sc.materials.append(Material(bsdf=Principled(transmission_weight=1.0, roughness=0.0, ior=1.5, thin_walled=thin)))
    sc.meshes.append(Mesh("pane", pane, np.array([[0, 1, 2], [0, 2, 3]]), len(sc.materials) - 1))
    with FilmRenderer(sc, "vulkan") as r:
        r.render(8, seed=3)
        plain = r.image()
        mask = r.glass_mask()
        assert 0 < mask.sum() < mask.size / 2, mask.sum()
        assert r.render_glass(8, seed=3) == mask.sum()
        kept = r.state()
        r.render_glass(8, seed=3)
        counts, img = r.sample_counts(), r.image()
        assert (counts[mask] == 24).all() and (counts[~mask] == 8).all()
        assert np.array_equal(img[~mask], plain[~mask]) and not np.array_equal(img[mask], plain[mask])
        r.clear()
        assert r.glass_done == 0 and not r.glass_mask().any()
        assert r.resume(kept) and r.glass_done == 8
        r.render_glass(8, seed=3)
        assert np.array_equal(r.image(), img)


def test_film_glass_samples_without_glass_do_nothing():
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    with FilmRenderer(S.cornell(16, 16, 4), "vulkan") as r:
        r.render(4, seed=3)
        assert r.render_glass(8, seed=3) == 0 and r.glass_done == 0 and (r.sample_counts() == 4).all()


def test_a_large_scene_drops_the_bricks_working_corners_and_looks_the_same():
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer

    def ball():
        s = Scene(camera=Camera(position=(0, -2.5, 0.5), target=(0, 0, 0), fov_deg=35, width=24, height=24),
                  environment=(0.4, 0.4, 0.5), max_bounces=3)
        s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 24), s.add_material(albedo=(0.7, 0.6, 0.5)))
        return s

    got = {}
    for keep in (10**9, 0):
        sc = ball()
        with type("Variant", (FilmRenderer,), {"KEEP_APRONS": keep})(sc, "vulkan") as r:
            got[keep] = r.render(4, seed=3), dict(sc.fields[0].bricks._aprons)
    assert got[10**9][1] and not got[0][1]
    assert np.array_equal(got[10**9][0], got[0][0])


def test_film_lean_image_is_bit_identical():
    """Film v4: image()'s lean path (the mean in float64, rounded once into float32) returns the same bytes as the
    old one (float64 frame copies through Renderer.image and _space)."""
    from orrunrender.bench import scenes as S
    from orrunrender.slang import FilmRenderer

    with FilmRenderer(S.lamps(16, 16, 4), "vulkan") as r:
        r.render(3, seed=5)
        a = r.image()
        r.lean_image = False
        b = r.image()
    assert a.dtype == b.dtype == np.float32 and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("case", ["finger", "lamps"])
def test_film_v2_sampling_is_unbiased(case):
    """Film v2's default sampling (LAMB_NEE=2 light samples at diffuse/walk-exit vertices, MIS by count; throughput
    roulette in skin walks; lamp triangles sampled by solid angle) converges to the Warp-era sampling's picture."""
    from orrunrender.bench import scenes as S
    from orrunrender.bench.slang_scenes import posed_finger
    from orrunrender.slang import FilmRenderer

    sc = posed_finger(32, 32, cell=1e-3, glossy=False)[0] if case == "finger" else S.lamps(32, 32, 4)
    out = []
    for v2 in (False, True):
        cls = type("Film", (FilmRenderer,), {"lamb_nee": 2 if v2 else 1, "walk_thr_rr": 24 if v2 else 0,
                                             "light_spherical": v2})  # programs build in __init__
        with cls(sc, "vulkan") as r:
            out.append(r.render(128, seed=11 + v2).astype(np.float64))
    a, b = out
    assert abs(a.mean() - b.mean()) < 0.01 * a.mean()
    # 4x4 blocks: no region biased beyond the noise
    blk = lambda x: x.reshape(8, 4, 8, 4, -1).mean((1, 3))
    assert float(np.abs(blk(a) - blk(b)).mean()) < 0.03 * a.mean()


@pytest.mark.parametrize("live", [False, True])
def test_exact_skin_shows_its_surface_colour(live):
    """SkinParams.exact: in even white light a pale pink ball, which the six skin values can't make, and a very dark one have
    their own colour."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene, uv_sphere
    from orrunrender.skin import SkinParams
    from orrunrender.slang.film import FilmRenderer
    from orrunrender.slang.renderer import SlangRenderer

    for want, melanin in (([0.80, 0.52, 0.40], 0.05), ([0.141, 0.061, 0.032], 0.284)):
        s = Scene()
        s.environment = (1.0, 1.0, 1.0)
        v, t = uv_sphere((0, 0, 0), 0.3, rings=32, segments=64)
        m = s.add_material(albedo=tuple(want), subsurface=1.0, skin=SkinParams(melanin=melanin, eumelanin=0.9, blood=0.03, exact=True),
                           bsdf=Principled(roughness=0.55, ior=1.0, specular_ior_level=0.0))  # fmt: skip
        s.add_mesh("ball", v, t, m, normals=v / np.linalg.norm(v, axis=1, keepdims=True))
        s.camera = Camera(position=(0, -3, 0), target=(0, 0, 0), up=(0, 0, 1), fov_deg=4.0, width=16, height=16)
        # still: the live view's program without what the scene has none of; all of it took 8 to 15 minutes to compile here
        r = SlangRenderer(s, still=True) if live else FilmRenderer(s)
        got = np.asarray(r.render(256), float)[..., :3].mean((0, 1))
        r.close()
        print("live" if live else "film", got, want)
        assert np.abs(got / want - 1).max() < 0.1
