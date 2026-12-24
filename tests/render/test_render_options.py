# SPDX-License-Identifier: GPL-3.0-or-later
"""Every render setting and lens setting changes what it is for: the renderer's camera and controls, which frames are made, and
the files (docs/CAMERAS.md). What the renderer does with its camera and controls is tested in experimental/orrun-render."""

import math
import pickle

import numpy as np
import pytest

pytest.importorskip("orrunrender")

from orrunfx.camera import optics as O
from orrunfx.core import render_options as RO
from orrunfx.core.commands import Engine
from orrunfx.render import orrun as R
from orrunfx.render import picture as P
from orrunfx.scene.scene import RenderSettings

# another value for each setting, with what it needs switched on
FILM = {"pixel_aspect": 2.0, "region": True, "shutter_curve": "0:0 0.5:1 1:0", "rolling": "top_bottom", "filter": "gaussian", "filter_width": 3.0}
NEEDS = {"rolling_share": {"rolling": "top_bottom"}, "filter_width": {"filter": "gaussian"}, "region": {"region_x0": 0.25}}
CONTROLS = {"transparent": True, "transparent_glass": True, "glass_roughness": 0.4, "bounces_diffuse": 1, "bounces_glossy": 1, "bounces_glass": 1,
            "bounces_volume": 1, "bounces_clear": 1, "min_bounces": 3, "reflective_caustics": False, "refractive_caustics": False, "filter_glossy": 1.0,
            "light_threshold": 0.05, "ao_bounces": 2, "ao_distance": 3.0, "ao_factor": 0.5}  # fmt: skip


def camera(options=None, **lens):
    return R.render_camera(R.ShotCamera((0, -4, 1), (0, 0, 1), fov=0.7, lens=lens), 160, 90, options)


def test_the_renderers_camera_reads_each_film_setting():
    assert camera().film is None
    for k, v in {**FILM, "rolling_share": 0.5}.items():
        base = NEEDS.get(k, {})
        assert pickle.dumps(camera({**base, k: v})) != pickle.dumps(camera(base)), k
    part = {"region": True, "region_x0": 0.25, "region_x1": 0.75, "region_y0": 0.0, "region_y1": 0.5}
    c = camera(part)
    assert (c.width, c.height) == (80, 45) and tuple(c.film.region) == (40, 0, 160, 90)


def test_the_renderers_controls_read_each_light_path_setting():
    from orrunrender.scene import Controls

    class Scene:
        controls = None

    for k, v in CONTROLS.items():
        s = Scene()
        R.apply_options(s, RO.full({k: v}))
        changed = [f for f in vars(Controls()) if getattr(s.controls, f) != getattr(Controls(), f)]
        assert len(changed) == 1, k
    s = Scene()
    R.apply_options(s, RO.full({}))
    assert s.controls is None  # nothing set: the renderer's own path


def test_the_shutter_opens_where_it_is_told():
    class Settings:
        motion_blur, shutter, options = True, 0.5, {}

    assert R.shutter_for(Settings, None) == (0.5, 0.0)
    for at, side in (("start", 1.0), ("end", -1.0)):
        Settings.options = {"shutter_at": at}
        assert R.shutter_for(Settings, None) == (0.5, side)
    Settings.options = {"time_old": 50, "time_new": 100}  # half speed: half the scene goes by while it is open
    assert R.shutter_for(Settings, None)[0] == 0.25
    own = R.ShotCamera((0, 0, 0), (0, 1, 0), lens={"own_shutter": True, "shutter_angle": 90.0, "shutter_at": "start"})
    Settings.options = {}
    assert R.shutter_for(Settings, own) == (0.25, 1.0)


def test_which_frames_are_made(tmp_path):
    r = RenderSettings(width=200, height=100, options={"percent": 50, "frame_step": 2})
    assert RO.picture_size(r) == (100, 50)
    assert RO.frame_pairs(r, list(range(1, 7))) == [(1, 1), (3, 3), (5, 5)]
    r = RenderSettings(options={"time_old": 100, "time_new": 200})
    assert [f for _n, f in RO.frame_pairs(r, [1, 2, 3])] == [1, 1, 2, 2, 3, 3]  # half speed: each frame is held as long as the others
    r = RenderSettings(options={"time_old": 200, "time_new": 100})
    assert [f for _n, f in RO.frame_pairs(r, [2, 4, 6])] == [2, 4, 6]
    p = tmp_path / "a.png"
    p.write_bytes(b"x")
    assert RO.claim([p], {}) and not RO.claim([p], {"overwrite": False})
    q = tmp_path / "b.png"
    both = {"overwrite": False, "placeholders": True}
    assert RO.claim([q], both) and q.exists() and not RO.claim([q], both)  # another machine leaves it alone
    RO.unclaim([q, p])
    assert not q.exists() and p.exists()  # the mark goes when the render fails; a finished picture never does


@pytest.mark.parametrize("key,value,base", [
    ("look", RO.LOOKS[-1], {}), ("gamma", 1.5, {}), ("curve", "0:0 0.5:0.7 1:1", {}), ("curve_red", "0:0 0.5:0.7 1:1", {}),
    ("curve_green", "0:0 0.5:0.7 1:1", {}), ("curve_blue", "0:0 0.5:0.7 1:1", {}), ("white_balance", True, {"temperature": 3200.0}),
    ("temperature", 3200.0, {"white_balance": True}), ("tint", 60.0, {"white_balance": True})])  # fmt: skip
def test_colour_settings_change_the_picture(key, value, base):
    img = np.random.default_rng(1).uniform(0.05, 0.9, (8, 8, 3))
    a, b = P.to_display(img, "Standard", options=base), P.to_display(img, "Standard", options={**base, key: value})
    moved = np.abs(a - b).max((0, 1)) > 0.01
    only = {"curve_red": 0, "curve_green": 1, "curve_blue": 2}.get(key)
    assert moved.any() and (only is None or moved.tolist() == [i == only for i in range(3)])



def test_every_lens_setting_reaches_the_camera():
    """Each of optics.SPECS moves the renderer's camera, its angle, its shutter or its two eyes."""
    def seen(lens):
        O.check(lens)
        c = R.render_camera(R.ShotCamera((0, -4, 1), (0, 0, 1), fov=math.radians(O.vertical_fov(lens, 16 / 9, 2.0)), lens=lens), 160, 90)
        eyes = R.eye_cameras(c, lens) if lens.get("stereo", "off") != "off" else None

        class S:
            motion_blur, shutter, options = True, 0.5, {}

        return pickle.dumps((c, eyes, R.shutter_for(S, R.ShotCamera((0, 0, 0), (0, 1, 0), lens=lens))))

    pano = {"stereo": "off_axis", "kind": "equirectangular", "spherical": True}
    needs = {"breathing": {"focus": 2.0, "fstop": 2.0}, "shutter_angle": {"own_shutter": True}, "shutter_at": {"own_shutter": True},
             "shutter_curve": {"own_shutter": True}, "rolling": {"own_shutter": True}, "rolling_share": {"own_shutter": True, "rolling": "top_bottom"},
             "focus": {"fstop": 2.0}, "own_shutter": {"shutter_angle": 90.0}, "spherical": {**pano, "spherical": False}, "pole_merge": pano,
             "pole_from": {**pano, "pole_merge": True}, "pole_to": {**pano, "pole_merge": True}, "eye_distance": {"stereo": "off_axis"},
             "converge": {"stereo": "off_axis"}, "pivot": {"stereo": "off_axis"}, "code": {"kind": "custom"},
             "angle": {"lens_unit": "angle"}, "sensor_height": {"sensor_fit": "vertical"}}  # fmt: skip
    values = {"sensor": "imax_15_70", "sensor_fit": "vertical", "kind": "orthographic", "stereo": "off_axis", "fisheye_poly": "0 0.6 0.01 0 0", "shutter_curve": "0:0 0.5:1 1:0", "pivot": "left",
              "code": "return float3(uv, 1.0);", "near": 0.5, "blades": 6, "pole_from": 40.0, "pole_to": 88.0}  # fmt: skip
    dead = []
    for k, (spec, default) in O.SPECS.items():
        if k in ("distortion_map", "bokeh", "exposure"):  # test_pictures_shape_the_lens, test_a_cameras_own_exposure
            continue
        if k in values:
            v = values[k]
        elif isinstance(default, bool):
            v = not default
        elif spec.choices:
            v = next(c for c in spec.choices if c != default)
        else:
            v = next(v for v in (0.75 * default, 1.25 * default, 0.2 * min(spec.max, 1.0)) if v != default and spec.min <= v <= spec.max)
        base = needs.get(k, {})
        if seen(base) == seen({**base, k: v}):
            dead.append(k)
    assert dead == []


def test_pictures_shape_the_lens(tmp_path):
    p = tmp_path / "p.png"
    P.write(p, np.full((4, 6, 3), 0.75))
    c = O.film({"bokeh": str(p), "distortion_map": str(p)})
    assert c.bokeh.shape == (4, 6) and c.distortion_map.shape == (4, 6, 2) and np.allclose(c.distortion_map[:, 0, 0], 2.0 * (0.75 - 0.5 / 6), atol=0.01)  # a map says where on the picture to look


# -- small real renders, one of each kind of output ----------------------------------------------------------------
@pytest.fixture(scope="module")
def shot():
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    e = Engine()
    e.new_scene()
    e.create_node("sphere_mesh", "ball", {})
    e.set_node_flag("ball", "display", True)
    e.set_render_settings(width=48, height=32, spp=2, denoise=False, view="Standard")
    return e


def test_a_cameras_own_exposure(shot, tmp_path):
    shot.set_render_settings(camera={"eye": [0, -4, 1], "target": [0, 0, 0.5], "fov": 40.0})
    a = picture(shot.render_final(output=str(tmp_path / "a.png"))["image"])
    shot.set_render_settings(camera={"eye": [0, -4, 1], "target": [0, 0, 0.5], "fov": 40.0, "lens": {"exposure": -2.0}})
    b = picture(shot.render_final(output=str(tmp_path / "b.png"))["image"])
    shot.undo()
    shot.undo()
    assert b[..., :3].mean() < 0.7 * a[..., :3].mean()


def picture(path):
    av = P._av()
    with av.open(str(path)) as f:
        return next(f.decode(video=0)).to_ndarray(format="rgba").astype(float) / 255.0


def test_a_region_sits_in_its_place_or_alone(shot, tmp_path):
    whole = shot.render_final(output=str(tmp_path / "w.png"))
    part = {"region": True, "region_x0": 0.25, "region_x1": 0.75, "region_y0": 0.25, "region_y1": 0.75}
    shot.set_render_settings(**part)
    out = shot.render_final(output=str(tmp_path / "r.png"))
    a, b = picture(whole["image"]), picture(out["image"])
    assert a.shape == b.shape and b[0, 0, 3] == 0.0 and b[16, 24, 3] == 1.0
    assert np.abs(a[8:24, 12:36, :3] - b[8:24, 12:36, :3]).mean() < 0.05  # the same part of the same picture, other noise
    shot.set_render_settings(region_crop=True)
    assert picture(shot.render_final(output=str(tmp_path / "c.png"))["image"]).shape[:2] == (16, 24)
    shot.undo()
    shot.undo()


def test_a_see_through_sky_and_burned_text(shot, tmp_path):
    shot.set_render_settings(transparent=True, camera={"eye": [0, -4, 0.5], "target": [0, 0, 0.8], "fov": 40.0})
    a = picture(shot.render_final(output=str(tmp_path / "t.png"))["image"])
    assert a[..., 3].min() == 0.0 and a[..., 3].max() == 1.0
    shot.undo()
    shot.set_render_settings(**{"film_exposure": 0.0, "burn_in": True, "burn_what": "frame", "burn_size": 20.0})
    b = picture(shot.render_final(output=str(tmp_path / "b.png"))["image"])
    assert b[:16, :, :3].max() == 0.0 and b[-8:, :, :3].max() > 0.5  # black film, white words at the bottom
    shot.undo()


@pytest.mark.parametrize("how,shape", [("separate files", (32, 48)), ("side by side", (32, 96)), ("top and bottom", (64, 48)), ("red cyan glasses", (32, 48))])
def test_a_3d_pair(shot, tmp_path, how, shape):
    if "eyes" not in (shot.scene.graph or {}).get("nodes", {}):
        shot.create_camera("eyes", shot="3d", subject="")
    shot.set_render_settings(**{"stereo_files": how})
    shot.render_final(output=str(tmp_path / "p.png"))
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == (["p_L.png", "p_R.png"] if how == "separate files" else ["p.png"])
    imgs = [picture(tmp_path / f) for f in files]
    assert imgs[0].shape[:2] == shape and (len(imgs) == 1 or np.abs(imgs[0] - imgs[1]).max() > 0.05)


def test_the_rendered_view_shows_the_same_colour():
    """The Rendered view's display pass (post.slang) against ``to_display``. The pass alone: building the whole view would
    also compile its path tracer, which some versions of the software Vulkan driver take half an hour over."""
    spy = pytest.importorskip("slangpy")
    from types import SimpleNamespace

    from orrunrender.scene import Camera
    from orrunrender.slang.realtime import RealtimeFrame, _buf, _zeros
    from orrunrender.slang.renderer import shared_device, shared_kernel

    w, h = 32, 24
    light = np.random.default_rng(3).uniform(0, 1.2, (h, w, 3)).astype(np.float32)
    _, dev = shared_device()
    prog, kernel = shared_kernel(dev, "post.slang", ["display"])
    f = RealtimeFrame.__new__(RealtimeFrame)
    f.dev, f.dn, f.prev_cam, f.exposure = dev, dict.fromkeys(("max_history", "plane_tol", "sigma_n", "sigma_p", "sigma_l", "hot"), 1.0), None, 0.5
    f.r = SimpleNamespace(width=w, height=h, samples=1, scene=SimpleNamespace(camera=Camera((0, -4, 1), (0, 0, 1), fov_deg=40.0, width=w, height=h)))
    f.k_post, f._k_display_plain = {"display": kernel}, kernel
    f.set_view("Standard", "sRGB")
    f.post = dev.create_shader_object(spy.ReflectionCursor(prog)["PR"])
    cur = spy.ShaderCursor(f.post)
    cur["width"], cur["height"] = w, h
    sizes = {"gb_ins": 4, "o_mv": 8}
    names = ("accum", "u_sum", "gb_pos", "gb_nrm", "gb_alb", "gb_ins", "h_irr", "h_alb", "h_pos", "h_nrm", "o_irr", "o_alb", "o_mv", "dem", "tmp", "to_prev")
    held = {k: _zeros(dev, w * h, sizes.get(k, 16)) for k in names}
    held["out"] = _buf(dev, np.dstack([light, np.ones((h, w), np.float32)]).reshape(-1, 4))
    for k, v in held.items():
        cur[k] = v
    f.img = dev.create_texture(format=spy.Format.rgba8_unorm, width=w, height=h, usage=spy.TextureUsage.unordered_access | spy.TextureUsage.copy_source)
    for g in ({}, {"gamma": 1.4, "curve_blue": "0:0.2 1:0.8"}, {"look": "punchy", "white_balance": True, "temperature": 4000.0}):
        f.set_grade(P.grade_table(g))
        enc = dev.create_command_encoder()
        f._pass(enc, "display", src=2)
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        got = f.img.to_numpy()[..., :3] / 255.0
        assert np.abs(got - P.to_display(light, "Standard", 0.5, "sRGB", g)).max() < 0.006, g


def test_every_file_of_a_frame_is_marked(shot, tmp_path):
    assert R.frame_files("a.exr", "a.png", {}, {}) == ["a.exr"] and R.frame_files(None, "a.png", {"stereo": "off_axis"}, {}) == ["a_L.png", "a_R.png"]
    assert R.frame_files(None, "a.png", {"stereo": "off_axis"}, {"stereo_files": "side by side"}) == ["a.png"]
    assert R.frame_files("a.exr", "a.png", {"stereo": "off_axis"}, {"stereo_files": "side by side"}) == ["a_L.exr", "a_R.exr"]


def test_a_see_through_3d_pair_keeps_its_alpha(shot, tmp_path):
    if "eyes" not in (shot.scene.graph or {}).get("nodes", {}):
        shot.create_camera("eyes", shot="3d", subject="")
    shot.set_render_settings(transparent=True, stereo_files="side by side")
    try:
        a = picture(shot.render_final(output=str(tmp_path / "p.png"))["image"])
    finally:
        shot.set_render_settings(transparent=False, stereo_files="separate files")
    half = a.shape[1] // 2
    assert all(0.0 in side[..., 3] and 1.0 in side[..., 3] for side in (a[:, :half], a[:, half:]))
