# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour, files and video of a render (render/picture.py): each file is read back by another library."""

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import render_options as RO  # noqa: E402
from orrunfx.render import picture as P  # noqa: E402


def scene_light(h=48, w=64):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x / w, y / h, 0.5 + 0.4 * np.sin(x / 9.0)], -1) * 1.5


def flat():
    img = np.zeros((64, 96, 3))
    img[:, :48], img[:, 48:] = (0.8, 0.3, 0.1), (0.1, 0.4, 0.7)
    return img


def read(path):
    av = pytest.importorskip("av")
    with av.open(str(path)) as f:
        return [fr.reformat(format="rgb48le", src_colorspace=None).to_ndarray().astype(float) / 65535.0 for fr in f.decode(video=0)]


def test_no_options_is_the_renderers_own_transform():
    from orrunrender.display import to_display

    img = scene_light()
    for view in ("AgX", "Standard"):
        assert np.array_equal(P.to_display(img, view, 0.7), np.clip(to_display(img, view, 0.7), 0, 1))


def test_white_balance_leaves_daylight_and_whitens_a_bulb():
    assert np.allclose(P.balance(6500.0, 10.0), np.eye(3), atol=0.012)  # Blender's neutral
    from orrunrender.spectral import blackbody_srgb

    bulb = np.asarray(blackbody_srgb(3200.0, 1.0))
    got = P.balance(3200.0, 0.0) @ (bulb / bulb.max())
    assert got.max() / got.min() < 1.01


def test_looks_hold_middle_grey_and_curves_go_through_their_points():
    grey = np.full((1, 1, 3), 0.18)
    for look in P.LOOKS:
        assert np.allclose(P.to_display(grey, "AgX", 0, options={"look": look}), P.to_display(grey, "AgX"), atol=1e-6), look
    ramp = np.linspace(0, 1, 5)[None, :, None] ** 2.2 * np.ones(3)
    out = P.to_display(ramp, "Standard", options={"curve": "0:0 0.5:0.7 1:1", "curve_red": "0:1 1:0"})
    assert (np.diff(out[0, :, 1]) > 0).all() and (np.diff(out[0, :, 0]) < 0).all()


@pytest.mark.parametrize("end,options,close", [
    (".png", {}, 0.005), (".png", {"bits": "16"}, 2e-5), (".tif", {}, 0.005), (".tiff", {"bits": "16"}, 2e-5), (".dpx", {"bits": "10"}, 0.001),
    (".dpx", {"bits": "16"}, 2e-5), (".webp", {"quality": 100}, 0.005), (".jpg", {"quality": 95}, 0.03), (".jp2", {"quality": 100}, 0.01), (".avif", {"quality": 95}, 0.04)])  # fmt: skip
def test_stills_read_back(tmp_path, end, options, close):
    p = tmp_path / f"a{end}"
    P.write(p, flat(), options)
    got = read(p)[0]
    want = flat()
    assert got.shape == want.shape
    d = np.abs(got - want)
    d[:, 40:56] = 0  # a lossy file may smear the edge between the halves
    assert d.max() < close


def test_jpeg_quality_changes_the_file(tmp_path):
    img = np.random.default_rng(0).random((64, 96, 3))
    size = []
    for q in (20, 60, 95):
        P.write(tmp_path / "q.jpg", img, {"quality": q})
        size.append((tmp_path / "q.jpg").stat().st_size)
    assert size[0] < 0.8 * size[1] < 0.8 * size[2]


def test_see_through_png_and_its_texts(tmp_path):
    p = tmp_path / "a.png"
    a = np.linspace(0, 1, 96)[None].repeat(64, 0)
    P.write(p, flat(), {}, a, {"Scene": "härd"})
    got = P.read_png(p)
    assert got.shape == (64, 96, 4) and np.allclose(got[..., 3], a, atol=0.003) and "härd".encode() in p.read_bytes()


def test_cineon_decodes_to_the_same_light(tmp_path):
    p = tmp_path / "a.cin"
    P.write(p, flat())
    words = np.frombuffer(p.read_bytes()[2048:], ">u4").reshape(64, 96)
    code = float((words[0, 0] >> 22) & 1023)
    low = 10 ** ((95 - 685) * 0.002 / 0.6)
    light = (10 ** ((code - 685) * 0.002 / 0.6) - low) / (1 - low)
    assert light == pytest.approx(((0.8 + 0.055) / 1.055) ** 2.4, rel=0.01)
    assert p.read_bytes()[:4] == bytes.fromhex("802a5fd7")  # (Blender 5 opens it at this light; FFmpeg has no reader)


@pytest.mark.parametrize("codec,end", [("h264", ".mp4"), ("h265", ".mp4"), ("av1", ".mkv"), ("vp9", ".webm"), ("prores", ".mov"), ("dnxhr", ".mov"), ("ffv1", ".mkv")])
def test_videos_read_back(tmp_path, codec, end):
    av = pytest.importorskip("av")
    big = np.repeat(np.repeat(flat(), 3, 0), 3, 1)  # DNxHR has a smallest size
    frames = [np.roll(big, 12 * k, 1) for k in range(6)]
    p = tmp_path / f"v{end}"
    P.write_video(p, frames, 24.0, {"video_codec": codec, "video_quality": 95}, {"title": "shot"})
    with av.open(str(p)) as f:
        assert f.streams.video[0].average_rate == 24
    got = read(p)
    assert len(got) == 6
    d = np.abs(got[3] - frames[3])
    assert np.median(d) < 0.02 and got[3].shape == big.shape


def test_a_video_takes_its_sound(tmp_path):
    av = pytest.importorskip("av")
    import wave

    s = (np.sin(np.arange(48000) * 440 * 2 * np.pi / 48000) * 12000).astype("<i2")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(48000), w.writeframes(s.tobytes())
    P.write_video(tmp_path / "v.mp4", [flat()] * 12, 24.0, {"video_sound": str(tmp_path / "a.wav")})
    with av.open(str(tmp_path / "v.mp4")) as f:
        n = sum(a.samples for a in f.decode(audio=0))
    assert 0.45 < n / 48000 < 0.6


def test_a_codec_in_the_wrong_file_says_so(tmp_path):
    with pytest.raises(P.PictureError, match="prores"):
        P.write_video(tmp_path / "v.mp4", [flat()], 24.0, {"video_codec": "prores"})


@pytest.mark.parametrize("codec", RO.EXR_CODECS)
def test_exr_in_every_compression(tmp_path, codec):
    OpenEXR = pytest.importorskip("OpenEXR")
    from orrunrender.aov import Layers

    la = Layers(64, 48, "srgb")
    img = scene_light().astype(np.float32)
    la.passes["Combined"] = (np.concatenate([img, np.ones((48, 64, 1), np.float32)], -1), "RGBA")
    la.passes["Depth"] = (img[..., :1] * 1000, "Z")
    P.write_exr(tmp_path / "a.exr", la, {"exr_codec": codec, "exr_half": True}, {"camera": "Close"})
    f = OpenEXR.File(str(tmp_path / "a.exr"), separate_channels=True)
    c = {k: v.pixels for k, v in f.channels().items()}
    assert c["ViewLayer.Combined.R"].dtype == np.float16 and c["ViewLayer.Depth.Z"].dtype == np.float32
    assert np.allclose(c["ViewLayer.Combined.G"], img[..., 1], atol=0.05 if codec[:2] in ("b4", "dw") else 1e-3)
    assert f.header()["orrun/camera"] == "Close"


def test_burned_text_is_readable_and_stays_at_the_bottom():
    m = P.text_mask("HI", 40.0)
    assert 0.1 < m.mean() < 0.6 and m[:, : m.shape[1] // 3].max() == 1.0
    img = P.burn(np.full((200, 300, 3), 0.5), "Frame 12", 8.0)
    changed = np.abs(img - 0.5).max(-1) > 0.01
    assert not changed[:150].any() and img.max() == pytest.approx(1.0)


def test_pairs():
    a, b = np.zeros((4, 6, 3)), np.ones((4, 6, 3))
    assert P.pair(a, b, "side by side").shape == (4, 12, 3) and P.pair(a, b, "top and bottom").shape == (8, 6, 3)
    assert P.pair(a, b, "red cyan glasses")[0, 0].tolist() == [0, 1, 1] and P.pair(a, b, "interlaced lines")[:2, 0, 0].tolist() == [0, 1]


def test_see_through_edges_keep_their_colour():
    light = np.array([[[0.4, 0.2, 0.1], [0.2, 0.1, 0.05], [0.0, 0.0, 0.0]]])  # the same thing, whole, half there and gone
    a = P.own_colour(light, np.array([[1.0, 0.5, 0.0]]))
    assert np.allclose(a[0, 0], a[0, 1]) and (a[0, 2] == 0.0).all()


def test_a_jpeg_carries_its_texts(tmp_path):
    P.write(tmp_path / "a.jpg", np.full((16, 16, 3), 0.5), {}, None, {"Camera": "Wide"})
    b = (tmp_path / "a.jpg").read_bytes()
    at = b.index(b"\xff\xfe")
    assert b[at + 4 : at + 2 + int.from_bytes(b[at + 2 : at + 4], "big")] == b"Camera: Wide"
    from PIL import Image

    assert Image.open(tmp_path / "a.jpg").convert("RGB").size == (16, 16)


def test_the_rendered_views_table_is_the_same_colour():
    g = {"white_balance": True, "temperature": 3200.0, "look": "punchy", "gamma": 1.3, "curve": "0:0 0.5:0.7 1:1", "curve_red": "0:0.1 1:0.9"}
    assert P.grade_table({}) is None
    t = P.grade_table(g).astype(float)
    x = np.random.default_rng(1).uniform(0, 1.5, (64, 1, 3))
    c = x @ t[:3, :3].T * 2.0**0.5  # as post.slang does it, exposure and all
    c = 0.18 * (np.maximum(c, 0) / 0.18) ** t[0, 3]
    grey = (c @ P.LUMA)[..., None]
    c = np.maximum(grey + (c - grey) * t[1, 3], 0)
    d = P.to_display(c, "Standard") * (t[2, 3] - 1)
    got = np.stack([np.interp(d[..., k], np.arange(int(t[2, 3])), t[3:, k]) for k in range(3)], -1)
    assert np.abs(got - P.to_display(x, "Standard", 0.5, "sRGB", g)).max() < 2e-3
