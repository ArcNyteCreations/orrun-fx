"""OCIO colour management (orrunrender.ocio): AgX and Standard as OCIO views land on display.py's pictures, ACES 2.0
is OCIO's own, and the viewport's GPU display (OCIO's shader through Slang, on lavapipe) matches OCIO's CPU path."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyOpenColorIO")


def _colours(n=2000):
    rng = np.random.default_rng(0)
    return np.concatenate([rng.uniform(0, 1, (n, 3)), rng.uniform(0, 40, (n, 3)),
                           rng.lognormal(-3, 3, (n, 3))]).astype(np.float32)


def test_agx_view_matches_display_py():
    from orrunrender import display as D
    from orrunrender import ocio

    img = _colours()
    assert np.abs(ocio.to_display(img, "AgX") - D.agx(img)).max() < 0.25 / 255
    assert np.abs(ocio.to_display(img, "agx", exposure=1.5) - D.agx(img, 1.5)).max() < 0.25 / 255
    assert np.abs(ocio.to_display(img, "Standard") - D.standard(img)).max() < 0.25 / 255


def test_display_py_routes_other_views_through_ocio():
    from orrunrender import display as D
    from orrunrender import ocio

    img = _colours().reshape(60, 100, 3)
    aces = D.to_display(img, "ACES 2.0")
    assert aces.shape == img.shape
    np.testing.assert_allclose(aces, ocio.to_display(img, "ACES 2.0"))
    # ACES 2.0 is a different picture: mid grey darker than AgX's 0.50, highlights still roll off below 1
    g = D.to_display(np.full((1, 1, 3), 0.18, np.float32), "ACES 2.0")[0, 0]
    assert 0.3 < g[0] < 0.5 and abs(g[0] - g[2]) < 1e-3
    assert D.to_display(np.full((1, 1, 3), 16.0), "ACES 2.0").max() < 1.0


def test_p3_display_differs_from_srgb_only_in_primaries():
    from orrunrender import ocio

    grey = np.full((4, 3), 0.18, np.float32)
    np.testing.assert_allclose(ocio.to_display(grey, "AgX", display="Display P3"), ocio.to_display(grey, "AgX"),
                               atol=1e-4)
    red = np.array([[1.0, 0.0, 0.0]], np.float32)
    assert ocio.to_display(red, "Standard", display="Display P3")[0, 1] > 0.1  # sRGB red sits inside P3


def test_unknown_view_refused():
    from orrunrender import ocio

    with pytest.raises(ValueError):
        ocio.view_name("Filmic")


def test_gpu_shader_tables_have_no_textures_left():
    from orrunrender import ocio

    for v in ocio.VIEWS:
        src, tables = ocio.gpu_shader(v)
        assert "ocio_display" in src and "Texture" not in src and "Sampler" not in src
        for name in tables:
            assert f"StructuredBuffer<float4> {name};" in src


spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")
@pytest.mark.parametrize(("view", "display"), [("ACES 2.0", "sRGB"), ("AgX", "Display P3"), ("Standard", "sRGB")])
def test_viewport_display_matches_ocio_cpu(view, display):
    from orrunrender import ocio
    from orrunrender.bench.field import scene_for, u0_bricks
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = scene_for("hard", 32, "diffuse", bricks=u0_bricks("hard"))
    r = SlangRenderer(sc, "vulkan")
    try:
        rf = RealtimeFrame(r, view=view, display=display, exposure=0.5)
        rng = np.random.default_rng(1)
        pic = (rng.lognormal(-1.5, 2.0, (r.height, r.width, 3))).astype(np.float32)
        enc = rf.dev.create_command_encoder()
        rf.show_linear(enc, pic)
        rf.dev.submit_command_buffer(enc.finish())
        rf.dev.wait()
        got = rf.image()[..., :3].astype(int)
        want = np.round(ocio.to_display(pic, view, 0.5, display) * 255).astype(int)
        assert np.abs(got - want).max() <= 1
    finally:
        r.close()


def test_exr_is_tagged_with_its_colour_space(tmp_path):
    """The multilayer EXR names its linear space by the Color Interop Forum id (colorInteropID)."""
    from orrunrender.aov import Layers, write_blender_exr

    for space, tag in (("srgb", b"lin_rec709_scene"), ("acescg", b"lin_ap1_scene")):
        lay = Layers(2, 2, space, passes={"Combined": (np.ones((2, 2, 4), np.float32), "RGBA")})
        p = tmp_path / f"{space}.exr"
        write_blender_exr(p, lay)
        head = p.read_bytes()[:4096]
        assert b"colorInteropID\0string\0" in head and tag in head


def test_studio_config_maps_our_names_onto_its_own(tmp_path, monkeypatch):
    """$ORRUNFX_OCIO swaps in a studio config: names it lacks (AgX, plain "sRGB") fall back to its defaults
    instead of failing the render; plain $OCIO (set for other programs) is left alone."""
    import PyOpenColorIO as OCIO

    from orrunrender import ocio

    path = tmp_path / "studio.ocio"
    OCIO.Config.CreateFromBuiltinConfig(ocio.CONFIG).serialize(str(path))
    img = np.full((2, 2, 3), 0.18, np.float32)

    def clear():
        for f in (ocio.config, ocio.processor, ocio.gpu_shader):
            f.cache_clear()

    monkeypatch.setenv("OCIO", str(tmp_path / "missing.ocio"))
    clear()
    try:
        assert ocio.to_display(img, "AgX").shape == (2, 2, 3)  # ours, $OCIO ignored
        monkeypatch.setenv("ORRUNFX_OCIO", str(path))
        clear()
        for view in ("AgX", "ACES 2.0", "Standard"):
            out = ocio.to_display(img, view)
            assert np.isfinite(out).all() and 0.0 < out.mean() < 1.0
    finally:
        monkeypatch.delenv("ORRUNFX_OCIO", raising=False)
        monkeypatch.delenv("OCIO", raising=False)
        clear()
