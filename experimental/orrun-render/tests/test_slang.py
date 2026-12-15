"""Software fallback correctness: the Slang renderer on Mesa lavapipe (CPU Vulkan) against the Warp renderer on
CPU, same seed. Runs on a hosted Linux job (no GPU). Lavapipe is the shipped software fallback, so the same
shaders must give the same pictures there."""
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


def _pair(scene, spp=16, **kw):
    from orrunrender.render import Renderer

    from orrunrender.slang import SlangRenderer

    w = Renderer(scene, device="cpu", **kw).render(spp, seed=3)
    s = SlangRenderer(scene, "vulkan", **kw).render(spp, seed=3)
    return w, s


def _fr1(mat):
    from orrunrender.bench.field import scene_for, u0_bricks

    return scene_for("hard", 48, mat, bricks=u0_bricks("hard"))


@pytest.mark.parametrize("mat", ["diffuse", "glossy"])
def test_fr1_matches_warp(mat):
    w, s = _pair(_fr1(mat))
    assert w.shape == s.shape
    assert abs(float(w.mean()) - float(s.mean())) < 1e-4
    # same sample streams: all but a few tie-break pixels agree
    assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < 0.005


def test_tiles_match_warp():
    from orrunrender.bench import field_materials as FM
    from orrunrender.bench.field import u0_bricks

    sc = FM.shot_scene([("hard", FM.bake_all(u0_bricks("hard")), None)], 48, (1.3, -1.1, 0.9), (0, 0, 0))
    for filt in ("bilinear", "catmull-rom"):
        w, s = _pair(sc, 8, field_filter=filt)
        assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < 0.005, filt


def test_render_picture_rebuilds_after_device_drop():
    import orrunrender.slang as SR

    sc = _fr1("diffuse")
    a = SR.render_picture(sc, spp=4, api="vulkan")
    SR.drop_device("vulkan")
    b = SR.render_picture(sc, spp=4, api="vulkan")
    assert np.array_equal(a, b)
