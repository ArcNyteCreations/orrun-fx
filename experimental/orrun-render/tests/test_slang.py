"""Software fallback correctness: the Slang renderer on Mesa lavapipe (CPU Vulkan) against the Warp renderer on
CPU, same seed. Runs on a hosted Linux job (no GPU). Lavapipe is the shipped software fallback, so the same
shaders must give the same pictures there."""
from __future__ import annotations

import os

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
