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


# -- FR8 strands (hair) ----------------------------------------------------------------------------------------
def _close(w, s, frac=0.01, mean=2e-4):
    assert w.shape == s.shape
    assert abs(float(w.mean()) - float(s.mean())) < mean * max(1.0, float(w.mean()))
    # same sample streams: all but a few tie-break pixels (fibre edges, float order) agree
    assert float((np.abs(w - s).max(-1) > 1e-3).mean()) < frac


def test_hair_furnace_matches_warp():
    from orrunrender.bench.slang_scenes import white_tuft

    w, s = _pair(white_tuft(32, 32), 8)
    _close(w, s)
    assert abs(float(s.mean()) - 1.0) < 0.02  # white fibres in a white furnace give the sky back


def test_groom_on_field_matches_warp():
    from orrunrender.bench.slang_scenes import groom_sun

    w, s = _pair(groom_sun(300, 48, 48), 8)
    _close(w, s)


def test_vellus_macro_matches_warp():
    from orrunrender.bench.slang_scenes import vellus_macro

    w, s = _pair(vellus_macro(64, 48, vellus=800, cell=0.5e-3), 8)
    _close(w, s)


def test_strands_only_scene():
    from orrunrender.bench.slang_scenes import white_tuft
    from orrunrender.slang import SlangRenderer

    sc = white_tuft(16, 16)
    sc.strands[0].hair[:, 0] = 0.9  # dark fibres: the tuft shows against the sky
    img = SlangRenderer(sc, "vulkan").render(4, seed=1)
    assert np.isfinite(img).all() and float(img.min()) < 0.5


# -- FR9 posed bodies through shell maps ----------------------------------------------------------------------
@pytest.mark.parametrize("glossy", [False, True])
def test_posed_finger_matches_warp(glossy):
    from orrunrender.bench.slang_scenes import posed_finger

    sc, _sh, _v = posed_finger(48, 48, cell=1e-3, glossy=glossy)
    w, s = _pair(sc, 8)
    _close(w, s, frac=0.005)
    assert float((np.abs(w - np.asarray(sc.environment)).max(-1) > 1e-3).mean()) > 0.1  # the finger is in frame


def test_pose_shell_follows_warp():
    from orrunrender.bench import scenes as SC
    from orrunrender.bench.slang_scenes import posed_finger
    from orrunrender.render import Renderer
    from orrunrender.slang import SlangRenderer

    sc, _sh, v = posed_finger(40, 40, angle=20.0, cell=1e-3)
    wr = Renderer(sc, device="cpu")
    sr = SlangRenderer(sc, "vulkan")
    a = sr.render(4, seed=3)
    pose = SC.bend(v, 70.0, 0.01)
    wr.pose_shell(0, pose)
    sr.pose_shell(0, pose)
    w = wr.render(4, seed=3)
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
