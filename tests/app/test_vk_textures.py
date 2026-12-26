# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface textures in the app: a textured import (Field Import) path traced in Rendered with its tiles, the
texture tiers (full, neural, auto) and auto's background neural bake (app/vk/rendered.py). Lavapipe is enough."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("slangpy")
pytest.importorskip("splatchar")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_gltf import CHECK, write_prop  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402

FAST_BAKE = dict(steps=300, batch=1 << 12)  # a test-sized neural bake (the shipped bake is 60k steps)


@pytest.fixture(scope="module")
def vk_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return app


@pytest.fixture
def prop(tmp_path, monkeypatch):
    """A Field Import of the checker box, its LiveField, and a viewport looking at it in Rendered."""
    from orrunfx.app import field_store as GF
    from orrunfx.app import view_modes as VM
    from orrunfx.app.vk.rendered import register
    from orrunfx.app.vk.viewport import VulkanViewport
    from orrunfx.core.commands import Engine

    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "imports"))
    monkeypatch.setenv("ORRUN_NTC_CACHE", str(tmp_path / "ntc"))
    e = Engine()
    e.field_import(str(write_prop(tmp_path / "prop")))
    live = GF.live_field("prop", e.field("prop"), fine=False)
    before = VM.renderer()
    VM.register_renderer(None)
    vp = VulkanViewport()
    vp.resize(160, 120)
    vp.show()
    assert register()
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], liquid_bodies=[]))
    vp.show_grid = False
    vp.overlay_field = live
    vp.camera.target = np.array([0.0, 0.0, 0.0])
    vp.camera.distance = 0.6
    yield SimpleNamespace(engine=e, live=live, vp=vp)
    vp.set_shading("solid")
    VM.register_renderer(before)
    vp.close()


def _rgb(img) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    rows = np.frombuffer(img.constBits(), np.uint8, count=img.bytesPerLine() * h).reshape(h, img.bytesPerLine())
    return rows[:, : w * 3].reshape(h, w, 3).astype(float)


def _checker(img: np.ndarray) -> tuple[float, float]:
    """Shares of the frame that read as the checker's red and its blue (hue, not brightness: lighting varies)."""
    s = img.sum(-1, keepdims=True) + 1e-6
    c = img / s
    red = (c[..., 0] > 0.55) & (c[..., 2] < 0.25)
    blue = (c[..., 2] > 0.5) & (c[..., 0] < 0.3)
    return float(red.mean()), float(blue.mean())


def _rendered(vp, frames: int = 3) -> np.ndarray:
    vp.set_shading("rendered")
    img = None
    for _ in range(frames):
        img = _rgb(vp.render_to_image(160, 120))
    return img


def test_rendered_shades_an_import_with_its_tiles(vk_app, prop):
    """Rendered draws the imported store itself (not the shape-only view bake): both checker colours show, which
    the display colour can't give. The tiles reach the renderer as texels (full tier)."""
    assert CHECK[0][0] > CHECK[0][2] and CHECK[1][2] > CHECK[1][0]
    prop.vp.set_textures("full")
    img = _rendered(prop.vp)
    red, blue = _checker(img)
    assert red > 0.02 and blue > 0.02, (red, blue)
    from orrunfx.app.vk import rendered as RD

    r = prop.vp._rendered.sv.r
    assert not r.ntc_models and "colour" in r.scene.fields[0].bricks.channels
    assert RD.textured(prop.live) is not None  # drawn from the import's stores, not the view bake


def test_textures_off_the_import_show_the_display_colour(vk_app, prop):
    """A cut into the import is drawn from its own bake, in the display colour (tiles through cuts come later)."""
    from orrunfx.app import field_store as GF

    e = prop.engine
    e.create_node("field_box", "cutter", {"size": [0.1, 0.1, 0.1], "center": [0.1, 0.1, 0.1]})
    e.create_node("field_boolean", "cut", {"mode": "subtract"})
    e.connect("prop", "field", "cut", "a")
    e.connect("cutter", "field", "cut", "b")
    prop.vp.overlay_field = GF.live_field("cut", e.field("cut"), fine=False)
    red, blue = _checker(_rendered(prop.vp))
    assert red < 0.005 and blue < 0.005


@pytest.mark.slow  # two renderers and a bake: 9 min without a graphics card
@pytest.mark.timeout(1800)
def test_auto_bakes_neural_models_in_the_background(vk_app, prop, monkeypatch):
    """Auto over budget: the renderer wants the store neural, the baker makes its model on its own device (here
    with a test-sized schedule), and the next frame rebuilds the view with the model: still the checker."""
    from orrunrender.slang import ntc as NTC

    from orrunfx.app.vk import rendered as RD

    vp = prop.vp
    vp.set_textures("auto", 0)  # every texel is over a zero budget
    monkeypatch.setattr(RD, "can_bake", lambda: False)
    _rendered(vp, 1)  # makes the view (no bake yet), to give it a test-sized schedule
    rv = vp._rendered
    rv.ntc_settings = NTC.TrainSettings(**FAST_BAKE)
    monkeypatch.setattr(RD, "_BAKER", [])  # a baker of this test's own
    monkeypatch.setattr(RD, "can_bake", lambda: True)  # lavapipe: the app only bakes on hardware GPUs
    monkeypatch.setattr(RD, "can_warm", lambda: False)  # but its programs are still made here, not by a helper first
    rv.drop()
    _rendered(vp, 1)
    assert rv.baker is RD.shared_baker() and any("baking" in n for n in rv.notes), rv.notes
    # the news comes back through the viewport's UiResults: wait for it to land on this (the GUI) thread
    wait_until(lambda: (rv.baker.baked == 1 and rv._stale) or rv.baker.errors, 600, pump=vk_app.processEvents)
    assert rv.baker.errors == [] and rv.baker.baked == 1
    assert rv.baker.want([f.bricks for f in rv.sv.r.scene.fields], rv.ntc_settings) == 0  # baked once only
    img = _rendered(vp, 2)
    assert rv.sv.r.ntc_models, "the rebuilt view picked the baked model"
    red, blue = _checker(img)
    assert red > 0.01 and blue > 0.01, (red, blue)


def test_auto_without_a_gpu_keeps_full_textures(vk_app, prop, monkeypatch):
    from orrunfx.app.vk import rendered as RD

    monkeypatch.setattr(RD, "can_bake", lambda: False)
    prop.vp.set_textures("auto", 0)
    _rendered(prop.vp, 1)
    rv = prop.vp._rendered
    assert rv.baker is None and any("need a hardware GPU" in n for n in rv.notes)
    assert not rv.sv.r.ntc_models
    with pytest.raises(ValueError):
        prop.vp.set_textures("half")
