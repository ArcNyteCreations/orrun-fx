# SPDX-License-Identifier: GPL-3.0-or-later
"""Render > Render Image / Render Animation / Render Settings: final renders with Orrun Render (film mode) from the
app, in a worker process, to an EXR with passes plus a display PNG (PRE_RELEASE 2.7: no Cycles needed for a final)."""

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _tank(app):
    """Three boxes and a water block, frame 0 cooked and shown."""
    w = MainWindow(end_frame=4)
    w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
    wait_until(lambda: w.engine.sim is not None and not w.busy and 0 in w.frames, 300, pump=app.processEvents)
    assert w.viewport.snapshot is not None
    w.stop()  # nothing moves the shown frame on while a test reads it
    w.cancel_cook()
    return w


def test_render_menu_and_settings_dialog(app, tmp_path):
    from orrunfx.app.final_render import RenderSettingsDialog

    w = MainWindow(end_frame=4)
    texts = [a.text() for a in w.render_menu.actions()]
    assert texts[:4] == ["Render Image", "Render Animation", "Render Settings…", "Stop Render"]
    assert w.act_render_image.shortcut().toString() == "F12"
    assert not w.stop_render()  # nothing running: Esc falls through to the other jobs
    d = RenderSettingsDialog(w)
    d.width_box.setValue(320)
    d.spp_box.setValue(16)
    d.output_edit.setText(str(tmp_path / "shot_####.exr"))
    d._lock()  # fixed camera from the view
    d.blur_box.setChecked(True)
    d.shutter_box.setValue(0.25)
    d.view_combo.setCurrentText("ACES 2.0")
    d.display_combo.setCurrentText("Display P3")
    d.apply()
    rs = w.engine.scene.render
    assert (rs.width, rs.spp) == (320, 16) and rs.camera is not None and "fov" in rs.camera
    assert (rs.motion_blur, rs.shutter, rs.view, rs.display) == (True, 0.25, "ACES 2.0", "Display P3")
    exr, png = w._final().outputs(7)
    assert exr == str(tmp_path / "shot_0007.exr") and png.endswith("shot_0007.png")
    d = RenderSettingsDialog(w)
    d.output_edit.setText("shot.txt")  # refused: the notice says why and nothing changes
    d.apply()
    assert w.engine.scene.render.output.endswith(".exr") and ".exr" in w.notice_label.text()
    w.engine.undo()
    assert w.engine.scene.render.spp == 256
    w.close()


def test_render_animation_needs_cooked_frames(app):
    w = MainWindow(end_frame=4)
    w.frames.clear()
    assert not w.render_animation()
    assert "Cook the play range" in w.notice_label.text()
    w.close()


def test_render_image_writes_exr_and_png(app, tmp_path):
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    w = _tank(app)
    w._quiet_render = True
    w.engine.set_render_settings(width=48, height=32, spp=2, denoise=False, output=str(tmp_path / "f_####.exr"))
    done = []
    w._final().finished.connect(done.append)
    assert w.render_image()
    wait_until(lambda: done, 600, pump=app.processEvents, step=0.05)
    out = done[0]
    assert out["code"] == 0 and not out["stopped"], out
    res = out["results"][0]
    assert "error" not in res, res
    exr, png = Path(res["exr"]), Path(res["png"])
    assert exr.exists() and png.exists() and exr.parent == tmp_path
    head = exr.read_bytes()[:20000]  # the channel list is in the header, named as Blender names them
    for name in (b"ViewLayer.Combined.R", b"ViewLayer.Depth.Z", b"ViewLayer.Normal.X"):
        assert name in head, name
    from PySide6.QtGui import QImage

    img = QImage(str(png))
    assert (img.width(), img.height()) == (48, 32)
    px = np.array([[img.pixelColor(x, y).value() for x in range(0, 48, 4)] for y in range(0, 32, 4)])
    assert px.std() > 3  # a box on a floor under a sky, not a blank frame
    assert "Rendered 1 frame" in w.notice_label.text()
    w.close()


def test_rendered_film_preview_gets_the_whole_shot(app, monkeypatch):
    """Rendered: the whole shot (boxes here) goes to the still view's film preview and, without what it can't
    draw, to the real-time core, made again only when what the view shows changes."""
    pytest.importorskip("orrunrender")
    from orrunfx.app.vk import rendered
    from orrunfx.app.vk.rendered import RenderedView

    monkeypatch.setattr(rendered, "FILM_SETTLE_S", 0.0)

    class FakeViewport:  # SlangViewport's scene side
        def __init__(self):
            self.scenes, self.cores = [], []

        def set_film_scene(self, sc):
            self.scenes.append(sc)

        def set_scene(self, sc):
            self.cores.append(sc)

    w = _tank(app)
    rv = RenderedView(None, film_preview=True)
    rv.sv = FakeViewport()
    rv._whole(w.viewport, 64, 48)
    assert not rv.sv.scenes and rv._film_wait is not None  # a changed shot waits to settle first
    rv._whole(w.viewport, 64, 48)
    assert len(rv.sv.scenes) == 1, rv.film_notes
    sc = rv.sv.scenes[0]
    assert len(sc.meshes) >= 4 and sc.fields and sc.sky is not None  # 3 boxes, the floor, the water surface
    assert len(rv.sv.cores) == 1 and len(rv.sv.cores[0].meshes) == len(sc.meshes)  # the moving view: same boxes
    rv._whole(w.viewport, 64, 48)
    assert len(rv.sv.scenes) == 1  # nothing changed: no new scene
    box = w.engine.scene.rigid_boxes[0].name
    w.viewport.hidden = set(w.viewport.hidden or ()) | {box}
    rv._whole(w.viewport, 64, 48)
    rv._whole(w.viewport, 64, 48)
    assert len(rv.sv.scenes) == 2 and len(rv.sv.scenes[1].meshes) == len(sc.meshes) - 1
    assert len(rv.sv.cores) == 2
    w.close()


def test_render_settings_keep_the_sim(app):
    """Render settings never change the simulation: the play process and the cooked frames stay."""
    w = _tank(app)
    live = w.worker._live()
    w.engine.set_render_settings(spp=32)
    assert w.worker._live() is live and 0 in w.frames
    w.close()
