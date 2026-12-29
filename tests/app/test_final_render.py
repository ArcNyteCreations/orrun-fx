# SPDX-License-Identifier: GPL-3.0-or-later
"""Render > Render Image / Render Animation / Render Settings: final renders with Orrastra Render (film mode) from the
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
    w.load_preset("fluid_tank_gate", spacing=0.06)
    wait_until(lambda: w.engine.sim is not None and not w.busy and 0 in w.frames, 300, pump=app.processEvents)
    assert w.viewport.snapshot is not None
    w.stop()  # nothing moves the shown frame on while a test reads it
    w.cancel_cook()
    return w


def test_render_menu_and_the_render_page(app, tmp_path):
    """Every setting on the page is in the scene at once, as one undo step; a refused one goes back."""
    from orrunfx.app.final_render import RenderPage

    w = MainWindow(end_frame=4)
    texts = [a.text() for a in w.render_menu.actions() if not a.isSeparator()]
    assert texts[:2] == ["Render Image", "Render Animation"] and "Stop Render" in texts
    assert w.act_render_image.shortcut().toString() == "F12"
    assert not w.stop_render()  # nothing running: Esc falls through to the other jobs
    page = RenderPage(w)
    rs = lambda: w.engine.scene.render  # noqa: E731

    def say(k, v):
        next(f for f in page.forms() if k in f.options)._set(k, v)

    for k, v in {"width": 320, "spp": 16, "output": str(tmp_path / "shot_####.exr"), "motion_blur": True, "shutter": 0.25,
                 "view": "ACES 2.0", "display": "Display P3", "noise_threshold": 0.01, "min_samples": 32, "time_limit": 90.0,
                 "clamp_indirect": 10.0, "glare": 0.2, "glare_streaks": 6}.items():
        say(k, v)
        assert getattr(rs(), k) == v, k
    assert rs().camera is None
    page.lock_camera()  # fixed camera from the view
    assert rs().camera is not None and "fov" in rs().camera
    w.engine.undo()
    assert rs().camera is None
    w.engine.undo()
    page.reload()
    assert rs().glare_streaks != 6 and page.values()["glare_streaks"] == rs().glare_streaks and rs().glare == 0.2
    exr, png = w._final().outputs(7)
    assert exr == str(tmp_path / "shot_0007.exr") and png.endswith("shot_0007.png")
    say("output", "shot.txt")  # refused: the notice says why and the page shows the scene's again
    assert rs().output.endswith(".exr") and ".exr" in w.notice_label.text() and page.values()["output"] == rs().output
    w.close()


def test_the_page_starts_at_the_scenes_defaults():
    from orrunfx.core import render_options as RO
    from orrunfx.scene.scene import RenderSettings

    rs = RenderSettings()
    assert {k: o.default for k, o in RO.FIELDS.items()} == {k: getattr(rs, k) for k in RO.FIELDS}


def test_render_animation_needs_cooked_frames(app):
    w = MainWindow(end_frame=4)
    w.engine.create_object(kind="rigid_box", name="crate", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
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


@pytest.mark.usefixtures("vulkan")
def test_rendered_film_preview_gets_the_whole_shot(app):
    """Rendered: the whole shot (boxes here) is the scene its renderer is made from (the still view's film preview
    draws all of it, the real-time core what it can), made again only when what the view shows changes."""
    pytest.importorskip("orrunrender")
    from orrunrender.slang.renderer import core_scene

    from orrunfx.app.vk import rendered
    from orrunfx.app.vk.rendered import RenderedView, _same_key

    w = _tank(app)
    rv = RenderedView(None, film_preview=True)
    key, make, settle, _ = rv.scene_spec(w.viewport, 64, 48)
    assert key[0] == "shot" and settle == rendered.FILM_SETTLE_S  # a changed shot waits to settle first
    sc, notes = make()()
    assert len(sc.meshes) >= 4 and sc.fields and sc.sky is not None, notes  # 3 boxes, the floor, the water
    core, _cut = core_scene(sc)
    assert len(core.meshes) == len(sc.meshes)  # the moving view: same boxes
    assert _same_key(rv.scene_spec(w.viewport, 64, 48)[0], key)  # nothing changed: same scene
    n = w.engine.add_shape("field_sphere", "Ball", {"radius": 0.1})
    w.engine.object_look(n["id"], colour=[0.8, 0.1, 0.1])
    w._refresh_scene()
    app.processEvents()
    key = rv.scene_spec(w.viewport, 64, 48)[0]
    assert _same_key(rv.scene_spec(w.viewport, 64, 48)[0], key)  # nor with a colour of its own: it would start over at every frame
    box = w.engine.scene.rigid_boxes[0].name
    w.viewport.hidden = set(w.viewport.hidden or ()) | {box}
    key2, make2, _, _ = rv.scene_spec(w.viewport, 64, 48)
    assert not _same_key(key2, key)
    assert len(make2()()[0].meshes) == len(sc.meshes) - 1
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_rendered_draws_the_meshes_of_a_scene_without_a_simulation(app):
    """No simulation, so no snapshot: Rendered still draws the meshes, alone and beside a field (it drew the field only)."""
    pytest.importorskip("orrunrender")
    from types import SimpleNamespace

    from orrunfx.app.vk.rendered import RenderedView

    w = _tank(app)
    vp = w.viewport
    vp.set_snapshot(None)
    tri = SimpleNamespace(geo=None, label="crate", tris=np.array([[0, 1, 2]]), points=np.eye(3))
    rv = RenderedView(None, film_preview=True)
    vp.overlay_field, vp.overlay_display, vp.overlay_effects = None, None, (tri,)
    key, make, _, _ = rv.scene_spec(vp, 64, 48)
    with_it = make()()[0]
    assert key[0] == "shot" and any("crate" in m.name for m in with_it.meshes)
    vp.overlay_display, vp.overlay_effects = tri, ()
    assert any("crate" in m.name for m in rv.scene_spec(vp, 64, 48)[1]()()[0].meshes)
    vp.overlay_display = None
    assert rv.scene_spec(vp, 64, 48) is None  # nothing to draw
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_render_settings_keep_the_sim(app):
    """Render settings never change the simulation: the play process and the cooked frames stay."""
    w = _tank(app)
    live = w.worker._live()
    w.engine.set_render_settings(spp=32)
    assert w.worker._live() is live and 0 in w.frames
    w.close()


def test_every_frame_of_an_animation_is_built_with_the_moving_camera(app, monkeypatch):
    """Render Animation of a scene without a simulation: each frame has its own camera, blurred by its move."""
    pytest.importorskip("orrunrender")
    from types import SimpleNamespace

    from PySide6.QtCore import QObject

    from orrunfx.app import final_render as FR
    from orrunfx.core import render_camera as RC
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.create_node("box_mesh", "b")
    e.set_node_flag("b", "display", True)
    e.set_render_settings(width=16, height=16, spp=1, denoise=False, motion_blur=True,
                          camera={"eye": [4, 0, 1], "target": [0, 0, 0], "fov": 40})
    for f, x in ((1, 4.0), (5, 6.0)):
        e.anim_set_key(RC.PATHS[0], f, [x, 0.0, 1.0])

    class Win(QObject):
        engine, frames, viewport = e, {}, None
        slider = SimpleNamespace(value=lambda: 1)

        def _scrub(self, f):
            pass

        def has_frame(self, f):
            return False

        def frame_at(self, f):
            return None

        def _folder(self, key):
            return "/nowhere"

        def notice(self, text, ms):
            raise AssertionError(text)

    def view(_viewport, engine, camera, **_):
        shot = FR.O.shot_from_engine(engine)
        shot.camera = camera
        return shot

    built, seen = [], FR.O.build_motion_scene
    monkeypatch.setattr(FR, "shot_from_view", view)
    monkeypatch.setattr(FR.O, "write_job", lambda path, scene, *a, **more: built.append(scene))
    monkeypatch.setattr(FR.O, "build_motion_scene", lambda *a: (sides.append(a[4:6]), seen(*a))[1])
    monkeypatch.setattr(FR.subprocess, "Popen", lambda *a, **k: SimpleNamespace(stdout=[], wait=lambda: 0, returncode=0,
                                                                               poll=lambda: 0))
    sides: list = []
    win = Win()
    r = FR.FinalRender(win)
    assert r.start([1, 2, 3]) and len(built) == 3
    assert len({s.camera.position[0] for s in built}) == 3
    assert all(a is not None and b is not None for a, b in sides)


def test_a_final_takes_every_effect_whatever_is_displayed(app):
    """The shot the app's finals render (``shot_at``) holds one of each effect, cooked for its own frame."""
    pytest.importorskip("orrunrender")
    from orrunfx.app.final_render import shot_at
    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O

    w = MainWindow(engine=Engine(), end_frame=4)
    try:
        w.send("new_scene")
        for kind in ("black_hole", "force_field", "portal", "beam", "spell"):
            w.send("create_effect", kind=kind)
        w.send("create_node", type="sphere_mesh", name="ball")
        w.send("set_node_flag", node="ball", flag="display", on=True)
        wait_until(lambda: not w.pending and w.viewport.overlay_effects and w.viewport.overlay_display is not None, 120,
                   pump=app.processEvents)
        shot = shot_at(w.viewport, w.engine)
        sc, notes = O.build_scene(shot, 64, 48)
        assert sc.hole is not None and sc.stars is not None and sc.energy and sc.portals and sc.glows, notes
        assert any(m.name.startswith("ball") for m in sc.meshes)
        assert not any("missing" in n for n in notes), notes
        assert len({k for k, _g in shot.effects}) == len(shot.effects) == 6  # each once
    finally:
        w.close()


def test_a_render_started_before_the_view_is_ready_takes_the_full_shape(app):
    """Render pressed while the view still loads a field, or shows its quick bake: the full field, not the preview's dots."""
    pytest.importorskip("orrunrender")
    from orrunfx.app.field_store import live_field
    from orrunfx.app.final_render import display_colour, shot_at
    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O

    e = Engine()
    e.new_scene()
    e.create_node("field_box", name="box")
    e.set_node_flag("box", "display", True)
    full = O.field_items(e, "box", 0)[0].store.cell
    quick = live_field("box", e.field("box", frame=0), fine=False)
    assert quick.store.cell > full
    w = MainWindow(engine=e, end_frame=4)
    try:
        for live in (None, quick):
            w.viewport.overlay_field, w.viewport.overlay_display = live, None
            shot = shot_at(w.viewport, e)
            assert [f.name for f in shot.fields] == ["box"] and shot.fields[0].store.cell == full
            assert not shot.effects and not shot.meshes  # (no dots beside it)
            assert shot.fields[0].colour == display_colour(w.viewport)
    finally:
        w.close()
