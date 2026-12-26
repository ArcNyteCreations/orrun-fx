# SPDX-License-Identifier: GPL-3.0-or-later
"""An object's display settings in the viewport (app/object_marks.py, docs/BLENDER_OBJECT_PROPS.md)."""

import math
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import object_marks as MK  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.core.snapshot import snapshot  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 2.0], half_extents=[0.1, 0.2, 0.3])
    e.create_object("rigid_box", "other", position=[1.0, 0.0, 2.0], half_extents=[0.1, 0.1, 0.1])
    e.build()
    return e


@pytest.mark.usefixtures("vulkan")
def test_nothing_set_draws_nothing(engine):
    s = snapshot(engine)
    assert MK.marks(engine.scene, s) == [] and MK.labels(engine.scene, s) == [] and MK.in_front(engine.scene, s) == []


@pytest.mark.parametrize("shape", ["BOX", "SPHERE", "CYLINDER", "CONE", "CAPSULE"])
def test_bounds_hold_the_shape(shape):
    half = np.array([0.1, 0.2, 0.9])
    p = MK.bounds_lines(shape, half)
    assert len(p) % 2 == 0 and np.isfinite(p).all() and np.isclose(np.abs(p[:, 2]).max(), 0.9)


@pytest.mark.usefixtures("vulkan")
def test_each_display_setting(engine):
    s = snapshot(engine)
    n = lambda **p: len(MK.marks(engine.scene, s)) if engine.set_object_props("crate", p) else 0  # noqa: E731
    assert n(show_axes=True) == 3 and n(show_axes=False, show_bounds=True) == 1 and n(show_wire=True) == 2
    engine.set_object_props("crate", {"show_wire": None, "show_bounds": None, "show_name": True, "display_as": "BOUNDS"})
    (name, at), = MK.labels(engine.scene, s)
    assert name == "crate" and np.allclose(at, (0, 0, 2)) and MK.undrawn(engine.scene) == {"crate"}
    (pts, _tone, _a, deep), = MK.marks(engine.scene, s)
    assert deep and np.allclose(np.abs(pts - (0, 0, 2)).max(0), (0.1, 0.2, 0.3))
    engine.set_object_props("crate", {"show_in_front": True})
    assert not MK.marks(engine.scene, s)[0][3]
    engine.set_object_props("crate", {"display_as": None, "colour": [1.0, 0.0, 0.0, 1.0]})
    (name, pts, tris), = MK.in_front(engine.scene, s)
    assert name == "crate" and len(tris) == 12 and MK.colour_of(engine.scene, "crate") == (1.0, 0.0, 0.0)


@pytest.mark.usefixtures("vulkan")
def test_a_motion_path_follows_the_recorded_frames(engine):
    frames = {}
    for f in range(8):
        frames[f] = snapshot(engine)
        engine.step(1)
    engine.set_object_props("crate", {"motion_path": True})
    paths = MK.Paths()
    p = engine.scene.graph["props"]["crate"]
    at, pts = paths.points(engine.scene, frames, "crate", p)
    assert at == list(range(8)) and np.allclose(pts, [frames[f].bodies[0][:3] for f in at])
    assert [len(x[0]) for x in paths.lines(engine.scene, frames, 3)] == [6, 8, 48]
    engine.set_object_props("crate", {"motion_path_range": "MANUAL", "motion_path_start": 2, "motion_path_end": 6, "motion_path_step": 2})
    assert paths.points(engine.scene, frames, "crate", engine.scene.graph["props"]["crate"])[0] == [2, 4, 6]


# -- in the window ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def win():
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe): no pictures of the view")
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    assert app is QApplication.instance()
    w.resize(900, 640)
    w.show()
    w.send("new_scene")
    w.send("create_object", kind="rigid_box", name="crate", position=[0.0, 0.0, 0.5], half_extents=[0.3, 0.3, 0.3])
    w.send("create_object", kind="rigid_box", name="wall", position=[0.0, -1.0, 0.5], half_extents=[0.8, 0.05, 0.5])
    go(w)
    end = time.monotonic() + 0.4  # the first object added is framed a moment later
    wait_until(lambda: time.monotonic() > end, 5, pump=app.processEvents, step=0.01)
    c = w.viewport.camera  # over the wall, so that it hides only the lower half of the crate
    c.target, c.yaw, c.pitch, c.distance = np.array([0.0, 0.0, 0.5]), math.radians(60.0), 0.55, 6.0
    yield w
    w.close()


def go(w):
    app = QApplication.instance()
    for _ in range(5):
        app.processEvents()
    wait_until(lambda: not w.pending, 60, pump=app.processEvents, step=0.005)
    for _ in range(5):
        app.processEvents()


def picture(w) -> np.ndarray:
    im = w.viewport.render_to_image(240, 160).convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine() // 4, 4)[:, : im.width(), :3].astype(int)


SETTINGS = [{"show_viewport": False}, {"show_name": True}, {"show_axes": True}, {"show_wire": True}, {"show_bounds": True}, {"show_in_front": True},
            {"display_as": "WIRE"}, {"display_as": "BOUNDS"}]  # fmt: skip


@pytest.mark.parametrize("values", SETTINGS, ids=lambda v: "-".join(map(str, *v.items())))
def test_each_setting_changes_the_view_and_goes_back(win, values):
    was = picture(win)
    win._graph_edit("set_object_props", name="crate", values=values)
    go(win)
    now = picture(win)
    win._graph_edit("set_object_props", name="crate", values=dict.fromkeys(values))
    go(win)
    assert (np.abs(now - was).max(-1) > 12).sum() > 8, values
    assert (np.abs(picture(win) - was).max(-1) > 12).sum() == 0


def test_object_colour_shows_in_the_color_view(win):
    win.set_shading("color")
    win._graph_edit("set_object_props", name="wall", values={"colour": [1.0, 0.0, 1.0, 1.0]})
    go(win)
    p = picture(win)
    win.set_shading("solid")
    assert ((p[..., 0] > 200) & (p[..., 1] < 60) & (p[..., 2] > 200)).sum() > 50


def test_hidden_objects_are_not_picked_and_frames_stay_cooked(win):
    win.frames[0] = win.viewport.snapshot
    before = dict(win.frames)
    win._graph_edit("set_object_props", name="wall", values={"show_viewport": False})
    go(win)
    assert "wall" in win.viewport.unseen and "wall" not in win.viewport.hidden and win.frames == before
    assert win.viewport.object_corners("wall") is None and win.viewport.object_corners("crate") is not None
    win._graph_edit("set_object_props", name="wall", values={"show_viewport": True})
    go(win)


def test_the_still_views_samples_and_denoising_follow_render_settings(win):
    from orrunfx.app.vk.rendered import preview_of

    assert preview_of(win.viewport) == (0, True)
    win.send("set_render_settings", view_samples=100, view_denoise=False)
    go(win)
    assert preview_of(win.viewport) == (100, False)
    win.send("undo")
    go(win)


def test_a_view_stops_at_the_samples_asked_for():
    pytest.importorskip("orrunrender")
    from orrunrender.slang.film_preview import steps_to

    assert steps_to(100) == [1, 2, 4, 8, 16, 32, 64, 100] and steps_to(1024)[-2:] == [512, 1024] and steps_to(1) == [1] and steps_to(3000)[-3:] == [1024, 2048, 3000]
