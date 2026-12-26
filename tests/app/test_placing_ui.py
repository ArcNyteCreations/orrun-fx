# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference pictures in the view, and the menus of placing things (docs/PLACING.md)."""

import numpy as np
import pytest

pytest.importorskip("slangpy")
from PySide6.QtCore import QMimeData, QPointF, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QColor, QDropEvent, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import placing_ui as P  # noqa: E402
from orrunfx.app.reference_view import ReferencePictures, Shown  # noqa: E402
from orrunfx.core import placing_nodes as PN  # noqa: E402
from orrunfx.core.nodegraph import NODE_TYPES  # noqa: E402

GREEN, RED = (0, 220, 0), (230, 0, 0)


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return a


@pytest.fixture
def view(app):
    from orrunfx.app.vk.viewport import VulkanViewport

    v = VulkanViewport()
    v.resize(300, 200)
    v.show()
    v.show_grid = False
    look(v, "front")
    return v


def look(v, name):
    v.camera.set_view(name)
    v.camera.target, v.camera.distance = np.zeros(3), 4.0


def shown(colour=GREEN, **kw):
    """A 40 x 20 picture, its left half in ``colour`` and its right half in red, 2 m wide."""
    a = np.zeros((20, 40, 4), np.uint8)
    a[:, :20, :3], a[:, 20:, :3], a[..., 3] = colour, RED, 255
    c = np.array([[-1, -0.5, 0], [1, -0.5, 0], [1, 0.5, 0], [-1, 0.5, 0]], float)
    return Shown(a, c, **{"opacity": 1.0, "depth": "default", "side": "both", "axis_aligned": False, **kw})


FRONT = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])  # stood up: seen from -Y


def at(y=0.0):
    M = FRONT.copy()
    M[1, 3] = y
    return M


def pixels(v, *rows):
    v.empties = [(f"p{i}", M, 2.0, s) for i, (M, s) in enumerate(rows)]
    img = v.render_to_image(300, 200).convertToFormat(QImage.Format.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : 3 * img.width()].reshape(img.height(), img.width(), 3).astype(int)
    k = img.width() / 300
    return lambda x, y: tuple(a[int(y * k), int(x * k)])


def near(got, want, by=12):
    return max(abs(a - b) for a, b in zip(got, want, strict=True)) <= by


def test_a_picture_stands_the_right_way_round_in_its_own_colours(view):
    px = pixels(view, (at(), shown()))
    assert near(px(120, 100), GREEN) and near(px(180, 100), RED)  # left is left
    empty = pixels(view)(120, 100)
    assert not near(empty, GREEN)
    view.camera.yaw += np.pi
    px = pixels(view, (at(), shown()))
    assert near(px(180, 100), GREEN) and near(px(120, 100), RED)  # from behind it is the other way round


def test_opacity_and_depth(view):
    back, half = pixels(view)(120, 100), pixels(view, (at(), shown(opacity=0.5)))(120, 100)
    assert near(half, [(a + b) / 2 for a, b in zip(back, GREEN, strict=True)], 6)
    blue = shown((0, 0, 230))
    assert near(pixels(view, (at(-0.5), blue), (at(), shown()))(120, 100), (0, 0, 230))  # the nearer one
    assert near(pixels(view, (at(-0.5), blue), (at(), shown(depth="front")))(120, 100), GREEN)
    assert near(pixels(view, (at(-0.5), shown(depth="back")), (at(), blue))(120, 100), (0, 0, 230))


def test_side_and_only_axis_aligned(view):
    s = {k: shown(side=k) for k in ("both", "front", "back")}
    assert [k for k in s if s[k].seen(at(), view.camera)] == ["both", "front"]
    view.camera.yaw += np.pi
    assert [k for k in s if s[k].seen(at(), view.camera)] == ["both", "back"]
    a = shown(axis_aligned=True)
    assert a.seen(at(), view.camera)
    view.camera.yaw += 0.2
    assert not a.seen(at(), view.camera) and shown().seen(at(), view.camera)
    look(view, "top")
    assert a.seen(np.eye(4), view.camera)  # the app's Top is four degrees off straight down


def test_rendered_hides_a_picture_behind_the_scene_and_keeps_the_frame_round_it(view):
    """The path-traced frame leaves no depth. Here a plain yellow frame stands in for it."""
    import slangpy as spy

    from orrunfx.app.geo_overlay import build
    from orrunfx.core.commands import Engine

    e = Engine()
    n = e.add_shape("box_mesh", "Box", {"center": [-0.5, -1.0, 0.0], "size": [0.3, 0.1, 0.3]})["node"]
    view.set_scene(e.scene)
    look(view, "front")
    view.overlay_display = build(e.geometry(n), n)

    class Film:
        sv, status, preparing = True, None, False

        def encode(self, enc, v, w, h, sync=False):
            tex = v.device.create_texture(format=v.targets[0].format, width=w, height=h, usage=spy.TextureUsage.shader_resource | spy.TextureUsage.render_target)
            enc.clear_texture_float(tex, clear_value=spy.float4(1.0, 1.0, 0.0, 1.0))
            return tex

        def moving_hits(self):
            return None

        def frame_done(self, ms):
            pass

    view._rendered, view.shading = Film(), "rendered"
    px = pixels(view, (at(), shown()))
    yellow = px(10, 10)
    assert min(yellow[:2]) > 200 and yellow[2] < 40
    xy, _z = view.camera.project(np.array([[-0.5, -1.0, 0.0]]), 300, 200)
    assert near(px(*xy[0]), yellow)  # the box as it was rendered, not the picture behind it
    assert near(px(180, 100), RED)
    view._rendered = None
    view.shading = "solid"


def test_clicking_a_picture_and_what_is_clear_in_it():
    s = shown()
    s.image[:, :10, 3] = 0
    d = np.array([0.0, 1.0, 0.0])
    assert s.hit(at(), np.array([0.2, -3.0, 0.0]), d) == pytest.approx(3.0)
    assert s.hit(at(), np.array([-0.9, -3.0, 0.0]), d) is None  # clear there
    assert s.hit(at(), np.array([1.2, -3.0, 0.0]), d) is None and s.hit(at(), np.array([0.2, 3.0, 0.0]), d) is None


def test_offset_size_and_a_sequence_that_starts_at_1001(tmp_path):
    for i, c in ((1001, GREEN), (1002, RED)):
        q = QImage(40, 20, QImage.Format.Format_RGB32)
        q.fill(QColor(*c))
        q.save(str(tmp_path / f"walk_{i}.png"))
    p = {**NODE_TYPES[PN.PICTURE].defaults, "picture": str(tmp_path / "walk_####.png"), "size": 2.0, "offset_x": 0.0, "offset_y": -0.5, "frames": 2}
    R = ReferencePictures()
    a, b = R.shown("k", p, 0.0, 24.0), R.shown("k", p, 1.0, 24.0)
    assert tuple(a.image[0, 0, :3]) == GREEN and tuple(b.image[0, 0, :3]) == RED
    np.testing.assert_allclose(a.corners, [[0, -0.5, 0], [2, -0.5, 0], [2, 0.5, 0], [0, 0.5, 0]])
    gone = R.shown("x", {**p, "picture": str(tmp_path / "none.png")}, 0.0, 24.0)
    assert gone.image is None and len(gone.outline(np.eye(4))) == 12  # a crossed square stands for it


def test_which_side_a_file_is_goes_by_its_name():
    assert P.sides_of(["/a/Kestrel_side.png", "/a/Kestrel_front.png"]) == {"right": "/a/Kestrel_side.png", "front": "/a/Kestrel_front.png"}
    assert P.sides_of(["/a/IMG_1.png", "/a/IMG_2.png"]) == {"front": "/a/IMG_1.png", "right": "/a/IMG_2.png"}
    assert P.sides_of(["/front/backdrop.png"]) == {"front": "/front/backdrop.png"}  # "back" inside a word is not a side
    assert P.sides_of(["/a/left_side.png", "/a/right_side.png"]) == {"left": "/a/left_side.png", "right": "/a/right_side.png"}


def test_a_new_picture_of_a_sequence_takes_the_place_of_the_last(view):
    for i in range(4):
        pixels(view, (at(), shown((0, 40 * i, 0))))
    assert sum(1 for k in view.raster._kept if str(k).startswith("picture_")) == 1


# -- the window ---------------------------------------------------------------------------------------
def pump(app, w, seconds=30.0):
    import time

    end = time.time() + seconds
    for _ in range(3):
        while time.time() < end:
            app.processEvents()
            if not w.busy:
                break
        app.processEvents()


def answer(w, seen, **values):
    def go(tries=400):
        d = w.placing.dialog
        if d is None:
            assert tries, "no question came"
            QTimer.singleShot(5, lambda: go(tries - 1))
            return
        seen.append(d)
        for k, v in values.items():
            d.form._set(k, v)
        d.accept()

    QTimer.singleShot(0, go)


def test_the_menus_do_it_all(app, tmp_path, monkeypatch):
    from orrunfx.app.main_window import MainWindow

    for k in ("front", "side"):
        q = QImage(20, 40, QImage.Format.Format_RGB32)
        q.fill(QColor(*GREEN))
        q.save(str(tmp_path / f"{k}.png"))
    w = MainWindow(layout="stage")
    w.resize(1000, 700)
    w.show()
    pump(app, w)
    w._graph_edit("new_scene")
    pump(app, w)
    for name, c, s in (("Shelf", [0, 0, 0.5], [1.0, 0.6, 0.1]), ("Tin", [0.1, 0, 0.8], [0.1, 0.1, 0.12]), ("Book", [-0.1, 0, 0.9], [0.2, 0.15, 0.04])):
        w._graph_edit("add_shape", type="box_mesh", name=name, params={"center": c, "size": s})
        pump(app, w)
        if w.ops.kind:
            w.ops.finish()
            pump(app, w)
    shelf, tin, book = w.ops.seen()
    seen, said = [], []
    notice = w.notice
    monkeypatch.setattr(w, "notice", lambda text, *a, **k: (said.append(text), notice(text, *a, **k))[1])

    w.ops.set_picked([tin, book])
    answer(w, seen)
    w.act_settle.trigger()
    pump(app, w)
    assert "lie still" in said[-1] and set(w.ops.several()) == {tin, book}
    assert w.engine.object_box(tin, 0.0)[0][2] == pytest.approx(0.55, abs=2e-3)

    w.ops.set_picked([tin, shelf])
    answer(w, seen, count=2, random_size=0.0)
    w.act_drop_copies.trigger()
    pump(app, w)
    assert len(w.ops.several()) == 2 and tin not in w.ops.several()

    w.ops.set_picked([])
    w.act_add_chain.trigger()
    pump(app, w)
    chain = w.ops.several()[0]
    assert w.placing._is_cable(chain)
    answer(w, seen, count=3)
    w.act_hang.trigger()
    pump(app, w)
    assert w.engine.scene.graph["nodes"][w.selected_node]["type"] == "hang_along"

    monkeypatch.setattr(P.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(tmp_path / "side.png"), str(tmp_path / "front.png")], "")))
    answer(w, seen, height=1.2)
    w.act_add_sides.trigger()
    pump(app, w)
    assert len(w.ops.several()) == 2 and all(w.ops.is_picture(k) for k in w.ops.several())
    assert len([1 for _k, _M, _s, show in w.viewport.empties if isinstance(show, Shown) and show.image is not None]) == 2

    w.viewport.set_view("front")
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(tmp_path / "front.png"))])
    drop = QDropEvent(QPointF(400, 500), Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    w.viewport.dropEvent(drop)
    pump(app, w)
    assert drop.isAccepted() and len(w.ops.several()) == 1 and w.ops.is_picture(w.ops.several()[0])

    w.act_settle.trigger()  # a picture does not fall
    assert "Pick what should fall" in said[-1] and len(seen) == 4
    w.close()
