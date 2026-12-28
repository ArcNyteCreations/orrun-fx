# SPDX-License-Identifier: GPL-3.0-or-later
"""The selected object has one outline round it, whatever kind of object it is (judges, 2026-12-24: a rigid box had white
brackets, a cloth a tint, and a shape nothing at all)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("slangpy")
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return app


@pytest.fixture(scope="module")
def w(app):
    was = os.environ.get("ORRUNFX_VIEWPORT")
    os.environ["ORRUNFX_VIEWPORT"] = "vulkan"
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage")
    w.resize(1280, 800)
    w.show()
    w.set_shading("solid")
    rest(app, w)
    yield w
    w.close()
    if was is None:
        os.environ.pop("ORRUNFX_VIEWPORT")
    else:
        os.environ["ORRUNFX_VIEWPORT"] = was


def rest(app, w):
    calm = [0]

    def still():
        calm[0] = calm[0] + 1 if w.pending == 0 and w.geo_jobs.idle else 0
        return calm[0] > 5

    wait_until(still, 120, pump=app.processEvents, what="the window at rest")


def lined(w) -> int:
    """How many pixels of the view have the outline's colour."""
    from orrunfx.app.stage.paint import colour
    from orrunfx.app.theme import TOKENS

    c = colour(str(TOKENS["sel.outline"]))
    img = w.viewport.render_to_image(640, 400).convertToFormat(QImage.Format.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : 3 * img.width()].reshape(-1, 3).astype(int)
    return int((np.abs(a - [c.red(), c.green(), c.blue()]).max(axis=1) < 12).sum())


KINDS = {
    "a shape": ("add_shape", {"type": "field_sphere", "name": "Ball"}),
    "a mesh": ("add_shape", {"type": "box_mesh", "name": "Mesh"}),
    "a rigid box": ("create_object", {"name": "crate", "kind": "rigid_box"}),
    "a cloth": ("create_object", {"name": "sheet", "kind": "garment", "panels": [
        {"name": "p", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]], "position": [0, 0, 1]}]}),
}


@pytest.mark.parametrize("kind", KINDS)
def test_the_selected_object_is_outlined(app, w, kind):
    command, args = KINDS[kind]
    w.send("new_scene")
    rest(app, w)
    w.send(command, **args)
    rest(app, w)
    key = w.engine.list_objects()["objects"][-1]["id"]
    if command == "create_object":
        w.select(args["name"])
    else:
        w.ops.select(key)
    w.viewport.frame_all()
    rest(app, w)
    w._stage_sync()
    assert w.viewport.outlined, "the view knows what is selected"
    drawn = lined(w)
    assert 200 < drawn < 20_000, "a thin line all the way round"
    for shading in ("lit", "wire", "xray"):
        w.set_shading(shading)
        assert lined(w) > 200, shading
    w.set_shading("solid")
    w.viewport.set_outlined()
    w.viewport.selected = None
    assert lined(w) < drawn / 10, "nothing selected, no line"


def pick(app, w, name):
    rest(app, w)
    w.select(name)
    w.viewport.frame_all()
    rest(app, w)
    w._stage_sync()
    lined(w)  # drawn once: the view knows what it could line
    w.sel_layer.sync()


@pytest.mark.parametrize("what", ["water", "bounds"])
def test_what_has_no_surface_to_line_keeps_its_brackets(app, w, what):
    w.send("new_scene")
    kind = "liquid_body" if what == "water" else "rigid_box"
    w.send("create_object", name="thing", kind=kind)
    if what == "bounds":
        w.send("set_object_props", name="thing", values={"display_as": "BOUNDS"})
    pick(app, w, "thing")
    assert "thing" in w.viewport.unlined and w.sel_layer.marks.rects
    w.send("create_object", name="solid", kind="rigid_box")
    pick(app, w, "solid")
    assert not w.viewport.unlined and not w.sel_layer.marks.rects


def test_pictures_have_no_line(app, w):
    from orrunfx.app.view_image import view_image

    w.send("new_scene")
    w.send("create_object", name="crate", kind="rigid_box")
    pick(app, w, "crate")
    assert lined(w) > 200
    real = w.viewport.render_to_image
    w.viewport.render_to_image = lambda *_a: real(640, 400) if w.viewport.plain else pytest.fail("not plain")
    try:
        view_image(w.viewport, plain=True), w.view_thumbnail()
    finally:
        del w.viewport.render_to_image
    w.viewport.plain = True
    try:
        assert lined(w) == 0
    finally:
        w.viewport.plain = False


def test_several_are_outlined_and_only_water_keeps_its_brackets(app, w):
    w.send("new_scene")
    w.send("create_object", name="water", kind="liquid_body")
    w.send("create_object", name="crate", kind="rigid_box", position=[3.0, 0.0, 1.0])
    w.send("add_shape", type="field_sphere", name="Ball", params={"center": [-3.0, 0.0, 1.0]})
    rest(app, w)
    ball = next(o["id"] for o in w.engine.list_objects()["objects"] if o["name"] == "Ball")
    pick(app, w, "crate")
    w.viewport.frame_all()
    rest(app, w)
    one = lined(w)
    w.ops.set_picked(["water", "crate", ball])
    rest(app, w)
    w._stage_sync()
    assert lined(w) > 1.3 * one, "round the ball too"
    assert w.viewport.unlined == {"water"}
    w.sel_layer.sync()
    assert len(w.sel_layer.marks.rects) == 1


def test_one_of_many_copies_can_be_clicked(app, w, monkeypatch):
    """Copies drawn as copies: a click picks the node, one copy has the line, and the list names them (Arc, 2026-12-27)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from orrunfx.app import geo_overlay as O
    from orrunfx.app.main_window import NODE_ROW

    monkeypatch.setattr(O, "MAX_DRAW_TRIS", 50)
    w.send("new_scene")
    rest(app, w)
    w.send("create_node", type="box_mesh", name="pod", params={"size": [1.0, 1.0, 1.0]})
    w.send("create_node", type="copies_array", name="pods", params={"layout": "line", "count": 9, "move": [2.0, 0.0, 0.0]})
    w.send("create_node", type="effect_output", name="row")
    w.send("connect", source="pod", output="geometry", target="pods", input="things")
    w.send("connect", source="pods", output="geometry", target="row", input="geometry")
    rest(app, w)
    vp = w.viewport
    drawn = next(m for m in vp.overlay_effects if m.label == "row")
    assert drawn.copies is not None and not len(drawn.tris)
    vp.frame_all()
    rest(app, w)
    lined(w)

    def click(p):
        vp.repaint()
        xy, _ = vp.camera.project(np.array(p, float), vp.width(), vp.height())
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(round(xy[0][0]), round(xy[0][1])))
        rest(app, w)
        w._stage_sync()

    click((8.0, 0.0, 0.0))
    assert w.selected_node == "row" and vp.picked_copy == ("row", 4)
    one = lined(w)
    assert one > 40
    rows = [it for it in w._list_rows() if it.data(0, NODE_ROW)]
    assert [it.data(0, NODE_ROW) for it in rows] == ["row"]
    w.deselect()
    rest(app, w)
    w.outliner.setCurrentItem(rows[0])
    rest(app, w)
    w._stage_sync()
    assert w.selected_node == "row" and vp.picked_copy is None
    assert lined(w) > 3 * one  # from the list: all of them
    click((8.0, 0.0, 0.0))
    assert vp.picked_copy == ("row", 4)
    w.outliner.itemClicked.emit(rows[0], 0)
    rest(app, w)
    assert vp.picked_copy is None  # and again, with its row lit all the while
    w._find_changed("chair")
    assert rows[0].isHidden()
    w._find_changed("ro")
    assert not rows[0].isHidden()
