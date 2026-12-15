# SPDX-License-Identifier: GPL-3.0-or-later
"""The live field view (F4): field recipes packed for the GPU trace, exact picking on the field, and the traced
image against the mesh (docs/FIELD_MODELING.md). The image test needs OpenGL 3.3 (a GPU or Mesa under Xvfb)."""

import os

import numpy as np
import pytest

pytest.importorskip("splatchar.model.gpu")

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import gl_field as GF
from orrunfx.core.commands import Engine


def engine() -> Engine:
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "corner_radius": 0.02, "center": [0, 0, 0.5],
                                        "rotation": [0, 0, 15]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.02})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    return e


def test_the_packed_program_gives_the_recipes_distances_near_the_surface():
    e = engine()
    f = e.field("cut")
    live = GF.live_field("cut", f)
    assert live is not None and live.table.shape == (3, GF.TEXELS * 4)
    p = np.random.default_rng(1).uniform(live.lo, live.hi, (400, 3))
    d = f.distance(p)
    near = np.abs(d) < 0.05  # far away the CPU recipe culls to a lower bound; near the surface both are exact
    assert near.sum() > 50
    np.testing.assert_allclose(GF.interpret(live.table, p[near]), d[near], atol=1e-5)
    assert e.field("no_such_node") is None
    assert GF.live_field("x", None) is None


def drawn_engine() -> Engine:
    """A lasso cut and an n-gon boss (Field Outline: the profile kind) and a panel line (Field Groove)."""
    e = engine()
    e.create_node("field_outline", "lasso", {"shape": "lasso", "size": [0.3, 0.2, 0.2], "center": [0.3, 0, 0.7],
                                             "points": "[[-0.1, -0.08], [0.12, -0.05], [0.02, 0.0], [0.1, 0.09], "
                                                       "[-0.08, 0.07]]"})
    e.create_node("field_outline", "boss", {"shape": "ngon", "sides": 6, "size": [0.16, 0.16, 0.08],
                                            "center": [-0.35, 0, 0.7], "corner_radius": 0.01})
    e.create_node("field_boolean", "drawn", {"mode": "subtract"})
    e.connect("cut", "field", "drawn", "a")
    e.connect("lasso", "field", "drawn", "b")
    e.create_node("field_boolean", "bossed", {"mode": "union"})
    e.connect("drawn", "field", "bossed", "a")
    e.connect("boss", "field", "bossed", "b")
    e.create_node("field_box", "wall", {"size": [0.004, 2.0, 2.0], "center": [-0.1, 0, 0.5]})
    e.create_node("field_groove", "panel", {"depth": 0.01, "width": 0.004})
    e.connect("bossed", "field", "panel", "field")
    e.connect("wall", "field", "panel", "guide")
    return e


def test_drawn_outlines_and_panel_lines_trace_on_the_gpu_too():
    e = drawn_engine()
    f = e.field("panel")
    live = GF.live_field("panel", f)
    assert live is not None
    p = np.random.default_rng(2).uniform(live.lo, live.hi, (3000, 3))
    r = f.recipe()  # in chunks of 200 points the recipe skips value culling: exact everywhere
    d = np.concatenate([r.distance(p[i : i + 200]) for i in range(0, len(p), 200)])
    np.testing.assert_allclose(GF.interpret(live.table, p), d, atol=1e-5)


def test_recipes_the_gpu_cant_trace_yet_fall_back_to_the_mesh():
    e = engine()
    e.create_node("field_damage", "hits", {"edits": '[{"kind": "dent", "at": [0, 0, 0.7], "radius": 0.05, '
                                                    '"depth": 0.01, "direction": [0, 0, -1]}]'})
    e.connect("cut", "field", "hits", "field")
    f = e.field("hits")
    assert f is not None and GF.live_field("hits", f) is None


def test_picking_the_traced_field_names_the_shape_that_made_the_surface():
    live = GF.live_field("cut", engine().field("cut"))
    down = np.array([0.0, 0.0, -1.0])
    node, dist = GF.pick(live, [0.4, 0.0, 3.0], down)
    assert node == "hull" and dist == pytest.approx(3.0 - 0.7, abs=1e-4)
    assert GF.pick(live, [0.0, 0.0, 0.55], down)[0] == "port"  # inside the bore, down onto its floor
    assert GF.pick(live, [5.0, 5.0, 3.0], down) == (None, None)
    assert GF.pick(live, [0.4, 0.0, 3.0], down, scene_hit=1.0) == (None, None)


# ---------------------------------------------------------------- the traced image


@pytest.fixture(scope="module")
def gl_app():
    pytest.importorskip("OpenGL")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.gl_viewport import gl_available

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context on this platform")
    return app


def _rgb(img) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : img.width() * 3]
    return a.reshape(img.height(), img.width(), 3).astype(int)


def _mask(img, bg) -> np.ndarray:
    """Pixels covered by the part: different from the empty view (backdrop and grid)."""
    return np.abs(_rgb(img) - bg).sum(axis=2) > 25


@pytest.mark.parametrize("make,node", [(engine, "cut"), (drawn_engine, "panel"), ("melted", "melt")])
def test_the_traced_field_covers_the_same_pixels_as_its_mesh(gl_app, make, node):
    from orrunfx.app.main_window import MainWindow

    e = melted_engine() if make == "melted" else make()
    w = MainWindow(engine=e, end_frame=96)
    w.resize(1000, 700)
    w.show()
    try:
        w.set_solid(light="flat", cavity=False, outline=False)  # one flat colour: coverage, not shading
        v = w.viewport
        v.show_grid = False
        v.camera.frame(np.array([-0.7, -0.5, 0.2]), np.array([0.7, 0.5, 0.8]))
        gl_app.processEvents()
        bg = _rgb(v.grabFramebuffer())
        if make == "melted":
            w.slider.setValue(96)  # the torch has cut a notch into the top edge by now
        w.toggle_flag(node, "display")
        wait_until(lambda: w.viewport.overlay_field is not None, 60, pump=gl_app.processEvents,
                   what="the field overlay never appeared")
        assert v.traced_field() is not None and v.field_pass_error is None
        gl_app.processEvents()
        traced = _mask(v.grabFramebuffer(), bg)
        w.set_live_fields(False)
        assert v.traced_field() is None
        v.overlay_display.edges = v.overlay_display.edges[:0]  # faces only: the wires are darker than the backdrop
        gl_app.processEvents()
        meshed = _mask(v.grabFramebuffer(), bg)
        assert traced.sum() > 0.02 * traced.size
        iou = (traced & meshed).sum() / (traced | meshed).sum()
        assert iou > 0.95, iou  # the preview mesh is 64 cells: only its edges differ from the exact surface
    finally:
        w.close()


def test_cuts_made_in_edit_mode_are_traced_not_skinned_over(gl_app):
    """An extrude down through the part and a chamfer: their cutters reach only a hair past the faces, so the cut's
    distance bound dips to about zero across the opening. The trace must not stop there and draw the uncut face."""
    from orrunfx.app.main_window import MainWindow

    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.0, 0.6, 0.2], "center": [0, 0, 0.5]})
    e.set_node_flag("hull", "display")
    n = e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.12)["node"]
    e.field_edit_op(n, "extrude", f"{n}:1.+z", -0.2)  # a window right through
    e.field_edit_op(n, "bevel", "hull.-x|hull.+y", 0.06, profile="chamfer")
    assert [r["status"] for r in e.field_edit_ops(n)["report"]] == ["ok"] * 3
    e.set_node_flag("hull", "display")
    w = MainWindow(engine=e, end_frame=96)
    w.resize(1000, 700)
    w.show()
    try:
        w.set_solid(light="flat", cavity=False, outline=False)
        v = w.viewport
        v.show_grid = False
        v.camera.frame(np.array([-0.6, -0.4, 0.3]), np.array([0.6, 0.4, 0.7]))
        v.camera.pitch = 1.1  # steep enough to look through the window
        gl_app.processEvents()
        bg = _rgb(v.grabFramebuffer())
        w.toggle_flag(n, "display")
        wait_until(lambda: w.viewport.overlay_field is not None, 60, pump=gl_app.processEvents,
                   what="the field overlay never appeared")
        assert v.traced_field() is not None and v.field_pass_error is None
        gl_app.processEvents()
        traced = _mask(v.grabFramebuffer(), bg)
        w.set_live_fields(False)
        v.overlay_display.edges = v.overlay_display.edges[:0]
        gl_app.processEvents()
        meshed = _mask(v.grabFramebuffer(), bg)
        iou = (traced & meshed).sum() / (traced | meshed).sum()
        assert iou > 0.95, iou  # with the window skinned over it was about 0.72
    finally:
        w.close()


def melted_engine() -> Engine:
    """A bar with a torch pit (Field Melt: the thin band kind)."""
    import json

    e = Engine()
    e.create_node("field_box", "bar", {"size": [0.6, 0.2, 0.2], "center": [0, 0, 0.5]})
    e.create_node("field_melt", "melt", {"heat": json.dumps([{"at": [0.05, 0.09, 1.2], "direction": [0, 0, -1],
                                                              "power": 20000.0, "radius": 0.02, "end": 4.0}]),
                                         "cell": 0.005})
    e.connect("bar", "field", "melt", "field")
    return e


def test_melted_parts_trace_their_band_on_the_gpu():
    e = melted_engine()
    f = e.field("melt", 96)
    live = GF.live_field("melt", f)
    assert live is not None and live.band is not None and live.band["atlas"].size > 0
    p = np.random.default_rng(3).uniform(live.lo, live.hi, (600, 3))
    p[:300] = np.random.default_rng(4).uniform([-0.05, 0.04, 0.5], [0.15, 0.14, 0.62], (300, 3))  # in the notch
    r = f.recipe()
    d = np.concatenate([r.distance(p[i:i + 200]) for i in range(0, len(p), 200)])
    np.testing.assert_allclose(GF.interpret(live.table, p, live.band), d, atol=1e-5)
