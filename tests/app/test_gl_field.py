# SPDX-License-Identifier: GPL-3.0-or-later
"""The field view: every field drawn from its brick store, never from a mesh (docs/FIELD_MODELING.md "Field view").
The packed textures read like the store, picking marches the same bricks, and (with OpenGL 3.3: a GPU, or Mesa
under Xvfb) every view mode draws cage, displacement, damage, scatter and band recipes while the mesher refuses to
run."""

import json
import os

import numpy as np
import pytest

from orrunfx_testing import wait_until
from orrunfx.app import gl_field as GF
from orrunfx.core.commands import Engine
from orrunfx.fields.model import FieldModel

MODES = ("solid", "wire", "xray", "heatmap", "color", "debug", "lit")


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


def recipes_engine() -> Engine:
    """The recipes the old GPU program could not express (they fell back to the 64-cell mesh): a surface pattern
    (displace), damage, and a copy on points (scatter), each its own node on the hull."""
    e = engine()
    e.create_node("field_displace", "knurl", {"pattern": "knurl", "amplitude": 0.004, "scale": 0.05})
    e.connect("cut", "field", "knurl", "field")
    e.create_node("field_damage", "hits", {"edits": json.dumps([{"kind": "dent", "at": [0, 0, 0.7], "radius": 0.08,
                                                                 "depth": 0.03, "direction": [0, 0, -1]}])})
    e.connect("cut", "field", "hits", "field")
    e.create_node("field_sphere", "rivet", {"radius": 0.03})
    e.create_node("grid", "spots", {"size": [0.8, 0.3, 0.0], "rows": 3, "columns": 5, "center": [0, 0, 0.7]})
    e.create_node("field_copy_to_points", "rivets", {})
    e.connect("rivet", "field", "rivets", "field")
    e.connect("spots", "geometry", "rivets", "points")
    e.create_node("field_boolean", "riveted", {"mode": "union"})
    e.connect("cut", "field", "riveted", "a")
    e.connect("rivets", "field", "riveted", "b")
    return e


def cage_field() -> FieldModel:
    """A subdivision cage (the poly-cage kind): a cube with one face pulled out."""
    from splatchar.model.cage import Cage

    c = Cage.cube((0.6, 0.4, 0.4), (0.0, 0.0, 0.5)).extrude([0], 0.2)
    return FieldModel.build("cage", {"kind": "cage", "cage": c.to_dict(), "levels": 2})


def melted_engine() -> Engine:
    """A bar with a torch pit (Field Melt: the thin band kind)."""
    e = Engine()
    e.create_node("field_box", "bar", {"size": [0.6, 0.2, 0.2], "center": [0, 0, 0.5]})
    e.create_node("field_melt", "melt", {"heat": json.dumps([{"at": [0.05, 0.09, 1.2], "direction": [0, 0, -1],
                                                              "power": 20000.0, "radius": 0.02, "end": 4.0}]),
                                         "cell": 0.005})
    e.connect("bar", "field", "melt", "field")
    return e


@pytest.fixture
def no_mesher(monkeypatch):
    """The exit test's rule: the mesher raises, so anything that still meshes a field for the view fails."""
    from orrunfx.core import field_nodes
    from orrunfx.fields import mesh

    def refuse(*_a, **_k):
        raise AssertionError("a field was meshed for the view (the mesher is for export only)")

    monkeypatch.setattr(mesh, "mesh_field", refuse)
    monkeypatch.setattr(field_nodes, "mesh_field", refuse)
    monkeypatch.setattr(field_nodes, "field_geometry", refuse)


# ---------------------------------------------------------------- bricks, packing, picking (CPU)

def test_the_packed_textures_read_like_the_brick_store():
    f = engine().field("cut")
    for fine in (False, True):
        live = GF.live_field("cut", f, fine)
        assert live.fine is fine and (live.packed["edges"] > 0) is fine  # edge planes only in the full bake
        rng = np.random.default_rng(1)
        p = rng.uniform(live.lo, live.hi, (4000, 3))
        q = live.store.distance(p)
        near = np.abs(q) < 3 * live.store.cell  # in the band (further out both read the clamped band)
        got = GF.read_packed(live.packed, p)
        np.testing.assert_allclose(got[near], q[near], atol=0.02 * live.store.cell)


def test_the_brick_view_is_within_a_cell_of_the_exact_field():
    f = engine().field("cut")
    live = GF.live_field("cut", f)
    rng = np.random.default_rng(2)
    p = rng.uniform(live.lo, live.hi, (20000, 3))
    exact = f.distance(p)
    near = np.abs(exact) < live.store.cell
    assert np.abs(live.store.distance(p[near]) - exact[near]).max() < 0.5 * live.store.cell


def test_a_store_too_big_to_trace_bakes_coarser(monkeypatch):
    monkeypatch.setattr(GF, "MAX_SLOTS", 400)
    live = GF.live_field("cut", engine().field("cut"), fine=False)
    assert sum(live.packed["dims"][0]) and live.store.cell > 1.2 / GF.QUICK_CELLS


def test_picking_marches_the_same_bricks_and_names_the_shape():
    live = GF.live_field("cut", engine().field("cut"), fine=False)
    down = np.array([0.0, 0.0, -1.0])
    node, dist = GF.pick(live, [0.4, 0.0, 3.0], down)
    assert node == "hull" and dist == pytest.approx(3.0 - 0.7, abs=0.1 * live.store.cell)
    assert GF.pick(live, [0.0, 0.0, 0.55], down)[0] == "port"  # inside the bore, down onto its floor
    assert GF.pick(live, [5.0, 5.0, 3.0], down) == (None, None)
    assert GF.pick(live, [0.4, 0.0, 3.0], down, scene_hit=1.0) == (None, None)
    at = GF.surface_point(live, [0.4, 0.0, 3.0], down)
    assert at is not None and at[2] == pytest.approx(0.7, abs=0.1 * live.store.cell)


def test_no_field_and_no_surface():
    e = engine()
    assert e.field("no_such_node") is None
    assert GF.live_field("x", None) is None
    e.create_node("field_box", "big", {"size": [3.0, 3.0, 3.0], "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "gone", {"mode": "subtract"})
    e.connect("cut", "field", "gone", "a")
    e.connect("big", "field", "gone", "b")
    assert GF.live_field("gone", e.field("gone"), fine=False) is None  # all cut away: nothing to draw


def test_a_refresh_keeps_the_full_bake():
    f = engine().field("cut")
    assert GF.shown_live(f, "cut") is None
    fine = GF.live_field("cut", f, fine=True)
    assert GF.shown_live(f, "cut") is fine
    # two nodes can yield the same field object: the kept bake names the node asked about, so a Pull drag on
    # one never edits the other (main, after PR 405)
    other = GF.shown_live(f, "copy")
    assert other.node == "copy" and other.store is fine.store and GF.shown_live(f, "cut") is fine


@pytest.mark.parametrize("node", ["knurl", "hits", "riveted"])
def test_recipes_the_old_gpu_program_could_not_express_bake_to_bricks(no_mesher, node):
    f = recipes_engine().field(node)
    live = GF.live_field(node, f, fine=False)
    assert live.packed["levels"] >= 2 and len(live.store.levels[0]) > 50


def test_cages_and_melt_bands_bake_to_bricks(no_mesher):
    live = GF.live_field("cage", cage_field(), fine=False)
    assert len(live.store.levels[0]) > 20
    m = GF.live_field("melt", melted_engine().field("melt", 96), fine=False)
    rng = np.random.default_rng(4)
    p = rng.uniform([-0.05, 0.04, 0.5], [0.15, 0.14, 0.62], (400, 3))  # in the notch the torch cut
    f = melted_engine().field("melt", 96)
    exact = f.distance(p)
    near = np.abs(exact) < m.store.cell
    assert near.sum() > 10
    assert np.abs(m.store.distance(p[near]) - exact[near]).max() < m.store.cell


# ---------------------------------------------------------------- the traced image (OpenGL 3.3)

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


def _window(gl_app, e):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(engine=e, end_frame=96)
    w.resize(1000, 700)
    w.show()
    w.set_solid(light="flat", cavity=False, outline=False)  # one flat colour: coverage, not shading
    v = w.viewport
    v.show_grid = False
    v.camera.frame(np.array([-0.7, -0.5, 0.2]), np.array([0.7, 0.5, 0.8]))
    gl_app.processEvents()
    return w, v


def test_the_traced_bricks_cover_the_pixels_the_cpu_march_hits(gl_app, no_mesher):
    w, v = _window(gl_app, engine())
    try:
        bg = _rgb(v.grabFramebuffer())
        w.toggle_flag("cut", "display")
        wait_until(lambda: v.overlay_field is not None, 60, pump=gl_app.processEvents, what="no field overlay")
        assert v.traced_field() is not None and v.field_pass_error is None and v.overlay_display is None
        gl_app.processEvents()
        img = v.grabFramebuffer()
        traced = _mask(img, bg)
        h, wd = traced.shape
        ys, xs = np.mgrid[4:h:12, 4:wd:12]
        live = v.overlay_field
        cpu = np.array([GF.ray_hit(live, *v.camera.ray(x + 0.5, y + 0.5, wd, h)) is not None
                        for x, y in zip(xs.ravel(), ys.ravel(), strict=True)])
        gpu = traced[ys.ravel(), xs.ravel()]
        assert cpu.sum() > 100
        iou = (cpu & gpu).sum() / (cpu | gpu).sum()
        assert iou > 0.97, iou
    finally:
        w.close()


def test_a_viewport_whose_field_shader_failed_shows_fields_as_meshes(gl_app):
    """A GPU that cannot build the brick trace drew a displayed field as nothing (main, after PR 405): the field
    is meshed instead, as before the brick view, and its bricks stay for picking and the modeling tools."""
    w, v = _window(gl_app, engine())
    try:
        v.field_pass, v.field_pass_error = None, "test: no brick trace"
        w.toggle_flag("cut", "display")
        wait_until(lambda: v.overlay_display is not None, 60, pump=gl_app.processEvents, what="no field mesh")
        assert v.traced_field() is None and v.overlay_field is not None
    finally:
        w.close()


def test_fields_are_meshed_for_the_view_only_when_the_field_shader_failed():
    """The same choice, without an OpenGL context: the window meshes a displayed field only for a viewport that
    says its brick trace failed."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(engine=engine(), end_frame=24)
    try:
        assert not w._fields_need_mesh()
        w.toggle_flag("cut", "display")
        wait_until(lambda: w.viewport.overlay_field is not None, 60, pump=app.processEvents, what="no field")
        assert w.viewport.overlay_display is None  # bricks only
        w.viewport.field_pass_error = "test: no brick trace"
        assert w._fields_need_mesh()
        w._refresh_flags()
        wait_until(lambda: w.viewport.overlay_display is not None, 60, pump=app.processEvents, what="no mesh")
    finally:
        w.close()


def test_every_view_mode_draws_every_recipe_from_bricks(gl_app, no_mesher):
    """The exit test: with the mesher refusing, each view mode draws a cage, a surface pattern, damage and a
    scatter, and the templates' and Lit's shadow passes, all from bricks."""
    w, v = _window(gl_app, recipes_engine())
    try:
        bg = _rgb(v.grabFramebuffer())
        for node in ("knurl", "hits", "riveted", "cage"):
            if node == "cage":
                v.overlay_field = GF.live_field("cage", cage_field(), fine=False)
            else:
                w.toggle_flag(node, "display")
                wait_until(lambda n=node: v.overlay_field is not None and v.overlay_field.node == n, 60,
                           pump=gl_app.processEvents, what=f"no field overlay for {node}")
            assert v.overlay_display is None  # nothing meshed
            for mode in MODES:
                w.set_shading(mode)
                gl_app.processEvents()
                covered = _mask(v.grabFramebuffer(), bg).mean()
                assert covered > 0.01, (node, mode, covered)
        w.set_shading("solid")
        w.toggle_flag("knurl", "template")
        wait_until(lambda: v.overlay_template_fields, 60, pump=gl_app.processEvents, what="no template field")
        assert not v.overlay_templates
        gl_app.processEvents()
        v.grabFramebuffer()
    finally:
        w.close()


def test_wire_and_xray_show_inner_surfaces_solid_hides(gl_app, no_mesher):
    """The bore through the hull: hidden in Solid from the top, seen through in Wire and X-ray."""
    w, v = _window(gl_app, engine())
    try:
        w.toggle_flag("cut", "display")
        wait_until(lambda: v.overlay_field is not None, 60, pump=gl_app.processEvents, what="no field overlay")
        v.camera.set_view("top")
        v.camera.frame(np.array([-0.7, -0.5, 0.2]), np.array([0.7, 0.5, 0.8]))
        shots = {}
        for mode in ("solid", "wire", "xray"):
            w.set_shading(mode)
            gl_app.processEvents()
            shots[mode] = _rgb(v.grabFramebuffer())
        h, wd = shots["solid"].shape[:2]
        # the bore runs along y under the top face: its walls show as lines in Wire, as layers in X-ray
        band = (slice(h // 2 - 60, h // 2 + 60), slice(wd // 2 - 40, wd // 2 + 40))
        assert np.std(shots["solid"][band]) < np.std(shots["xray"][band])
        assert np.std(shots["solid"][band]) < np.std(shots["wire"][band])
    finally:
        w.close()


def test_cuts_made_in_edit_mode_are_traced_not_skinned_over(gl_app, no_mesher):
    """PR 384's case on bricks: a window extruded through the part and a chamfer, made in Edit mode. The traced
    image must show the window open (it matches the CPU march of the same bricks, and the hull's own exact field)."""
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.0, 0.6, 0.2], "center": [0, 0, 0.5]})
    e.set_node_flag("hull", "display")
    n = e.field_edit_op("hull", "inset", "hull.+z", 0.0, thickness=0.12)["node"]
    e.field_edit_op(n, "extrude", f"{n}:1.+z", -0.2)  # a window right through
    e.field_edit_op(n, "bevel", "hull.-x|hull.+y", 0.06, profile="chamfer")
    assert [r["status"] for r in e.field_edit_ops(n)["report"]] == ["ok"] * 3
    e.set_node_flag("hull", "display")
    w, v = _window(gl_app, e)
    try:
        v.camera.frame(np.array([-0.6, -0.4, 0.3]), np.array([0.6, 0.4, 0.7]))
        v.camera.pitch = 1.1  # steep enough to look through the window
        gl_app.processEvents()
        bg = _rgb(v.grabFramebuffer())
        w.toggle_flag(n, "display")
        wait_until(lambda: v.overlay_field is not None, 60, pump=gl_app.processEvents, what="no field overlay")
        gl_app.processEvents()
        traced = _mask(v.grabFramebuffer(), bg)
        h, wd = traced.shape
        ys, xs = np.mgrid[4:h:10, 4:wd:10]
        live, f = v.overlay_field, v.overlay_field.field
        rays = [v.camera.ray(x + 0.5, y + 0.5, wd, h) for x, y in zip(xs.ravel(), ys.ravel(), strict=True)]
        cpu = np.array([GF.ray_hit(live, o, d) is not None for o, d in rays])
        gpu = traced[ys.ravel(), xs.ravel()]
        iou = (cpu & gpu).sum() / (cpu | gpu).sum()
        assert iou > 0.95, iou  # with the window skinned over it was 0.87 (0.72 on the old recipe trace)
        # and the bricks themselves keep the window open: rays through its middle miss the exact field too
        from orrunfx.fields.damage import ray_through

        exact = np.array([ray_through(f, np.asarray(o), np.asarray(d))[0] is not None for o, d in rays])
        assert (cpu & exact).sum() / (cpu | exact).sum() > 0.97
    finally:
        w.close()
