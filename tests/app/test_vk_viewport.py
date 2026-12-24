# SPDX-License-Identifier: GPL-3.0-or-later
"""The Vulkan viewport (app/vk): every frame recorded with Slang render pipelines and read back through
``render_to_image``. Runs on any Vulkan device, Mesa's lavapipe included (the software fallback), with the
offscreen Qt platform (frames are read back and painted instead of presented)."""

import numpy as np
import pytest

pytest.importorskip("slangpy")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.vk.geometry import look_at, perspective  # noqa: E402


@pytest.fixture(scope="module")
def vk_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return app


def _view(cls_kw=None, size=(400, 300)):
    from orrunfx.app.vk.viewport import VulkanViewport

    vp = VulkanViewport()
    vp.resize(*size)
    vp.show()
    return vp


def _rgb(img) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    return a[:, : img.width() * 3].reshape(img.height(), img.width(), 3).astype(int)


def _quat_z_to(n):
    n = np.asarray(n, np.float64)
    q = np.concatenate([1.0 + n[:, 2:3], -n[:, 1:2], n[:, 0:1], np.zeros((len(n), 1))], axis=1)
    flip = q[:, 0] < 1e-6
    q[flip] = (0.0, 1.0, 0.0, 0.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _store(centres, normals, radius, rgb, positions="f32", rot=None, scale=None):
    from orrunfx.core.splatstore import SplatStore

    k = len(centres)
    scale = np.tile(np.float32([radius, radius, 0.0]), (k, 1)) if scale is None else scale
    return SplatStore.pack(centres, scale, _quat_z_to(normals) if rot is None else rot,
                           np.tile(np.float32(rgb), (k, 1)), np.ones(k, np.float32), positions=positions)


def test_camera_matrices():
    eye = np.array([1.0, -2.0, 1.5])
    p = look_at(eye, (0.0, 0.0, 0.0)) @ np.array([0.0, 0.0, 0.0, 1.0])
    assert p[0] == pytest.approx(0) and p[1] == pytest.approx(0) and p[2] == pytest.approx(-np.linalg.norm(eye))
    from orrunfx.app.vk.raster import vk_proj

    m = vk_proj(perspective(1.0, 1.5, 0.1, 10.0))
    for z, ndc in ((-0.1, 0.0), (-10.0, 1.0)):  # Vulkan's depth range
        c = m @ np.array([0, 0, z, 1.0])
        assert c[2] / c[3] == pytest.approx(ndc)


def test_renders_scene_and_any_size_off_screen(vk_app):
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = _view()
    vp.set_scene(fluid_tank_gate())
    vp.set_shading("solid")
    vp.set_snapshot(Snapshot(0, 0.0, points=np.array([[0.6, 0.3, 0.2]], np.float32),
                             speeds=np.zeros(1, np.float32)))
    img = vp.render_to_image()
    assert vp.error is None and img.width() == round(400 * vp.devicePixelRatioF())
    a = _rgb(img)
    c = a[a.shape[0] // 2, a.shape[1] // 2]  # the centre particle in the fluid colour, not the backdrop
    assert c[2] > 120 and c[2] > c[0]
    small = vp.render_to_image(160, 90)  # thumbnails, playblast, agents: any size, no window needed
    assert (small.width(), small.height()) == (160, 90)
    vk_app.processEvents()  # the widget's own frame (read back and painted on the offscreen platform)
    assert vp.present_mode in ("readback", "swapchain", "none")
    vp.close()


def test_renders_character_mesh_and_surfels_side_by_side(vk_app):
    from types import SimpleNamespace

    from orrunfx.app.worker import Snapshot

    c = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.2, 0.2) for z in (0.8, 1.2)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([t for a, b, cc, d in quads for t in ((a, b, cc), (a, cc, d))], np.int32)
    rng = np.random.default_rng(0)
    n = rng.normal(size=(3000, 3)).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    sf = _store(n * 0.2 + np.float32([0, 0, 1.0]), n, 0.03, (0.9, 0.3, 0.2))
    vp = _view(size=(600, 300))
    vp.set_shading("solid")
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "compare"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": c, "triangles": tris},
                                                        "surfels": sf, "source": "core"}}))
    vp.frame_all()
    a = _rgb(vp.render_to_image(600, 300))
    left, right = a[150, 150], a[150, 450]
    assert abs(left[0] - left[2]) < 40 and left[0] > 60  # clay
    assert right[0] > right[1] + 40  # the surfels' red albedo
    assert np.abs(a[8:60, 10:200] - a[8:60, 10:11]).max() > 60  # Compare's label is drawn in the frame
    vp.close()


@pytest.mark.parametrize("positions", ["f32", "q16"])
def test_splat_records_decode_on_the_gpu(vk_app, positions):
    from types import SimpleNamespace

    from orrunfx.app.worker import Snapshot

    q_face = _quat_z_to(np.array([[0.0, -1.0, 0.0]]))[0]
    turn = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])

    def mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    rot = np.array([mul(q_face, turn)])
    extra = np.float32([[5.0, 5.0, 5.0], [-5.0, -5.0, -5.0]])
    centres = np.concatenate([np.float32([[0.0, 0.0, 1.0]]), extra])
    rots = np.concatenate([rot, np.tile(rot, (2, 1))])
    scales = np.float32([[0.3, 0.05, 0.0], [0.01, 0.01, 0.0], [0.01, 0.01, 0.0]])
    store = _store(centres, None, 0, (0.9, 0.1, 0.1), positions, rot=rots, scale=scales)
    vp = _view(size=(300, 300))
    vp.set_shading("solid")
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "surfels"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": None, "surfels": store, "source": "core"}}))
    vp.set_view("front")
    vp.camera.target = np.array([0.0, 0.0, 1.0])
    vp.camera.distance = 3.0
    a = _rgb(vp.render_to_image(300, 300))
    vp.close()
    mask = (a[..., 0] - a[..., 2]) > 60
    ys, xs = np.nonzero(mask)
    assert len(ys) > 20
    assert np.ptp(ys) > 3 * np.ptp(xs)  # sigma 0.3 up, 0.05 across
    assert abs(ys.mean() - 150) < 15 and abs(xs.mean() - 150) < 15


def _fluid_view(shading):
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = _view(size=(480, 320))
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
    g = np.stack(np.meshgrid(*[np.linspace(lo[i] + 0.05, (hi[i] - 0.05) if i < 2 else lo[2] + 0.2, 14)
                               for i in range(3)], indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    vp.set_snapshot(Snapshot(0, 0.0, points=g, speeds=np.linspace(0, 2, len(g)).astype(np.float32)))
    vp.set_shading(shading)
    return vp, _rgb(vp.render_to_image(480, 320)).astype(float)


def test_view_modes_look_different(vk_app):
    frames = {}
    for mode in ("solid", "wire", "xray", "heatmap", "color", "debug"):
        vp, frames[mode] = _fluid_view(mode)
        assert vp.shading == mode
        vp.close()
    for a in ("wire", "xray", "heatmap", "debug"):
        assert np.abs(frames[a] - frames["solid"]).mean() > 2, a
    with pytest.raises(ValueError):
        vp.set_shading("teapot")


def test_solid_cavity_and_outline(vk_app):
    """Solid's screen-space cavity and outline change the frame where objects meet the background."""
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = _view(size=(320, 240))
    vp.set_scene(fluid_tank_gate())
    vp.set_snapshot(Snapshot(0, 0.0))
    vp.set_shading("solid")
    plain = _rgb(vp.render_to_image()).astype(float)
    vp.set_solid(cavity=True, outline=True)
    fx = _rgb(vp.render_to_image()).astype(float)
    diff = np.abs(fx - plain).sum(-1)
    assert (diff > 30).mean() > 0.002  # the boxes' outlines
    assert (diff > 30).mean() < 0.2  # not the whole frame
    vp.close()


def test_lit_draws_a_film_frame(vk_app):
    vp, lit = _fluid_view("lit")
    assert vp.shading == "lit"
    lum = lit.mean(-1)  # a real picture: a range of tones, nothing blown out or black, no NaN holes
    assert 25 < lum.mean() < 170
    assert lum.std() > 8
    assert (lum < 2).mean() < 0.02 and (lum > 253).mean() < 0.02
    assert ((lit[..., 2] - lit[..., 0]) > 25).mean() > 0.01  # the water reads as water
    _, solid = _fluid_view("solid")
    assert np.abs(lit - solid).mean() > 3
    vp.close()


def test_light_fits_the_tank():
    from orrunfx.app.vk.film import light_radius, ortho

    c, r = light_radius((0, 0, 0), (1.0, 0.4, 0.5), 3.0)
    assert np.allclose(c, (0.5, 0.2, 0.25)) and r >= np.linalg.norm((1.0, 0.4, 0.5)) / 2
    c, r = light_radius(None, None, 3.0)
    assert r == 3.0
    m = ortho(-1, 1, -1, 1, 0.1, 10)
    assert np.allclose(m @ np.array([1, 1, -10, 1.0]), (1, 1, 1, 1))


def _field_engine():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "corner_radius": 0.02, "center": [0, 0, 0.5],
                                        "rotation": [0, 0, 15]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.02})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    return e


def test_field_view_traces_bricks_in_every_mode(vk_app):
    """A field node drawn from its brick store: the traced surface matches the CPU's ray read of the same
    bricks (field_store.ray_hit) at the centre pixel, and Wire / X-ray draw it differently."""
    from types import SimpleNamespace

    pytest.importorskip("splatchar")
    from orrunfx.app import field_store as GF

    f = _field_engine().field("cut")
    if f is None:
        pytest.skip("field nodes need the character core")
    live = GF.live_field("cut", f, fine=False)
    vp = _view(size=(320, 240))
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.show_grid = False
    vp.overlay_field = live
    vp.camera.target = np.array([0.0, 0.0, 0.5])
    vp.camera.distance = 2.2
    shots = {}
    for mode in ("solid", "wire", "xray"):
        vp.set_shading(mode)
        shots[mode] = _rgb(vp.render_to_image(320, 240)).astype(float)
    bg = shots["solid"][2, 2]
    hit = np.abs(shots["solid"] - bg).sum(-1) > 30
    eye = vp.camera.eye()
    d = np.asarray(vp.camera.target) - eye
    t = GF.ray_hit(live, eye, d / np.linalg.norm(d))
    assert (t is not None) == bool(hit[120, 160])
    assert hit.mean() > 0.05
    assert np.abs(shots["wire"] - shots["solid"]).mean() > 3
    assert np.abs(shots["xray"] - shots["solid"]).mean() > 3
    vp.close()


def test_a_high_slope_bound_leaves_no_holes(vk_app):
    """A post on a plate, seen past the post: rays that skim it used up their steps when the field's slope bound was
    high (a filter's is about 20), and the plate behind it was missing."""
    from types import SimpleNamespace

    pytest.importorskip("splatchar")
    from scipy import ndimage

    from orrunfx.app import field_store as GF
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "slab", {"size": [0.4, 0.25, 0.08]})
    e.create_node("field_cylinder", "post", {"radius": 0.06, "height": 0.3, "center": [0, 0, 0.1]})
    e.create_node("field_boolean", "both", {"mode": "union"})
    e.connect("slab", "field", "both", "a")
    e.connect("post", "field", "both", "b")
    f = e.field("both")
    if f is None:
        pytest.skip("field nodes need the character core")
    shots = []
    for lip in (1.0, 21.0):
        live = GF.live_field("both", f)
        live.packed = {**live.packed, "lip": lip}
        live.lip = lip
        vp = _view(size=(320, 240))
        vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
        vp.show_grid = False
        vp.overlay_field = live
        vp.camera.target = np.array([0.0, 0.0, 0.05])
        vp.camera.distance = 0.8
        vp.camera.yaw, vp.camera.pitch = 0.52, 0.52
        vp.set_shading("solid")
        shots.append(_rgb(vp.render_to_image(320, 240)).astype(float))
        vp.close()
    differ = np.abs(shots[0] - shots[1]).sum(-1) > 30
    assert not ndimage.binary_opening(differ, np.ones((3, 3))).any()  # outline pixels may flip; a hole is an area


def test_outlines_are_clean(vk_app):
    """A box's outline against the same view at four times the size: pixels half covered were drawn whole, and
    normals that point a little away were turned round, so outlines were rows of light and dark specks (28 levels off
    on average; about 4 now)."""
    from types import SimpleNamespace

    pytest.importorskip("splatchar")
    from scipy import ndimage

    from orrunfx.app import field_store as GF
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "b", {"size": [0.4, 0.25, 0.08]})
    f = e.field("b")
    if f is None:
        pytest.skip("field nodes need the character core")
    live = GF.live_field("b", f)

    def shot(k):
        vp = _view(size=(320 * k, 240 * k))
        vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
        vp.show_grid = False
        vp.overlay_field = live
        vp.camera.target = np.zeros(3)
        vp.camera.distance = 0.8
        vp.camera.yaw, vp.camera.pitch = 0.52, 0.52
        vp.set_shading("solid")
        img = _rgb(vp.render_to_image(320 * k, 240 * k)).astype(float)
        vp.close()
        return img

    fine = shot(4).reshape(240, 4, 320, 4, 3).mean((1, 3))
    solid = np.abs(fine - fine[0, 0]).sum(-1) > 30
    rim = ndimage.binary_dilation(solid, iterations=2) & ~ndimage.binary_erosion(solid, iterations=2)
    off = np.abs(shot(1) - fine).mean(-1)[rim]
    assert rim.sum() > 1000 and off.mean() < 8 and np.percentile(off, 95) < 45


def test_rendered_path_traces_the_displayed_field(vk_app):
    """Rendered: Orrun Render's Slang path tracer draws the displayed field (its brick store read as the
    renderer's BrickSet); a still view keeps asking for frames while it converges."""
    from types import SimpleNamespace

    pytest.importorskip("splatchar")
    from orrunfx.app import field_store as GF
    from orrunfx.app import view_modes as VM

    f = _field_engine().field("cut")
    if f is None:
        pytest.skip("field nodes need the character core")
    live = GF.live_field("cut", f, fine=False)
    from orrunfx.app.vk.rendered import register

    before = VM.renderer()
    VM.register_renderer(None)
    vp = _view(size=(160, 120))
    assert register() and VM.renderer() is not None  # make_viewport registers Rendered for the Vulkan view
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.overlay_field = live
    vp.camera.target = np.array([0.0, 0.0, 0.5])
    vp.camera.distance = 2.2
    vp.set_shading("solid")
    solid = _rgb(vp.render_to_image(160, 120)).astype(float)
    vp.set_shading("rendered")
    a = _rgb(vp.render_to_image(160, 120)).astype(float)
    assert vp.wants_frames()
    for _ in range(4):
        b = _rgb(vp.render_to_image(160, 120)).astype(float)
    assert np.abs(a - solid).mean() > 3  # its own look, not Solid's
    hit = np.abs(solid - solid[2, 2]).sum(-1) > 30
    assert b[hit].mean() > 10  # the object is lit
    vp.set_shading("solid")
    assert vp._rendered.sv is None  # stop() lets the renderer go
    VM.register_renderer(before)
    vp.close()


def test_a_still_mesh_keeps_its_gpu_buffers(vk_app, monkeypatch):
    """A displayed mesh keeps its normals and GPU buffers per cooked result: a repaint uploads nothing."""
    from orrunfx.app import character_view as CV
    from orrunfx.app import geo_overlay as O
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("grid", "g", {"size": [1, 1, 0], "rows": 30, "columns": 30})
    m = O.build(e.geometry("g"), "g")
    vp = _view(size=(320, 240))
    vp.set_shading("solid")
    vp.overlay_display = m
    first = _rgb(vp.render_to_image())
    made = []
    R = vp._raster
    real = R.static_buffer
    monkeypatch.setattr(R, "static_buffer", lambda *a, **k: (made.append(1), real(*a, **k))[1])
    monkeypatch.setattr(CV, "vertex_normals", lambda *a, **k: made.append("normals"))
    again = _rgb(vp.render_to_image())
    assert not made
    assert np.array_equal(first, again)
    vp.close()


def test_backdrop_copies_and_device_loss_rebuild(vk_app):
    """The glass stage gets small copies of the frame (backdrop_sink); a lost device is rebuilt and the next
    picture comes from the new one."""
    from orrunfx.scene.presets import fluid_tank_gate

    vp = _view(size=(320, 240))
    vp.set_scene(fluid_tank_gate())
    got = []
    vp.backdrop_sink = got.append
    vp.repaint()
    vk_app.processEvents()
    assert got and got[-1].width() == max(2, round(320 * vp.devicePixelRatioF()) // 16)
    before = vp.render_to_image(64, 48)
    vp._rebuild()  # what a device-lost error triggers
    after = vp.render_to_image(64, 48)
    assert vp._raster is not None and _rgb(after).shape == _rgb(before).shape
    vp.close()


def test_heatmap_temperature_colours_a_box_per_vertex(vk_app):
    """Heatmap > Temperature: a box with hot samples on one side shows a colour gradient; with no thermal data it is
    the flat no-data grey (docs/plans/sim-heat-map.md)."""
    from types import SimpleNamespace

    from orrunfx import thermal as TH
    from orrunfx.app.worker import Snapshot

    box = SimpleNamespace(name="crate", position=(0.0, 0.0, 0.5), half_extents=(0.4, 0.4, 0.4), solver="rigid")
    scene = SimpleNamespace(tank=None, rigid_boxes=[box], fluids=[])
    bodies = np.array([[0.0, 0.0, 0.5, 0, 0, 0, 1.0]], np.float32)
    pts = TH.box_samples(bodies[0][:3], bodies[0][3:], box.half_extents)
    kelvin = (TH.AMBIENT + 600.0 * np.clip((pts[:, 0] + 0.4) / 0.8, 0, 1)).astype(np.float32)  # hot at +x

    def shot(snap):
        vp = _view(size=(320, 240))
        vp.set_scene(scene)
        vp.set_snapshot(snap)
        vp.set_shading("heatmap")
        vp.set_heat("temperature")
        vp.set_view("front")
        vp.camera.target = np.array([0.0, 0.0, 0.5])
        vp.camera.distance = 3.0
        a = _rgb(vp.render_to_image(320, 240))
        vp.close()
        return a

    hot = shot(Snapshot(0, 0.0, bodies=bodies, thermal={"rigid:crate": (pts, kelvin)}))
    flat = shot(Snapshot(0, 0.0, bodies=bodies))
    def ends(a):  # the box's colour at its left and right ends in the middle row, found against the backdrop
        row = a[120].astype(float)
        xs = np.nonzero(np.abs(row - a[2, 2]).sum(-1) > 40)[0]
        assert len(xs) > 30
        w = max(3, len(xs) // 8)
        return row[xs[:w]].mean(0), row[xs[-w:]].mean(0)

    left, right = ends(hot)
    assert np.abs(left - right).sum() > 60  # cold (purple) one side, hot (yellow) the other
    assert np.abs(hot.astype(float) - flat).mean() > 2  # without thermal data the box stays the no-data grey


def test_character_shows_its_files_colours(vk_app):
    """An imported body's look: a colour per point in Solid and Lit, its see-through triangles left out, Wire and
    Color as before."""
    from types import SimpleNamespace

    from orrunfx.app.worker import Snapshot

    pts = np.array([[-0.5, 0, 0], [0, 0, 0], [0.5, 0, 0], [-0.5, 0, 1], [0, 0, 1], [0.5, 0, 1]], np.float32)
    pts = np.concatenate([pts, pts[:, :] - np.float32([0, 0.05, 0])])  # a second sheet in front: see-through
    quad = lambda a, b, c, d: [(a, b, c), (a, c, d)]  # noqa: E731
    tris = np.array(quad(0, 1, 4, 3) + quad(1, 2, 5, 4) + quad(6, 8, 11, 9), np.int32)
    rgb = np.array([[200, 40, 40]] * 12, np.uint8)
    rgb[[2, 5]] = 40, 40, 200
    look = SimpleNamespace(rgb=rgb, live=lambda t: t[:4])
    vp = _view(size=(400, 300))
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "mesh"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": pts, "triangles": tris}, "surfels": None,
                                                        "source": "core", "look": look}}))
    vp.camera.yaw, vp.camera.pitch = -np.pi / 2, 0.0
    vp.frame_all()
    got = {}
    for mode in ("solid", "lit", "color"):
        vp.set_shading(mode)
        a = _rgb(vp.render_to_image(400, 300))
        got[mode] = a
    # by hue: Lit is darker than Solid
    reds = {m: int(((a[..., 0] > 2 * a[..., 1]) & (a[..., 0] > 2 * a[..., 2]) & (a[..., 0] > 30)).sum())
            for m, a in got.items()}  # fmt: skip
    blues = {m: int(((a[..., 2] > 2 * a[..., 1]) & (a[..., 2] > 1.5 * a[..., 0]) & (a[..., 2] > 30)).sum())
             for m, a in got.items()}  # fmt: skip
    print(reds, blues)
    assert min(reds["solid"], reds["lit"]) > 2000 and min(blues["solid"], blues["lit"]) > 300
    assert reds["color"] < 500
    vp.close()


def _overlay(what: str):
    from orrunfx.app.geo_overlay import OverlayMesh

    a = np.float32([[-1, 0, 0.5], [1, 0, 0.5]])
    white = np.ones((1, 3), np.float32)
    return OverlayMesh(points=a, label="fx", **{"lines": {"lines": a, "line_rgb": white}, "fibres": {"fibres": a, "fibre_rgb": white},
                                                "boxes": {"boxes": a}, "crosses": {"crosses": a, "cross_rgb": white}}[what])


@pytest.mark.parametrize("what", ["lines", "fibres", "boxes", "crosses"])
@pytest.mark.parametrize("vulkan", [True, False])
def test_every_part_of_an_effect_is_drawn_and_framed(vk_app, monkeypatch, vulkan, what):
    """Hair, boxes and coloured points of an Effect Output, and the coloured lines of a template node, on both viewports."""
    from orrunfx.scene.scene import Scene

    from orrunfx.app.viewport import Viewport
    from orrunfx.app.vk.viewport import VulkanViewport

    cls = VulkanViewport if vulkan else Viewport
    vp = cls()
    vp.scene = Scene()
    try:
        drawn = []
        if vulkan:
            monkeypatch.setattr(vp, "_thick", lambda pts, *a, **k: drawn.append(len(pts)))
        else:
            monkeypatch.setattr(vp, "_segments", lambda p, pts, *a, **k: drawn.append(len(pts)))
            monkeypatch.setattr(vp, "_draw_handles", lambda *a: None)

        def count():
            drawn.clear()
            vp._draw_overlay_lines() if vulkan else vp._draw_overlay(None, 400, 300)
            return sum(drawn)

        none = count()
        vp.overlay_effects = (_overlay(what),)
        assert count() > none
        lo, hi = vp.scene_bounds()
        assert lo[0] <= -1 and hi[0] >= 1
        vp.overlay_effects = ()
        vp.overlay_templates = [_overlay(what)]
        if what != "fibres":
            assert count() > none
    finally:
        vp.close()


def test_effect_faces_are_drawn_beside_a_displayed_field(vk_app, monkeypatch):
    from orrunfx.app.vk.viewport import VulkanViewport

    vp = VulkanViewport()
    try:
        monkeypatch.setattr(vp, "_draw_field", lambda: True)
        seen = []
        monkeypatch.setattr(vp, "_overlay_mesh_faces", lambda m, tag: seen.append(m))
        fx, shown = _overlay("lines"), _overlay("boxes")
        vp.overlay_display, vp.overlay_effects = shown, (fx,)
        vp._draw_overlay_faces()
        assert any(m is fx for m in seen) and not any(m is shown for m in seen)
    finally:
        vp.close()


@pytest.mark.parametrize("shading", ["solid", "lit"])
def test_a_forest_of_copies_looks_like_its_trees(vk_app, monkeypatch, shading):
    """More copies than can be made real are drawn as copies: the same picture as real ones, in colours of their own."""
    from orrunfx.app import geo_overlay as O
    from orrunfx.core import instances as I
    from orrunfx.core.geometry import Geometry

    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    P = np.concatenate([np.column_stack([0.3 * np.cos(a), 0.3 * np.sin(a), 0 * a + z]) for z in (0.0, 1.0)])
    q = np.arange(12)
    T = np.concatenate([np.column_stack([q, (q + 1) % 12, 12 + (q + 1) % 12]), np.column_stack([q, 12 + (q + 1) % 12, 12 + q])])
    post = Geometry.from_polys(P, T)
    post.set_attrib("prim", "material", np.full(len(T), "wood", object), type="string")
    x, y = np.meshgrid(np.arange(6) - 2.5, np.arange(6) - 2.5)
    turn = np.array([[0.8, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, -0.3, 1.0]])
    many = I.make(Geometry.from_points(np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()])), [post], np.zeros(36, int), turn)
    got = []
    for limit in (10, 1_000_000):
        monkeypatch.setattr(O, "MAX_DRAW_TRIS", limit)
        monkeypatch.setattr(O, "MAX_WIRED", 0)
        vp = _view()
        vp.show_grid = False
        vp.set_shading(shading)
        vp.overlay_display = O.build(many)
        assert (vp.overlay_display.copies is not None) == (limit == 10)
        vp.camera.target = np.array([0.0, 0.0, 0.5])
        vp.camera.distance = 9.0
        got.append(_rgb(vp.render_to_image()))
        vp.close()
    assert np.ptp(got[0].reshape(-1, 3), axis=0).max() > 60
    assert np.abs(got[0] - got[1]).mean() < 1.5


@pytest.mark.parametrize("mode", ["lit", "solid"])
def test_window_sheets_are_smooth_and_hidden_by_what_stands_in_front(vk_app, mode):
    """A window's faces: lines thinner than a pixel stay whole and even, and an object in front covers them."""
    from types import SimpleNamespace

    from orrunfx.app.geo_overlay import OverlayMesh

    def strip(z, half):
        pts = np.float32([[-1, 0, z - half], [1, 0, z - half], [1, 0, z + half], [-1, 0, z + half]])
        return pts, np.uint32([[0, 1, 2], [0, 2, 3]]), np.full((4, 3), 255, np.uint8), 1.0

    vp = _view(size=(400, 300))
    try:
        vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
        vp.set_shading(mode)
        vp.camera.yaw, vp.camera.pitch, vp.camera.distance = -np.pi / 2 + 0.25, 0.12, 4.0
        vp.camera.target = np.array([0.0, 0.0, 0.5])
        none = _rgb(vp.render_to_image(400, 300))
        thin = OverlayMesh()
        thin.sheets = [strip(0.5, 0.004)]  # about 0.7 pixels thick, and slanted by the view
        vp.overlay_effects = (thin,)
        got = (_rgb(vp.render_to_image(400, 300)) - none).sum(-1).clip(0)[:, 150:250].sum(0)  # its light, column by column
        assert got.min() > 0 and got.std() / got.mean() < 0.15, (got.min(), got.std() / got.mean())
        y = 0.5 * np.sign(vp.camera.eye()[1])  # between the eye and the strip
        wall = OverlayMesh(points=np.float32([[-2, y, -1], [2, y, -1], [2, y, 2], [-2, y, 2]]), tris=np.uint32([[0, 1, 2], [0, 2, 3]]))
        vp.overlay_display, vp.overlay_effects = wall, ()
        covered = _rgb(vp.render_to_image(400, 300))
        vp.overlay_effects = (thin,)
        assert np.abs(covered - none).mean() > 3 and np.abs(_rgb(vp.render_to_image(400, 300)) - covered).max() <= 1
    finally:
        vp.close()


def test_window_sheets_over_rendereds_moving_frames_are_hidden_by_what_the_rays_hit(vk_app, monkeypatch):
    """Rendered's moving frames have no effects of their own and leave no depth: the camera rays' hits hide the window."""
    from types import SimpleNamespace

    from orrunfx.app.geo_overlay import OverlayMesh

    vp = _view(size=(400, 300))
    try:
        vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
        vp.set_shading("solid")
        vp.camera.yaw, vp.camera.pitch, vp.camera.distance = -np.pi / 2, 0.0, 4.0
        vp.camera.target = np.array([0.0, 0.0, 0.5])
        none = _rgb(vp.render_to_image(400, 300))
        m = OverlayMesh()
        m.sheets = [(np.float32([[-1, 0, 0], [1, 0, 0], [1, 0, 1], [-1, 0, 1]]), np.uint32([[0, 1, 2], [0, 2, 3]]), np.full((4, 3), 255, np.uint8), 1.0)]
        vp.overlay_effects = (m,)
        eye, to = np.asarray(vp.camera.eye(), float), np.array([0.0, 0.0, 0.5])
        hits = np.zeros((300, 400, 4), np.float32)
        hits[:, :200, :3], hits[:, 200:, :3] = eye + (to - eye) * 0.5, eye + (to - eye) * 1e5  # left: something nearer; right: the sky
        buf = vp._raster.static_buffer(hits.reshape(-1, 4))
        real = vp._draw_light_sheets
        monkeypatch.setattr(vp, "_draw_light_sheets", lambda: real(buf))
        got = np.abs(_rgb(vp.render_to_image(400, 300)) - none).sum(-1)
        assert got[:, :200].max() <= 3 and (got[:, 200:] > 60).sum() > 3000
    finally:
        vp.close()


def test_window_sheets_sit_right_in_every_view_beside(vk_app):
    """The views beside the main one start lower in the picture: their windows' own finer picture lands where they do."""
    import copy
    from types import SimpleNamespace

    from orrunfx.app.geo_overlay import OverlayMesh

    vp = _view(size=(600, 400))
    try:
        vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
        vp.set_shading("solid")
        vp.camera.yaw, vp.camera.pitch, vp.camera.distance = -np.pi / 2, 0.0, 4.0
        vp.camera.target = np.array([0.0, 0.0, 0.5])
        vp.side_cameras = [copy.deepcopy(vp.camera) for _ in range(2)]
        assert [p[1] > 0 for p in vp.panes()] == [False, False, True]
        none = _rgb(vp.render_to_image(600, 400))
        m = OverlayMesh()
        m.sheets = [(np.float32([[-0.4, 0, 0.3], [0.4, 0, 0.3], [0.4, 0, 0.7], [-0.4, 0, 0.7]]), np.uint32([[0, 1, 2], [0, 2, 3]]), np.full((4, 3), 255, np.uint8), 1.0)]
        vp.overlay_effects = (m,)
        got = np.abs(_rgb(vp.render_to_image(600, 400)) - none).sum(-1) > 60
        for x, y, w, h, *_ in vp.panes():
            rows, cols = np.nonzero(got[int(y) : int(y + h), int(x) : int(x + w)])
            assert len(rows) > 100 and abs(rows.mean() - h / 2) < 3 and abs(cols.mean() - w / 2) < 3, (x, y, w, h)
    finally:
        vp.close()


def test_lit_draws_the_moon_where_it_stands(vk_app):
    """The night sky (docs/plans/night-sky-and-move.md) through the view's camera, over a black world."""
    from orrunfx.look import Look, Moon, Night, World

    vp = _view(size=(480, 320))
    vp.set_shading("lit")
    vp.camera.target, vp.camera.pitch = np.array([0.0, 0.0, 2.0]), float(np.radians(-12.0))  # above the floor, looking up a little
    moon = Moon(surface="smooth", size=6.0, brightness=3.0, glow=0.0)
    eye, view, proj, _, _ = vp._camera(480, 320)
    f = -np.asarray(view)[2, :3]
    moon = Moon(surface="smooth", size=6.0, brightness=3.0, glow=0.0, azimuth=float(np.degrees(np.arctan2(f[0], f[1]))) + 5.0,
                elevation=float(np.degrees(np.arcsin(f[2]))) + 4.0)
    vp.set_look(Look(world=World(kind="const", color=(0.0, 0.0, 0.0)), night=Night(moons=(moon,), milky_way=0.0, faintest=4.0)))
    vp.render_to_image(480, 320)
    vp._film_pass.night.wait = True
    lum = _rgb(vp.render_to_image(480, 320)).mean(-1)
    p = np.asarray(proj) @ np.asarray(view) @ np.array([*(np.asarray(eye) + 1e5 * np.array(moon.towards())), 1.0])
    x, y = (p[0] / p[3] * 0.5 + 0.5) * 480, (0.5 - 0.5 * p[1] / p[3]) * 320
    ys, xs = np.nonzero(lum > 120)
    assert len(xs) > 200 and abs(xs.mean() - x) < 3 and abs(ys.mean() - y) < 3
    vp.close()
