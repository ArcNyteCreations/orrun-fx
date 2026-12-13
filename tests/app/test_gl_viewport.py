# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU viewport tests. Need an OpenGL 3.3 context (a GPU, or Mesa under Xvfb); skipped otherwise."""

import numpy as np
import pytest

pytest.importorskip("OpenGL")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.gl_viewport import look_at, perspective  # noqa: E402


def test_look_at_puts_target_on_negative_z():
    eye = np.array([1.0, -2.0, 1.5])
    v = look_at(eye, (0.0, 0.0, 0.0))
    p = v @ np.array([0.0, 0.0, 0.0, 1.0])
    assert p[0] == pytest.approx(0) and p[1] == pytest.approx(0) and p[2] == pytest.approx(-np.linalg.norm(eye))


def test_perspective_maps_near_and_far_to_clip_range():
    m = perspective(1.0, 1.5, 0.1, 10.0)
    for z, ndc in ((-0.1, -1.0), (-10.0, 1.0)):
        c = m @ np.array([0, 0, z, 1.0])
        assert c[2] / c[3] == pytest.approx(ndc)


def _quat_z_to(n):
    """wxyz rotations whose local z is each unit normal n (shortest arc from +z)."""
    n = np.asarray(n, np.float64)
    q = np.concatenate([1.0 + n[:, 2:3], -n[:, 1:2], n[:, 0:1], np.zeros((len(n), 1))], axis=1)
    flip = q[:, 0] < 1e-6  # n = -z: half a turn about x
    q[flip] = (0.0, 1.0, 0.0, 0.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _store(centres, normals, radius, rgb, positions="f32", rot=None, scale=None):
    """Surfels as the compact SplatStore the character solver hands the viewport."""
    from orrunfx.core.splatstore import SplatStore

    k = len(centres)
    scale = np.tile(np.float32([radius, radius, 0.0]), (k, 1)) if scale is None else scale
    return SplatStore.pack(centres, scale, _quat_z_to(normals) if rot is None else rot,
                           np.tile(np.float32(rgb), (k, 1)), np.ones(k, np.float32), positions=positions)


@pytest.fixture(scope="module")
def gl_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.gl_viewport import gl_available

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context on this platform")
    return app


def test_renders_scene(gl_app):
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    pts = np.array([[0.6, 0.3, 0.2]], np.float32)
    vp.set_snapshot(Snapshot(0, 0.0, points=pts, speeds=np.zeros(1, np.float32)))
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None
    # the centre particle is drawn in the fluid colour (blue dominant), not the backdrop
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    assert c.blue() > 120 and c.blue() > c.red()
    vp.close()


def test_renders_character_mesh_and_surfels_side_by_side(gl_app):
    from types import SimpleNamespace

    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot

    # a closed box "body" and a ball of skin-coloured surfels at the same place
    c = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.2, 0.2) for z in (0.8, 1.2)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([t for a, b, cc, d in quads for t in ((a, b, cc), (a, cc, d))], np.int32)
    rng = np.random.default_rng(0)
    n = rng.normal(size=(3000, 3)).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    sf = _store(n * 0.2 + np.float32([0, 0, 1.0]), n, 0.03, (0.9, 0.3, 0.2))
    vp = GLViewport()
    vp.resize(600, 300)
    vp.show()
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "compare"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": c, "triangles": tris},
                                                        "surfels": sf, "source": "core"}}))
    vp.frame_all()
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None
    ratio = img.width() / 600
    left = img.pixelColor(int(150 * ratio), int(150 * ratio))  # clay: grey, red ~ green ~ blue
    right = img.pixelColor(int(450 * ratio), int(150 * ratio))  # the surfels' albedo: red dominant
    assert abs(left.red() - left.blue()) < 40 and left.red() > 60
    assert right.red() > right.green() + 40
    vp.close()


def _splat_image(gl_app, store):
    from types import SimpleNamespace

    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot

    vp = GLViewport()
    vp.resize(300, 300)
    vp.show()
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "surfels"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": None, "surfels": store, "source": "core"}}))
    vp.set_view("front")
    vp.camera.target = np.array([0.0, 0.0, 1.0])
    vp.camera.distance = 3.0
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None
    a = np.array([[img.pixelColor(x, y).red() - img.pixelColor(x, y).blue() for x in range(0, img.width(), 2)]
                  for y in range(0, img.height(), 2)])
    vp.close()
    return a > 60  # the splat's red against the grey backdrop


@pytest.mark.parametrize("positions", ["f32", "q16"])
def test_splat_records_decode_on_the_gpu(gl_app, positions):
    """The shader decodes the 20-byte records: a long thin splat whose long axis is turned 90 degrees in its
    plane stands upright (rotation, both scales), in its own red (albedo), at its place (f32 or 16-bit)."""
    # facing the front camera (-y), long axis local x turned to world z: a tall, thin red ellipse
    q_face = _quat_z_to(np.array([[0.0, -1.0, 0.0]]))[0]
    turn = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # 90 degrees about local z

    def mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    rot = np.array([mul(q_face, turn)])
    from orrunfx.app import character_view as CV

    n_world = CV.surfel_arrays(_store(np.float32([[0, 0, 1.0]]), None, 0, (0.9, 0.1, 0.1), rot=rot,
                                      scale=np.float32([[0.3, 0.05, 0.0]])))["normals"][0]
    assert abs(abs(n_world[1]) - 1.0) < 1e-3  # facing the camera
    extra = np.float32([[5.0, 5.0, 5.0], [-5.0, -5.0, -5.0]])  # far off screen: a big chunk box for q16
    centres = np.concatenate([np.float32([[0.0, 0.0, 1.0]]), extra])
    rots = np.concatenate([rot, np.tile(rot, (2, 1))])
    scales = np.float32([[0.3, 0.05, 0.0], [0.01, 0.01, 0.0], [0.01, 0.01, 0.0]])
    mask = _splat_image(gl_app, _store(centres, None, 0, (0.9, 0.1, 0.1), positions, rot=rots, scale=scales))
    ys, xs = np.nonzero(mask)
    assert len(ys) > 20
    tall, wide = np.ptp(ys), np.ptp(xs)
    assert tall > 3 * wide  # sigma 0.3 up, 0.05 across: 6 to 1
    h, w = mask.shape
    assert abs(ys.mean() - h / 2) < 0.05 * h and abs(xs.mean() - w / 2) < 0.05 * w  # at its place


@pytest.mark.parametrize("shading", ["solid", "lit"])
def test_renders_cloth_in_fabric_colours_from_both_sides(gl_app, shading):
    from orrunfx.app import cloth_view as CLV
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene("cloth_gate")
    e.set_panel("tunic", "front", material="denim")
    e.set_seam_stitch("tunic", 0, style="leather_cord")  # stitches and fasteners draw in every pass too
    e.add_fastener("tunic", "front", [0.3, 0.3], kind="stud")
    cloth = CLV.gather(e)
    assert cloth["tunic"]["stitches"] and cloth["tunic"]["fasteners"]
    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    vp.set_scene(e.scene)
    vp.set_snapshot(Snapshot(0, 0.0, cloth=cloth))
    vp.set_shading(shading)
    vp.frame_all()
    for view in ("front", "side"):  # the front panel faces you, then the cloth is seen edge on from the side
        vp.set_view(view)
        gl_app.processEvents()
        img = vp.grabFramebuffer()
        assert vp.ready and vp.error is None
    vp.set_view("front")
    vp.camera.yaw += np.pi  # from behind: back faces must still be lit, never black
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    # the far side is in the sun's shadow in Lit, so dimmer there, but still lit by the sky
    assert max(c.red(), c.green(), c.blue()) > (60 if shading == "solid" else 30)
    vp.close()


def _fluid_view(gl_app, shading):
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = GLViewport()
    vp.resize(480, 320)
    vp.show()
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
    g = np.stack(np.meshgrid(*[np.linspace(lo[i] + 0.05, (hi[i] - 0.05) if i < 2 else lo[2] + 0.2, 14)
                               for i in range(3)], indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    vp.set_snapshot(Snapshot(0, 0.0, points=g, speeds=np.zeros(len(g), np.float32)))
    vp.set_shading(shading)
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    a = np.array([[img.pixelColor(x, y).getRgb()[:3] for x in range(0, img.width(), 4)]
                  for y in range(0, img.height(), 4)], float)
    return vp, a


def test_lit_is_the_default_and_draws_a_film_frame(gl_app):
    vp, lit = _fluid_view(gl_app, "lit")
    assert vp.shading == "lit" and vp.film is not None, vp.film_error
    # a real picture: a range of tones, nothing blown out or black across the frame, no NaN holes
    lum = lit.mean(-1)
    assert 25 < lum.mean() < 170
    assert lum.std() > 8
    assert (lum < 2).mean() < 0.02 and (lum > 253).mean() < 0.02
    # the water reads as water: somewhere it is clearly bluer than it is red
    assert ((lit[..., 2] - lit[..., 0]) > 25).mean() > 0.01
    vp.close()


def test_shading_modes_look_different(gl_app):
    frames = {}
    for mode in ("solid", "lit", "debug"):
        vp, frames[mode] = _fluid_view(gl_app, mode)
        assert vp.shading == mode
        vp.close()
    assert np.abs(frames["lit"] - frames["solid"]).mean() > 3
    with pytest.raises(ValueError):
        vp.set_shading("teapot")


def test_lit_falls_back_to_solid_without_float_targets(gl_app):
    vp, _ = _fluid_view(gl_app, "solid")
    vp.film = None  # what initializeGL leaves when the GPU cannot render to float textures
    vp.set_shading("lit")
    assert vp.shading == "solid"
    vp.close()


def test_light_fits_the_tank():
    from orrunfx.app.gl_film import light_radius, ortho

    c, r = light_radius((0, 0, 0), (1.0, 0.4, 0.5), 3.0)
    assert np.allclose(c, (0.5, 0.2, 0.25)) and r >= np.linalg.norm((1.0, 0.4, 0.5)) / 2
    c, r = light_radius(None, None, 3.0)
    assert r == 3.0
    m = ortho(-1, 1, -1, 1, 0.1, 10)
    assert np.allclose(m @ np.array([1, 1, -10, 1.0]), (1, 1, 1, 1))


def test_streams_a_huge_displayed_cloud(gl_app, monkeypatch):
    """The GPU viewport picks a huge cloud's points from its streamed LOD per camera, like the software one."""
    from orrunfx.app import geo_overlay as O
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.core import stream
    from orrunfx.core.geometry import Geometry

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 10_000)
    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    vp.overlay_display = O.build(Geometry.from_points(np.random.default_rng(3).random((40_000, 3))), "scatter")
    vp.grabFramebuffer()
    assert vp.overlay_display.stream.wait(60)
    for _ in range(3000):  # the poll timer repaints until the camera's points land, then stops
        gl_app.processEvents()
        if vp._stream_poll is None and vp.overlay_display.stream_key is not None:
            break
        if vp.overlay_display.stream_pick is not None:
            vp.overlay_display.stream_pick.result(30)
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None and not img.isNull()
    assert 0 < len(vp.overlay_display.crosses) <= O.MAX_CROSSES
    vp.close()
    stream.forget()


def test_a_still_mesh_repaints_without_cpu_work_and_gpu_wires_match(gl_app, monkeypatch):
    """A displayed mesh keeps its normals and GL buffers per cooked result, and wires are widened in a geometry
    shader: a 2M-triangle mesh cost ~2.1 s of CPU per repaint (normals 0.57 s, CPU wire quads 1.54 s)."""
    from PySide6.QtGui import QImage

    from orrunfx.app import character_view as CV
    from orrunfx.app import geo_overlay as O
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("grid", "g", {"size": [1, 1, 0], "rows": 30, "columns": 30})
    m = O.build(e.geometry("g"), "g")

    def shot(gpu):
        vp = GLViewport()
        vp.resize(320, 240)
        vp.show()
        vp.shading = "solid"
        vp.overlay_display = m
        gl_app.processEvents()
        vp.grabFramebuffer()
        if vp.error:
            pytest.skip(vp.error)
        if not gpu:
            vp.p_wide = None
        calls = []
        monkeypatch.setattr(CV, "vertex_normals", lambda *a, **k: calls.append("normals"))
        real = O.thick_line_tris
        monkeypatch.setattr(O, "thick_line_tris", lambda *a, **k: (calls.append("thick"), real(*a, **k))[1])
        vp.update()
        img = vp.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
        monkeypatch.undo()
        vp.close()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        return a[:, : img.width() * 3].astype(int), calls

    gpu, calls = shot(True)
    assert "normals" not in calls, "normals are worked out once per cooked result"
    cpu, cpu_calls = shot(False)
    if "thick" in calls:  # no geometry shaders on this GL: the CPU path is the only one
        return
    assert "thick" in cpu_calls  # the fallback still draws wires
    assert np.mean(np.abs(gpu - cpu)) < 1.0  # the GPU widens wires to the same shape as the CPU did


def test_streams_a_huge_displayed_mesh_with_colourful_points(gl_app, monkeypatch):
    """A huge mesh is drawn from its streamed mesh LOD (faces with flat normals) and knows its whole box; a
    coloured cloud draws its crosses per colour group."""
    from orrunfx.app import geo_overlay as O
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.core import stream
    from orrunfx.core.geometry import Geometry

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_TRIS", 2_000)
    r = c = 60
    u, v = np.meshgrid(np.linspace(0, 1, c), np.linspace(0, 1, r))
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    mesh = Geometry.from_polys(np.stack([u.ravel(), v.ravel(), 0.1 * np.sin(6 * u.ravel())], 1),
                               np.stack([i, i + 1, i + c + 1, i + c], -1).reshape(-1, 4))
    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    vp.overlay_display = O.build(mesh, "terrain")
    vp.grabFramebuffer()
    assert vp.overlay_display.stream.wait(60)
    for _ in range(3000):
        gl_app.processEvents()
        if vp._stream_poll is None and vp.overlay_display.stream_key is not None:
            break
        if vp.overlay_display.stream_pick is not None:
            vp.overlay_display.stream_pick.result(30)
    m = vp.overlay_display
    assert vp.error is None and 0 < len(m.tris) <= O.MAX_STREAM_TRIS and len(m.normals) == len(m.points)
    np.testing.assert_allclose(m.box[1] - m.box[0], [1.0, 1.0, 0.2], atol=0.02)  # Frame All: the whole mesh
    g = Geometry.from_points(np.random.default_rng(3).random((500, 3)))
    g.set_attrib("point", "Cd", np.random.default_rng(4).random((500, 3)))
    vp.overlay_display = O.build(g, "colours")
    assert not vp.grabFramebuffer().isNull() and vp.error is None
    vp.close()
    stream.forget()
