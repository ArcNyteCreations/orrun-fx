# SPDX-License-Identifier: GPL-3.0-or-later
"""A field's paint in the ordinary views (docs/plans/everyday-interface.md, A1): the packed tiles read as the store does,
a brush stroke sends only what it changed, and Solid and Material show the paint."""

import numpy as np
import pytest

pytest.importorskip("splatchar")

from orrunfx.app import paint_view as PV  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

RED, BLUE = [0.8, 0.02, 0.02], [0.02, 0.05, 0.8]
TOP = np.array([[0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def painted():
    """(engine, field with one red stroke over the top, the same with a blue one added)."""
    pytest.importorskip("slangpy")
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device for the paint kernels")
    e = Engine()
    e.create_node("field_box", "crate", {"size": [1.0, 1.0, 1.0], "center": [0, 0, 0.5]})
    r = e.paint_stroke("crate", [[-0.3, -0.2, 1.0], [0.3, -0.2, 1.0]], 0.08, color=RED, roughness=0.15, metal=1.0)
    first = e.field(r["node"])
    assert PV.of_field(first) is not None  # shown before the second stroke
    e.paint_stroke(r["node"], [[-0.3, 0.2, 1.0], [0.3, 0.2, 1.0]], 0.08, color=BLUE, layer=0)
    return e, first, e.field(r["node"])


def test_the_packed_paint_reads_like_the_store(painted):
    _e, _first, f = painted
    pack = PV.of_field(f)
    assert pack is not None and pack.painted
    store = pack.stores[0]
    rng = np.random.default_rng(3)
    p = np.concatenate([np.c_[rng.uniform(-0.45, 0.45, (60, 2)), np.ones(60)], [[0, -0.2, 1.0], [0, 0.2, 1.0]]])
    n = np.repeat(TOP, len(p), 0)
    want = store.sample("colour", p, n)[:, :3]
    want = want / 255.0 if want.max() > 1.5 else want
    got = np.array([PV.read(pack, a, b)["colour"] for a, b in zip(p, n, strict=True)])
    assert np.abs(got - want).max() < 0.02
    assert got[-2][0] > 0.7 > 0.3 > got[-2][2] and got[-1][2] > 0.7 > 0.4 > got[-1][0]
    mark = PV.read(pack, p[-2], n[0])
    assert mark["roughness"] == pytest.approx(0.15, abs=0.03) and mark["metal"] == pytest.approx(1.0, abs=0.03)


def test_a_stroke_changes_a_few_runs_of_the_pack_before(painted):
    _e, first, second = painted
    a, b = PV.of_field(first), PV.of_field(second)
    assert b.before is not None and b.before() is a and b.keys is a.keys
    fresh = PV.pack(list(zip(b.stores, [np.eye(4)[:3]] * len(b.stores), strict=True)), True)
    sent = 0
    for c in PV.CHANNELS:
        t = a.texels[c].copy()
        for start, n in b.runs.get(c, ()):
            t[start:start + n] = b.texels[c][start:start + n]
            sent += n
        assert np.array_equal(t, b.texels[c]) and np.array_equal(b.texels[c], fresh.texels[c])
    assert 0 < sent < 0.4 * sum(len(b.texels[c]) for c in PV.CHANNELS)


def test_a_field_without_paint_has_no_pack():
    e = Engine()
    e.create_node("field_box", "crate", {"size": [1.0, 1.0, 1.0]})
    assert PV.of_field(e.field("crate")) is None


def test_solid_and_material_show_the_paint(painted):
    from types import SimpleNamespace

    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import field_store as GF
    from orrunfx.app.vk.viewport import VulkanViewport

    _app = QApplication.instance() or QApplication([])
    vp = VulkanViewport()
    vp.resize(320, 240)
    vp.show()
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], liquid_bodies=[]))
    vp.show_grid = False
    vp.camera.target, vp.camera.distance, vp.camera.pitch = np.array([0.0, 0.0, 1.0]), 2.2, 1.2

    def marks(field, mode):
        vp.overlay_field = GF.live_field("crate", field, fine=False)
        vp.set_shading(mode)
        img = vp.render_to_image(320, 240).convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(240, img.bytesPerLine())[:, :960].reshape(240, 320, 3).astype(int)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        return int(((r > g + 50) & (r > b + 50)).sum()), int(((b > g + 40) & (b > r + 40)).sum())

    _e, first, second = painted
    try:
        for mode in ("solid", "lit"):
            red, blue = marks(first, mode)
            assert red > 150 and blue < 20, (mode, red, blue)
            red, blue = marks(second, mode)  # the second stroke goes up as an update of the first's buffers
            assert red > 150 and blue > 150, (mode, red, blue)
        assert marks(second, "xray")[0] < 20
    finally:
        vp.close()
