# SPDX-License-Identifier: GPL-3.0-or-later
"""The Render window: what it shows is what the files hold."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("OpenEXR")
pytest.importorskip("orrunrender")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.render import layers as L  # noqa: E402
from orrunfx.render import picture as P  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _read(path):
    return np.rint(P.read_png(path) * 255).astype(int)


def _files(tmp, name="a", gain=1.0, size=(300, 520)):
    """An EXR as a render writes it (light, depth, normals, objects) and its picture."""
    from orrunrender import aov

    h, w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    light = np.stack([x / w * 3.0, y / h, 0.2 + 0 * x], -1) * np.float32(gain)
    ls = aov.Layers(w, h, "srgb")
    ls.passes["Combined"] = (np.concatenate([light, np.ones((h, w, 1), np.float32)], -1), "RGBA")
    ls.passes["Depth"] = ((1.0 + x / 100.0)[..., None], "Z")
    ls.passes["Normal"] = (np.stack([0 * x, 0 * x + 1, 0 * x], -1), "XYZ")
    exr, png = tmp / f"{name}.exr", tmp / f"{name}.png"
    aov.write_blender_exr(exr, ls)
    look = {"view": "AgX", "display": "sRGB", "exposure": 0.5, "options": {}}
    P.write(png, P.to_display(light, "AgX", 0.5))
    return str(png), str(exr), look, light


def _open(app, *renders):
    from orrunfx.app.render_view import RenderView

    v = RenderView()
    v.resize(1100, 640)
    v.show()
    for n, (png, exr, look, _light) in enumerate(renders):
        v.add(png, exr, look, f"render {n}")
        wait_until(lambda n=n: v.slots[n] is not None and v.canvas.a is v.slots[n]["picture"], 60, pump=app.processEvents)
    pic = v.current()["picture"]
    wait_until(lambda: all(pic.held(k) for k in pic.beside()), 60, pump=app.processEvents)
    return v


def test_layers_hold_the_files_numbers(tmp_path):
    png, exr, look, light = _files(tmp_path)
    r = L.Rendered(exr, look)
    assert r.layers() == ["Combined", "Depth", "Normal"] and (r.width, r.height) == (520, 300)
    assert np.array_equal(r.layer("Combined")[..., :3], light) and r.letters("Normal") == "XYZ"
    r.layer("Depth")
    got = r.pixel("Combined", 200, 100)
    assert got["values"]["R"] == light[100, 200, 0] and got["depth"] == pytest.approx(3.0)
    assert r.pixel("Combined", 520, 0) is None
    # shown at rest: the same picture the render wrote
    a = P.whole_numbers(L.shown(r, "Combined", r.layer("Combined")), 8)
    assert np.array_equal(a, _read(png)[..., :3])
    r.close()
    with pytest.raises(L.LayerError):
        r.layer("Depth")


def test_cryptomatte_names_what_is_under_the_pointer(tmp_path):
    from orrunrender import aov

    name = "Crate"
    h = aov.crypto_hash(name)
    val = np.frombuffer(np.uint32(h).tobytes(), np.float32)[0]
    ls = aov.Layers(4, 4, "srgb")
    ls.passes["Combined"] = (np.ones((4, 4, 4), np.float32), "RGBA")
    ranks = np.zeros((4, 4, 2, 2), np.float32)
    ranks[1, 2, 0] = val, 1.0
    ls.crypto["CryptoObject"] = (ranks, {name: f"{h:08x}"})
    aov.write_blender_exr(tmp_path / "c.exr", ls)
    r = L.Rendered(tmp_path / "c.exr")
    assert r.layers() == ["Combined"]
    for k in r.beside():
        r.layer(k)
    assert r.object_at(2, 1) == {"Object": "Crate"} and r.object_at(0, 0) == {}


def test_window_shows_zooms_and_reads(app, tmp_path):
    first = _files(tmp_path)
    v = _open(app, first)
    c = v.canvas
    c.zoom_to(1.0)
    c.origin = QPointF(10.0, 10.0)
    img = c.grab().toImage()
    want = _read(first[0])
    if c.devicePixelRatioF() == 1.0:
        for x, y in ((5, 5), (257, 255), (400, 290)):  # across tiles too
            q = img.pixelColor(10 + x, 10 + y)
            assert (q.red(), q.green(), q.blue()) == tuple(want[y, x, :3])
    # the place under the pointer stays put while zooming
    at = QPointF(210.0, 110.0)
    was = c.pixel_at(at)
    c.zoom_to(8.0, at)
    assert c.pixel_at(at) == was == (200, 100)
    text = v.pixel_text(was)
    assert "X 200  Y 199" in text and f"R {first[3][100, 200, 0]:.4g}" in text and "3.000 m" in text
    # exposure and gamma are for looking; the picture's own come back
    v.exposure_box.setValue(1.0)
    up = c.whole(4096)
    assert np.allclose(up, P.to_display(first[3], "AgX", 1.5), atol=1e-6)
    v.view_box.setCurrentText("Raw")
    assert np.allclose(c.whole(4096), P.to_display(first[3], "Raw", 1.5), atol=1e-6)
    v.reset_look()
    assert np.allclose(c.whole(4096), P.to_display(first[3], "AgX", 0.5), atol=1e-6)
    for name in ("Depth", "Normal"):
        v.layer_box.setCurrentText(name)
        wait_until(lambda n=name: c.layer == n, 60, pump=app.processEvents)
        c.grab()
    assert np.allclose(c.whole(4096)[0, 0], (0.5, 1.0, 0.5))
    v.layer_box.setCurrentText("Combined")
    v.channel_box.setCurrentText("Red")
    one = c.whole(4096)
    assert np.array_equal(one[..., 0], one[..., 2])
    v.channel_box.setCurrentText("Color")
    out = v.save_as(str(tmp_path / "saved.png"))
    assert np.array_equal(_read(out)[..., :3], want[..., :3])
    assert open(v.save_as(str(tmp_path / "all.exr")), "rb").read() == open(first[1], "rb").read()
    v.release()
    v.close()


def test_slots_and_comparing(app, tmp_path):
    a, b = _files(tmp_path, "a"), _files(tmp_path, "b", 0.5)
    v = _open(app, a, b)
    assert v.at == 1 and v.with_box.currentText() == "Slot 1"
    c = v.canvas
    c.fit()
    for mode in ("Side by Side", "Difference", "Wipe"):
        v.compare_box.setCurrentText(mode)
        wait_until(lambda m=mode: c.mode == m, 60, pump=app.processEvents)
        c.grab()
    c.zoom_to(1.0)
    c.origin, c.split = QPointF(0.0, 0.0), 0.5
    img = c.grab().toImage()
    if c.devicePixelRatioF() == 1.0:  # left of the line the shown slot, right of it the other
        for x, png in ((200, b[0]), (300, a[0])):
            q = img.pixelColor(x, 150)
            assert (q.red(), q.green(), q.blue()) == tuple(_read(png)[150, x, :3])
    QTest.keyClick(v, Qt.Key.Key_1)
    assert v.at == 0
    QTest.keyClick(v, Qt.Key.Key_J)
    assert v.at == 1
    # the next render over the same files leaves the slots as they were
    before = v.slots[0]["picture"].layer("Combined").copy()
    _files(tmp_path, "a", 0.1)
    v.slots[0]["picture"].rest()
    assert np.array_equal(v.slots[0]["picture"].layer("Combined"), before)
    for n in range(2, 9):
        v.add(*b[:3], "more")
        wait_until(lambda n=n: v.at == n % 8, 60, pump=app.processEvents)
    assert v.at == 0 and all(v.slots) and v.count == 9
    v.release()
    v.close()


def test_pictures_and_nonsense(app, tmp_path):
    png, _exr, _look, _light = _files(tmp_path)
    r = L.Rendered(png)
    assert np.array_equal(P.whole_numbers(L.shown(r, "Combined", r.layer("Combined")), 8), _read(png)[..., :3])
    from orrunfx.app.render_view import RenderView

    v = RenderView()
    (tmp_path / "bad.exr").write_bytes(b"no picture")
    v.add(str(tmp_path / "bad.exr"), str(tmp_path / "bad.exr"), None, "x")
    wait_until(lambda: "Open the file" in v.info.text(), 60, pump=app.processEvents)
    assert v.current() is None and v.save_as("x.png") is None
    v.canvas.grab()
    v.release()
    v.close()


def test_menu_opens_it(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(end_frame=2)
    w.act_view_render.trigger()
    assert w.render_view is not None and w.render_view.isVisible()
    w.close()
    assert w.render_view.results.closed
