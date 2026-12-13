# SPDX-License-Identifier: GPL-3.0-or-later
"""MatCap shading, cavity and outline in Solid mode (Tora, Dec 12: renders make form hard to read)."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from orrunfx.app import matcap as MC


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_every_matcap_is_a_shaded_sphere():
    for name in MC.NAMES:
        img = MC.image(name, 128)
        assert img.shape == (128, 128, 3) and img.dtype == np.uint8
        lum = img.astype(float).mean(axis=2)
        assert lum.std() > 8, f"{name} is too flat to show form"
    clay = MC.image("Clay", 128).astype(float).mean(axis=2)
    assert clay[30, 30] > clay[100, 100] + 25  # lit from the upper left, shadow lower right


def test_lookup_matches_the_gpu_image_and_normals_show_direction():
    rgb = MC.lookup("Normals", np.array([[1.0, 0, 0.01], [0, 1.0, 0.01], [0, 0, 1.0]]))
    assert rgb[0, 0] > rgb[0, 2]  # +x is red
    assert rgb[1, 1] > rgb[1, 0]  # +y is green
    assert rgb[2, 2] > 0.7  # facing the camera is blue
    flipped = MC.lookup("Clay", np.array([[0.2, 0.3, -0.9]]))
    assert np.allclose(flipped, MC.lookup("Clay", np.array([[0.2, 0.3, 0.9]])))


def test_software_viewport_shades_by_matcap(app):
    from orrunfx.app.viewport import Viewport

    v = Viewport()
    n = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    v.set_shading("solid")
    studio = v.solid_shade(n, 0.4, 1.0)
    v.set_solid(light="matcap", matcap="Clay")
    clay = v.solid_shade(n, 0.4, 1.0)
    assert np.isfinite(clay).all() and not np.allclose(clay, studio)
    v.set_solid(light="flat")
    assert np.allclose(v.solid_shade(n, 0.4, 1.0), 1.0)
    v.set_shading("lit")  # options only apply in Solid
    assert np.allclose(v.solid_shade(n, 0.4, 1.0), studio)
    with pytest.raises(ValueError):
        v.set_solid(matcap="Gold Leaf")
    with pytest.raises(ValueError):
        v.set_solid(light="sunset")
    v.close()


def test_window_menu_settings_and_search(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    from orrunfx.app.prefs import Preferences

    s = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    prefs = Preferences(tmp_path / "prefs.json")
    w = MainWindow(settings=s, prefs=prefs)
    w.set_shading("lit")
    labels = [a.text() for a in w.solid_menu().actions()]
    assert {"Studio", "MatCap", "Flat", "Cavity", "Outline"} <= set(labels)
    w.set_solid(light="matcap", matcap="Red Wax", cavity=True)
    assert w.viewport.shading == "solid"  # picking a Solid option shows Solid
    assert w.viewport.matcap == "Red Wax" and w.viewport.cavity
    assert "Red Wax" in w.notice_label.text()
    titles = [e.title for e in w.palette_entries()]
    assert "MatCap: Chrome" in titles and "Turn cavity off" in titles
    w.close()
    again = Preferences(tmp_path / "prefs.json")  # the Solid options are kept in the preferences file
    again.load()
    w2 = MainWindow(settings=s, prefs=again)
    assert (w2.viewport.solid_light, w2.viewport.matcap, w2.viewport.cavity, w2.viewport.outline) == \
        ("matcap", "Red Wax", True, False)
    w2.close()


def test_command_line_shading(app):
    from orrunfx.app.__main__ import apply_shading, parse
    from orrunfx.app.main_window import MainWindow

    assert parse(["--shading", "matcap:Jade"]).shading == "matcap:Jade"
    w = MainWindow()
    apply_shading(w, "matcap")
    v = w.viewport
    assert (v.shading, v.solid_light, v.matcap, v.cavity, v.outline) == ("solid", "matcap", "Clay", True, True)
    apply_shading(w, "debug")
    assert v.shading == "debug"
    for bad in ("matcap:Gold", "toon"):
        with pytest.raises(SystemExit):
            apply_shading(w, bad)
    w.close()


def test_offscreen_preview_defaults_to_matcap(tmp_path):
    from PySide6.QtGui import QImage

    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.render import preview

    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    preview.render_scene(e, width=320, path=tmp_path / "m.png")
    preview.render_scene(e, width=320, path=tmp_path / "s.png", shading="studio")
    a, b = QImage(str(tmp_path / "m.png")), QImage(str(tmp_path / "s.png"))
    assert not a.isNull() and a.size() == b.size() and a != b
    with pytest.raises(CommandError):
        preview.render_scene(e, width=320, shading="wax")


def test_gl_matcap_cavity_and_outline_change_the_picture(app):
    pytest.importorskip("OpenGL")
    from orrunfx.app.gl_viewport import GLViewport, gl_available
    from orrunfx.scene.presets import destruction_gate

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context on this platform")
    vp = GLViewport()
    vp.resize(360, 260)
    vp.show()
    vp.set_scene(destruction_gate())
    vp.set_shading("solid")

    def grab():
        app.processEvents()
        img = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGB32)
        return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)[..., :3].astype(int)

    studio = grab()
    vp.set_solid(light="matcap", matcap="Clay")
    clay = grab()
    vp.set_solid(cavity=True, outline=True)
    fx = grab()
    assert vp.ready and vp.error is None
    assert np.abs(clay - studio).mean() > 1.0
    if vp.solid_fx is None:
        pytest.skip(f"no off-screen target for cavity: {getattr(vp, 'solid_fx_error', '')}")
    assert np.abs(fx - clay).mean() > 0.2  # edges lit, outlines drawn
    assert np.abs(fx - clay).mean() < 30  # ...but the same scene, still there
    vp.close()
