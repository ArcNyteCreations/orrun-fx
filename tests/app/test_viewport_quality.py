# SPDX-License-Identifier: GPL-3.0-or-later
"""Lit viewport quality (Tora, Dec 12: jagged, "tearing" mesh edges; hard to tell if shaders work):
multisampled scene, shadow offset that follows scene size, metals, vsync and Shader Check."""

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app import shader_check as SC
from orrunfx.app.gl_film import msaa_samples, shadow_offset


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_msaa_samples_capped_by_the_gpu(monkeypatch):
    monkeypatch.delenv("ORRUNFX_MSAA", raising=False)
    assert msaa_samples(32) == 8
    assert msaa_samples(4) == 4
    assert msaa_samples(1) == 0 and msaa_samples(0) == 0
    monkeypatch.setenv("ORRUNFX_MSAA", "0")
    assert msaa_samples(32) == 0
    monkeypatch.setenv("ORRUNFX_MSAA", "nonsense")
    assert msaa_samples(32) == 8


def test_shadow_offset_follows_the_size_of_a_shadow_texel():
    small, big = shadow_offset(1.0, 2048), shadow_offset(50.0, 2048)
    assert big == pytest.approx(
        small * 50
    )  # a town-sized scene gets a bigger offset: no acne
    assert shadow_offset(10.0, 4096) == pytest.approx(shadow_offset(10.0, 2048) / 2)
    assert shadow_offset(1.0, 2048) < 0.002  # small props keep contact shadows


def test_shader_check_rack_sits_in_front_of_the_scene_on_the_ground():
    lo, hi = np.array([-2.0, -1.0, 0.0]), np.array([3.0, 2.0, 2.5])
    rack = SC.layout(lo, hi, ground=0.0)
    assert [n for n, _, _ in rack] == list(SC.MATERIALS)
    from orrunfx.look import LIBRARY

    assert all(n in LIBRARY for n in SC.MATERIALS)
    for _, c, r in rack:
        assert c[1] + r < lo[1]  # never inside or behind the scene
        assert c[2] == pytest.approx(r)  # resting on the floor
    cs = np.array([c for _, c, _ in rack])
    d = np.linalg.norm(cs[:, None] - cs[None], axis=-1) + np.eye(len(cs)) * 1e9
    assert d.min() > 2 * rack[0][2]  # no two spheres touch
    blo, bhi = SC.bounds(rack)
    assert (bhi - blo)[0] >= hi[0] - lo[0] - 1e-9 or (bhi - blo)[0] >= 1.4
    assert SC.layout(None, None)  # an empty scene still gets a rack


def test_uv_sphere_is_a_unit_sphere():
    v, n = SC.uv_sphere(16, 8)
    assert v.shape[1] == 3 and len(v) % 3 == 0
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(v, n)


def test_default_surface_format_has_vsync():
    from orrunfx.app.gl_viewport import gl_format

    assert gl_format().swapInterval() == 1


def _grab(app, vp):
    for _ in range(3):
        app.processEvents()
    img = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGB32)
    return (
        np.frombuffer(img.constBits(), np.uint8)
        .reshape(img.height(), img.width(), 4)[..., :3]
        .astype(int)
    )


def test_gl_lit_edges_are_antialiased_and_shader_check_draws(app, monkeypatch):
    pytest.importorskip("OpenGL")
    from orrunfx.app.gl_viewport import GLViewport, gl_available
    from orrunfx.scene.presets import destruction_gate

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context on this platform")

    shots = {}
    for msaa, size in (
        ("0", (420, 300)),
        ("8", (420, 300)),
        ("ss", (420, 300)),
        ("ref", (840, 600)),
    ):
        monkeypatch.setenv("ORRUNFX_MSAA", msaa if msaa in ("0", "8") else "8")
        monkeypatch.setenv("ORRUNFX_SUPERSAMPLE", "1" if msaa == "ss" else "0")
        vp = GLViewport()
        vp.resize(*size)
        vp.show()
        vp.set_scene(destruction_gate())
        vp.set_shading("lit")
        vp.frame_all()
        shots[msaa] = (_grab(app, vp), vp.film.samples if vp.film is not None else None)
        if msaa == "8" and vp.film is not None:
            plain = shots[msaa][0]
            vp.set_shader_check(True)
            vp.frame_all()
            checked = _grab(app, vp)
            assert (
                np.abs(checked - plain).mean() > 1.0
            )  # the spheres (and their labels) are there
        assert vp.ready and vp.error is None
        vp.close()
    if shots["8"][1] is None:
        pytest.skip("no float render targets for Lit on this GPU")
    assert shots["0"][1] == 0
    if shots["8"][1] < 2:
        pytest.skip("this GPU has no multisample float targets")
    # against a 2x supersampled reference, MSAA edges are closer than single-sampled (FXAA) ones
    ref = shots["ref"][0]
    ref = ref.reshape(300, 2, 420, 2, 3).mean((1, 3))
    gy, gx = np.gradient(ref.sum(-1))
    edges = np.hypot(gx, gy) > 40
    err = {k: np.abs(shots[k][0] - ref)[edges].mean() for k in ("0", "8", "ss")}
    assert edges.sum() > 100
    print("edge error vs 2x reference", err)
    assert err["8"] < err["0"] * 0.85, err
    assert err["ss"] < err["8"], err  # supersampling on top smooths further


def test_window_shader_check_action_and_search(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(settings=None)
    w.set_shader_check(True)
    assert w.viewport.shader_check and w.act_shader_check.isChecked()
    assert w.viewport.shading in ("lit", "solid")
    assert "Turn Shader Check off" in [e.title for e in w.palette_entries()]
    w.act_shader_check.setChecked(False)
    assert not w.viewport.shader_check
    w.close()


def test_two_sided_shading_mirrors_instead_of_flipping():
    """A hard `N = -N` where the smooth normal turns away from the eye draws a stair-stepped line
    inside triangles that no MSAA can smooth (the "tearing" Tora saw where cloth meets a body)."""
    from orrunfx.app import gl_film, gl_viewport

    for src in (gl_film.LIT_FS, gl_viewport._MESH_FS):
        assert "N = -N" not in src
        assert "dFdx(wpos)" in src
