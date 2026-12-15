# SPDX-License-Identifier: GPL-3.0-or-later
"""Software OpenGL for PCs without an OpenGL 3.3 driver (app/soft_gl.py): the brick viewport runs on Qt's own
Mesa llvmpipe there. The Windows test draws a field with it in a child process (forced with ORRUNFX_GL=software,
so it runs on a GPU runner too)."""

import os
import subprocess
import sys
import textwrap

import pytest

from orrunfx.app import soft_gl


def test_only_windows_switches_opengl(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert soft_gl.choose() == "system"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("ORRUNFX_GL", "hardware")
    assert soft_gl.choose() == "system"


def test_a_failed_probe_means_software(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("ORRUNFX_GL", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    dll = tmp_path / "opengl32sw.dll"
    dll.write_bytes(b"x")
    monkeypatch.setattr(soft_gl, "qt_software_dll", lambda: dll)
    used = []
    monkeypatch.setattr(soft_gl, "use_software", lambda d: used.append(d) or True)
    monkeypatch.setattr(soft_gl, "probe", lambda: (2, 1))  # Windows' Basic Display Adapter: OpenGL 1.1 / 2.1
    assert soft_gl.choose() == "software" and used == [dll]
    monkeypatch.setattr(soft_gl, "probe", lambda: (4, 6))
    assert soft_gl.choose() == "hardware" and (tmp_path / "OrrunFX" / "softgl" / "gl-ok").is_file()
    monkeypatch.setattr(soft_gl, "probe", lambda: None)  # a passed probe is remembered: no child process
    assert soft_gl.choose() == "hardware"


def test_the_probe_reports_a_version():
    pytest.importorskip("PySide6")
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        pytest.skip("the probe makes an on-screen context: no display here")
    v = soft_gl.probe()
    assert v is not None  # the child printed its "gl MAJOR.MINOR" line (0.0: no context at all)


DRAW = textwrap.dedent("""
    import os, sys
    import numpy as np
    from orrunfx.app import soft_gl
    assert soft_gl.choose() == "software", "software OpenGL was not loaded"
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    from orrunfx.app.gl_viewport import GLViewport, gl_available, gl_format
    from PySide6.QtGui import QOpenGLContext, QOffscreenSurface
    ctx = QOpenGLContext(); ctx.setFormat(gl_format())
    made = ctx.create()
    info = f"created={made} version={ctx.format().version()} profile={ctx.format().profile()}"
    if made:
        surf = QOffscreenSurface(); surf.setFormat(ctx.format()); surf.create()
        if ctx.makeCurrent(surf):
            f = ctx.functions()
            info += f" renderer={f.glGetString(0x1F01)} gl={f.glGetString(0x1F02)}"
            ctx.doneCurrent()
    plain = QOpenGLContext()
    info += f" | default context: created={plain.create()} version={plain.format().version()}"
    info += f" profile={plain.format().profile()} QT_OPENGL_DLL={os.environ.get('QT_OPENGL_DLL')}"
    print(info)
    assert gl_available(), "no OpenGL 3.3 from Mesa: " + info
    from orrunfx.app import gl_field as GF
    from orrunfx.core.commands import Engine
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "center": [0, 0, 0.5]})
    v = GLViewport()
    v.resize(400, 300)
    v.show()
    v.camera.frame(np.array([-0.7, -0.5, 0.2]), np.array([0.7, 0.5, 0.8]))
    app.processEvents()
    v.overlay_field = GF.live_field("hull", e.field("hull"), fine=False)
    for mode in ("solid", "wire", "xray", "lit"):
        v.shading = mode
        img = v.grabFramebuffer()
        assert v.field_pass_error is None, v.field_pass_error
        print(mode, img.width(), img.height())
    print("ok")
""")


QT_ONLY = textwrap.dedent("""
    from PySide6.QtGui import QGuiApplication, QOpenGLContext
    app = QGuiApplication([])
    from orrunfx.app.gl_viewport import gl_format
    for fmt in (gl_format(), None):
        c = QOpenGLContext()
        if fmt is not None:
            c.setFormat(fmt)
        print("qt software:", c.create(), c.format().version(), c.format().profile())
""")


@pytest.mark.skipif(sys.platform != "win32", reason="software OpenGL is switched on only on Windows")
def test_the_brick_viewport_draws_with_software_opengl():
    if soft_gl.qt_software_dll() is None:
        pytest.skip("this Qt has no opengl32sw.dll")
    # the real window platform: CI runs Qt "offscreen", which has no OpenGL at all
    env = dict(os.environ, ORRUNFX_GL="software", QT_QPA_PLATFORM="windows", QT_LOGGING_RULES="qt.qpa.gl=true",
               QT_FORCE_STDERR_LOGGING="1")
    r = subprocess.run([sys.executable, "-c", DRAW], capture_output=True, text=True, timeout=600, env=env)
    if not (r.returncode == 0 and "ok" in r.stdout):
        # for comparison: Qt's own software path (it loads opengl32sw.dll itself; PyOpenGL isn't involved here)
        qt_env = dict(env, ORRUNFX_GL="hardware", QT_OPENGL="software")
        q = subprocess.run([sys.executable, "-c", QT_ONLY], capture_output=True, text=True, timeout=120, env=qt_env)
        pytest.fail(r.stdout[-2000:] + r.stderr[-5000:] + "\n--- Qt software alone ---\n" + q.stdout + q.stderr[-3000:])
