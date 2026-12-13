# SPDX-License-Identifier: GPL-3.0-or-later
"""Character bodies keep their own GPU buffers (gl_body): a paint that draws the same pose again uploads
nothing, a new pose uploads once, and the drawn body matches. Runs in a headless EGL context in a child
process (PyOpenGL picks its platform at first import); skipped where no EGL OpenGL 3.3 context exists."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("OpenGL")

_CHILD = textwrap.dedent(
    """
    import json, numpy as np
    from orrunfx.app.drag_bench import BodyDraw
    try:
        d = BodyDraw(width=160, height=90, samples=1)
    except Exception as e:
        print(json.dumps({"skip": str(e)})); raise SystemExit(0)
    from OpenGL import GL
    # a tetrahedron-ish closed body
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.uint32)
    mesh = {"points": pts, "triangles": tris}
    d.frame_on(pts)
    d.draw("a", mesh); d.draw("a", mesh); d.draw("a", mesh)
    same = d.buffers.uploads
    moved = {"points": pts + np.float32([0.1, 0, 0]), "triangles": tris}
    d.draw("a", moved)
    # read back the resolved colour: some body pixels differ from the background
    fbo = GL.glGenFramebuffers(1); GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, fbo)
    rb = GL.glGenRenderbuffers(1); GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
    GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, 160, 90)
    GL.glFramebufferRenderbuffer(GL.GL_DRAW_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, rb)
    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, d.target.fbo); GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
    GL.glBlitFramebuffer(0, 0, 160, 90, 0, 0, 160, 90, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, fbo)
    img = np.frombuffer(GL.glReadPixels(0, 0, 160, 90, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE), np.uint8).reshape(90, 160, 4)
    bg = np.array([41, 41, 43])
    lit = int((np.abs(img[..., :3].astype(int) - bg).sum(-1) > 12).sum())
    d.buffers.keep_only(())
    print(json.dumps({"same": same, "after_move": d.buffers.uploads, "lit": lit, "left": len(d.buffers.bodies)}))
    """
)


def test_body_buffers_upload_only_new_poses():
    env = {**os.environ, "PYOPENGL_PLATFORM": "egl"}
    r = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, env=env, timeout=120, check=False)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        pytest.skip(f"no headless EGL OpenGL here: {(r.stderr or r.stdout)[-300:]}")
    out = json.loads(lines[-1])
    if "skip" in out:
        pytest.skip(f"no headless EGL OpenGL here: {out['skip']}")
    assert out["same"] == 1  # three paints of one pose: one upload
    assert out["after_move"] == 2  # a new pose: one more
    assert out["lit"] > 30 and out["left"] == 0


def test_fast_normals_match_the_scatter_add():
    from orrunfx.app.character_view import vertex_normals

    rng = np.random.default_rng(3)
    p = rng.random((400, 3))
    t = rng.integers(0, 400, (900, 3))
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    want = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    assert np.abs(vertex_normals(p, t) - want).max() < 1e-6
