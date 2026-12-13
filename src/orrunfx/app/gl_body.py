# SPDX-License-Identifier: GPL-3.0-or-later
"""Character bodies in the GL viewport: one set of GPU buffers per body, uploaded only when the body changed.

Each paint used to upload every character's points, normals and triangles again, through one shared buffer set,
once per pass that draws characters (solid, film, Compare's second half), and recomputed nothing only because
normals were memoised. A posed body now keeps its own buffers: a paint that draws the same mesh again (the
camera orbits, a handle highlights, a second pass) uploads nothing, a new pose uploads points and normals into
the buffers it already has (``glBufferSubData`` when the size holds) and the triangles go up once per topology.

Nothing here needs Qt: ``egl_context`` makes a headless OpenGL 3.3 core context so the Pose tool's drag bench
(``orrunfx.app.drag_bench``) can time this exact path on a GPU pod with no display.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

from .character_view import vertex_normals


class _Body:
    __slots__ = ("bufs", "idx", "n_idx", "n_pts", "normals", "pts_ref", "tri_ref", "vao")

    def __init__(self):
        self.vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao)
        self.bufs = GL.glGenBuffers(2)
        for loc in (0, 1):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.bufs[loc])
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        self.idx = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.idx)  # part of the VAO's state
        GL.glBindVertexArray(0)
        self.pts_ref = self.tri_ref = None  # the arrays uploaded, held so their ids can never be reused
        self.n_pts = self.n_idx = 0
        self.normals = None

    def free(self) -> None:
        GL.glDeleteBuffers(2, self.bufs)
        GL.glDeleteBuffers(1, [self.idx])
        GL.glDeleteVertexArrays(1, [self.vao])


class BodyBuffers:
    """GPU buffers for the posed bodies drawn in one GL context, keyed by name. ``bind(name, mesh)`` makes the
    body's VAO current (uploading only what changed since the last call) and returns its index count.
    A mesh is ``{"points": (V, 3), "triangles": (T, 3)}``; a change is a new points or triangles array object
    (posing always makes new arrays; the uploaded ones are held, so an id is never mistaken for another's)."""

    def __init__(self):
        self.bodies: dict[str, _Body] = {}
        self.uploads = 0  # vertex uploads since made (tests and the bench count them)

    def bind(self, name: str, mesh: dict) -> int:
        b = self.bodies.get(name)
        if b is None:
            b = self.bodies[name] = _Body()
        GL.glBindVertexArray(b.vao)
        pts, tris = mesh["points"], mesh["triangles"]
        if b.tri_ref is not tris:
            t = np.ascontiguousarray(tris, np.uint32)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, t.nbytes, t, GL.GL_STATIC_DRAW)
            b.tri_ref, b.n_idx, b.pts_ref = tris, int(t.size), None  # new topology: normals change too
        if b.pts_ref is not pts:
            p = np.ascontiguousarray(pts, np.float32)
            b.normals = vertex_normals(p, tris)
            same = len(p) == b.n_pts
            for loc, data in ((0, p), (1, b.normals)):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, b.bufs[loc])
                if same:
                    GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, data.nbytes, data)
                else:
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
            b.pts_ref, b.n_pts = pts, len(p)
            self.uploads += 1
        return b.n_idx

    def keep_only(self, names) -> None:
        """Free the buffers of bodies no longer drawn (call with a current context)."""
        for n in [n for n in self.bodies if n not in names]:
            self.bodies.pop(n).free()

    def free(self) -> None:
        self.keep_only(())


def egl_context(width: int = 16, height: int = 16):
    """A headless OpenGL 3.3 core context made current on this thread (EGL: the first GPU device, else the
    default display). Needs ``PYOPENGL_PLATFORM=egl`` set before OpenGL is first imported. Returns
    (display, context, vendor string); raises RuntimeError when no context can be made."""
    import ctypes

    from OpenGL import EGL

    def _display():
        try:
            from OpenGL.EGL.EXT.device_base import eglQueryDevicesEXT
            from OpenGL.EGL.EXT.platform_base import eglGetPlatformDisplayEXT
            from OpenGL.EGL.EXT.platform_device import EGL_PLATFORM_DEVICE_EXT

            devs = (EGL.EGLDeviceEXT * 8)()
            n = EGL.EGLint()
            if eglQueryDevicesEXT(8, devs, ctypes.pointer(n)) and n.value:
                for i in range(n.value):
                    d = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devs[i], None)
                    if d:
                        yield d
        except Exception:  # noqa: BLE001, S110 - no device extension: fall back to the default display
            pass
        yield EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)

    why = "no EGL display"
    for dpy in _display():
        major, minor = EGL.EGLint(), EGL.EGLint()
        try:
            if not EGL.eglInitialize(dpy, ctypes.pointer(major), ctypes.pointer(minor)):
                continue
        except Exception as e:  # noqa: BLE001 - PyOpenGL raises on EGL errors
            why = f"eglInitialize: {e}"
            continue
        cfg_attr = (EGL.EGLint * 13)(EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT, EGL.EGL_RED_SIZE, 8,
                                     EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8, EGL.EGL_DEPTH_SIZE, 24,
                                     EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT, EGL.EGL_NONE)  # fmt: skip
        cfg = EGL.EGLConfig()
        n = EGL.EGLint()
        if not EGL.eglChooseConfig(dpy, cfg_attr, ctypes.pointer(cfg), 1, ctypes.pointer(n)) or n.value < 1:
            why = "no pbuffer OpenGL config"
            continue
        surf = EGL.eglCreatePbufferSurface(dpy, cfg, (EGL.EGLint * 5)(EGL.EGL_WIDTH, width, EGL.EGL_HEIGHT,
                                                                       height, EGL.EGL_NONE))  # fmt: skip
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        ctx_attr = (EGL.EGLint * 7)(EGL.EGL_CONTEXT_MAJOR_VERSION, 3, EGL.EGL_CONTEXT_MINOR_VERSION, 3,
                                    EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                    EGL.EGL_NONE)  # fmt: skip
        ctx = EGL.eglCreateContext(dpy, cfg, EGL.EGL_NO_CONTEXT, ctx_attr)
        if not ctx or not EGL.eglMakeCurrent(dpy, surf, surf, ctx):
            why = "could not make an OpenGL 3.3 core context current"
            continue
        vendor = f"{GL.glGetString(GL.GL_VENDOR).decode()} | {GL.glGetString(GL.GL_RENDERER).decode()}"
        return dpy, ctx, vendor
    raise RuntimeError(why)


__all__ = ["BodyBuffers", "egl_context", "vertex_normals"]
