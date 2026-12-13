# SPDX-License-Identifier: GPL-3.0-or-later
"""Solid shading extras for the GL viewport: cavity (ridges lighter, valleys darker) and object outlines.

Both work in screen space, as Blender's Solid mode does. The opaque scene is drawn into an off-screen
multisampled target that also stores each pixel's view-space normal; after resolving it, one full-screen
pass compares each pixel's normal and depth with its neighbours:

* curvature = how fast the normal turns across the pixel (positive on ridges and hard edges, negative in
  creases), which brightens edges and darkens dents, so form reads even under flat or matcap light;
* an outline wherever the surface jumps in depth or meets the background.

The pass also writes the scene's depth, so the grid, wires and handles drawn afterwards still hide behind
objects. MatCap and Flat lighting themselves live in the mesh shaders (gl_viewport) and need none of this.
"""

from __future__ import annotations

import numpy as np
from OpenGL import GL

_VS = """#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"""

_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform sampler2D colorTex; uniform sampler2D normalTex; uniform sampler2D depthTex;
uniform vec2 texel; uniform float px;
uniform int cavity; uniform float ridge; uniform float valley;
uniform int outline; uniform vec4 outlineColor;
uniform float near; uniform float far;
float lin(float d) { float z = d * 2.0 - 1.0; return 2.0 * near * far / (far + near - z * (far - near)); }
void main() {
    vec4 c = texture(colorTex, uv);
    vec4 n = texture(normalTex, uv);
    float d = texture(depthTex, uv).r;
    float z = lin(d);
    vec3 col = c.rgb;
    if (cavity == 1 && n.a > 0.5) {
        float curv = 0.0, wsum = 0.0;
        for (int s = 1; s <= 3; s++) {  // a few distances: fine detail and broader forms
            vec2 o = texel * px * float(s);
            vec4 r = texture(normalTex, uv + vec2(o.x, 0.0)), l = texture(normalTex, uv - vec2(o.x, 0.0));
            vec4 u = texture(normalTex, uv + vec2(0.0, o.y)), b = texture(normalTex, uv - vec2(0.0, o.y));
            float zr = lin(texture(depthTex, uv + vec2(o.x, 0.0)).r), zl = lin(texture(depthTex, uv - vec2(o.x, 0.0)).r);
            float zu = lin(texture(depthTex, uv + vec2(0.0, o.y)).r), zb = lin(texture(depthTex, uv - vec2(0.0, o.y)).r);
            float tol = 0.04 * z + 1e-4;  // ignore neighbours on another object far behind or in front
            float okx = r.a * l.a * step(abs(zr - zl), tol * 2.0 * float(s));
            float oky = u.a * b.a * step(abs(zu - zb), tol * 2.0 * float(s));
            float w = 1.0 / float(s);
            curv += w * (okx * (r.x - l.x) + oky * (u.y - b.y));
            wsum += w * 0.5 * (okx + oky);
        }
        curv = wsum > 0.0 ? curv / (2.0 * wsum) : 0.0;
        col += ridge * clamp(curv * 2.5, 0.0, 1.0) * (0.35 + 0.65 * col);
        col *= 1.0 - valley * clamp(-curv * 2.5, 0.0, 1.0) * 0.75;
    }
    if (outline == 1) {
        // anti-aliased: the share of a ring of 12 neighbours (1.25 px out) across an edge, so the line
        // fades in over a pixel instead of switching on and off pixel by pixel (no stair steps, no dashes)
        float edge = 0.0;
        for (int i = 0; i < 12; i++) {
            float a = float(i) * 0.5235988 + 0.2617994;
            vec2 o = texel * px * 1.25 * vec2(cos(a), sin(a));
            float na = texture(normalTex, uv + o).a;
            float zo = lin(texture(depthTex, uv + o).r);
            if (n.a > 0.5 && na < 0.5) edge += 1.0;  // the object's side of where it meets the background
            else if (n.a > 0.5) edge += smoothstep(0.04, 0.08, (zo - z) / z);  // the near side of a depth jump
        }
        edge = clamp(edge / 4.0, 0.0, 1.0);
        col = mix(col, outlineColor.rgb, edge * outlineColor.a);
    }
    gl_FragDepth = d;
    color = vec4(col, 1.0);
}"""


class SolidTargets:
    """Off-screen targets and the cavity/outline pass. ``begin(w, h)`` before drawing the opaque scene,
    ``finish(...)`` to put it on screen."""

    def __init__(self, compile_fn, samples: int = 4):
        self.prog = compile_fn(_VS, _FS)
        self.vao = GL.glGenVertexArrays(1)
        self.size = (0, 0)
        self.samples = min(samples, int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES)))
        self.ms_fbo = self.fbo = None
        self._ms_bufs: list[int] = []
        self.tex: list[int] = []

    def _free(self):
        if self.fbo is not None:
            GL.glDeleteFramebuffers(1, [self.fbo])
            GL.glDeleteTextures(len(self.tex), self.tex)
        if self.ms_fbo is not None:
            GL.glDeleteFramebuffers(1, [self.ms_fbo])
            GL.glDeleteRenderbuffers(len(self._ms_bufs), self._ms_bufs)
        self.ms_fbo = self.fbo = None
        self._ms_bufs, self.tex = [], []

    def _make(self, w, h):
        self._free()
        fmts = ((GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE), (GL.GL_RGBA16F, GL.GL_RGBA, GL.GL_FLOAT),
                (GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT))
        # resolved, single-sample textures the pass reads
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        self.tex = list(np.atleast_1d(GL.glGenTextures(3)))
        for i, (t, (internal, fmt, typ)) in enumerate(zip(self.tex, fmts, strict=True)):
            GL.glBindTexture(GL.GL_TEXTURE_2D, t)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, typ, None)
            for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_NEAREST)
            for k in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_CLAMP_TO_EDGE)
            att = GL.GL_DEPTH_ATTACHMENT if i == 2 else GL.GL_COLOR_ATTACHMENT0 + i
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, att, GL.GL_TEXTURE_2D, t, 0)
        GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("solid target incomplete")
        # multisampled targets the scene is drawn into, so edges stay smooth as in the plain Solid view
        if self.samples > 1:
            try:
                self.ms_fbo = GL.glGenFramebuffers(1)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.ms_fbo)
                self._ms_bufs = list(np.atleast_1d(GL.glGenRenderbuffers(3)))
                for i, (rb, (internal, _, _)) in enumerate(zip(self._ms_bufs, fmts, strict=True)):
                    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
                    GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, internal, w, h)
                    att = GL.GL_DEPTH_ATTACHMENT if i == 2 else GL.GL_COLOR_ATTACHMENT0 + i
                    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, att, GL.GL_RENDERBUFFER, rb)
                GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
                if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError("multisampled solid target incomplete")
            except Exception:  # noqa: BLE001 - draw without multisampling then
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glDeleteFramebuffers(1, [self.ms_fbo])
                if self._ms_bufs:
                    GL.glDeleteRenderbuffers(len(self._ms_bufs), self._ms_bufs)
                self.ms_fbo, self._ms_bufs, self.samples = None, [], 0
        self.size = (w, h)

    def begin(self, w: int, h: int) -> None:
        if self.size != (w, h):
            self._make(w, h)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.ms_fbo if self.ms_fbo is not None else self.fbo)
        GL.glViewport(0, 0, w, h)
        GL.glClearBufferfv(GL.GL_COLOR, 0, np.zeros(4, np.float32))
        GL.glClearBufferfv(GL.GL_COLOR, 1, np.zeros(4, np.float32))
        GL.glClearBufferfv(GL.GL_DEPTH, 0, np.ones(1, np.float32))

    def finish(self, target_fbo: int, x0: int, y0: int, near: float, far: float, px: float,
               cavity: bool, ridge: float, valley: float, outline: bool, outline_rgba) -> None:
        w, h = self.size
        if self.ms_fbo is not None:  # resolve the samples into the textures
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.ms_fbo)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.fbo)
            for i in (0, 1):
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0 + i)
                GL.glDrawBuffers(1, [GL.GL_COLOR_ATTACHMENT0 + i])
                GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
            GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
            GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glViewport(x0, y0, w, h)
        p = self.prog
        GL.glUseProgram(p)
        for i, name in enumerate(("colorTex", "normalTex", "depthTex")):
            GL.glActiveTexture(GL.GL_TEXTURE0 + i)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex[i])
            GL.glUniform1i(GL.glGetUniformLocation(p, name), i)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        u = lambda n: GL.glGetUniformLocation(p, n)
        GL.glUniform2f(u("texel"), 1.0 / w, 1.0 / h)
        GL.glUniform1f(u("px"), max(1.0, px))
        GL.glUniform1i(u("cavity"), int(cavity))
        GL.glUniform1f(u("ridge"), ridge)
        GL.glUniform1f(u("valley"), valley)
        GL.glUniform1i(u("outline"), int(outline))
        GL.glUniform4f(u("outlineColor"), *outline_rgba)
        GL.glUniform1f(u("near"), near)
        GL.glUniform1f(u("far"), far)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_ALWAYS)
        GL.glDisable(GL.GL_BLEND)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glDepthFunc(GL.GL_LESS)
