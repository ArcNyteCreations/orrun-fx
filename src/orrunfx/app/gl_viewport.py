# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU viewport (OpenGL 3.3 core).

Draws everything on the GPU: a gradient backdrop, an anti-aliased infinite
ground grid that fades with distance, the tank, lit rigid boxes with
selection outlines, and fluid particles as instanced sphere impostors
(per-pixel normals and depth, so they intersect boxes correctly) coloured by
speed. Millions of particles stay interactive.

Data is uploaded from the latest snapshot each frame. A later step maps
Warp's CUDA buffers straight into GL so nothing goes through the CPU.

Falls back to the software Viewport when OpenGL 3.3 is not available.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import character_view as CV
from . import cloth_view as ClothV
from . import geo_overlay as O
from . import matcap as MC
from . import shader_check as SC
from .gl_body import BodyBuffers
from .gl_film import FilmPipeline, light_radius
from .stage.selection import sel_colour
from . import view_modes as VM
from .theme import TOKENS
from .viewport import OrbitCamera, ViewportControls, quat_to_matrix

# --------------------------------------------------------------------------- shaders
_BG_VS = """#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.999, 1.0);
}"""
_BG_FS = """#version 330 core
in vec2 uv; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform vec3 top; uniform vec3 bottom;
void main() {
    float v = clamp(uv.y, 0.0, 1.0);
    vec3 c = mix(bottom, top, smoothstep(0.0, 1.0, v));
    // soft vignette
    vec2 d = uv - 0.5; c *= 1.0 - 0.35 * dot(d, d);
    color = vec4(c, 1.0);
    gnormal = vec4(0.0);
}"""

_GRID_VS = """#version 330 core
uniform mat4 viewProj; uniform vec3 centre; uniform float extent;
out vec3 world;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    world = vec3(centre.xy + c[gl_VertexID] * extent, 0.0);
    gl_Position = viewProj * vec4(world, 1.0);
}"""
_GRID_FS = """#version 330 core
in vec3 world; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform vec3 eye; uniform vec3 minor; uniform vec3 major; uniform float fade;
float lines(vec2 p, float step) {
    vec2 g = abs(fract(p / step - 0.5) - 0.5) / fwidth(p / step);
    return 1.0 - min(min(g.x, g.y), 1.0);
}
void main() {
    float a1 = lines(world.xy, 0.1);
    float a2 = lines(world.xy, 0.5);
    float d = length(world.xy - eye.xy);
    float f = exp(-pow(d / fade, 2.0));
    vec3 c = mix(minor, major, a2);
    float a = max(a1 * 0.55, a2) * f;
    // axis lines
    vec2 ax = abs(world.xy) / fwidth(world.xy);
    if (ax.y < 1.0) { c = vec3(0.85, 0.32, 0.38); a = max(a, (1.0 - ax.y) * f); }
    if (ax.x < 1.0) { c = vec3(0.26, 0.78, 0.55); a = max(a, (1.0 - ax.x) * f); }
    if (a < 0.01) discard;
    color = vec4(c, a);
    gnormal = vec4(0.0);
}"""

_LINE_VS = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 viewProj;
void main() { gl_Position = viewProj * vec4(pos, 1.0); }"""
_LINE_FS = """#version 330 core
layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal; uniform vec4 tint;
void main() { color = tint; gnormal = vec4(0.0); }"""

# Thick lines on the GPU: each segment (GL_LINES) becomes a screen-space quad ``width`` device pixels wide with
# square caps, cut at the camera plane: the same shape as geo_overlay.thick_line_tris, without the CPU work (a
# 2M-edge wireframe cost 1.5 s per repaint there; compiled-core measurement, Dec 13).
_WIDE_GS = """#version 330 core
layout(lines) in; layout(triangle_strip, max_vertices = 4) out;
uniform vec2 viewport; uniform float width;
void main() {
    vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
    const float near = 1e-5;
    if (a.w <= near && b.w <= near) return;
    if (a.w <= near) a = mix(a, b, (near - a.w) / (b.w - a.w));
    if (b.w <= near) b = mix(b, a, (near - b.w) / (a.w - b.w));
    vec3 na = a.xyz / a.w, nb = b.xyz / b.w;
    vec2 d = (nb.xy - na.xy) * viewport * 0.5;
    float l = length(d);
    d = l > 1e-9 ? d / l : vec2(1.0, 0.0);
    vec2 off = vec2(-d.y, d.x) * width / viewport, ext = d * width / viewport;
    na.xy -= ext; nb.xy += ext;
    gl_Position = vec4(na.xy - off, na.z, 1.0); EmitVertex();
    gl_Position = vec4(na.xy + off, na.z, 1.0); EmitVertex();
    gl_Position = vec4(nb.xy - off, nb.z, 1.0); EmitVertex();
    gl_Position = vec4(nb.xy + off, nb.z, 1.0); EmitVertex();
    EndPrimitive();
}"""

# Solid mode's other lightings, shared by the mesh and surfel shaders: MatCap (a lit sphere looked up by the
# view-space normal, see matcap.py) and Flat (the colour as it is). lighting: 0 Studio, 1 MatCap, 2 Flat.
_SOLID_COMMON = """uniform int lighting; uniform sampler2D matcap; uniform mat3 viewRot; uniform float tint;
vec3 solid_other(vec3 Nv, vec3 base) {
    if (lighting == 2) return base;
    vec3 m = texture(matcap, vec2(Nv.x * 0.49 + 0.5, 0.5 - Nv.y * 0.49)).rgb;
    vec3 b = base / max(max(base.r, max(base.g, base.b)), 1e-3);  // the colour's hue, at full brightness
    return m * mix(vec3(1.0), b, tint);
}"""

_MESH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
layout(location = 2) in float inside;  // ring or layer number (broken faces of parts with an inside, FS5)
uniform mat4 viewProj; uniform mat4 model;
out vec3 n; out vec3 wpos; out float vinside;
void main() {
    vec4 w = model * vec4(pos, 1.0);
    wpos = w.xyz; n = mat3(model) * nrm; vinside = inside;
    gl_Position = viewProj * w;
}"""
SHEET_METAL = (0.62, 0.64, 0.68)  # bare sheet metal, a cool grey
WOOD_CUT = (0.80, 0.64, 0.44)  # freshly broken wood with growth rings: pale wood, the rings drawn darker

_MESH_FS = """#version 330 core
in vec3 n; in vec3 wpos; in float vinside; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform vec3 base; uniform vec3 eye; uniform vec3 light; uniform float veil;  // veil: see-through share (onion skins)
uniform int stripes;  // 1: darken a band at the end of every ring or layer (inside), as latewood shows on a cut
""" + _SOLID_COMMON + """
void main() {
    vec3 col = base;
    if (stripes != 0) {
        float x = fract(vinside), aa = max(fwidth(vinside), 1e-4);
        float late = smoothstep(0.78 - aa, 0.78 + aa, x) * (1.0 - smoothstep(1.0 - aa, 1.0, x));
        col *= mix(1.0, 0.55, late);
    }
    vec3 N = normalize(n), V = normalize(eye - wpos), L = normalize(light);
    // thin sheets show both sides: mirror the normal onto the side of the face you see. Mirroring (not a
    // sign flip) is continuous, so a smooth-shaded mesh seen edge-on never gets a hard, stair-stepped line
    vec3 Ng = normalize(cross(dFdx(wpos), dFdy(wpos)));
    if (dot(Ng, V) < 0.0) Ng = -Ng;
    N = normalize(N - 2.0 * min(dot(N, Ng), 0.0) * Ng + 1e-6 * Ng);
    vec3 Nv = normalize(viewRot * N);
    gnormal = vec4(Nv, 1.0);
    if (lighting != 0) { color = vec4(solid_other(Nv, col), 1.0 - veil); return; }
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.25;
    vec3 c = col * (0.18 + 0.32 * hemi + 0.65 * diff) + spec + rim * vec3(0.6, 0.7, 1.0);
    color = vec4(c, 1.0 - veil);
}"""

SPLAT_BOX_UNIT = 7  # texture unit of the 16-bit positions' chunk boxes (clear of the matcap and film units)

# Surfels straight from the compact splat store (core/splatstore.py): one instance per 20-byte record, decoded
# here, so the GPU holds 32 bytes a splat (26 with 16-bit positions) instead of float arrays. The record:
# rotation as smallest three (2 + 3 x 10 bits), log scale and albedo as float16 (GL decodes those), then
# material, opacity and flags. 16-bit positions are steps of their chunk's box (boxes: lo, hi per chunk).
_SURFEL_VS = """#version 330 core
layout(location = 0) in vec3 position;  // float32, or uint16 / 65535 of the chunk box when quantized
layout(location = 1) in uint rot;
layout(location = 2) in vec3 log_scale;
layout(location = 3) in vec3 albedo;
uniform mat4 viewProj;
uniform int quantized;
uniform int chunk;
uniform float shrink = 1.0;  // Wire: splats as small points
uniform samplerBuffer boxes;
out vec2 uv; out vec3 n; out vec3 wpos; out vec3 vcol;
vec4 unpack_rot(uint bits) {  // wxyz, as native.unpack_splats
    int big = int(bits >> 30u);
    vec3 c = vec3(float((bits >> 20u) & 1023u), float((bits >> 10u) & 1023u), float(bits & 1023u));
    c = (c / 511.5 - 1.0) * 0.70710678118654752;
    float w = sqrt(max(1.0 - dot(c, c), 0.0));
    vec4 q = big == 0 ? vec4(w, c) : big == 1 ? vec4(c.x, w, c.yz) : big == 2 ? vec4(c.xy, w, c.z) : vec4(c, w);
    return normalize(q);
}
void main() {
    vec2 k[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = k[gl_VertexID];
    vec3 centre = position;
    if (quantized != 0) {
        int b = 2 * (gl_InstanceID / chunk);
        vec3 lo = texelFetch(boxes, b).xyz, hi = texelFetch(boxes, b + 1).xyz;
        centre = lo + position * (hi - lo);
    }
    vec4 q = unpack_rot(rot);
    float w = q.x, x = q.y, y = q.z, z = q.w;
    vec3 ax = vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y));
    vec3 ay = vec3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x));
    n = vec3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
    vec2 s = exp(log_scale.xy) * shrink;  // a disc in the splat's own xy plane, one standard deviation across
    wpos = centre + uv.x * s.x * ax + uv.y * s.y * ay;
    vcol = albedo;
    gl_Position = viewProj * vec4(wpos, 1.0);
}"""

_SURFEL_FS = """#version 330 core
in vec2 uv; in vec3 n; in vec3 wpos; in vec3 vcol; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform vec3 eye; uniform vec3 light;
uniform vec4 override;  // a view mode's flat colour when override.a > 0 (Wire, Color, Heatmap's no-data grey)
uniform float alpha = 1.0;  // X-ray
""" + _SOLID_COMMON + """
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;  // a round splat on the skin's tangent plane
    vec3 col = override.a > 0.0 ? override.rgb : vcol;
    vec3 V = normalize(eye - wpos);
    vec3 N = dot(n, V) < 0.0 ? -n : n;
    vec3 Nv = normalize(viewRot * N);
    gnormal = vec4(Nv, 1.0);
    if (lighting != 0) { color = vec4(solid_other(Nv, col) * (1.0 - 0.15 * r2), alpha); return; }
    vec3 L = normalize(light);
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    float edge = 1.0 - 0.25 * r2;  // a little darker at the rim, so single splats read
    color = vec4(col * (0.22 + 0.3 * hemi + 0.6 * diff) * edge, alpha);
}"""

_SPHERE_VS = """#version 330 core
layout(location = 0) in vec3 centre;
layout(location = 1) in float speed;
uniform mat4 view; uniform mat4 proj; uniform float radius;
out vec2 uv; out vec3 vcentre; out float vspeed;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = c[gl_VertexID];
    vec4 vc = view * vec4(centre, 1.0);
    vcentre = vc.xyz; vspeed = speed;
    gl_Position = proj * vec4(vc.xy + uv * radius, vc.z, 1.0);
}"""
_SPHERE_FS = """#version 330 core
in vec2 uv; in vec3 vcentre; in float vspeed; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform mat4 proj; uniform float radius; uniform vec3 deep; uniform vec3 foam; uniform vec3 lightView;
// view modes: 0 shaded deep to foam by speed, 1 Heatmap's ramp of the value over range, 2 flat deep (Wire, Color)
uniform int mode; uniform vec2 range; uniform float alpha = 1.0;
""" + VM.ramp_glsl() + """
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;
    vec3 N = vec3(uv, sqrt(1.0 - r2));
    vec3 p = vcentre + N * radius;
    vec4 clip = proj * vec4(p, 1.0);
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
    gnormal = vec4(N, 1.0);
    vec3 L = normalize(lightView);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, normalize(L + vec3(0, 0, 1))), 0.0), 64.0);
    if (mode == 2) { color = vec4(deep * (1.0 - 0.35 * r2 * r2), alpha); return; }  // flat, a darker rim to tell drops apart
    float t = clamp(vspeed / 1.5, 0.0, 1.0);
    vec3 base = mix(deep, foam, t * 0.85);
    if (mode == 1) {  // the ramp, lit softly so the shape of the fluid still reads
        base = heat_ramp((vspeed - range.x) / max(range.y - range.x, 1e-9));
        color = vec4(base * (0.62 + 0.45 * diff), alpha);
        return;
    }
    float fres = pow(1.0 - N.z, 2.5);
    vec3 c = base * (0.45 + 0.6 * diff) + spec * 0.5 + fres * 0.3 * vec3(0.7, 0.9, 1.0);
    color = vec4(c, alpha);
}"""


LIGHT = (0.35, -0.5, 0.8)  # Solid and Debug: a fixed studio light
GHOST_VEIL = 0.78  # onion-skin skins: how much of the scene shows through


def _compile(vs: str, fs: str, gs: str | None = None) -> int:
    def shader(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode())
        return s

    prog = GL.glCreateProgram()
    stages = [shader(vs, GL.GL_VERTEX_SHADER), shader(fs, GL.GL_FRAGMENT_SHADER)]
    if gs is not None:
        stages.append(shader(gs, GL.GL_GEOMETRY_SHADER))
    for s in stages:
        GL.glAttachShader(prog, s)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
    return prog


def _rgb(token: str) -> tuple[float, float, float]:
    c = QColor(TOKENS[token])
    return c.redF(), c.greenF(), c.blueF()


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fov / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def _cube():
    v, n = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = sign
            a, b = [(axis + 1) % 3, (axis + 2) % 3]
            quad = []
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis], p[a], p[b] = sign, i * sign, j
                quad.append(p)
            v += quad
            n += [normal] * 6
    return np.array(v, np.float32), np.array(n, np.float32)


_CUBE_EDGES = np.array(
    [[x, y, z] for (a, b) in [((-1, -1, -1), (1, -1, -1)), ((-1, 1, -1), (1, 1, -1)), ((-1, -1, 1), (1, -1, 1)),
                               ((-1, 1, 1), (1, 1, 1)), ((-1, -1, -1), (-1, 1, -1)), ((1, -1, -1), (1, 1, -1)),
                               ((-1, -1, 1), (-1, 1, 1)), ((1, -1, 1), (1, 1, 1)), ((-1, -1, -1), (-1, -1, 1)),
                               ((1, -1, -1), (1, -1, 1)), ((-1, 1, -1), (-1, 1, 1)), ((1, 1, -1), (1, 1, 1))]
     for (x, y, z) in (a, b)], np.float32)  # fmt: skip


def gl_format() -> QSurfaceFormat:
    f = QSurfaceFormat()
    f.setVersion(3, 3)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setDepthBufferSize(24)
    f.setSamples(4)
    f.setSwapInterval(QSurfaceFormat.defaultFormat().swapInterval())  # vsync (on unless Preferences turn it off)
    f.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    return f


def install_default_format(vsync: bool = True) -> None:
    """Make gl_format() the default for every window (call before QApplication), so the top-level
    window that shows the viewport also swaps with vsync (Preferences > Viewport > Vertical Sync)."""
    f = QSurfaceFormat.defaultFormat()
    f.setSwapInterval(1 if vsync else 0)
    f.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
    f.setDepthBufferSize(max(f.depthBufferSize(), 24))
    QSurfaceFormat.setDefaultFormat(f)


class GLViewport(ViewportControls, QOpenGLWidget):
    """Drop-in replacement for Viewport, drawn with OpenGL."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFormat(gl_format())
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self.ready = False
        self.error: str | None = None
        self._drag = None

    # same data API as the software viewport
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            if self.camera.frame(scene.tank.lo, scene.tank.hi):
                self._framed()
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update_compare_labels()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update_compare_labels()

    # -- GL setup ----------------------------------------------------------------------
    def initializeGL(self):
        try:
            self.p_bg = _compile(_BG_VS, _BG_FS)
            self.p_grid = _compile(_GRID_VS, _GRID_FS)
            self.p_line = _compile(_LINE_VS, _LINE_FS)
            self.p_mesh = _compile(_MESH_VS, _MESH_FS)
            self.p_sphere = _compile(_SPHERE_VS, _SPHERE_FS)
            self.p_surfel = _compile(_SURFEL_VS, _SURFEL_FS)
        except Exception as e:  # noqa: BLE001 - report and let the window fall back
            self.error = str(e)
            return
        try:  # thick lines widened on the GPU; without geometry shaders they are built on the CPU
            self.p_wide = _compile(_LINE_VS, _LINE_FS, _WIDE_GS)
        except Exception:  # noqa: BLE001
            self.p_wide = None
        self._gl_cache: dict = {}  # name -> (owner, vao, buffers, count): GL buffers kept while the data stays
        try:  # the Lit look needs float render targets; without them Solid still works
            self.film = FilmPipeline(_compile)
            self.film_error = None
        except Exception as e:  # noqa: BLE001
            self.film, self.film_error = None, str(e)
            if self.shading == "lit":
                self.shading = "solid"
        try:  # Solid's cavity and outline need an off-screen target with normals; without it they are just off
            from .gl_solid import SolidTargets

            self.solid_fx = SolidTargets(_compile, samples=8)  # capped by the GPU
        except Exception as e:  # noqa: BLE001
            self.solid_fx, self.solid_fx_error = None, str(e)
        try:  # the field view: field nodes traced from their brick stores (gl_field)
            from .gl_field import FieldPass

            self.field_pass, self.field_pass_error = FieldPass(_compile, _SOLID_COMMON), None
        except Exception as e:  # noqa: BLE001
            self.field_pass, self.field_pass_error = None, str(e)
        self.tex_matcap, self._matcap_loaded = GL.glGenTextures(1), None
        self.vao_empty = GL.glGenVertexArrays(1)
        # cube mesh
        verts, norms = _cube()
        self.vao_cube = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_cube)
        for loc, data in ((0, verts), (1, norms)):
            buf = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        # Shader Check's sphere
        verts, norms = SC.uv_sphere()
        self.sphere_count = len(verts)
        self.vao_sphere = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_sphere)
        for loc, data in ((0, verts), (1, norms)):
            buf = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        # dynamic lines
        self.vao_lines = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_lines)
        self.buf_lines = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        # particles: per-instance centre and speed
        self.vao_parts = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_parts)
        self.buf_pos = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glVertexAttribDivisor(0, 1)
        self.buf_speed = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 1, GL.GL_FLOAT, False, 0, None)
        GL.glVertexAttribDivisor(1, 1)
        # character meshes: positions and normals, indexed
        self.vao_char = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_char)
        self.buf_char = GL.glGenBuffers(2)
        for loc in (0, 1):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        self.buf_char_idx = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
        self.buf_inside = GL.glGenBuffers(1)  # a displayed field mesh's rings or layers (location 2, when shown)
        self._inside_uploaded = None
        # surfels: one instance per compact splat record (positions buffer + records buffer, pointers set per block)
        self.vao_surf = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_surf)
        self.buf_surf = GL.glGenBuffers(2)  # positions (float32 or uint16), records (20 bytes)
        for loc in range(4):
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindVertexArray(0)
        # 16-bit positions' chunk boxes, a buffer texture on its own unit (always bound, so the sampler is valid)
        self.buf_boxes, self.tex_boxes = GL.glGenBuffers(1), GL.glGenTextures(1)
        GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self.buf_boxes)
        GL.glBufferData(GL.GL_TEXTURE_BUFFER, 32, np.zeros(8, np.float32), GL.GL_STREAM_DRAW)
        GL.glActiveTexture(GL.GL_TEXTURE0 + SPLAT_BOX_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.tex_boxes)
        GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self.buf_boxes)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        self._normals_cache: dict[str, tuple[int, np.ndarray]] = {}
        self.bodies = BodyBuffers()  # posed character bodies, each with its own GPU buffers
        self.ready = True

    def _u(self, prog, name):
        return GL.glGetUniformLocation(prog, name)

    def _mat(self, prog, name, m):
        GL.glUniformMatrix4fv(self._u(prog, name), 1, GL.GL_TRUE, np.asarray(m, np.float32))

    # -- drawing ------------------------------------------------------------------------
    def paintGL(self):
        if not self.ready:
            return
        h = max(1, self.height())
        ratio = self.devicePixelRatioF()
        GL.glViewport(0, 0, int(self.width() * ratio), int(h * ratio))
        # Shader Check's labels are painted with QPainter, which leaves its own GL state: start clean
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_STENCIL_TEST)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glColorMask(True, True, True, True)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glClearColor(0, 0, 0, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        for x0, w, what in self.views():  # one view, or two side by side in Compare (same camera)
            if self.shading == "lit" and self.film is not None:
                self._paint_film(x0, max(1, w), h, what, ratio)
                continue
            fx = self.shading == "solid" and (self.cavity or self.outline) and self.solid_fx is not None
            if fx:
                try:
                    self.solid_fx.begin(max(1, int(w * ratio)), int(h * ratio))
                except Exception as e:  # noqa: BLE001 - this GPU can't: plain Solid from now on
                    self.solid_fx, self.solid_fx_error = None, str(e)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
                    fx = False
            if not fx:
                GL.glViewport(int(x0 * ratio), 0, int(w * ratio), int(h * ratio))
            view = self._paint_opaque(max(1, w), h, what)
            if fx:
                cam = self.camera
                self.solid_fx.finish(self.defaultFramebufferObject(), int(x0 * ratio), 0,
                                     max(cam.distance * 0.01, 1e-3), cam.distance * 50, ratio,
                                     self.cavity, self.cavity_ridge, self.cavity_valley, self.outline,
                                     (*_rgb("vp.outline"), 0.85))
            self._paint_overlays(*view)
        GL.glBindVertexArray(0)
        if getattr(self, "backdrop_sink", None) is not None:
            self._grab_backdrop(ratio)
        if self.shader_check:
            self._label_shader_check(h)
        if self.field_label and self.field_drag is not None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.TextAntialiasing)
            self.paint_field_label(painter)
            painter.end()
        self.painted()

    def _grab_backdrop(self, ratio: float) -> None:
        """Hand the Stage glass a small copy of this frame (1/16 size), made on the GPU from the frame just
        drawn: two scaled blits and a tiny read-back, never a second render. At most ~8 times a second."""
        import time

        now = time.monotonic()
        wait = 0.12 - (now - getattr(self, "_backdrop_t", 0.0))
        if wait > 0:  # too soon after the last copy: come back once, so the glass never keeps a stale frame
            if not getattr(self, "_backdrop_missed", False):
                self._backdrop_missed = True
                from PySide6.QtCore import QTimer

                QTimer.singleShot(int(wait * 1000) + 10, self, self.update)
            return
        self._backdrop_t, self._backdrop_missed = now, False
        try:
            from PySide6.QtOpenGL import QOpenGLFramebufferObject

            W, H = max(16, int(self.width() * ratio)), max(16, int(self.height() * ratio))
            sizes = [(W, H), (max(4, W // 4), max(4, H // 4)), (max(2, W // 16), max(2, H // 16))]
            fbos = getattr(self, "_backdrop_fbos", None)
            if fbos is None or (fbos[0].width(), fbos[0].height()) != sizes[0]:
                fbos = [QOpenGLFramebufferObject(w, h) for w, h in sizes]
                self._backdrop_fbos = fbos
            src, src_size = self.defaultFramebufferObject(), sizes[0]
            for fbo, size, filt in zip(fbos, sizes, (GL.GL_NEAREST, GL.GL_LINEAR, GL.GL_LINEAR)):
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, src)
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, fbo.handle())
                GL.glBlitFramebuffer(0, 0, *src_size, 0, 0, *size, GL.GL_COLOR_BUFFER_BIT, filt)
                src, src_size = fbo.handle(), size
            # toImage reads through GL_READ_FRAMEBUFFER: bind the small target for both, or it reads a corner
            # of the middle one (a magnified, stale-looking crop: why the frost showed almost nothing)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbos[-1].handle())
            img = fbos[-1].toImage()
        except Exception:  # noqa: BLE001 - no blits on this GL: the glass keeps its static frost
            self.backdrop_sink = None
            return
        finally:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
        self.backdrop_sink(img)

    def _label_shader_check(self, h):
        """Material names under Shader Check's spheres (each view in Compare)."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.TextAntialiasing)
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() - 1))
        painter.setFont(f)
        painter.setPen(QColor(TOKENS["vp.label"]))
        for x0, w, _ in self.views():
            _, view, proj, _, _ = self._camera(max(1, w), h)
            vp = proj @ view
            for name, c, r in self.shader_spheres():
                p = vp @ np.array([c[0], c[1], c[2] - r * 1.08, 1.0])
                if p[3] <= 1e-6:
                    continue
                x = x0 + (p[0] / p[3] * 0.5 + 0.5) * w
                y = (1.0 - (p[1] / p[3] * 0.5 + 0.5)) * h
                if 0 <= x - x0 <= w and 0 <= y <= h:
                    painter.drawText(int(x - 50), int(y + 2), 100, 16, Qt.AlignHCenter | Qt.AlignTop,
                                     name.replace("_", " ").title())
        painter.end()

    def _draw_shader_check(self, vp, eye, light, prog=None):
        """Shader Check's material spheres. prog: the film's shadow program (depth only); in Lit each sphere
        binds the lit program with its material; in Solid they take the plain mesh shader and base colour."""
        if not self.shader_check:
            return
        from ..look import LIBRARY

        film = self.film if self.shading == "lit" else None
        GL.glBindVertexArray(self.vao_sphere)
        p = prog or self.p_mesh
        if prog is not None or film is None:
            GL.glUseProgram(p)
            self._mat(p, "viewProj", vp)
            if prog is None:
                GL.glUniform3f(self._u(p, "eye"), *eye)
                if light is not None:
                    GL.glUniform3f(self._u(p, "light"), *light)
        for name, c, r in self.shader_spheres():
            m = LIBRARY.get(name)
            if m is None:
                continue
            if prog is None and film is not None:
                p = film.lit_program(eye, rough=m.roughness, metallic=m.metallic, linear_base=True)
                GL.glUniform3f(self._u(p, "base"), *m.base_color)
            elif prog is None:
                GL.glUniform3f(self._u(p, "base"), *(float(v) ** (1 / 2.2) for v in m.base_color))
            model = np.eye(4)
            model[:3, :3] *= r
            model[:3, 3] = c
            self._mat(p, "model", model)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self.sphere_count)

    def _camera(self, w, h):
        cam = self.camera
        eye = cam.eye()
        near, far = max(cam.distance * 0.01, 1e-3), cam.distance * 50
        return eye, look_at(eye, cam.target), perspective(cam.fov, w / h, near, far), near, far

    def _paint_film(self, x0, w, h, what, ratio):
        """The Lit look: shadows, a cyclorama, a liquid surface and AgX (see gl_film)."""
        film = self.film
        pw, ph = max(1, int(w * ratio)), max(1, int(h * ratio))
        ss = film.render_scale(pw, ph)  # small enough views render at 2x and average down (supersampling)
        film.resize(int(pw * ss), int(ph * ss), ss)
        eye, view, proj, near, far = self._camera(w, h)
        tank = self.scene.tank if self.scene is not None else None
        centre, radius = light_radius(tank.lo if tank else None, tank.hi if tank else None,
                                      max(1.0, self.camera.distance * 0.8))
        if tank is None:  # fit the shadow map to what is there (tighter fit = sharper, step-free shadows)
            b = self.scene_bounds()
            if b is not None and self.shader_check:
                rb = SC.bounds(self.shader_spheres())
                b = (np.minimum(b[0], rb[0]), np.maximum(b[1], rb[1]))
            if b is not None:
                centre, radius = light_radius(*b, 1.0)
            else:
                centre = np.asarray(self.camera.target, float)
        film.fit_light(centre, radius)
        count, pradius = self._upload_particles() if self.show_particles else (0, 0.0)
        mesh_what = tuple(x for x in what if x == "mesh")
        # 1. shadow map: everything that should cast
        prog = film.begin_shadow()
        if self.show_bodies:
            self._draw_boxes(film.light_vp, eye, None, prog=prog)
            self._draw_pieces(film.light_vp, eye, None, prog=prog)
            self._draw_sheets(film.light_vp, eye, None, prog=prog)
        self._draw_characters(film.light_vp, eye, None, mesh_what, prog=prog, surfels=False)
        self._draw_cloth(film.light_vp, eye, None, prog=prog)
        self._draw_overlay_faces(film.light_vp, eye, None, prog=prog)
        self._draw_shader_check(film.light_vp, eye, None, prog=prog)
        if count:
            film.shadow_spheres(self.vao_parts, count, pradius)
        # 2. the opaque scene in HDR
        ground_z = self.ground_height()
        film.begin_scene(view, proj, eye, ground_z, max(6.0, self.camera.distance * 6), self.show_grid)
        tank_model = None
        if tank is not None and self.show_tank:
            lo, hi = np.array(tank.lo, float), np.array(tank.hi, float)
            tank_model = np.eye(4)
            tank_model[:3, :3] = np.diag((hi - lo) / 2)
            tank_model[:3, 3] = (lo + hi) / 2
            film.glass(self.vao_cube, tank_model, eye, GL.GL_FRONT, 0.6)  # far walls, seen through the water
        look = film.look  # roughness per kind of thing from the shared material library
        lit = film.lit_program(eye, rough=look.material("plastic").roughness)
        if self.show_bodies:
            self._draw_boxes(film.vp, eye, None, prog=lit)
            self._draw_pieces(film.vp, eye, None, prog=lit)
            steel = look.material("sheet_steel")
            lit = film.lit_program(eye, rough=steel.roughness, metallic=steel.metallic)
            self._draw_sheets(film.vp, eye, None, prog=lit)
        lit = film.lit_program(eye, rough=look.material("clay").roughness)
        self._draw_characters(film.vp, eye, None, what, prog=lit)
        lit = film.lit_program(eye, rough=look.material("cotton").roughness)  # cloth: soft, matte
        self._draw_cloth(film.vp, eye, None, prog=lit)
        self._draw_overlay_faces(film.vp, eye, None, prog=film.lit_program(eye, rough=0.5))
        self._draw_shader_check(film.vp, eye, None)
        # 3. the liquid surface, then the near glass
        film.fluid(self.vao_parts, count, pradius, near, far)
        if tank_model is not None:
            film.glass(self.vao_cube, tank_model, eye, GL.GL_BACK, 1.0)
        # 4. tone map into the window, then thin overlays
        film.finish(self.defaultFramebufferObject(), int(x0 * ratio), 0, pw, ph)
        GL.glViewport(int(x0 * ratio), 0, pw, ph)
        vp = proj @ view
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if tank_model is not None:
            c, s = tank_model[:3, 3], np.diag(tank_model[:3, :3])
            self._lines(vp, _CUBE_EDGES * s + c, (0.85, 0.9, 0.95, 0.28))
        if self.show_bodies:
            self._draw_selection(vp)
        self._vp, self._view_px = vp, (pw, ph)
        self._draw_overlay_lines(vp)  # display/template wires and handles, on top of the film image
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_handles()
        GL.glDisable(GL.GL_BLEND)

    def _solid_uniforms(self, view) -> None:
        """Solid lighting for the mesh and surfel shaders: Studio, MatCap or Flat (Debug keeps Studio)."""
        mode = {"studio": 0, "matcap": 1, "flat": 2}.get(self.solid_light, 0) if self.shading == "solid" else 0
        if self.shading in ("wire", "color"):
            mode = 2  # flat, unlit colour
        if mode == 1 and self._matcap_loaded != self.matcap:
            img = MC.image(self.matcap)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_matcap)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, img.shape[1], img.shape[0], 0, GL.GL_RGB,
                            GL.GL_UNSIGNED_BYTE, img)
            for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_LINEAR)
            for k in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_CLAMP_TO_EDGE)
            self._matcap_loaded = self.matcap
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_matcap)
        rot = np.ascontiguousarray(np.asarray(view, np.float32)[:3, :3])
        fp = getattr(self, "field_pass", None)
        for p in (self.p_mesh, self.p_surfel, *((fp.prog,) if fp is not None else ())):
            GL.glUseProgram(p)
            GL.glUniform1i(self._u(p, "lighting"), mode)
            GL.glUniform1i(self._u(p, "matcap"), 0)
            GL.glUniform1f(self._u(p, "tint"), 1.0 if self.matcap_tint else 0.0)
            GL.glUniformMatrix3fv(self._u(p, "viewRot"), 1, GL.GL_TRUE, rot)

    def _paint_view(self, w, h, what):
        self._paint_overlays(*self._paint_opaque(w, h, what))

    def _paint_opaque(self, w, h, what):
        """Backdrop and everything solid; returns what the overlays need."""
        cam = self.camera
        eye = cam.eye()
        view = look_at(eye, cam.target)
        proj = perspective(cam.fov, w / h, max(cam.distance * 0.01, 1e-3), cam.distance * 50)
        vp = proj @ view

        # backdrop
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.p_bg)
        GL.glUniform3f(self._u(self.p_bg, "top"), *_rgb("vp.top"))
        GL.glUniform3f(self._u(self.p_bg, "bottom"), *_rgb("vp.bottom"))
        GL.glBindVertexArray(self.vao_empty)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)

        light = np.array(LIGHT)
        self._solid_uniforms(view)
        self._vp, self._view_px = vp, (w * self.devicePixelRatioF(), h * self.devicePixelRatioF())
        mode = self.shading
        if mode == "xray":
            # see-through: nothing writes depth, so every surface blends in; hidden edges first, faint
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glDisable(GL.GL_DEPTH_TEST)
            try:
                self._edges_only = True
                self._set_veil(1.0 - VM.XRAY_EDGE_ALPHA, flat=True)
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                self._paint_meshes(vp, eye, light, what)
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                self._edges_only = False
                self._set_veil(1.0 - VM.XRAY_ALPHA, flat=False)
                self._paint_meshes(vp, eye, light, what)
                self._paint_points(view, proj, vp, eye, light, what)
            finally:
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                self._edges_only = False
                self._set_veil(0.0, flat=False)
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthMask(GL.GL_TRUE)
                GL.glDisable(GL.GL_BLEND)
        elif mode == "wire":  # edges only: meshes as lines, colliders as outlines, particles as points
            try:
                self._edges_only = True
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                self._paint_meshes(vp, eye, light, what)
            finally:
                GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                self._edges_only = False
            self._paint_points(view, proj, vp, eye, light, what)
        else:
            self._paint_meshes(vp, eye, light, what)
            self._paint_points(view, proj, vp, eye, light, what)
        return vp, eye, w, h

    def _paint_meshes(self, vp, eye, light, what):
        """Everything drawn as triangles (the view modes draw it as lines or see-through too)."""
        if self.show_bodies:
            self._draw_boxes(vp, eye, light)
            self._draw_pieces(vp, eye, light)
            self._draw_joints(vp)
            self._draw_sheets(vp, eye, light)
        self._draw_characters(vp, eye, light, what, surfels=False)
        self._draw_cloth(vp, eye, light)
        self._draw_shader_check(vp, eye, light)
        self._draw_overlay_faces(vp, eye, light)

    def _paint_points(self, view, proj, vp, eye, light, what):
        """Particles, smoke, debris and splats: round sprites, always filled (Wire shrinks them to points)."""
        if self.show_particles:
            self._draw_particles(view, proj, light)
            self._draw_gas(view, proj, light)
        if self.show_bodies:
            self._draw_debris(view, proj, light)
        if "surfels" in what:
            self._draw_characters(vp, eye, light, what, meshes=False)

    def _set_veil(self, veil: float, flat: bool) -> None:
        """X-ray: the mesh shader's see-through share (and flat lighting for the faint hidden-edge pass)."""
        GL.glUseProgram(self.p_mesh)
        GL.glUniform1f(self._u(self.p_mesh, "veil"), veil)
        GL.glUniform1i(self._u(self.p_mesh, "lighting"), 2 if flat else 0)
        if flat:
            GL.glUniform3f(self._u(self.p_mesh, "base"), *VM.wire_colour())
        self._veil_flat = flat

    def _base(self, p, rgb, kind: str | None = None, name: str | None = None, selected: bool = False,
              dim: float = 1.0) -> None:
        """Set a mesh's colour: the view mode's (Color, Wire, Heatmap's no data, X-ray's edges) on the plain mesh
        shader, ``rgb`` otherwise (the film's programs always keep their own). ``rgb`` already carries the
        selection tint and the dimming; over a mode's colour they are mixed in again: the active colour on a
        selected object in Heatmap (as the software view does), the ghost's dimming in every mode."""
        if p == self.p_mesh:
            if getattr(self, "_veil_flat", False):
                rgb = VM.wire_colour()
            elif kind is not None:
                c = self.mode_colour(kind, name)
                if c is not None:
                    if selected and self.shading == "heatmap":
                        c = tuple(0.72 * x + 0.28 * a for x, a in zip(c, _rgb("active"), strict=True))
                    rgb = tuple(dim * x for x in c)
        GL.glUniform3f(self._u(p, "base"), *rgb)

    def _sphere_style(self, kind: str, values: str | None = None) -> float:
        """The sprite shader's view-mode uniforms for one kind of points; returns the radius factor (Wire's
        points are smaller). ``values``: which Heatmap values (view_modes.heat_values) these points carry."""
        p, mode = self.p_sphere, self.shading
        GL.glUniform1f(self._u(p, "alpha"), VM.XRAY_ALPHA if mode == "xray" else 1.0)
        GL.glUniform1i(self._u(p, "mode"), 0)
        if mode in ("wire", "color"):
            GL.glUniform1i(self._u(p, "mode"), 2)
            GL.glUniform3f(self._u(p, "deep"), *(self.mode_colour(kind) or VM.wire_colour()))
            return VM.WIRE_POINT if mode == "wire" else 1.0
        if mode == "heatmap":
            vals, rng = self.heat()
            if values in vals and rng is not None:
                GL.glUniform1i(self._u(p, "mode"), 1)
                GL.glUniform2f(self._u(p, "range"), *rng)
            else:
                grey = VM.nodata_colour()
                GL.glUniform3f(self._u(p, "deep"), *grey)
                GL.glUniform3f(self._u(p, "foam"), *grey)
        return 1.0

    def _paint_overlays(self, vp, eye, w, h):
        """Grid, tank, selection, wires and handles: on top, depth-tested against the opaque scene."""
        cam = self.camera
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if self.show_grid:
            GL.glDepthMask(GL.GL_FALSE)
            GL.glUseProgram(self.p_grid)
            self._mat(self.p_grid, "viewProj", vp)
            GL.glUniform3f(self._u(self.p_grid, "centre"), *cam.target)
            GL.glUniform1f(self._u(self.p_grid, "extent"), max(4.0, cam.distance * 4))
            GL.glUniform3f(self._u(self.p_grid, "eye"), *eye)
            GL.glUniform3f(self._u(self.p_grid, "minor"), *_rgb("vp.grid"))
            GL.glUniform3f(self._u(self.p_grid, "major"), *_rgb("vp.grid.major"))
            GL.glUniform1f(self._u(self.p_grid, "fade"), max(1.5, cam.distance * 1.2))
            GL.glBindVertexArray(self.vao_empty)
            GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
            GL.glDepthMask(GL.GL_TRUE)
        if self.show_tank:
            self._draw_tank(vp)
        if self.show_bodies:
            self._draw_selection(vp)
        self._draw_ghosts(vp, eye)
        self._draw_overlay_lines(vp)
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_handles()
        GL.glDisable(GL.GL_BLEND)

    def _draw_cloth(self, vp, eye, light, prog=None):
        """Garments panel by panel in their fabric's colour, lit from whichever side faces you.

        ``prog``: the film's shadow or lit program; None for the plain mesh shader (all three are two-sided)."""
        cloth = self.cloth()
        if not cloth:
            return
        p = prog or self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        self._mat(p, "model", np.eye(4))
        GL.glUniform3f(self._u(p, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(p, "light"), *light)
        GL.glBindVertexArray(self.vao_char)
        # garments lie on the skin: pull them a hair towards the camera so the two never z-fight (the
        # flickering stair-step "tearing" where cloth touches a body); the shadow pass keeps its own offset
        shadow = self.film is not None and p == self.film.p_depth
        if not shadow:
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(-1.0, -4.0)
        try:
            self._draw_cloth_panels(cloth, p)
        finally:
            if not shadow:
                GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _draw_cloth_panels(self, cloth, p):
        from ..look import LIBRARY

        for name, c in cloth.items():
            pts = np.ascontiguousarray(c["points"], np.float32)
            key = id(c["points"])
            cached = self._normals_cache.get("cloth:" + name)
            if cached is None or cached[0] != key:
                cached = (key, CV.vertex_normals(pts, c["triangles"]))
                self._normals_cache["cloth:" + name] = cached
            for loc, data in ((0, pts), (1, cached[1])):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
            for panel, fabric, ids in c["panels"]:
                tris = np.ascontiguousarray(c["triangles"][ids], np.uint32)
                if not tris.size:
                    continue
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
                GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_STREAM_DRAW)
                base = ClothV.shade_rgb(fabric)
                if self.film is not None and p == self.film.p_lit and fabric in LIBRARY:  # Lit: the fabric's own sheen
                    GL.glUniform1f(self._u(p, "rough"), LIBRARY[fabric].roughness)
                if self.cloth_highlight == (name, panel) or (name == self.selected and not panel):
                    base = tuple(0.72 * b + 0.28 * a for b, a in zip(base, _rgb("active"), strict=True))
                    self._base(p, base, "cloth", name, selected=True)
                else:
                    self._base(p, base, "cloth", name)
                GL.glDrawElements(GL.GL_TRIANGLES, tris.size, GL.GL_UNSIGNED_INT, None)
            for fpts, ftris, rgb in c.get("fasteners", ()):  # rivets, grommets, studs, spikes riding on it
                if not len(ftris):
                    continue
                fpts = np.ascontiguousarray(fpts, np.float32)
                for loc, data in ((0, fpts), (1, np.ascontiguousarray(CV.vertex_normals(fpts, ftris), np.float32))):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
                ft = np.ascontiguousarray(ftris, np.uint32)
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
                GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, ft.nbytes, ft, GL.GL_STREAM_DRAW)
                base = rgb if p != self.p_mesh else tuple(min(1.0, x ** (1 / 2.2)) for x in rgb)  # film is linear
                self._base(p, base, "cloth", name)
                GL.glDrawElements(GL.GL_TRIANGLES, ft.size, GL.GL_UNSIGNED_INT, None)

    def _draw_characters(self, vp, eye, light, what, prog=None, surfels=True, meshes=True):
        chars = self.characters()
        # a character with no surfels yet stands in as a dim mesh in a surfel view, so it never just vanishes
        ghosts = {n for n, c in chars.items() if "surfels" in what and not c.get("surfels") and c.get("mesh")}
        p = prog or self.p_mesh
        if meshes and ("mesh" in what or ghosts):
            GL.glUseProgram(p)
            self._mat(p, "viewProj", vp)
            self._mat(p, "model", np.eye(4))
            GL.glUniform3f(self._u(p, "eye"), *eye)
            if light is not None:
                GL.glUniform3f(self._u(p, "light"), *light)
            for name, c in chars.items():
                m = c.get("mesh")
                if not m or not len(m["triangles"]) or ("mesh" not in what and name not in ghosts):
                    continue
                count = self.bodies.bind(name, m)  # uploads only a new pose (gl_body)
                base = _rgb("char.clay")
                if name in ghosts:
                    base = tuple(0.5 * b for b in base)
                elif name == self.selected:  # the active object's orange, mixed in
                    base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
                self._base(p, base, "character", name, selected=name == self.selected,
                           dim=0.5 if name in ghosts else 1.0)
                GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, None)
            GL.glBindVertexArray(self.vao_char)  # later passes draw with a VAO bound, as before
            self.bodies.keep_only(chars)
        if "surfels" in what and surfels:
            if light is None:
                light = np.array(LIGHT)
            GL.glUseProgram(self.p_surfel)
            self._mat(self.p_surfel, "viewProj", vp)
            GL.glUniform3f(self._u(self.p_surfel, "eye"), *eye)
            GL.glUniform3f(self._u(self.p_surfel, "light"), *light)
            mode = self.shading
            GL.glUniform1f(self._u(self.p_surfel, "shrink"), VM.WIRE_POINT if mode == "wire" else 1.0)
            GL.glUniform1f(self._u(self.p_surfel, "alpha"), VM.XRAY_ALPHA if mode == "xray" else 1.0)
            GL.glBindVertexArray(self.vao_surf)
            for name, c in chars.items():
                flat = self.mode_colour("character", name)
                GL.glUniform4f(self._u(self.p_surfel, "override"), *(flat or (0.0, 0.0, 0.0)), 1.0 if flat else 0.0)
                store = c.get("surfels")
                for block in store.blocks() if store else ():
                    self._draw_splat_block(block)

    def _draw_ghosts(self, vp, eye) -> None:
        """Onion skins of the posed skin (the Pose tool's neighbouring keys): see-through, tinted, front faces
        only, and never written to the depth or normal buffers (so outlines and handles ignore them)."""
        ghosts = getattr(self, "live_ghosts", None)
        if not ghosts:
            return
        p = self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        self._mat(p, "model", np.eye(4))
        GL.glUniform3f(self._u(p, "eye"), *eye)
        GL.glUniform3f(self._u(p, "light"), *LIGHT)
        GL.glUniform1f(self._u(p, "veil"), GHOST_VEIL)
        GL.glBindVertexArray(self.vao_char)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glColorMaski(1, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)
        try:
            for i, (token, m) in enumerate(ghosts):
                pts = np.ascontiguousarray(m["points"], np.float32)
                key = ("ghost", i)
                cached = self._normals_cache.get(key)
                if cached is None or cached[0] is not m["points"]:
                    cached = (m["points"], CV.vertex_normals(pts, m["triangles"]))
                    self._normals_cache[key] = cached
                tris = np.ascontiguousarray(m["triangles"], np.uint32)
                for loc, data in ((0, pts), (1, np.ascontiguousarray(cached[1], np.float32))):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
                GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_STREAM_DRAW)
                GL.glUniform3f(self._u(p, "base"), *_rgb(token))
                GL.glDrawElements(GL.GL_TRIANGLES, tris.size, GL.GL_UNSIGNED_INT, None)
        finally:
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glColorMaski(1, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glUniform1f(self._u(p, "veil"), 0.0)

    def _draw_splat_block(self, block) -> None:
        """One SplatBlock of the compact store, its records uploaded as they are (the shader decodes them)."""
        n = len(block)
        if not n:
            return
        quantized = block.positions is None
        pos = np.ascontiguousarray(block.q if quantized else block.positions)
        rec = np.ascontiguousarray(block.records).view(np.uint8)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_surf[0])
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
        GL.glVertexAttribPointer(0, 3, GL.GL_UNSIGNED_SHORT if quantized else GL.GL_FLOAT, quantized, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_surf[1])
        GL.glBufferData(GL.GL_ARRAY_BUFFER, rec.nbytes, rec, GL.GL_STREAM_DRAW)
        stride = rec.nbytes // n
        GL.glVertexAttribIPointer(1, 1, GL.GL_UNSIGNED_INT, stride, ctypes.c_void_p(0))
        GL.glVertexAttribPointer(2, 3, GL.GL_HALF_FLOAT, False, stride, ctypes.c_void_p(4))
        GL.glVertexAttribPointer(3, 3, GL.GL_HALF_FLOAT, False, stride, ctypes.c_void_p(10))
        GL.glUniform1i(self._u(self.p_surfel, "quantized"), int(quantized))
        GL.glUniform1i(self._u(self.p_surfel, "chunk"), int(block.chunk))
        if quantized:  # chunk boxes as a buffer texture: lo, hi (RGBA32F, w unused) per chunk
            boxes = np.zeros((len(block.lo), 2, 4), np.float32)
            boxes[:, 0, :3], boxes[:, 1, :3] = block.lo, block.hi
            GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self.buf_boxes)
            GL.glBufferData(GL.GL_TEXTURE_BUFFER, boxes.nbytes, boxes, GL.GL_STREAM_DRAW)
            GL.glActiveTexture(GL.GL_TEXTURE0 + SPLAT_BOX_UNIT)  # bound again: something may have used the unit
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.tex_boxes)
            GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glUniform1i(self._u(self.p_surfel, "boxes"), SPLAT_BOX_UNIT)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, n)

    def _draw_sheets(self, vp, eye, light, prog=None):
        """Metal sheets (the "metal" solver), as lit two-sided meshes."""
        sheets = getattr(self.snapshot, "sheets", None) if self.snapshot is not None else None
        if not sheets:
            return
        pm = prog or self.p_mesh
        GL.glUseProgram(pm)
        self._mat(pm, "viewProj", vp)
        self._mat(pm, "model", np.eye(4))
        GL.glUniform3f(self._u(pm, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(pm, "light"), *light)
        GL.glBindVertexArray(self.vao_char)
        for name, (pts, tris) in sheets.items():
            if name in self.hidden:
                continue
            pts = np.ascontiguousarray(pts, np.float32)
            idx = np.ascontiguousarray(tris, np.uint32)
            for loc, data in ((0, pts), (1, CV.vertex_normals(pts, tris))):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STREAM_DRAW)
            base = SHEET_METAL
            if name == self.selected:
                base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
            self._base(pm, base, "metal", name, selected=name == self.selected)
            GL.glDrawElements(GL.GL_TRIANGLES, idx.size, GL.GL_UNSIGNED_INT, None)

    def _draw_joints(self, vp):
        """A small cross at every joint bond that still holds (welds, bolts, hinges...); broken ones vanish."""
        pts = getattr(self.snapshot, "joints", None) if self.snapshot is not None else None
        if pts is None or not len(pts):
            return
        r = 0.012
        segs = np.concatenate([np.stack([pts - r * e, pts + r * e], axis=1) for e in np.eye(3)]).reshape(-1, 3)
        self._lines(vp, segs, (*_rgb("accent"), 1.0), depth=False)

    def _lines(self, vp, pts: np.ndarray, rgba, depth=True):
        # core profile only guarantees 1 px lines; thicker strokes come from layering
        if not len(pts):
            return
        GL.glUseProgram(self.p_line)
        self._mat(self.p_line, "viewProj", vp)
        GL.glUniform4f(self._u(self.p_line, "tint"), *rgba)
        GL.glBindVertexArray(self.vao_lines)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        data = np.ascontiguousarray(pts, np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        if not depth:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDrawArrays(GL.GL_LINES, 0, len(data))
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _drop_cached(self, name: str) -> None:
        got = self._gl_cache.pop(name, None) if hasattr(self, "_gl_cache") else None
        if got is not None:
            GL.glDeleteVertexArrays(1, [got[1]])
            GL.glDeleteBuffers(len(got[2]), list(got[2]))

    def _cached(self, name: str, owner, arrays: tuple, index=None):
        """A VAO with ``arrays`` at locations 0, 1... (and ``index`` as its element buffer), uploaded once while
        ``owner`` (a tuple of the arrays it came from) holds the same objects: a still mesh costs nothing per
        repaint, and a streamed LOD that swaps its arrays uploads again."""
        got = self._gl_cache.get(name)
        if got is not None and len(got[0]) == len(owner) and all(a is b for a, b in zip(got[0], owner, strict=True)):
            return got[1], got[3]
        self._drop_cached(name)
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        bufs = []
        for loc, data in enumerate(arrays):
            data = np.ascontiguousarray(data, np.float32)
            b = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, b)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
            bufs.append(b)
        count = len(arrays[0]) if arrays else 0
        if index is not None:
            idx = np.ascontiguousarray(index, np.uint32)
            b = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, b)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
            bufs.append(b)
            count = idx.size
        self._gl_cache[name] = (owner, vao, bufs, count)
        return vao, count

    def _thick(self, pts: np.ndarray, rgba, width: float, depth: bool = True, keep=None) -> None:
        """Lines ``width`` logical pixels wide (times the screen's pixel ratio, so they read at 4K). ``keep``
        = (name, owner arrays): the segments stay on the GPU while those arrays are the same objects."""
        if len(pts) < 2:
            return
        if getattr(self, "p_wide", None):
            p = self.p_wide
            GL.glUseProgram(p)
            self._mat(p, "viewProj", self._vp)
            GL.glUniform4f(self._u(p, "tint"), *rgba)
            GL.glUniform2f(self._u(p, "viewport"), *self._view_px)
            GL.glUniform1f(self._u(p, "width"), width * self.devicePixelRatioF())
            n = len(pts) - len(pts) % 2
            if keep is not None:
                vao, n = self._cached(keep[0], keep[1], (pts[:n],))
                GL.glBindVertexArray(vao)
            else:
                GL.glBindVertexArray(self.vao_lines)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
                data = np.ascontiguousarray(pts[:n], np.float32)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
            if not depth:
                GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glDrawArrays(GL.GL_LINES, 0, n)
            GL.glEnable(GL.GL_DEPTH_TEST)
            return
        wpx, hpx = self._view_px
        tris = O.thick_line_tris(self._vp, pts, width * self.devicePixelRatioF(), wpx, hpx)
        if not len(tris):
            return
        GL.glUseProgram(self.p_line)
        self._mat(self.p_line, "viewProj", np.eye(4))
        GL.glUniform4f(self._u(self.p_line, "tint"), *rgba)
        GL.glBindVertexArray(self.vao_lines)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_DYNAMIC_DRAW)
        if not depth:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(tris))
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_arrange_points(self):
        """Arrangement points on the body: a small cross with a stalk showing which way a panel there faces."""
        if not self.arrange_points:
            return
        r, g, b = _rgb("solver.cloth")
        size = max(self.camera.distance * 0.008, 4e-3)
        pos = np.array([pt["position"] for pt in self.arrange_points], float)
        nrm = np.array([pt["normal"] for pt in self.arrange_points], float)
        stalks = np.stack([pos, pos + nrm * size * 4], 1).reshape(-1, 3)
        for depth, alpha in ((False, 0.3), (True, 1.0)):
            self._thick(O.crosses(pos, size), (r, g, b, alpha), 2.5, depth=depth)
            self._thick(stalks, (r, g, b, alpha), 1.5, depth=depth)

    def _draw_seam_lines(self):
        """Seams of unsimulated garments, as in the 2D window: both edges in the seam's colour and thread
        lines between them (red when twisted), faint where the body hides them."""
        for c in self.cloth().values():
            for line, rgb, _dia in c.get("stitches", ()):  # visible stitching rides on the cloth, start or simulated
                if len(line) > 1:
                    col = tuple(min(1.0, x ** (1 / 2.2)) for x in rgb)
                    self._thick(np.stack([line[:-1], line[1:]], 1).reshape(-1, 3), (*col, 1.0), 2.0)
            for sm in c.get("seams", ()):
                r, g, b = QColor(ClothV.SEAM_COLOURS[sm["index"] % len(ClothV.SEAM_COLOURS)]).getRgbF()[:3]
                edges = np.concatenate([np.stack([e[:-1], e[1:]], 1).reshape(-1, 3) for e in (sm["a"], sm["b"])])
                rr, rg, rb = _rgb("state.error") if sm["twisted"] else (r, g, b)
                rungs = sm["rungs"].reshape(-1, 3)
                for depth, alpha in ((False, 0.25), (True, 1.0)):
                    self._thick(edges, (r, g, b, alpha), 3.0, depth=depth)
                    self._thick(rungs, (rr, rg, rb, alpha * 0.85), 1.5, depth=depth)

    def _draw_overlay_faces(self, vp, eye, light, prog=None):
        """The displayed node's faces: solid shading, or a film program (shadow depth or lit HDR) in Lit."""
        if self._draw_field(vp, eye, light, prog):
            return
        self.stream_overlay()  # a huge mesh: this camera's triangles from its streamed LOD
        m = self.overlay_display
        if m is None or not len(m.tris):
            self._drop_cached("overlay_faces")  # a big mesh left the view: free its GPU copy (and the mesh)
            return
        p = prog or self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        self._mat(p, "model", np.eye(4))
        GL.glUniform3f(self._u(p, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(p, "light"), *light)
        # normals and buffers once per cooked result, not per repaint (0.57 s of normals on a 2M-tri mesh)
        nrm = O.shading_normals(m)  # a streamed mesh swaps its arrays per camera: the arrays are the key
        vao, count = self._cached("overlay_faces", (m.points, m.tris, nrm), (m.points, nrm), m.tris)
        GL.glBindVertexArray(vao)
        display = _rgb("geo.display")
        self._base(p, display, "geo")
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)  # edges drawn later sit on top of the faces
        runs = m.material_runs if sum(r[1] for r in m.material_runs) * 3 == count else []  # not a streamed LOD
        inside = m.inside if m.inside is not None and len(m.inside) == len(m.points) else None
        if prog is None and (runs or inside is not None):
            # Solid: each physical material in its look's colour (rust, ice, oak...), rings and layers as stripes
            if inside is not None:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_inside)
                if self._inside_uploaded is not inside:
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, inside.nbytes, inside, GL.GL_STATIC_DRAW)
                    self._inside_uploaded = inside
                GL.glEnableVertexAttribArray(2)
                GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, False, 0, None)
                GL.glUniform1i(self._u(p, "stripes"), 1)
            for first, n, rgb in runs or [(0, count // 3, None)]:
                self._base(p, rgb or display, "geo")
                GL.glDrawElements(GL.GL_TRIANGLES, 3 * n, GL.GL_UNSIGNED_INT, ctypes.c_void_p(12 * first))
            if inside is not None:
                GL.glDisableVertexAttribArray(2)  # other draws with this VAO read the default (0): no stripes
                GL.glVertexAttrib1f(2, 0.0)
                GL.glUniform1i(self._u(p, "stripes"), 0)
        else:
            GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, None)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def traced_field(self):
        """The LiveField drawn from its bricks right now (every view mode), or None."""
        if self.overlay_field is None or getattr(self, "field_pass", None) is None:
            return None
        return self.overlay_field

    def _field_pixel(self) -> float:
        return 2.0 * np.tan(0.5 * self.camera.fov) / max(1.0, self.height() * self.devicePixelRatioF())

    def _draw_field(self, vp, eye, light, prog=None) -> bool:
        """The displayed field traced from its bricks in the current view mode (gl_field). False when there is
        none (the displayed node is a mesh, or the GPU has no field pass)."""
        live = self.traced_field()
        if live is None:
            return False
        fp, pixel, mode = self.field_pass, self._field_pixel(), self.shading
        assert fp is not None  # traced_field() is None without a field pass
        display = _rgb("geo.display")
        film = self.film if mode == "lit" else None
        if prog is not None:  # Lit: the film's shadow-map depth pass or its HDR scene pass
            if film is None:
                return True
            fp.draw_lit(live, film, eye, display, pixel, self.vao_cube, self._u, rough=0.5,
                        shadow=prog == film.p_depth)
            GL.glUseProgram(prog)
            return True
        if mode == "xray":
            if getattr(self, "_edges_only", False):
                return True  # one pass draws every layer and its lines (see-through)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            fp.draw(live, vp, eye, light, self.mode_colour("geo") or display, pixel, self.vao_cube, self._u, mode=2,
                    line=VM.wire_colour(), alpha=VM.XRAY_ALPHA, edge_alpha=min(1.0, 2.0 * VM.XRAY_EDGE_ALPHA))
        elif mode == "wire":
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            blend = GL.glIsEnabled(GL.GL_BLEND)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            fp.draw(live, vp, eye, light, display, pixel, self.vao_cube, self._u, mode=1,
                    line=self.mode_colour("geo") or VM.wire_colour(), edge_alpha=0.3)
            if not blend:
                GL.glDisable(GL.GL_BLEND)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        else:
            fp.draw(live, vp, eye, light, self.mode_colour("geo") or display, pixel, self.vao_cube, self._u)
        return True

    def _draw_template_fields(self, vp) -> None:
        """Template-flagged field nodes: faint lines from their bricks (Wire's look), over the scene."""
        fp = getattr(self, "field_pass", None)
        lives = [t for t in getattr(self, "overlay_template_fields", ()) if t is not None]
        if fp is None or not lives:
            return
        eye = self.camera.eye()
        GL.glDisable(GL.GL_DEPTH_TEST)
        for live in lives:
            fp.draw(live, vp, eye, None, _rgb("geo.template"), self._field_pixel(), self.vao_cube, self._u, mode=1,
                    line=_rgb("geo.template"), edge_alpha=0.3)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_overlay_lines(self, vp):
        self.stream_overlay()  # huge clouds: this camera's points from their streamed LOD
        cross = max(self.camera.distance * 0.012, 1e-4)
        self._draw_template_fields(vp)
        r, g, b = _rgb("geo.template")
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._thick(pts, (r, g, b, 0.45), 1.0, depth=False)
        snap = self.snapshot
        for seg, rgb in (snap.hair.values() if snap is not None and getattr(snap, "hair", None) else ()):
            eye = self.camera.eye()  # simulated hair in the shot (Hair Solver), shaded like groomed hair
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(seg, rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        m = self.overlay_display
        # a field's preview mesh (its triangles carry their shape) shows no wires in Solid and Lit: they are the
        # mesher's triangles, not the model's edges (a poly cage shows its own wire in Edit mode)
        field_mesh = m is not None and len(m.tri_shape) > 0 and self.shading not in ("wire", "xray")
        if m is None or not len(m.edges) or self.traced_field() is not None or field_mesh:
            self._drop_cached("overlay_wires")
        if m is None:
            return
        if len(m.fibres):  # hair: shaded by fibre direction (Kajiya-Kay), coloured by its pigment
            eye = self.camera.eye()
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(m.fibres, m.fibre_rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        r, g, b = _rgb("geo.wire")
        if self.traced_field() is None and not field_mesh:  # a traced field has no mesh wires (coarser mesh)
            self._thick(m.edges, (r, g, b, 0.9), 1.0, keep=("overlay_wires", (m.edges,)))
        r, g, b = _rgb("select")
        fp = getattr(self, "field_preview", None)
        if fp is not None and len(fp) >= 2:  # the draw-cut outline being dragged out on a face
            loop = np.asarray(fp, np.float32)
            self._thick(np.stack([loop, np.roll(loop, -1, axis=0)], 1).reshape(-1, 3), (r, g, b, 1.0), 2.0,
                        depth=False)
        self._thick(self.groom_preview(), (r, g, b, 1.0), 2.5, depth=False)  # a Groom stroke being drawn
        self._thick(self.cloth_preview(), (r, g, b, 1.0), 2.0, depth=False)  # a cloth drag, pinch or first click
        r, g, b = _rgb("vp.cursor")
        self._thick(self.groom_cursor(), (r, g, b, 0.9), 1.0, depth=False)  # the brush circle
        r, g, b = _rgb("geo.points")
        if len(m.crosses) and len(m.cross_rgb) == len(m.crosses):  # points with a colour (Cd)
            for pts, col in O.colour_groups(m.crosses, m.cross_rgb):
                self._thick(O.crosses(pts, cross), (*col, 1.0), 1.5)
        else:
            self._thick(O.crosses(m.crosses, cross), (r, g, b, 1.0), 1.5)
        self._thick(m.boxes, (r, g, b, 0.95), 1.5)

    def _draw_handles(self):
        """Parameter handles on top of everything: thick lines, and dots as zero-length square-capped lines."""
        self.follow_handles()
        for g in self.handles:
            if g.node in self.hidden:  # H hides an object's handles with it
                continue
            for sh in g.shapes(self.camera, max(1, self.height())):
                rgba = (*_rgb(sh.token), sh.alpha)
                if len(sh.lines):
                    self._thick(sh.lines, rgba, sh.width, depth=False)
                if len(sh.dots):
                    self._thick(np.repeat(sh.dots, 2, axis=0), rgba, sh.dot, depth=False)

    def _draw_tank(self, vp):
        if self.scene is None or self.scene.tank is None:
            return
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        r, g, b = _rgb("vp.tank")
        self._lines(vp, _CUBE_EDGES * s + c, (r, g, b, 0.22), depth=False)  # see-through ghost
        self._lines(vp, _CUBE_EDGES * s + c, (r, g, b, 0.7))

    def _boxes(self):
        if self.scene is None:
            return []
        out = []
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        for i, b in enumerate(self.scene.rigid_boxes):
            if b.name in self.hidden:
                continue
            xf = bodies[i] if bodies is not None and i < len(bodies) else np.array([*b.position, 0, 0, 0, 1.0])
            m = np.eye(4)
            m[:3, :3] = quat_to_matrix(xf[3:]) * np.array(b.half_extents)
            m[:3, 3] = xf[:3]
            off = self.ghost_offset(b.name)
            if off is not None:
                m[:3, 3] = m[:3, 3] + off
            out.append((b.name, m))
        return out

    def _draw_boxes(self, vp, eye, light, prog=None):
        p = prog or self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        GL.glUniform3f(self._u(p, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(p, "light"), *light)
        film = self.film is not None and p == self.film.p_lit  # Lit is the film look: neutral clay, not a UI colour
        base = _rgb("char.clay" if film else "solver.rigid")
        if prog is None and getattr(self, "_edges_only", False):  # Wire and X-ray: colliders as their outlines
            alpha = 1.0 if self.shading == "wire" else VM.XRAY_EDGE_ALPHA * 2
            for name, m in self._boxes():
                rgb = self.mode_colour("rigid", name) or VM.wire_colour()
                self._lines(vp, _CUBE_EDGES @ m[:3, :3].T + m[:3, 3], (*rgb, alpha))
            return
        GL.glBindVertexArray(self.vao_cube)
        for name, m in self._boxes():
            self._base(p, base, "rigid", name)
            self._mat(p, "model", m)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)

    # -- breakable solids: their pieces, moved by the rigid solver --------------------------------
    def _piece_meshes(self, b):
        """Upload a breakable's pieces once per fracture: one buffer, each piece's outside then inside faces."""
        from ..destruction.build import break_up, inside_of
        from ..fields.inside import pattern_value

        cache = self.__dict__.setdefault("_pieces", {})
        fr = break_up(b)
        key = (b.name, id(fr), b.inside)
        hit = cache.get(b.name)
        if hit is not None and hit[0] == key:
            return hit[1], fr
        if hit is not None:
            GL.glDeleteVertexArrays(1, [hit[1][0]])
            GL.glDeleteBuffers(len(hit[1][2]), hit[1][2])
        spec = inside_of(b)
        verts, norms, values, ranges, start = [], [], [], [], 0
        for p in fr.pieces:
            counts = []
            for inside in (False, True):
                f = p.faces[p.interior == inside]
                tri = p.vertices[f].reshape(-1, 3)
                n = np.cross(tri[1::3] - tri[0::3], tri[2::3] - tri[0::3])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
                verts.append(tri)
                norms.append(np.repeat(n, 3, axis=0))
                if spec is not None:  # rings or layers where the piece sat at rest
                    values.append(pattern_value(spec, tri + p.centre) if inside else np.zeros(len(tri)))
                counts.append(len(tri))
            ranges.append((start, counts[0], counts[1]))
            start += sum(counts)
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        bufs = []
        arrays = [(0, np.concatenate(verts), 3), (1, np.concatenate(norms), 3)]
        if values:
            arrays.append((2, np.concatenate(values), 1))
        for loc, data, size in arrays:
            data = np.ascontiguousarray(data, np.float32)
            buf = GL.glGenBuffers(1)
            bufs.append(buf)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, False, 0, None)
        GL.glBindVertexArray(0)
        entry = (vao, ranges, bufs)
        cache[b.name] = (key, entry)
        return entry, fr

    def _draw_pieces(self, vp, eye, light, prog=None):
        if self.scene is None or not getattr(self.scene, "breakables", None):
            return
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        first = sum(1 for b in self.scene.rigid_boxes if b.solver == "rigid")
        pm = prog or self.p_mesh
        GL.glUseProgram(pm)
        self._mat(pm, "viewProj", vp)
        GL.glUniform3f(self._u(pm, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(pm, "light"), *light)
        outside, inside = _rgb("solver.rigid"), _rgb("text.dim")
        for b in self.scene.breakables:
            if b.solver != "rigid":
                continue
            try:
                (vao, ranges, bufs), fr = self._piece_meshes(b)
            except (ValueError, KeyError):  # a breakable that cannot be built yet: the panel reports why
                continue
            if b.name not in self.hidden:
                GL.glBindVertexArray(vao)
                ringed = len(bufs) > 2 and pm == self.p_mesh  # broken faces show the part's rings or layers
                cut = WOOD_CUT if ringed and '"rings"' in b.inside else inside
                for p, (start, n_out, n_in) in zip(fr.pieces, ranges, strict=True):
                    k = first + p.index
                    xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                    m = np.eye(4)
                    m[:3, :3] = quat_to_matrix(xf[3:])
                    m[:3, 3] = xf[:3]
                    self._mat(pm, "model", m)
                    self._base(pm, outside, "rigid", b.name)
                    GL.glDrawArrays(GL.GL_TRIANGLES, start, n_out)
                    if n_in:
                        self._base(pm, cut, "rigid", b.name)
                        if ringed:
                            GL.glUniform1i(self._u(pm, "stripes"), 1)
                        GL.glDrawArrays(GL.GL_TRIANGLES, start + n_out, n_in)
                        if ringed:
                            GL.glUniform1i(self._u(pm, "stripes"), 0)
            first += len(fr.pieces)

    def _draw_selection(self, vp):
        for name, m in self._boxes():
            if name == self.selected:  # Stage: white, with a dark keyline just outside (bible "Selection")
                pts = (_CUBE_EDGES * 1.02) @ m[:3, :3].T + m[:3, 3]
                line = sel_colour("sel.line")
                r, g, b = line.redF(), line.greenF(), line.blueF()
                self._lines(vp, pts, (r, g, b, 0.35), depth=False)
                self._lines(vp, pts, (r, g, b, 1.0))
                key = sel_colour("sel.keyline")
                outer = (_CUBE_EDGES * 1.035) @ m[:3, :3].T + m[:3, 3]
                if key.alphaF() > 0:
                    self._lines(vp, outer, (key.redF(), key.greenF(), key.blueF(), key.alphaF()))
                else:  # Classic: the second, softer line of the same colour
                    self._lines(vp, outer, (r, g, b, 0.6))

    def _upload_particles(self) -> tuple[int, float]:
        """Send the fluid's particles to the GPU: (count, radius), or (0, 0) when there is nothing to draw."""
        snap = self.snapshot
        if snap is None or snap.points is None or not len(snap.points):
            return 0, 0.0
        if self.scene is not None and any(f.name in self.hidden for f in self.scene.fluids):
            return 0, 0.0
        pos = snap.points
        off = self.ghost_offset(self.scene.fluids[0].name) if self.scene is not None and self.scene.fluids else None
        if off is not None:
            pos = pos + off
        pos = np.ascontiguousarray(pos, np.float32)
        spd = np.ascontiguousarray(snap.speeds if snap.speeds is not None else np.zeros(len(pos)), np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, spd.nbytes, spd, GL.GL_STREAM_DRAW)
        spacing = self.scene.fluids[0].spacing if self.scene and self.scene.fluids else 0.04
        return len(pos), 0.5 * spacing

    def _draw_particles(self, view, proj, light):
        count, radius = self._upload_particles()
        if not count:
            return
        GL.glUseProgram(self.p_sphere)
        self._mat(self.p_sphere, "view", view)
        self._mat(self.p_sphere, "proj", proj)
        deep = (0.18, 0.56, 0.95)
        # Debug colours particles by speed (foam = fast); Solid shows the fluid in one colour
        foam = (0.85, 0.95, 1.0) if self.shading == "debug" else deep
        GL.glUniform3f(self._u(self.p_sphere, "deep"), *deep)
        GL.glUniform3f(self._u(self.p_sphere, "foam"), *foam)
        radius *= self._sphere_style("fluid", "particles")  # Heatmap's speed is the speeds already uploaded
        GL.glUniform1f(self._u(self.p_sphere, "radius"), radius)
        lv = view[:3, :3] @ light
        GL.glUniform3f(self._u(self.p_sphere, "lightView"), *lv)
        GL.glBindVertexArray(self.vao_parts)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, count)

    def _draw_gas(self, view, proj, light):
        """Smoke and fire preview: smoky voxels as small grey spheres, hot ones shading to flame orange."""
        snap = self.snapshot
        if snap is None or snap.gas_points is None or not len(snap.gas_points):
            return
        if self.scene is not None and any(d.name in self.hidden for d in getattr(self.scene, "gas_domains", ())):
            return
        pos = np.ascontiguousarray(snap.gas_points, np.float32)
        heat = np.ascontiguousarray(snap.gas_heat * 1.5 / 0.85, np.float32)  # the shader maps 1.5 to full mix
        if self.shading == "heatmap":
            vals, _ = self.heat()
            if "gas" in vals:  # Heatmap: the chosen quantity itself, mapped by the shader's range
                heat = np.ascontiguousarray(vals["gas"], np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, heat.nbytes, heat, GL.GL_STREAM_DRAW)
        GL.glUseProgram(self.p_sphere)
        self._mat(self.p_sphere, "view", view)
        self._mat(self.p_sphere, "proj", proj)
        GL.glUniform3f(self._u(self.p_sphere, "deep"), 0.42, 0.42, 0.44)
        GL.glUniform3f(self._u(self.p_sphere, "foam"), 1.0, 0.55, 0.15)
        GL.glUniform1f(self._u(self.p_sphere, "radius"), 0.35 * snap.gas_voxel * self._sphere_style("gas", "gas"))
        GL.glUniform3f(self._u(self.p_sphere, "lightView"), *(view[:3, :3] @ light))
        GL.glBindVertexArray(self.vao_parts)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(pos))

    def _draw_debris(self, view, proj, light):
        """Debris chunks as small grey spheres and dust as fine pale specks (destruction, D3)."""
        snap = self.snapshot
        if snap is None:
            return
        for pts, radius, deep, foam in ((getattr(snap, "debris", None), max(getattr(snap, "debris_size", 0.0), 0.003),
                                         (0.42, 0.41, 0.39), (0.62, 0.6, 0.57)),
                                        (getattr(snap, "dust", None), 0.004, (0.7, 0.68, 0.64), (0.85, 0.83, 0.8))):
            if pts is None or not len(pts):
                continue
            pos = np.ascontiguousarray(pts, np.float32)
            spd = np.zeros(len(pos), np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, spd.nbytes, spd, GL.GL_STREAM_DRAW)
            GL.glUseProgram(self.p_sphere)
            self._mat(self.p_sphere, "view", view)
            self._mat(self.p_sphere, "proj", proj)
            GL.glUniform3f(self._u(self.p_sphere, "deep"), *deep)
            GL.glUniform3f(self._u(self.p_sphere, "foam"), *foam)
            GL.glUniform1f(self._u(self.p_sphere, "radius"), radius * self._sphere_style("rigid"))
            GL.glUniform3f(self._u(self.p_sphere, "lightView"), *(view[:3, :3] @ light))
            GL.glBindVertexArray(self.vao_parts)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(pos))

    def set_film_quality(self, msaa: int | None = None, shadow: int | None = None) -> None:
        """MSAA samples and shadow map size for Lit, live (Preferences > Viewport). Before the GL context exists
        the values wait in LOOK and the pipeline is made with them."""
        from .gl_film import LOOK

        if msaa is not None:
            LOOK["msaa"] = int(msaa)
        if shadow is not None:
            LOOK["shadow_size"] = int(shadow)
        if self.film is None or not self.isValid():
            return
        self.makeCurrent()
        try:
            self.film.set_quality(msaa, shadow)
        finally:
            self.doneCurrent()
        self.update()

    # -- interaction (same controls as the software viewport) ------------------------------
    def wheelEvent(self, e):
        self.zoom_wheel(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.cancel_handle_drag():
            return
        if self.groom_key(e) or self.cloth_key(e):
            return
        if e.key() == Qt.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)


def gl_available() -> bool:
    """True when an OpenGL 3.3 core context can be created on this platform."""
    from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext

    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        return False
    ctx = QOpenGLContext()
    ctx.setFormat(gl_format())
    if not ctx.create():
        return False
    v = ctx.format().version()
    if v < (3, 3):
        return False
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    ok = ctx.makeCurrent(surf)
    ctx.doneCurrent()
    return bool(ok)


__all__ = ["GLViewport", "ctypes", "gl_available", "look_at", "perspective"]
