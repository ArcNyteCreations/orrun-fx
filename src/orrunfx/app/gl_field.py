# SPDX-License-Identifier: GPL-3.0-or-later
"""The live field view (F4): the displayed field node drawn by sphere tracing on the GPU, no mesh in between.

A field recipe compiles to the flat stack program of ``splatchar.model.gpu`` (push a shape's distance, combine
the top two, shell or offset the top, push or pop a point frame). Here that program is packed into a small
float texture, and one fragment shader interprets it for every pixel the field's bounding box covers: march
the ray by distance / Lipschitz, bisect the crossing, take the normal from four more samples, shade it like
the Solid mesh shader (Studio, MatCap, Flat) and write the true depth, so the traced surface sits in the same
depth buffer as every mesh, grid line and handle.

Editing a field never compiles a shader: a new recipe is a new texture (a few kilobytes), so dragging a handle
redraws the exact surface every frame instead of re-meshing. Recipes the stack program can't express yet
(cages, damage, displacement) return None from ``pack`` and the window shows the mesh as before.
"""

from __future__ import annotations

import numpy as np

TEXELS = 6  # RGBA texels per instruction: (op, a, b, scale), params 0-3, params 4-7, three rows of [R | t]
MAX_CODE = 4096  # instructions in one field (texture height); bigger recipes fall back to the mesh
STEPS = 192  # march steps per ray


def pack(recipe) -> tuple[np.ndarray, float, dict | None] | None:
    """The recipe as an (N, TEXELS * 4) float32 table, its Lipschitz bound and its thin band (None without one;
    see ``band_textures``), or None when the GPU stack program can't express it (or it is too big)."""
    try:
        from splatchar.model.gpu import compile_recipe
    except ImportError:  # no Warp: nothing to compile with
        return None
    bands: list = []
    try:
        prog = compile_recipe(recipe, bands)
    except (NotImplementedError, ValueError, KeyError):
        return None
    n = len(prog.code)
    if not n or n > MAX_CODE or len(bands) > 1:  # one band per traced field for now
        return None
    band = None
    if bands:
        from splatchar.model.band import get

        band = band_textures(get(bands[0]))
        if band is None:
            return None
    t = np.zeros((n, TEXELS * 4), np.float32)
    t[:, 0:3] = np.asarray(prog.code, np.float32)[:, :3]
    t[:, 3] = prog.scale
    t[:, 4:12] = np.asarray(prog.params, np.float32)
    R = np.asarray(prog.rot, np.float64)
    tr = np.asarray(prog.trans, np.float64)
    for row in range(3):
        t[:, 12 + 4 * row: 15 + 4 * row] = R[:, row, :]
        t[:, 15 + 4 * row] = tr[:, row]
    return t, float(max(recipe.lipschitz(), 1.0)), band


MAX_INDEX = 128 ** 3  # tiles in the band's index box (a 3D texture of slots)
MAX_ATLAS = 4096  # tiles in one band's atlas


def band_textures(store) -> dict | None:
    """A band store as two 3D textures: ``index`` (the box of tile keys it spans, each texel the tile's atlas
    slot or -1) and ``atlas`` (the tiles' 8 x 8 x 8 values packed in a grid of slots), with the box origin
    ``lo`` (tile key), the slot grid ``slots`` and the ``cell``; None when too big to trace."""
    from splatchar.model.band import TILE

    keys = sorted(store.tiles)
    if not keys:
        return {"index": np.full((1, 1, 1), -1.0, np.float32), "atlas": np.zeros((TILE,) * 3, np.float32),
                "lo": (0, 0, 0), "slots": (1, 1, 1), "cell": store.cell, "store": store}
    k = np.asarray(keys)
    lo, hi = k.min(0), k.max(0)
    dims = hi - lo + 1
    if int(np.prod(dims)) > MAX_INDEX or len(keys) > MAX_ATLAS:
        return None
    index = np.full(tuple(dims[::-1]), -1.0, np.float32)  # z, y, x (texture order)
    a = int(np.ceil(len(keys) ** (1.0 / 3.0) - 1e-9))
    slots = (a, a, int(np.ceil(len(keys) / (a * a))))
    atlas = np.zeros((slots[2] * TILE, slots[1] * TILE, slots[0] * TILE), np.float32)  # z, y, x
    for i, key in enumerate(keys):
        x, y, z = np.asarray(key) - lo
        index[z, y, x] = float(i)
        sx, sy, sz = i % a, (i // a) % a, i // (a * a)
        atlas[sz * TILE:(sz + 1) * TILE, sy * TILE:(sy + 1) * TILE, sx * TILE:(sx + 1) * TILE] = \
            np.transpose(store.tiles[key], (2, 1, 0))  # tile[x, y, z] -> texture [z, y, x]
    return {"index": index, "atlas": atlas, "lo": tuple(int(v) for v in lo), "slots": slots, "cell": store.cell,
            "store": store}


def interpret(table: np.ndarray, p: np.ndarray, band: dict | None = None) -> np.ndarray:
    """The packed program run on the CPU, exactly as the shader reads it (for tests and as the reference)."""
    code = np.asarray(table[:, 0:3], np.int32)
    out = np.empty(len(p))
    for k, x in enumerate(np.asarray(p, np.float64)):
        st, frames, q = [], [], x.copy()
        for i, (op, a, b) in enumerate(code):
            s = float(table[i, 3])
            prm = table[i, 4:12].astype(np.float64)
            R = np.stack([table[i, 12 + 4 * r: 15 + 4 * r] for r in range(3)]).astype(np.float64)
            t = np.array([table[i, 15 + 4 * r] for r in range(3)], np.float64)
            if op == 0:
                st.append(_shape_np(a, R.T @ (q - t) / s, prm) * s)
            elif op == 1:
                bb = st.pop()
                st[-1] = (max(st[-1], min(st[-1] + prm[0], prm[1] - abs(bb))) if a == 3
                          else _bool_np(a, b, st[-1], bb, prm[0]))
            elif op == 2:
                st[-1] = abs(st[-1]) - prm[0]
            elif op == 3:
                st[-1] = st[-1] - prm[0]
            elif op == 4:
                frames.append((q, s))
                q = R.T @ (q - t) / s
            elif op == 5:
                q, s0 = frames.pop()
                st[-1] *= s0
            elif op == 7:
                st += [prm[0], 1.0]
            elif op == 8:
                qq = np.array([np.hypot(q[0], q[1]), q[2]]) if b == 1 else q[:2]
                e, w = prm[2:4] - prm[0:2], qq - prm[0:2]
                bb = w - np.clip(w @ e / max(e @ e, 1e-30), 0.0, 1.0) * e
                st[-2] = min(st[-2], bb @ bb)
                c1, c2, c3 = qq[1] >= prm[1], qq[1] < prm[3], e[0] * w[1] > e[1] * w[0]
                if (c1 and c2 and c3) or (not c1 and not c2 and not c3):
                    st[-1] = -st[-1]
            elif op == 10:
                st[-1] += float(band["store"].sample(q[None])[0])
            elif op == 9:
                sg = st.pop()
                d2 = sg * np.sqrt(st[-1])
                if b == 0:
                    w = np.array([d2 + prm[1], abs(q[2]) - (0.5 * prm[0] - prm[1])])
                    d2 = min(w.max(), 0.0) + np.linalg.norm(np.maximum(w, 0.0)) - prm[1]
                st[-1] = d2
            else:
                frames.append((q, 1.0))
                q = q.copy()
                q[a] = abs(q[a])
        out[k] = st[0]
    return out


def _shape_np(kind, q, p):
    """Mirror of the shader's ``shape`` (and of ``splatchar.model.gpu._shape``)."""
    if kind == 7:
        h0, h1 = q[1] * p[0] + q[2] * p[1], q[1] * p[2] + q[2] * p[3]
        body = _edge_np(h0, h1, int(p[6]), p[5], p[7])
        return max(body, _box_np(q, np.array([0.5 * p[4], 2 * p[5], 2 * p[5]])))
    if kind == 8:
        h0 = q[2] * p[0]
        dr = np.hypot(q[0], q[1]) - p[1]
        body = _edge_np(h0, dr * p[2], int(p[4]), p[3], p[5])
        return max(body, np.hypot(h0, dr) - 2.5 * p[3])
    if kind == 0:
        rr = min(p[3], 0.5 * p[0], 0.5 * p[1], 0.5 * p[2])
        return _box_np(q, 0.5 * p[:3] - rr) - rr
    if kind == 1:
        return np.linalg.norm(q) - p[0]
    if kind == 2:
        rr = min(p[2], p[0], 0.5 * p[1])
        dx, dz = np.hypot(q[0], q[1]) - (p[0] - rr), abs(q[2]) - (0.5 * p[1] - rr)
        return min(max(dx, dz), 0.0) + np.hypot(max(dx, 0.0), max(dz, 0.0)) - rr
    if kind == 3:
        return np.hypot(np.hypot(q[0], q[1]) - p[0], q[2]) - p[1]
    if kind == 4:
        ca, ba = p[0:3], p[3:6] - p[0:3]
        pa = q - ca
        h = np.clip(pa @ ba / max(ba @ ba, 1e-18), 0.0, 1.0)
        return np.linalg.norm(pa - h * ba) - p[6]
    if kind == 6:
        return q @ p[:3] - p[3]
    r1, r2, hh = p[0], p[1], 0.5 * p[2]
    qx, qy = np.hypot(q[0], q[1]), q[2]
    cax, cay = qx - min(qx, r1 if qy < 0 else r2), abs(qy) - hh
    k2x, k2y = r2 - r1, 2 * hh
    t = np.clip(((r2 - qx) * k2x + (hh - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)
    cbx, cby = qx - r2 + t * k2x, qy - hh + t * k2y
    s = -1.0 if cbx < 0 and cay < 0 else 1.0
    return s * np.sqrt(min(cax * cax + cay * cay, cbx * cbx + cby * cby))


def _box_np(q, h):
    d = np.abs(q) - h
    return np.linalg.norm(np.maximum(d, 0.0)) + min(d.max(), 0.0)


def _edge_np(h0, h1, blend, r, convex):
    if convex > 0.5:
        return max(h0, h1, -_bool_np(1, blend, h0, h1, r))
    return max(_bool_np(0, blend, h0, h1, r), -min(h0, h1))


def _bool_np(kind, blend, a, b, r):
    if kind == 2:
        b = -b
    if kind == 0:
        if blend == 1:
            h = max(r - abs(a - b), 0.0) / r
            return min(a, b) - h * h * r * 0.25
        if blend == 2:
            return max(r, min(a, b)) - np.hypot(max(r - a, 0.0), max(r - b, 0.0))
        if blend == 3:
            return min(a, b, (a - r + b) * 0.70710678118654752)
        return min(a, b)
    if blend == 1:
        h = max(r - abs(a - b), 0.0) / r
        return max(a, b) + h * h * r * 0.25
    if blend == 2:
        return min(-r, max(a, b)) + np.hypot(max(r + a, 0.0), max(r + b, 0.0))
    if blend == 3:
        return max(a, b, (a + r + b) * 0.70710678118654752)
    return max(a, b)


# ---------------------------------------------------------------- the shader

VS = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 viewProj; uniform vec3 lo; uniform vec3 hi;
out vec3 wpos;
void main() {
    wpos = mix(lo, hi, pos * 0.5 + 0.5);  // the unit cube [-1, 1] stretched over the field's bounds
    gl_Position = viewProj * vec4(wpos, 1.0);
}"""

FS_HEAD = """#version 330 core
in vec3 wpos; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform sampler2D prog; uniform int count; uniform float lip; uniform float pixel;
uniform sampler3D bandIndex; uniform sampler3D bandAtlas; uniform ivec3 bandLo; uniform ivec3 bandSlots;
uniform float bandCell;
uniform mat4 viewProj; uniform vec3 eye; uniform vec3 light; uniform vec3 base; uniform vec3 lo; uniform vec3 hi;
"""

FS_BODY = """
vec4 T(int i, int k) { return texelFetch(prog, ivec2(k, i), 0); }

// the thin band (FS2): trilinear inside 8 x 8 x 8 vertex tiles of 7 cells, 0 outside every tile
float bandAt(vec3 p) {
    vec3 g = p / bandCell;
    ivec3 t = ivec3(floor(g / 7.0));
    ivec3 it = t - bandLo;
    if (any(lessThan(it, ivec3(0))) || any(greaterThanEqual(it, textureSize(bandIndex, 0)))) return 0.0;
    int slot = int(texelFetch(bandIndex, it, 0).r);
    if (slot < 0) return 0.0;
    vec3 local = g - vec3(t) * 7.0;
    ivec3 i0 = clamp(ivec3(floor(local)), ivec3(0), ivec3(6));
    vec3 f = local - vec3(i0);
    ivec3 b = ivec3(slot % bandSlots.x, (slot / bandSlots.x) % bandSlots.y, slot / (bandSlots.x * bandSlots.y)) * 8 + i0;
    float c000 = texelFetch(bandAtlas, b, 0).r, c100 = texelFetch(bandAtlas, b + ivec3(1, 0, 0), 0).r;
    float c010 = texelFetch(bandAtlas, b + ivec3(0, 1, 0), 0).r, c110 = texelFetch(bandAtlas, b + ivec3(1, 1, 0), 0).r;
    float c001 = texelFetch(bandAtlas, b + ivec3(0, 0, 1), 0).r, c101 = texelFetch(bandAtlas, b + ivec3(1, 0, 1), 0).r;
    float c011 = texelFetch(bandAtlas, b + ivec3(0, 1, 1), 0).r, c111 = texelFetch(bandAtlas, b + ivec3(1, 1, 1), 0).r;
    return mix(mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y), mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y), f.z);
}

float box_sd(vec3 q, vec3 h) {
    vec3 d = abs(q) - h;
    return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0);
}

float boolop(int kind, int blend, float a, float b, float r) {
    if (kind == 2) b = -b;
    if (kind == 0) {
        if (blend == 1) { float h = max(r - abs(a - b), 0.0) / r; return min(a, b) - h * h * r * 0.25; }
        if (blend == 2) return max(r, min(a, b)) - length(vec2(max(r - a, 0.0), max(r - b, 0.0)));
        if (blend == 3) return min(min(a, b), (a - r + b) * 0.70710678);
        return min(a, b);
    }
    if (blend == 1) { float h = max(r - abs(a - b), 0.0) / r; return max(a, b) + h * h * r * 0.25; }
    if (blend == 2) return min(-r, max(a, b)) + length(vec2(max(r + a, 0.0), max(r + b, 0.0)));
    if (blend == 3) return max(max(a, b), (a + r + b) * 0.70710678);
    return max(a, b);
}

float edge_profile(float h0, float h1, int blend, float r, float convex) {
    if (convex > 0.5) return max(max(h0, h1), -boolop(1, blend, h0, h1, r));
    return max(boolop(0, blend, h0, h1, r), -min(h0, h1));
}

float shape(int kind, vec3 q, vec4 p0, vec4 p1) {
    if (kind == 7) {
        float h0 = q.y * p0.x + q.z * p0.y, h1 = q.y * p0.z + q.z * p0.w;
        return max(edge_profile(h0, h1, int(p1.z), p1.y, p1.w), box_sd(q, vec3(0.5 * p1.x, 2.0 * p1.y, 2.0 * p1.y)));
    }
    if (kind == 8) {
        float h0 = q.z * p0.x, dr = length(q.xy) - p0.y;
        return max(edge_profile(h0, dr * p0.z, int(p1.x), p0.w, p1.y), length(vec2(h0, dr)) - 2.5 * p0.w);
    }
    if (kind == 0) {
        float rr = min(p0.w, min(0.5 * p0.x, min(0.5 * p0.y, 0.5 * p0.z)));
        return box_sd(q, 0.5 * p0.xyz - rr) - rr;
    }
    if (kind == 1) return length(q) - p0.x;
    if (kind == 2) {
        float rr = min(p0.z, min(p0.x, 0.5 * p0.y));
        float dx = length(q.xy) - (p0.x - rr), dz = abs(q.z) - (0.5 * p0.y - rr);
        return min(max(dx, dz), 0.0) + length(vec2(max(dx, 0.0), max(dz, 0.0))) - rr;
    }
    if (kind == 3) return length(vec2(length(q.xy) - p0.x, q.z)) - p0.y;
    if (kind == 4) {
        vec3 ca = p0.xyz, ba = vec3(p0.w, p1.x, p1.y) - ca, pa = q - ca;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-18), 0.0, 1.0);
        return length(pa - h * ba) - p1.z;
    }
    if (kind == 6) return dot(q, p0.xyz) - p0.w;
    float r1 = p0.x, r2 = p0.y, hh = 0.5 * p0.z;  // cone, radius1 at -z, radius2 at +z
    float qx = length(q.xy), qy = q.z;
    float cax = qx - min(qx, qy < 0.0 ? r1 : r2), cay = abs(qy) - hh;
    float k2x = r2 - r1, k2y = 2.0 * hh;
    float t = clamp(((r2 - qx) * k2x + (hh - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0);
    float cbx = qx - r2 + t * k2x, cby = qy - hh + t * k2y;
    float s = (cbx < 0.0 && cay < 0.0) ? -1.0 : 1.0;
    return s * sqrt(min(cax * cax + cay * cay, cbx * cbx + cby * cby));
}

float field(vec3 x) {
    float st[32]; int sp = 0;
    vec3 fp[8]; float fs[8]; int fi = 0;
    vec3 p = x;
    for (int i = 0; i < count; ++i) {
        vec4 c = T(i, 0);
        int op = int(c.x);
        if (op == 0 || op == 4) {
            vec4 r0 = T(i, 3), r1 = T(i, 4), r2 = T(i, 5);
            vec3 d = p - vec3(r0.w, r1.w, r2.w);
            // q = R^T (p - t) / s, with R's rows in r0..r2
            vec3 q = (d.x * r0.xyz + d.y * r1.xyz + d.z * r2.xyz) / c.w;
            if (op == 0) { st[sp] = shape(int(c.y), q, T(i, 1), T(i, 2)) * c.w; sp += 1; }
            else { fp[fi] = p; fs[fi] = c.w; fi += 1; p = q; }
        } else if (op == 1) {
            vec4 b0 = T(i, 1);
            if (int(c.y) == 3) st[sp - 2] = max(st[sp - 2], min(st[sp - 2] + b0.x, b0.y - abs(st[sp - 1])));  // groove
            else st[sp - 2] = boolop(int(c.y), int(c.z), st[sp - 2], st[sp - 1], b0.x);
            sp -= 1;
        } else if (op == 2) {
            st[sp - 1] = abs(st[sp - 1]) - T(i, 1).x;
        } else if (op == 3) {
            st[sp - 1] = st[sp - 1] - T(i, 1).x;
        } else if (op == 5) {
            fi -= 1; p = fp[fi]; st[sp - 1] *= fs[fi];
        } else if (op == 10) {  // thin band correction
            st[sp - 1] += bandAt(p);
        } else if (op == 7) {  // profile start: (squared distance, sign)
            st[sp] = T(i, 1).x; st[sp + 1] = 1.0; sp += 2;
        } else if (op == 8) {  // one profile edge a -> b, in (x, y) or, revolved, (|xy|, z)
            vec2 q = int(c.z) == 1 ? vec2(length(p.xy), p.z) : p.xy;
            vec4 ab = T(i, 1);
            vec2 e = ab.zw - ab.xy, w = q - ab.xy;
            vec2 bb = w - clamp(dot(w, e) / max(dot(e, e), 1e-30), 0.0, 1.0) * e;
            st[sp - 2] = min(st[sp - 2], dot(bb, bb));
            bool c1 = q.y >= ab.y, c2 = q.y < ab.w, c3 = e.x * w.y > e.y * w.x;
            if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) st[sp - 1] = -st[sp - 1];
        } else if (op == 9) {  // profile end: extruded along z (depth, round) or revolved as is
            float d2 = st[sp - 1] * sqrt(st[sp - 2]);
            if (int(c.z) == 0) {
                vec4 e0 = T(i, 1);
                vec2 w = vec2(d2 + e0.y, abs(p.z) - (0.5 * e0.x - e0.y));
                d2 = min(max(w.x, w.y), 0.0) + length(max(w, 0.0)) - e0.y;
            }
            st[sp - 2] = d2; sp -= 1;
        } else {  // mirror
            fp[fi] = p; fs[fi] = 1.0; fi += 1;
            int a = int(c.y);
            if (a == 0) p.x = abs(p.x); else if (a == 1) p.y = abs(p.y); else p.z = abs(p.z);
        }
    }
    return st[0];
}

vec2 slab(vec3 o, vec3 d) {
    vec3 inv = 1.0 / d, a = (lo - o) * inv, b = (hi - o) * inv;
    vec3 n = min(a, b), f = max(a, b);
    return vec2(max(max(n.x, n.y), max(n.z, 0.0)), min(f.x, min(f.y, f.z)));
}

vec3 gradient(vec3 x, float e) {
    return vec3(1, -1, -1) * field(x + e * vec3(1, -1, -1)) + vec3(-1, -1, 1) * field(x + e * vec3(-1, -1, 1))
         + vec3(-1, 1, -1) * field(x + e * vec3(-1, 1, -1)) + vec3(1, 1, 1) * field(x + e * vec3(1, 1, 1));
}

void main() {
    vec3 o = eye, d = normalize(wpos - eye);
    vec2 span = slab(o, d);
    float t = span.x, tp = t, far = span.y;
    bool hit = false;
    float best = 1e9, tbest = t, fbest = 0.0;  // the ray's closest pass in pixels: a near miss is a partly covered pixel
    // A hit is a sign change, never "close to zero": a cut's distance (max(a, -b)) is only a lower bound, and where
    // the cutter's face lies on the part's face (pockets, chamfers, knife slots reach a hair past it) the bound
    // dips to about zero across the whole opening with no surface there. Stopping there drew the uncut face.
    for (int s = 0; s < STEPS; ++s) {
        float f = field(o + t * d);
        float tol = pixel * max(t, 1e-3);
        if (f / tol < best) { best = f / tol; tbest = t; fbest = f; }
        if (f < 0.0) {  // stepped through: bisect back to the surface
            float a = tp, b = t;
            for (int k = 0; k < 20; ++k) {
                float m = 0.5 * (a + b);
                if (field(o + m * d) > 0.0) a = m; else b = m;
            }
            t = 0.5 * (a + b); hit = true; break;
        }
        tp = t;
        t += max(f / lip, 0.25 * tol);
        if (t > far) break;
    }
    float cover = 1.0;
    if (!hit) {  // within about a pixel of the silhouette: shade the closest point, partly covered (MSAA)
        if (best > 1.5) discard;
        cover = clamp(1.0 - (best - 0.5), 0.0, 1.0);
        if (cover <= 0.0) discard;
        t = tbest;
        // only if a surface is really there: a step past the bound toward it must land inside (a cut's opening
        // has no surface, its gradient is about zero, and the probe stays outside or is NaN)
        vec3 xb = o + t * d;
        vec3 g = gradient(xb, max(pixel * t * 0.5, 1e-6));
        if (!(field(xb - normalize(g) * (fbest + 0.5 * pixel * t)) < 0.0)) discard;
    }
    vec3 x = o + t * d;
    float e = max(pixel * t * 0.5, 1e-6);
    vec3 N = normalize(gradient(x, e));
    vec4 clip = viewProj * vec4(x, 1.0);
    gl_FragDepth = clamp(0.5 * clip.z / clip.w + 0.5, 0.0, 1.0);
    vec3 V = -d, L = normalize(light);
    if (dot(N, V) < 0.0) N = -N;  // looking out from inside the solid (camera within it)
    vec3 Nv = normalize(viewRot * N);
    gnormal = vec4(Nv, 1.0);
    if (lighting != 0) { color = vec4(solid_other(Nv, base), cover); return; }
    float diff = max(dot(N, L), 0.0), hemi = 0.5 + 0.5 * N.z;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.25;
    color = vec4(base * (0.18 + 0.32 * hemi + 0.65 * diff) + spec + rim * vec3(0.6, 0.7, 1.0), cover);
}"""


def fragment_source(solid_common: str) -> str:
    return FS_HEAD + solid_common + FS_BODY.replace("STEPS", str(STEPS))


class FieldPass:
    """GL resources for the live field view: the shader and the program texture (needs a current context)."""

    def __init__(self, compile_fn, solid_common: str):
        from OpenGL import GL

        self.GL = GL
        self.prog = compile_fn(VS, fragment_source(solid_common))
        self.tex = GL.glGenTextures(1)
        self.band_tex = GL.glGenTextures(2)  # the thin band's index and atlas (3D)
        self._band = None  # the band dict now in them
        self._no_band = self._empty()
        self._uploaded = None  # id of the table now in the texture
        self.count = 0

    def upload(self, table: np.ndarray) -> None:
        if self._uploaded is not None and self._uploaded is table:
            return
        GL = self.GL
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        data = np.ascontiguousarray(table, np.float32)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, TEXELS, len(data), 0, GL.GL_RGBA, GL.GL_FLOAT, data)
        for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_NEAREST)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        self._uploaded, self.count = table, len(data)

    def upload_band(self, band: dict | None) -> None:
        if band is None:  # no band: the shader's lookups find no tile
            band = self._no_band
        if self._band is band:
            return
        GL = self.GL
        for unit, tex, data in ((GL.GL_TEXTURE2, self.band_tex[0], band["index"]),
                                (GL.GL_TEXTURE3, self.band_tex[1], band["atlas"])):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_3D, tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
            d = np.ascontiguousarray(data, np.float32)
            GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_R32F, d.shape[2], d.shape[1], d.shape[0], 0, GL.GL_RED,
                            GL.GL_FLOAT, d)
            for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_3D, k, GL.GL_NEAREST)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        self._band = band

    @staticmethod
    def _empty() -> dict:
        return {"index": np.full((1, 1, 1), -1.0, np.float32), "atlas": np.zeros((8, 8, 8), np.float32),
                "lo": (0, 0, 0), "slots": (1, 1, 1), "cell": 1.0, "empty": True}

    def draw(self, live, vp, eye, light, base, pixel: float, vao_cube: int, uniform) -> None:
        """Trace ``live`` (a LiveField) over its bounding box. ``uniform(prog, name)`` finds a location;
        the Solid lighting uniforms are set by the caller like for the mesh shader."""
        GL = self.GL
        self.upload(live.table)
        p = self.prog
        GL.glUseProgram(p)
        GL.glUniformMatrix4fv(uniform(p, "viewProj"), 1, GL.GL_TRUE, np.asarray(vp, np.float32))
        GL.glUniform3f(uniform(p, "lo"), *live.lo)
        GL.glUniform3f(uniform(p, "hi"), *live.hi)
        GL.glUniform3f(uniform(p, "eye"), *eye)
        GL.glUniform3f(uniform(p, "light"), *(light if light is not None else (0.4, -0.6, 1.0)))
        GL.glUniform3f(uniform(p, "base"), *base)
        GL.glUniform1i(uniform(p, "count"), self.count)
        GL.glUniform1f(uniform(p, "lip"), live.lip)
        GL.glUniform1f(uniform(p, "pixel"), pixel)
        GL.glUniform1i(uniform(p, "prog"), 1)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        self.upload_band(live.band)
        b = self._band
        GL.glUniform1i(uniform(p, "bandIndex"), 2)
        GL.glUniform1i(uniform(p, "bandAtlas"), 3)
        GL.glUniform3i(uniform(p, "bandLo"), *b["lo"])
        GL.glUniform3i(uniform(p, "bandSlots"), *b["slots"])
        GL.glUniform1f(uniform(p, "bandCell"), float(b["cell"]))
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_3D, self.band_tex[0])
        GL.glActiveTexture(GL.GL_TEXTURE3)
        GL.glBindTexture(GL.GL_TEXTURE_3D, self.band_tex[1])
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_FRONT)  # the box's far faces: rays start at the eye or the near face, whichever is later
        GL.glEnable(GL.GL_SAMPLE_ALPHA_TO_COVERAGE)  # soft silhouettes in multisampled targets
        GL.glBindVertexArray(vao_cube)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDisable(GL.GL_SAMPLE_ALPHA_TO_COVERAGE)
        GL.glDisable(GL.GL_CULL_FACE)


class LiveField:
    """What the viewport traces for the displayed field node: the packed program, its bounds and Lipschitz
    bound, and the field itself (for exact picking on the CPU)."""

    __slots__ = ("band", "field", "hi", "lip", "lo", "node", "table")

    def __init__(self, node: str, field, table: np.ndarray, lip: float, band: dict | None = None):
        self.node, self.field, self.table, self.lip, self.band = node, field, table, lip, band
        lo, hi = field.bounds()
        pad = 0.02 * float(np.max(np.asarray(hi) - np.asarray(lo))) + 1e-4
        self.lo = tuple(float(v) for v in np.asarray(lo) - pad)
        self.hi = tuple(float(v) for v in np.asarray(hi) + pad)


def live_field(node: str, field) -> LiveField | None:
    """A LiveField for a FieldModel, or None when it can't be traced on the GPU (the mesh is shown then)."""
    if field is None:
        return None
    packed = field.cached(("gl_field",), lambda: pack(field.recipe()))
    if packed is None:
        return None
    return LiveField(node, field, *packed)


def pick(live: LiveField, o, d, scene_hit: float | None = None) -> tuple[str | None, float | None]:
    """The field node that made the surface where the ray first meets the traced field, and the distance;
    (None, None) on a miss or when a scene object (``scene_hit``) is nearer."""
    from ..fields.damage import ray_through

    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    entry, _ = ray_through(live.field, o, d)
    if entry is None:
        return None, None
    dist = float(np.linalg.norm(entry - o))
    if scene_hit is not None and scene_hit < dist:
        return None, None
    r = live.field.recipe()
    _, owner = r.evaluate(np.asarray(entry, np.float64)[None])
    ids = r.shape_ids()
    i = int(owner[0])
    return (ids[i] if 0 <= i < len(ids) else None), dist
