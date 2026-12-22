// SPDX-License-Identifier: GPL-3.0-or-later
// Gamma glass drawn in the Vulkan frame (spec: judges 2026-12-15 glass-look/SUMMARY.md; numbers: glass_tokens.py).
//
// - kawase_down / kawase_up: the dual-Kawase blur of the shot (half resolution and down, then back up to half)
// - probe: each glass shape's backdrop luminance (4x4 taps of the most blurred level), smoothed over frames and
//   quantised so the frost and the text bed never shimmer; one thread per shape
// - glass_vs / glass_fs: one shape (a clockwise polygon, an SDF so every chamfer and rim is anti-aliased): the
//   muted blur (refracted only inside the rim band), the frost tint thickened where the shot is bright, the body
//   gradient, the text bed, the sheen, the rim (lit by the scene's key light), the cut-glass facets and the glint
// - layer_vs / layer_fs: a premultiplied picture (a Qt panel's contents) at its place in the frame
//
// Colours are sRGB-encoded token values blended in the frame's sRGB-encoded RGBA8, as Qt's painter blends them,
// so the Qt-styled docks and the GPU glass match.

// ---------------------------------------------------------------------------------------------------------------
// blur
struct Blur {
    Texture2D<float4> src;
    SamplerState smp;
    RWTexture2D<float4> dst;
    float2 src_texel;  // 1 / source size
    float2 dst_texel;  // 1 / destination size
    int2 dst_size;
    float offset;
    float pad;
    StructuredBuffer<int2> tiles;  // 8x8 destination tiles to fill (the glass's footprint plus the blur's reach)
};
ParameterBlock<Blur> B;

// one thread group per listed tile: the rest of the level is never read under a glass shape
int2 blur_px(uint3 gid, uint3 gtid) { return B.tiles[gid.x] * 8 + int2(gtid.xy); }

[shader("compute")]
[numthreads(8, 8, 1)]
void kawase_down(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint3 tid = uint3(blur_px(gid, gtid), 0);
    if (any(int2(tid.xy) >= B.dst_size)) return;
    float2 uv = (float2(tid.xy) + 0.5) * B.dst_texel;
    float2 h = B.src_texel * (0.5 + B.offset);
    float4 s = B.src.SampleLevel(B.smp, uv, 0) * 4.0;
    s += B.src.SampleLevel(B.smp, uv + float2(-h.x, -h.y), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(h.x, -h.y), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(-h.x, h.y), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(h.x, h.y), 0);
    B.dst[tid.xy] = s / 8.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void kawase_up(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint3 tid = uint3(blur_px(gid, gtid), 0);
    if (any(int2(tid.xy) >= B.dst_size)) return;
    float2 uv = (float2(tid.xy) + 0.5) * B.dst_texel;
    float2 h = B.src_texel * (0.5 + B.offset);
    float4 s = B.src.SampleLevel(B.smp, uv + float2(-h.x * 2.0, 0.0), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(h.x * 2.0, 0.0), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(0.0, -h.y * 2.0), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(0.0, h.y * 2.0), 0);
    s += B.src.SampleLevel(B.smp, uv + float2(-h.x, -h.y), 0) * 2.0;
    s += B.src.SampleLevel(B.smp, uv + float2(h.x, -h.y), 0) * 2.0;
    s += B.src.SampleLevel(B.smp, uv + float2(-h.x, h.y), 0) * 2.0;
    s += B.src.SampleLevel(B.smp, uv + float2(h.x, h.y), 0) * 2.0;
    B.dst[tid.xy] = s / 12.0;
}

// ---------------------------------------------------------------------------------------------------------------
// shapes
struct Shape {
    float4 box;     // x0, y0, x1, y1 of the polygon in frame pixels
    float4 tint;    // the frost (sRGB, alpha = the token's)
    int first;      // first point in P.pts
    int count;      // points (clockwise on screen)
    int slot;       // probe slot (kept while the shape lives)
    int flags;      // 1 focused, 2 text bed, 4 frosted (blur behind; else the plain fallback), 8 adapt, 16 new
    float band;     // rim band (px)
    float px;       // device pixels per logical pixel
    float glint_run;
    int tri_first;  // first vertex of its triangles in R.tris (the polygon grown by 2 px, ear-clipped)
};

struct Probe {
    float4 v;  // x smoothed bright luminance, y smoothed dark luminance, z frost alpha, w text-bed factor (0..1)
};

struct Shapes {
    StructuredBuffer<Shape> shapes;
    StructuredBuffer<float2> pts;
    RWStructuredBuffer<Probe> probe;
    Texture2D<float4> coarse;  // the most blurred level
    SamplerState smp;
    int count;
    float smooth;   // per-frame moving-average weight
    float steps;    // quantisation steps of the smoothed luminance
    int light_glass;  // pale glass (Appearance: Light): thicken over dark shots, not bright ones
    float2 frame;   // frame size in px
    float bed_lo;   // text-bed opacity over the darkest / brightest shot
    float bed_hi;
};
ParameterBlock<Shapes> S;

float lin1(float c) { return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4); }
float luma(float3 c) { return 0.2126 * lin1(c.r) + 0.7152 * lin1(c.g) + 0.0722 * lin1(c.b); }

static const float TEXT_BED_LUMINANCE = 0.12;  // glass.TEXT_BED_LUMINANCE
static const float LIGHT_BED_LUMINANCE = 0.30;

[shader("compute")]
[numthreads(32, 1, 1)]
void probe(uint3 tid : SV_DispatchThreadID) {
    int i = int(tid.x);
    if (i >= S.count) return;
    Shape s = S.shapes[i];
    float bright = 0.0, dark = 1.0;
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            float2 p = lerp(s.box.xy, s.box.zw, (float2(x, y) + 0.5) / 4.0);
            float l = luma(S.coarse.SampleLevel(S.smp, p / S.frame, 0).rgb);
            bright = max(bright, l);
            dark = min(dark, l);
        }
    }
    Probe pr = S.probe[s.slot];
    if (pr.v.x < 0.0 || (s.flags & 16) != 0) {  // a new shape: start from this frame
        pr.v.x = bright;
        pr.v.y = dark;
    } else {
        pr.v.x = lerp(pr.v.x, bright, S.smooth);
        pr.v.y = lerp(pr.v.y, dark, S.smooth);
    }
    float qb = round(pr.v.x * S.steps) / S.steps, qd = round(pr.v.y * S.steps) / S.steps;
    float base = s.tint.a;
    float lt = luma(s.tint.rgb);
    float a = base, t = 0.0;
    if ((s.flags & 8) != 0) {
        if (S.light_glass != 0) {
            if (qd < LIGHT_BED_LUMINANCE) a = min(0.97, max(base, (LIGHT_BED_LUMINANCE - qd) / max(1e-6, lt - qd)));
            t = saturate(1.0 - qd / 0.5);
        } else {
            if (qb > TEXT_BED_LUMINANCE) a = min(0.94, max(base, (qb - TEXT_BED_LUMINANCE) / max(1e-6, qb - lt)));
            t = saturate((qb - 0.05) / 0.45);
        }
    }
    pr.v.z = a;
    pr.v.w = t;
    S.probe[s.slot] = pr;
}

// ---------------------------------------------------------------------------------------------------------------
// what the glass draws read (the probe's results read-only)
struct Draw {
    StructuredBuffer<Shape> shapes;
    StructuredBuffer<float2> pts;
    StructuredBuffer<Probe> probe;
    StructuredBuffer<float2> tris;
    float2 frame;
    int light_glass;
    int shape;      // the shape this draw fills
    float bed_lo;
    float bed_hi;
    float pad0, pad1;
};
ParameterBlock<Draw> R;

// the glass material (token colours, sRGB with alpha)
struct GlassMat {
    float4 top, bottom, fallback, bed, bed_worst, sheen;
    float4 rim_outer, rim_outer_shade, rim_dark, rim_band, rim_inner, rim_inner_focus, rim_glint, rim_bevel;
    float4 facet_lit, facet_lit_edge, facet_lit_inner, facet_shade, facet_shade_edge, facet_shade_inner;
    float2 light;        // screen-space direction towards the key light (y down)
    float saturation;    // how much colour the frost keeps of the shot
    float ceiling;       // brightest channel it lets through (dark glass)
    float floor_light;   // darkest channel (pale glass)
    float refract_px;    // refraction band (px, logical)
    float refract_shift; // backdrop shift at the very edge (px, logical)
    float facet_w;       // facet band (px, logical)
    // obsidian (bible v3, section 3): polished black volcanic glass instead of the blue-grey frost
    float obs_on;        // 1 dark appearance (obsidian), 0 the light appearance keeps its pale frost
    float obs_dim;       // the refracted shot is darkened to this share
    float obs_body;      // opacity of the obsidian body over it
    float obs_band;      // flow-band brightness
    float obs_reflect;   // screen-space reflection of the shot on the gloss
    float obs_gloss;     // top gloss
    float obs_streak;    // the one specular streak
    float obs_shadow;    // inner shadow at the edges
    float obs_fresnel;   // how far round the frame the rim stays bright (px, logical)
    Texture2D<float4> blur;  // the half-res blur
    SamplerState smp;
};
ParameterBlock<GlassMat> M;

struct GOut {
    float4 pos : SV_Position;
    float2 p;  // frame pixel
};

[shader("vertex")]
GOut glass_vs(uint vid : SV_VertexID) {
    Shape s = R.shapes[R.shape];
    float2 p = R.tris[s.tri_first + int(vid)];
    GOut o;
    o.p = p;
    float2 ndc = float2(p.x / R.frame.x * 2.0 - 1.0, 1.0 - p.y / R.frame.y * 2.0);  // y down the frame
    o.pos = float4(ndc.x, ndc.y, 0.0, 1.0);
    return o;
}

// signed distance to the polygon (positive inside, px) and the nearest edge (start point, unit direction)
float poly_sdf(Shape s, float2 p, out float2 ea, out float2 ed) {
    float best = 1e9;
    bool inside = false;
    ea = float2(0.0);
    ed = float2(1.0, 0.0);
    for (int i = 0; i < s.count; i++) {
        float2 a = R.pts[s.first + i];
        float2 b = R.pts[s.first + (i + 1) % s.count];
        float2 e = b - a, w = p - a;
        float t = saturate(dot(w, e) / max(1e-9, dot(e, e)));
        float2 q = w - e * t;
        float d = dot(q, q);
        if (d < best) {
            best = d;
            ea = a;
            ed = normalize(e);
        }
        bool c1 = p.y >= a.y, c2 = p.y < b.y, c3 = e.x * w.y > e.y * w.x;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) inside = !inside;
    }
    float d = sqrt(best);
    return inside ? d : -d;
}

float4 over(float4 dst, float4 src) {  // straight-alpha "source over"
    float a = src.a + dst.a * (1.0 - src.a);
    float3 c = a > 1e-6 ? (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / a : float3(0.0);
    return float4(c, a);
}

float line_at(float d, float at, float width) {  // coverage of a line ``width`` px wide centred at depth ``at``
    return saturate(width * 0.5 + 0.5 - abs(d - at));
}

// value noise and a little fbm in window pixels: one slab for the whole window, so the flow bands line up from
// panel to panel (they are cut from the same stone)
float hash2(float2 q) { return frac(sin(dot(q, float2(127.1, 311.7))) * 43758.5453); }
float vnoise(float2 q) {
    float2 i = floor(q), f = frac(q);
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash2(i), hash2(i + float2(1, 0)), u.x), lerp(hash2(i + float2(0, 1)), hash2(i + float2(1, 1)), u.x), u.y);
}
float fbm(float2 q) {
    float a = 0.5, v = 0.0;
    for (int k = 0; k < 4; k++) { v += a * vnoise(q); q = q * 2.03 + 17.0; a *= 0.5; }
    return v;
}

// the obsidian body at window pixel p (straight alpha): near-black with faint flow banding, a very low green-blue
// sheen in the bands and violet towards the top-left glare
float obsidian_band(float2 p, float px) {
    float2 q = p / px;  // logical px: the stone looks the same on every screen
    float warp = fbm(q / 300.0) * 260.0 + fbm(q / 80.0) * 40.0;
    float flow = sin((q.x * 0.35 + q.y * 0.9 + warp) / 60.0);
    return pow(flow * 0.5 + 0.5, 4.0) * (0.5 + 0.5 * fbm(q / 120.0 + 3.0));
}

float4 obsidian(float2 p, float px) {
    float band = obsidian_band(p, px);
    float v = 0.010 + band * M.obs_band;
    float3 c = float3(v * 0.97, v * (1.0 + band * 0.08), v * 1.03);
    return float4(c, M.obs_body);
}

float3 mute(float3 c) {
    float g = dot(c, float3(0.2126, 0.7152, 0.0722));
    float3 r = g + (c - g) * M.saturation;
    if (R.light_glass != 0) return M.floor_light + r * (1.0 - M.floor_light);
    float peak = max(r.r, max(r.g, r.b));
    return peak > M.ceiling ? r * (M.ceiling / max(peak, 1e-6)) : r;
}

[shader("fragment")]
float4 glass_fs(GOut i) : SV_Target {
    Shape s = R.shapes[R.shape];
    float2 p = i.p;
    float2 ea, ed;
    float d = poly_sdf(s, p, ea, ed);
    float cover = saturate(d + 0.5);
    if (cover <= 0.0) discard;
    float px = s.px;
    float2 inward = float2(-ed.y, ed.x);  // clockwise on screen: (-dy, dx) points inside
    float4 pr = R.probe[s.slot].v;
    // the body: the muted blur (refracted in the rim band) under the frost, or the plain fallback tint
    float4 col;
    float2 size = s.box.zw - s.box.xy;
    float vt = saturate((p.y - s.box.y) / max(1.0, size.y));
    if ((s.flags & 4) != 0) {
        float rb = M.refract_px * px;
        float2 q = p;
        if (d < rb) q += inward * M.refract_shift * px * (1.0 - saturate(d / rb));
        float3 shot = mute(M.blur.SampleLevel(M.smp, q / R.frame, 0).rgb);
        bool obs = M.obs_on > 0.5 && R.light_glass == 0;
        col = float4(obs ? shot * M.obs_dim : shot, 1.0);
        col = over(col, float4(s.tint.rgb, pr.z));
        col = over(col, lerp(M.top, M.bottom, vt));
        if (obs) col = over(col, obsidian(p, px));  // the near-black stone body
    } else {
        col = M.fallback;
    }
    if (M.obs_on > 0.5 && R.light_glass == 0)  // the inner shadow: the stone is thick at its edges
        col = over(col, float4(0.0, 0.0, 0.0, M.obs_shadow * (1.0 - saturate(d / (12.0 * px)))));
    float band = s.band;
    // the text bed: everything inside the band; thicker where the shot is bright (dark glass) or dark (pale glass)
    if ((s.flags & 2) != 0) {
        float4 bed = lerp(M.bed, float4(M.bed_worst.rgb, M.bed.a), pr.w);
        bed.a = lerp(R.bed_lo, R.bed_hi, pr.w) * saturate(d - (band + 1.0) + 0.5);
        col = over(col, bed);
    }
    // obsidian over the bed: the stone's bands, reflection, gloss and streak must show behind the words too
    if ((s.flags & 4) != 0 && M.obs_on > 0.5 && R.light_glass == 0) {
        col = over(col, float4(1.0, 1.0, 1.0, M.obs_band * obsidian_band(p, px)));  // the flow bands
        // a faint reflection of the shot on the polish: the shot mirrored about the panel's top edge
        float2 m = float2(p.x, 2.0 * s.box.y - p.y + size.y * 0.35);
        float3 refl = mute(M.blur.SampleLevel(M.smp, clamp(m, float2(0.0), R.frame) / R.frame, 0).rgb);
        col = over(col, float4(refl * M.obs_dim, M.obs_reflect));
        col = over(col, float4(1.0, 1.0, 1.0, M.obs_gloss * pow(1.0 - vt, 3.0)));
        float sy = s.box.y + min(size.y * 0.07, 40.0 * px) + (p.x - s.box.x) * 0.05;
        float run = clamp(1.0 - (p.x - s.box.x) / max(1.0, size.x), 0.2, 1.0);
        col = over(col, float4(1.0, 1.0, 1.0, M.obs_streak * exp(-pow((p.y - sy) / (2.5 * px), 2.0)) * run));
    }
    // the sheen: light caught from the top left, gone before the middle
    float reach = max(40.0 * px, min(size.x, size.y) * 1.2);
    float sh = 1.0 - saturate(dot(p - s.box.xy, float2(0.5, 0.5)) / (reach * 0.55));
    col = over(col, float4(M.sheen.rgb, M.sheen.a * sh));
    // the rim: pale band, inner line, then the edges
    col = over(col, float4(M.rim_band.rgb, M.rim_band.a * saturate(band - d + 0.5)));
    bool focused = (s.flags & 1) != 0;
    float4 inner = focused ? M.rim_inner_focus : M.rim_inner;
    col = over(col, float4(inner.rgb, inner.a * line_at(d, band, (focused ? 1.5 : 1.25) * px)));
    bool diagonal = abs(ed.x) > 0.2 && abs(ed.y) > 0.2;
    float lit = dot(-inward, M.light);  // > 0: the edge faces the key light
    if (diagonal) {  // a cut-glass facet: lit facing the light, in shade away from it
        float fw = M.facet_w * px;
        bool on = lit > 0.0;
        float4 f = on ? M.facet_lit : M.facet_shade;
        float4 fe = on ? M.facet_lit_edge : M.facet_shade_edge;
        float4 fi = on ? M.facet_lit_inner : M.facet_shade_inner;
        col = over(col, float4(f.rgb, f.a * saturate(fw - d + 0.5)));
        col = over(col, float4(fi.rgb, fi.a * line_at(d, fw, 1.0 * px)));
        col = over(col, float4(fe.rgb, fe.a * line_at(d, 0.6 * px, 1.2 * px)));
    } else {
        float k = saturate(lit * 1.25);  // 1 on the lit edges, 0 on the shaded ones
        if (k > 0.0) {  // the bevel: the rounded lip, bright at the edge and gone half a band in
            float depth = max(2.0 * px, band * 0.6);
            col = over(col, float4(M.rim_bevel.rgb, M.rim_bevel.a * k * saturate(1.0 - d / depth)));
        }
        float t = saturate(dot(p - s.box.xy, float2(1.0, 1.0)) / max(1.0, size.x + size.y));
        float4 outer = lerp(M.rim_outer, M.rim_outer_shade, max(t, 1.0 - k));
        if (M.obs_on > 0.5 && R.light_glass == 0) {  // fresnel: bright at the top-left cut, fading round the frame
            float f = exp(-length(p - R.pts[s.first]) / max(1.0, M.obs_fresnel * px));
            outer = lerp(M.rim_outer_shade, M.rim_outer, f);
        }
        col = over(col, float4(outer.rgb, outer.a * line_at(d, 0.5 * px, 1.0 * px)));
        col = over(col, float4(M.rim_dark.rgb, M.rim_dark.a * line_at(d, 2.0 * px, 1.0 * px)));
        // the glint: one static run of light from the top-left cut along the lit edges
        if (k > 0.0 && s.glint_run > 0.0) {
            float2 start = R.pts[s.first];
            float g = 1.0 - saturate(length(p - start) / s.glint_run);
            col = over(col, float4(M.rim_glint.rgb, M.rim_glint.a * g * k * line_at(d, 0.6 * px, 1.2 * px)));
        }
    }
    return float4(col.rgb, col.a * cover);
}

// ---------------------------------------------------------------------------------------------------------------
// a premultiplied picture at a rect of the frame
struct Layer {
    Texture2D<float4> img;
    float4 rect;  // x0, y0, x1, y1 in frame pixels
    float2 frame;
    float opacity;
    float pad;
    StructuredBuffer<float4> tiles;  // the inked parts of the picture (frame pixels): six vertices each
};
ParameterBlock<Layer> L;

struct LOut {
    float4 pos : SV_Position;
    float2 uv;
};

[shader("vertex")]
LOut layer_vs(uint vid : SV_VertexID) {
    uint k = vid % 6;
    float4 t = L.tiles[vid / 6];
    float2 c = float2(float(k == 1 || k == 2 || k == 4), float(k == 2 || k == 4 || k == 5));
    float2 p = lerp(t.xy, t.zw, c);
    LOut o;
    o.uv = (p - L.rect.xy) / max(L.rect.zw - L.rect.xy, float2(1e-6));
    float2 ndc = float2(p.x / L.frame.x * 2.0 - 1.0, 1.0 - p.y / L.frame.y * 2.0);
    o.pos = float4(ndc.x, ndc.y, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 layer_fs(LOut i) : SV_Target {
    uint w, h;
    L.img.GetDimensions(w, h);
    int2 q = clamp(int2(i.uv * float2(w, h)), int2(0), int2(int(w) - 1, int(h) - 1));
    return L.img.Load(int3(q, 0)) * L.opacity;
}
