// SPDX-License-Identifier: GPL-3.0-or-later
// GPU text and flat shapes (vk/text.py): one instanced draw of quads, each a solid rectangle, a hinted glyph bitmap
// (coverage at exact device pixels, from the same font files and rasteriser as Qt) or an SDF glyph (large or rotated
// text). Output is premultiplied, blended "over" in the frame's sRGB-encoded RGBA8 as Qt's painter blends.

struct Quad {
    float4 origin_uv;  // xy: frame px of the quad's top-left corner; zw: atlas px of the glyph's top-left
    float4 axes;       // the quad's x edge (xy) and y edge (zw) in frame px (rotation, size)
    float4 color;      // sRGB, straight alpha
    float2 uv_size;    // atlas px of the glyph's box
    int mode;          // 0 solid, 1 bitmap glyph, 2 SDF glyph
    float sdf_scale;   // SDF: frame px per atlas px
};

struct TextArgs {
    StructuredBuffer<Quad> quads;
    Texture2D<float> bitmaps;  // R8 coverage atlas
    Texture2D<float> sdf;      // R8 distance atlas (0.5 = the outline)
    SamplerState smp;
    float2 frame;
    float spread;              // SDF: atlas px of distance from 0.5 to 0 or 1
    float pad;
};
ParameterBlock<TextArgs> T;

struct TOut {
    float4 pos : SV_Position;
    float2 uv;
    nointerpolation int q;
};

[shader("vertex")]
TOut text_vs(uint vid : SV_VertexID) {
    int q = int(vid / 6u);
    uint k = vid % 6u;
    float2 c = float2(float(k == 1u || k == 2u || k == 4u), float(k == 2u || k == 4u || k == 5u));
    Quad d = T.quads[q];
    float2 p = d.origin_uv.xy + d.axes.xy * c.x + d.axes.zw * c.y;
    TOut o;
    o.uv = d.origin_uv.zw + d.uv_size * c;
    o.q = q;
    o.pos = float4(p.x / T.frame.x * 2.0 - 1.0, 1.0 - p.y / T.frame.y * 2.0, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 text_fs(TOut i) : SV_Target {
    Quad d = T.quads[i.q];
    float a = d.color.a;
    if (d.mode == 1) {
        a *= T.bitmaps.Load(int3(int2(floor(i.uv)), 0));
    } else if (d.mode == 2) {
        uint w, h;
        T.sdf.GetDimensions(w, h);
        float dist = T.sdf.SampleLevel(T.smp, i.uv / float2(w, h), 0);
        float px = 1.0 / max(1e-3, 2.0 * T.spread * d.sdf_scale);  // one frame pixel in distance units
        a *= saturate((dist - 0.5) / px + 0.5);
    }
    if (a <= 0.0) discard;
    return float4(d.color.rgb * a, a);
}
