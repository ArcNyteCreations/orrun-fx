// SPDX-License-Identifier: GPL-3.0-or-later
// Draws the Qt panels' pictures into a Vulkan frame (vk/pictures.py); colors are sRGB, blended as Qt blends them.

// a premultiplied picture at a rect of the frame
struct Picture {
    Texture2D<float4> img;
    float4 rect;  // x0, y0, x1, y1 in frame pixels
    float2 frame;
    StructuredBuffer<float4> tiles;  // the inked parts of the picture (frame pixels): six vertices each
};
ParameterBlock<Picture> L;

struct POut {
    float4 pos : SV_Position;
    float2 uv;
};

[shader("vertex")]
POut picture_vs(uint vid : SV_VertexID) {
    uint k = vid % 6;
    float4 t = L.tiles[vid / 6];
    float2 c = float2(float(k == 1 || k == 2 || k == 4), float(k == 2 || k == 4 || k == 5));
    float2 p = lerp(t.xy, t.zw, c);
    POut o;
    o.uv = (p - L.rect.xy) / max(L.rect.zw - L.rect.xy, float2(1e-6));
    float2 ndc = float2(p.x / L.frame.x * 2.0 - 1.0, 1.0 - p.y / L.frame.y * 2.0);
    o.pos = float4(ndc.x, ndc.y, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 picture_fs(POut i) : SV_Target {
    uint w, h;
    L.img.GetDimensions(w, h);
    int2 q = clamp(int2(i.uv * float2(w, h)), int2(0), int2(int(w) - 1, int(h) - 1));
    return L.img.Load(int3(q, 0));
}
