// SPDX-License-Identifier: GPL-3.0-or-later
// Solid's cavity (ridges lighter, valleys darker) and object outlines, in screen space as Blender's Solid mode
// does (the GL viewport's gl_solid.py ported): each pixel's view-space normal and depth against its neighbours.
// curvature = how fast the normal turns across the pixel; an outline wherever the surface jumps in depth or meets
// the background. Reads the frame's colour, normal and depth, writes the result to ``dst`` (copied back after).

struct SolidFx {
    Texture2D<float4> color;
    Texture2D<float4> normal;
    Texture2D<float> depth;
    RWTexture2D<float4> dst;
    int4 view;  // x0, y0, width, height of the view in the frame
    float4 outline_color;
    float px;  // device pixels per logical pixel
    float near;
    float far;
    int cavity;
    float ridge;
    float valley;
    int outline;
    float flat;  // orthographic: how far off things count as (0: perspective, by their depth)
};
ParameterBlock<SolidFx> X;

float lin(float d) {  // Vulkan depth (0..1, from a GL projection remapped) to distance
    if (X.flat > 0.0) return X.near + d * (X.far - X.near);
    float z = d * 2.0 - 1.0;
    return 2.0 * X.near * X.far / (X.far + X.near - z * (X.far - X.near));
}

int2 clampv(int2 p) { return clamp(p, X.view.xy, X.view.xy + X.view.zw - 1); }
float4 nrm(float2 p) { return X.normal.Load(int3(clampv(int2(round(p))), 0)); }
float dz(float2 p) { return lin(X.depth.Load(int3(clampv(int2(round(p))), 0))); }

[shader("compute")]
[numthreads(8, 8, 1)]
void solid_fx(uint3 tid : SV_DispatchThreadID) {
    if (any(int2(tid.xy) >= X.view.zw)) return;
    int2 q = X.view.xy + int2(tid.xy);
    float2 p = float2(q);
    float4 c = X.color.Load(int3(q, 0));
    float4 n = X.normal.Load(int3(q, 0));
    float z = lin(X.depth.Load(int3(q, 0)));
    float3 col = c.rgb;
    if (X.cavity == 1 && n.a > 0.9) {
        float curv = 0.0, wsum = 0.0;
        for (int s = 1; s <= 3; s++) {
            float o = X.px * float(s);
            float4 r = nrm(p + float2(o, 0)), l = nrm(p - float2(o, 0));
            float4 u = nrm(p - float2(0, o)), b = nrm(p + float2(0, o));  // up the image is up in view space
            float zr = dz(p + float2(o, 0)), zl = dz(p - float2(o, 0));
            float zu = dz(p - float2(0, o)), zb = dz(p + float2(0, o));
            float tol = 0.04 * (X.flat > 0.0 ? X.flat : z) + 1e-4;
            float okx = step(0.9, min(r.a, l.a)) * step(abs(zr - zl), tol * 2.0 * float(s));
            float oky = step(0.9, min(u.a, b.a)) * step(abs(zu - zb), tol * 2.0 * float(s));
            float w = 1.0 / float(s);
            curv += w * (okx * (r.x - l.x) + oky * (u.y - b.y));
            wsum += w * 0.5 * (okx + oky);
        }
        curv = wsum > 0.0 ? curv / (2.0 * wsum) : 0.0;
        col += X.ridge * clamp(curv * 2.5, 0.0, 1.0) * (0.35 + 0.65 * col);
        col *= 1.0 - X.valley * clamp(-curv * 2.5, 0.0, 1.0) * 0.75;
    }
    if (X.outline == 1 && (n.a > 0.9 || n.a < 0.5)) {
        float edge = 0.0;
        for (int i = 0; i < 12; i++) {
            float a = float(i) * 0.5235988 + 0.2617994;
            float2 o = X.px * 1.25 * float2(cos(a), -sin(a));
            float na = nrm(p + o).a;
            float zo = dz(p + o);
            if (n.a > 0.5 && na < 0.5) edge += 1.0;
            else if (n.a > 0.5) edge += smoothstep(0.04, 0.08, (zo - z) / (X.flat > 0.0 ? X.flat : z));
        }
        edge = clamp(edge / 4.0, 0.0, 1.0);
        col = lerp(col, X.outline_color.rgb, edge * X.outline_color.a);
    }
    X.dst[q] = float4(col, 1.0);
}
