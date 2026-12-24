// SPDX-License-Identifier: GPL-3.0-or-later
// Looking through a camera (vk/camera_fx.py): a picture behind or over the shot, what is in focus, and a quick depth of field.
// Runs over one view's drawn scene and its depth. The blur's size is the thin lens's: apex * |1 / depth - 1 / focus| pixels
// across, the same formula the renderer's lens gives, so the preview and the render agree on what is soft and how much.

struct CameraFx {
    Texture2D<float4> color;
    Texture2D<float> depth;
    RWTexture2D<float4> dst;
    Texture2D<float4> picture;
    SamplerState smp;
    int4 view;       // x0, y0, width, height of the view in the target
    float4 frame;    // x, y, width, height of the camera's picture in the view, pixels
    float4 to_uv;    // frame position (0..1, less 0.5) -> picture uv, a 2x2 matrix
    float4 place;    // xy: added to it; z: strength; w: 0 no picture, 1 behind, 2 in front
    float4 tint;     // the highlight's colour (sRGB), a: how strong
    float near;
    float far;
    float focus;
    float apex;      // pixels of this view
    float apex_out;  // pixels of the finished picture
    float sharp_px;  // blurred less than this counts as sharp, in finished pixels
    int mode;        // 0 nothing, 1 highlight, 2 blur, 3 both eyes in one
    float pad;
};
ParameterBlock<CameraFx> X;

float dist(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * X.near * X.far / (X.far + X.near - z * (X.far - X.near));
}
int2 clampv(int2 p) { return clamp(p, X.view.xy, X.view.xy + X.view.zw - 1); }
float soft(float d) { return abs((d >= 1.0 ? 0.0 : 1.0 / dist(d)) - 1.0 / X.focus); }
float3 seen(int2 q) { return X.color.Load(int3(q, 0)).rgb; }
float grey(int2 q) { return dot(seen(clampv(q)), float3(0.299, 0.587, 0.114)); }

[shader("compute")]
[numthreads(8, 8, 1)]
void camera_fx(uint3 tid : SV_DispatchThreadID) {
    if (any(int2(tid.xy) >= X.view.zw)) return;
    int2 q = X.view.xy + int2(tid.xy);
    float4 c = X.color.Load(int3(q, 0));
    if (X.mode == 3) {  // red cyan glasses: ``picture`` is the left eye's whole frame
        X.dst[q] = float4(X.picture.Load(int3(q, 0)).r, c.gb, c.a);
        return;
    }
    float d = X.depth.Load(int3(q, 0));
    float3 col = c.rgb;
    if (X.mode == 2 && X.apex > 0.0) {
        float own = 0.5 * soft(d) * X.apex;  // radius, pixels
        const float most = 48.0;
        float reach = 0.0;
        for (int i = 0; i < 24; i++) {  // the widest blur near by: soft things in front spread over sharp ones
            float r = most * sqrt((i + 0.5) / 24.0), a = 2.399963 * i;
            float e = X.depth.Load(int3(clampv(q + int2(r * cos(a), r * sin(a))), 0));
            float s = min(0.5 * soft(e) * X.apex, most);
            if (s >= r && e <= d) reach = max(reach, s);
        }
        float R = clamp(max(own, reach), 0.0, most);
        if (R > 0.6) {
            float3 sum = col;
            float w = 1.0;
            for (int i = 0; i < 96; i++) {
                float r = R * sqrt((i + 0.5) / 96.0), a = 2.399963 * i;
                int2 p = clampv(q + int2(round(float2(r * cos(a), r * sin(a)))));
                float e = X.depth.Load(int3(p, 0));
                float s = 0.5 * soft(e) * X.apex;
                if (e > d + 1e-6) s = min(s, own);  // what lies behind doesn't spread over what is in front
                float k = saturate(s - r + 1.0);
                sum += k * seen(p);
                w += k;
            }
            col = sum / w;
        }
    }
    if (X.mode == 1 && d < 1.0) {
        float blur = soft(d) * X.apex_out;
        float in_focus = X.apex_out > 0.0 ? smoothstep(X.sharp_px * 1.25, X.sharp_px * 0.75, blur) : 1.0;
        float gx = grey(q + int2(1, 0)) - grey(q - int2(1, 0)), gy = grey(q + int2(0, 1)) - grey(q - int2(0, 1));
        float edge = saturate(6.0 * sqrt(gx * gx + gy * gy));
        col = lerp(col, X.tint.rgb, X.tint.a * in_focus * (0.22 + 0.78 * edge));
    }
    if (X.place.w > 0.5 && (X.place.w > 1.5 || d >= 1.0)) {
        float2 f = (float2(tid.xy) + 0.5 - X.frame.xy) / X.frame.zw - 0.5 - X.place.xy;
        float2 uv = float2(X.to_uv.x * f.x + X.to_uv.y * f.y, X.to_uv.z * f.x + X.to_uv.w * f.y) + 0.5;
        if (all(uv >= 0.0) && all(uv <= 1.0)) {
            float4 p = X.picture.SampleLevel(X.smp, uv, 0);
            col = lerp(col, p.rgb, p.a * X.place.z);
        }
    }
    X.dst[q] = float4(col, c.a);
}
